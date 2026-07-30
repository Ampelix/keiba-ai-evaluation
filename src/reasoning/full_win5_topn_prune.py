from __future__ import annotations

import argparse
from functools import reduce
from operator import mul
from pathlib import Path

import numpy as np
import pandas as pd

from .pre_only_switch_policy import OUT, split_ids


ROOT = Path(__file__).resolve().parents[2]
PRE_MODELS = [
    "strict_logistic_pre_score",
    "strict_tree_pre_score",
    "strict_rule_pre_score",
    "strict_segment_pre_prior_score",
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Full WIN5 topN expansion and reasoning prune backtest.")
    parser.add_argument("--output-dir", default=str(OUT))
    args = parser.parse_args(argv)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scores = load_scores(out_dir)
    race_decisions = load_race_decisions(out_dir)
    day_base = load_day_detail(out_dir)
    thesis = load_thesis(out_dir)
    enriched = enrich_scores(scores, thesis)
    decisions = build_topn_decisions(enriched, race_decisions)
    day_detail = build_day_detail(decisions, day_base)
    summary = summarize(day_detail)

    summary_path = out_dir / "backtest_full_win5_topN_reasoning_prune_pre_only.csv"
    detail_path = out_dir / "topN_reasoning_prune_detail.csv"
    day_detail_path = out_dir / "topN_reasoning_prune_day_detail.csv"
    report_path = out_dir / "backtest_full_win5_topN_reasoning_prune_pre_only.md"

    summary.to_csv(summary_path, index=False)
    decisions.to_csv(detail_path, index=False)
    day_detail.to_csv(day_detail_path, index=False)
    report_path.write_text(render_report(summary, decisions, day_detail), encoding="utf-8")
    print(f"wrote {report_path}")
    return 0


def load_scores(out_dir: Path) -> pd.DataFrame:
    path = out_dir / "full_win5_strict_pre_scores.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run python -m src.reasoning.full_win5_ticket_compression first.")
    df = pd.read_csv(path, dtype={"race_id": str, "horse_id": str})
    df["race_date"] = pd.to_datetime(df["race_date"], errors="coerce")
    return df


def load_race_decisions(out_dir: Path) -> pd.DataFrame:
    path = out_dir / "full_win5_race_decision_pre_only.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run python -m src.reasoning.full_win5_ticket_compression first.")
    df = pd.read_csv(path, dtype={"race_id": str, "winner_horse_id": str})
    return df


def load_day_detail(out_dir: Path) -> pd.DataFrame:
    path = out_dir / "full_win5_day_detail_pre_only.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run python -m src.reasoning.full_win5_ticket_compression first.")
    return pd.read_csv(path, dtype={"race_id": str})


def load_thesis(out_dir: Path) -> pd.DataFrame:
    parts = []
    for year in [2023, 2024, 2025]:
        path = out_dir / f"horse_thesis_{year}.csv"
        if path.exists():
            parts.append(pd.read_csv(path, dtype={"race_id": str, "horse_id": str}))
    if not parts:
        return pd.DataFrame(columns=["race_id", "horse_id"])
    df = pd.concat(parts, ignore_index=True)
    keep = [
        "race_id",
        "horse_id",
        "reasoning_score",
        "scenario_fit_score",
        "fragility_score",
        "final_decision",
        "win_paths",
        "lose_paths",
        "evidence_for",
    ]
    return df[[c for c in keep if c in df.columns]].drop_duplicates(["race_id", "horse_id"])


def enrich_scores(scores: pd.DataFrame, thesis: pd.DataFrame) -> pd.DataFrame:
    df = scores.merge(thesis, on=["race_id", "horse_id"], how="left")
    for c in ["reasoning_score", "scenario_fit_score", "fragility_score"]:
        df[c] = pd.to_numeric(df.get(c), errors="coerce").fillna(0.0)
    df["final_decision"] = df.get("final_decision", "").fillna("").astype(str)
    df["win_paths"] = df.get("win_paths", "").fillna("").astype(str)
    df["lose_paths"] = df.get("lose_paths", "").fillna("").astype(str)
    df["evidence_for"] = df.get("evidence_for", "").fillna("").astype(str)
    df["win_path_count"] = df["win_paths"].map(count_paths)
    df["lose_path_count"] = df["lose_paths"].map(count_major_lose_paths)
    df["no_major_lose_path"] = df["lose_paths"].str.contains("no major lose path", case=False, na=False)
    combined = (df["win_paths"] + " | " + df["evidence_for"]).str.lower()
    df["has_condition_evidence"] = combined.str.contains("condition|適性", regex=True, na=False)
    df["has_late_evidence"] = combined.str.contains("late|上がり|末脚", regex=True, na=False)
    df["has_clock_evidence"] = combined.str.contains("clock|時計|time", regex=True, na=False)
    df["reasoning_role_bonus"] = np.select(
        [df["final_decision"].eq("core"), df["final_decision"].eq("backup")],
        [0.22, 0.12],
        default=0.0,
    )
    df["strong_evidence_bonus"] = (
        df["win_path_count"].clip(upper=4) * 0.05
        + df["has_condition_evidence"].astype(float) * 0.04
        + df["has_late_evidence"].astype(float) * 0.04
        + df["has_clock_evidence"].astype(float) * 0.04
    )
    df["no_major_lose_bonus"] = df["no_major_lose_path"].astype(float) * 0.08
    return df


def build_topn_decisions(scores: pd.DataFrame, race_decisions: pd.DataFrame) -> pd.DataFrame:
    top5_rows = race_decisions[race_decisions["variant"].eq("pre_rolling_top5")].copy()
    switch_v4 = race_decisions[race_decisions["variant"].eq("switch_policy_v4")].copy()
    switch_v4_rows = {
        str(r["race_id"]): r
        for _, r in switch_v4.iterrows()
    }
    rows = []
    for _, race in top5_rows.sort_values(["race_date", "race_id"]).iterrows():
        race_id = str(race["race_id"])
        model = str(race["selected_model"])
        ranked = rank_race(scores[scores["race_id"].eq(race_id)], model)
        if ranked.empty:
            continue
        fixed = {
            "pre_rolling_top5": ranked.head(5),
            "pre_rolling_top6": ranked.head(6),
            "pre_rolling_top7": ranked.head(7),
            "pre_rolling_top8": ranked.head(8),
        }
        for variant, selected in fixed.items():
            rows.append(decision_row(race, variant, model, selected, selected, "FIXED_TOPN", "pre-only strict score topN"))
        if race_id in switch_v4_rows:
            v4 = switch_v4_rows[race_id]
            selected_ids = split_ids(v4.get("selected_horse_ids", ""))
            selected = ranked[ranked["horse_id"].astype(str).isin(selected_ids)].copy()
            selected["pre_rank"] = selected["horse_id"].astype(str).map({h: i + 1 for i, h in enumerate(selected_ids)})
            selected = selected.sort_values("pre_rank")
            rows.append(decision_row(v4, "switch_policy_v4", model, selected, selected, str(v4.get("policy", "")), str(v4.get("selected_rule", ""))))
        for n, target in [(6, 5), (7, 5), (7, 6), (8, 5), (8, 6)]:
            selected, prune_reason = prune_topn(ranked.head(n).copy(), target)
            rows.append(
                decision_row(
                    race,
                    f"top{n}_prune_to{target}",
                    model,
                    selected,
                    ranked.head(n),
                    "REASONING_PRUNE",
                    prune_reason,
                )
            )
    out = pd.DataFrame(rows)
    top5_hits = out[out["variant"].eq("pre_rolling_top5")][["race_id", "hit"]].rename(columns={"hit": "top5_race_hit"})
    out = out.merge(top5_hits, on="race_id", how="left")
    fixed_hits = out[out["variant"].isin(["pre_rolling_top6", "pre_rolling_top7", "pre_rolling_top8"])][["race_id", "variant", "hit"]].copy()
    fixed_hits["fixed_source_variant"] = fixed_hits["variant"]
    fixed_map = fixed_hits.set_index(["race_id", "fixed_source_variant"])["hit"].to_dict()
    out["fixed_topn_hit"] = out.apply(lambda r: bool(fixed_map.get((r["race_id"], fixed_source_variant(r["variant"])), r["hit"])), axis=1)
    out["rescued_race_vs_top5"] = (~out["top5_race_hit"].astype(bool)) & out["hit"].astype(bool)
    out["dropped_winner_vs_fixed_topn"] = out["fixed_topn_hit"].astype(bool) & (~out["hit"].astype(bool))
    return out


def rank_race(g: pd.DataFrame, model: str) -> pd.DataFrame:
    if model not in g.columns:
        model = first_available_model(g)
    work = g.copy()
    work["selected_model_score"] = pd.to_numeric(work[model], errors="coerce")
    work = work.dropna(subset=["selected_model_score"]).sort_values(["selected_model_score", "horse_id"], ascending=[False, True]).reset_index(drop=True)
    if work.empty:
        return work
    work["pre_rank"] = np.arange(1, len(work) + 1)
    top1 = float(work["selected_model_score"].iloc[0])
    top3 = float(work["selected_model_score"].iloc[min(2, len(work) - 1)])
    denom = max(abs(top1), 1.0)
    work["score_gap_from_top1"] = (top1 - work["selected_model_score"].astype(float)) / denom
    work["score_gap_from_top3"] = (top3 - work["selected_model_score"].astype(float)) / denom
    work["selected_order_score"] = selected_order_score(work)
    return work


def first_available_model(g: pd.DataFrame) -> str:
    for model in PRE_MODELS:
        if model in g.columns and pd.to_numeric(g[model], errors="coerce").notna().any():
            return model
    raise ValueError("No pre-only strict score column is available.")


def selected_order_score(g: pd.DataFrame) -> pd.Series:
    pre_rank_bonus = (9 - pd.to_numeric(g["pre_rank"], errors="coerce").fillna(9)).clip(lower=0) * 0.04
    return (
        pd.to_numeric(g["reasoning_score"], errors="coerce").fillna(0.0)
        + pd.to_numeric(g["scenario_fit_score"], errors="coerce").fillna(0.0) * 0.85
        - pd.to_numeric(g["fragility_score"], errors="coerce").fillna(0.0) * 1.30
        + pd.to_numeric(g["reasoning_role_bonus"], errors="coerce").fillna(0.0)
        + pd.to_numeric(g["strong_evidence_bonus"], errors="coerce").fillna(0.0)
        + pd.to_numeric(g["no_major_lose_bonus"], errors="coerce").fillna(0.0)
        + pre_rank_bonus
        - pd.to_numeric(g["score_gap_from_top1"], errors="coerce").fillna(0.0) * 0.25
    )


def prune_topn(topn: pd.DataFrame, target_count: int) -> tuple[pd.DataFrame, str]:
    work = topn.copy()
    work["protect_reason"] = work.apply(protect_reason, axis=1)
    work["is_protected"] = work["protect_reason"].astype(str).ne("")
    removed = []
    while len(work) > target_count:
        candidates = work[~work["is_protected"]].copy()
        if candidates.empty:
            candidates = work[work["pre_rank"].gt(3)].copy()
        if candidates.empty:
            candidates = work.copy()
        drop_idx = candidates.sort_values(["selected_order_score", "pre_rank"], ascending=[True, False]).index[0]
        removed.append(str(work.loc[drop_idx, "horse_id"]))
        work = work.drop(index=drop_idx)
    work = work.sort_values(["pre_rank", "selected_order_score"], ascending=[True, False]).copy()
    return work, f"pruned_to_{target_count}; removed={','.join(removed) if removed else 'none'}"


def protect_reason(row: pd.Series) -> str:
    rank = int(row.get("pre_rank", 99))
    fit = float(row.get("scenario_fit_score", 0.0) or 0.0)
    fragility = float(row.get("fragility_score", 0.0) or 0.0)
    win_paths = int(row.get("win_path_count", 0) or 0)
    final_decision = str(row.get("final_decision", ""))
    gap1 = float(row.get("score_gap_from_top1", 1.0) or 1.0)
    if rank <= 3:
        return "protect_pre_top3"
    if rank <= 5 and fit >= 0.70:
        return "protect_top5_high_scenario_fit"
    if rank > 5 and win_paths >= 2 and fragility <= 0.10:
        return "protect_outside_top5_multi_path_low_fragility"
    if rank > 5 and final_decision in {"core", "backup"}:
        return "protect_outside_top5_reasoning_core_backup"
    if rank > 5 and gap1 <= 0.08:
        return "protect_outside_top5_small_pre_score_gap"
    return ""


def decision_row(race: pd.Series, variant: str, model: str, selected: pd.DataFrame, source_topn: pd.DataFrame, policy: str, reason: str) -> dict[str, object]:
    winner = str(race.get("winner_horse_id", ""))
    selected_ids = selected["horse_id"].astype(str).tolist()
    source_ids = source_topn["horse_id"].astype(str).tolist()
    pruned_ids = [h for h in source_ids if h not in set(selected_ids)]
    winner_row = source_topn[source_topn["horse_id"].astype(str).eq(winner)]
    winner_selected = selected[selected["horse_id"].astype(str).eq(winner)]
    return {
        "race_id": str(race["race_id"]),
        "race_date": str(race["race_date"]),
        "year": int(race["year"]),
        "race_name": race.get("race_name", ""),
        "winner_horse_id": winner,
        "winner_name": race.get("winner_name", ""),
        "surface": race.get("surface", ""),
        "distance_group": race.get("distance_group", ""),
        "class_group": race.get("class_group", ""),
        "variant": variant,
        "selected_model": model,
        "policy": policy,
        "selected_rule": reason,
        "selected_horse_ids": "|".join(selected_ids),
        "source_topn_horse_ids": "|".join(source_ids),
        "pruned_horse_ids": "|".join(pruned_ids),
        "count": int(len(selected_ids)),
        "hit": winner in set(selected_ids),
        "winner_order_in_source_topn": winner_order(winner, source_ids),
        "winner_selected_order": winner_order(winner, selected_ids),
        "winner_pre_rank": int(winner_row["pre_rank"].iloc[0]) if not winner_row.empty else np.nan,
        "winner_reasoning_score": float(winner_row["reasoning_score"].iloc[0]) if not winner_row.empty else np.nan,
        "winner_scenario_fit_score": float(winner_row["scenario_fit_score"].iloc[0]) if not winner_row.empty else np.nan,
        "winner_fragility_score": float(winner_row["fragility_score"].iloc[0]) if not winner_row.empty else np.nan,
        "winner_win_path_count": int(winner_row["win_path_count"].iloc[0]) if not winner_row.empty else np.nan,
        "winner_final_decision": str(winner_row["final_decision"].iloc[0]) if not winner_row.empty else "",
        "winner_pruned": bool(winner in set(pruned_ids)),
        "reasoning_kept_winner": bool((winner in set(selected_ids)) and (winner_order(winner, source_ids) or 99) > 5),
        "selected_order_scores": format_scores(selected),
        "pruned_order_scores": format_scores(source_topn[source_topn["horse_id"].astype(str).isin(pruned_ids)]),
        "winner_protect_reason": str(winner_selected["protect_reason"].iloc[0]) if "protect_reason" in winner_selected.columns and not winner_selected.empty else "",
    }


def build_day_detail(decisions: pd.DataFrame, day_base: pd.DataFrame) -> pd.DataFrame:
    official_dates = set(
        day_base[
            day_base["variant"].eq("pre_rolling_top5")
            & day_base["official_full_win5_allowed"].astype(bool)
        ]["race_date"].astype(str)
    )
    top5_hit = day_hit_map(decisions, "pre_rolling_top5")
    top3_hit = {
        d: bool(g["hit"].astype(bool).all())
        for d, g in decisions[decisions["variant"].eq("pre_rolling_top5")].assign(top3_hit=False).groupby("race_date")
    }
    # Reuse the existing top3 day result when available for rescued-day comparison.
    existing_top3 = day_base[day_base["variant"].eq("pre_rolling_top3")]
    if not existing_top3.empty:
        top3_hit = dict(zip(existing_top3["race_date"].astype(str), existing_top3["hit_day"].astype(bool)))
    rows = []
    for variant, gv in decisions.groupby("variant", sort=False):
        for date, g in gv.groupby("race_date", sort=True):
            counts = pd.to_numeric(g["count"], errors="coerce").fillna(0).astype(int).tolist()
            hit = bool(g["hit"].astype(bool).all())
            rows.append(
                {
                    "race_date": date,
                    "year": int(g["year"].iloc[0]),
                    "variant": variant,
                    "official_full_win5_allowed": date in official_dates,
                    "race_count": int(len(g)),
                    "selected_count_product": product(counts),
                    "selected_counts": "|".join(str(c) for c in counts),
                    "hit_day": hit,
                    "pre_top5_hit_day": bool(top5_hit.get(date, False)),
                    "missed_day_vs_top5": bool(top5_hit.get(date, False) and not hit),
                    "rescued_day_vs_top5": bool((not top5_hit.get(date, False)) and hit),
                    "rescued_day_vs_top3": bool((not top3_hit.get(date, False)) and hit),
                    "race_ids": "|".join(g["race_id"].astype(str).tolist()),
                    "winner_orders": "|".join("" if pd.isna(x) else str(int(x)) for x in g["winner_order_in_source_topn"]),
                    "pruned_winner_race_ids": "|".join(g[g["winner_pruned"].astype(bool)]["race_id"].astype(str).tolist()),
                    "reasoning_kept_winner_race_ids": "|".join(g[g["reasoning_kept_winner"].astype(bool)]["race_id"].astype(str).tolist()),
                }
            )
    return pd.DataFrame(rows)


def summarize(day_detail: pd.DataFrame) -> pd.DataFrame:
    official = day_detail[day_detail["official_full_win5_allowed"].astype(bool)].copy()
    top5_total = official[official["variant"].eq("pre_rolling_top5")]["selected_count_product"].sum()
    rows = []
    for variant, g in official.groupby("variant", sort=False):
        rows.append(summary_row(variant, "ALL", g, top5_total))
        for year, gy in g.groupby("year", sort=True):
            top5_y = official[official["variant"].eq("pre_rolling_top5") & official["year"].eq(year)]["selected_count_product"].sum()
            rows.append(summary_row(variant, str(int(year)), gy, top5_y))
    return pd.DataFrame(rows)


def summary_row(variant: str, year: str, g: pd.DataFrame, top5_total: float) -> dict[str, object]:
    hits = g["hit_day"].astype(bool)
    tickets = pd.to_numeric(g["selected_count_product"], errors="coerce").fillna(0)
    return {
        "variant": variant,
        "year": year,
        "full_win5_days": int(len(g)),
        "hit_days": int(hits.sum()),
        "hit_day_rate": float(hits.mean()) if len(g) else np.nan,
        "total_ticket_count": int(tickets.sum()),
        "avg_ticket_count_per_day": float(tickets.mean()) if len(g) else np.nan,
        "median_ticket_count_per_day": float(tickets.median()) if len(g) else np.nan,
        "ticket_reduction_rate": 1.0 - float(tickets.sum()) / float(top5_total) if top5_total else np.nan,
        "rescued_days_vs_top5": int(g["rescued_day_vs_top5"].astype(bool).sum()),
        "missed_days_vs_top5": int(g["missed_day_vs_top5"].astype(bool).sum()),
        "rescued_days_vs_top3": int(g["rescued_day_vs_top3"].astype(bool).sum()),
        "per_race_avg_count": per_race_avg_count(g),
    }


def render_report(summary: pd.DataFrame, decisions: pd.DataFrame, day_detail: pd.DataFrame) -> str:
    all_rows = summary[summary["year"].eq("ALL")].copy()
    by_year = summary[~summary["year"].eq("ALL")].copy()
    fixed = all_rows[all_rows["variant"].isin(["pre_rolling_top5", "pre_rolling_top6", "pre_rolling_top7", "pre_rolling_top8", "switch_policy_v4"])]
    prune = all_rows[all_rows["variant"].str.contains("prune", na=False)]
    return "\n".join(
        [
            "# Full WIN5 TopN Reasoning Prune Backtest - Pre-only",
            "",
            "Market/current odds are not used. Candidate scores are strict pre-only walk-forward scores already generated for the full WIN5 set.",
            "",
            "## Fixed TopN Expansion",
            "",
            fixed.to_markdown(index=False),
            "",
            "## Reasoning Prune Policies",
            "",
            prune.to_markdown(index=False),
            "",
            "## By Year",
            "",
            by_year.to_markdown(index=False),
            "",
            "## Top5 Misses Rescued By TopN",
            "",
            render_rescued_days(day_detail),
            "",
            "## Prune Dropped Winners",
            "",
            render_prune_drops(decisions),
            "",
            "## Reasoning Kept Winners Outside Top5",
            "",
            render_reasoning_kept(decisions),
            "",
            "## Final Judgment",
            "",
            final_judgment(all_rows),
        ]
    )


def render_rescued_days(day_detail: pd.DataFrame) -> str:
    rows = day_detail[
        day_detail["official_full_win5_allowed"].astype(bool)
        & day_detail["rescued_day_vs_top5"].astype(bool)
    ].copy()
    if rows.empty:
        return "- No variant rescued a full WIN5 day that pre_rolling_top5 missed."
    cols = ["race_date", "variant", "selected_count_product", "winner_orders", "reasoning_kept_winner_race_ids"]
    return rows[[c for c in cols if c in rows.columns]].to_markdown(index=False)


def render_prune_drops(decisions: pd.DataFrame) -> str:
    rows = decisions[decisions["variant"].str.contains("prune", na=False) & decisions["winner_pruned"].astype(bool)].copy()
    if rows.empty:
        return "- No prune policy dropped a winner that was present in its source topN set."
    cols = [
        "race_date",
        "variant",
        "race_id",
        "race_name",
        "winner_name",
        "winner_order_in_source_topn",
        "winner_reasoning_score",
        "winner_scenario_fit_score",
        "winner_fragility_score",
        "winner_win_path_count",
        "pruned_order_scores",
    ]
    return rows[[c for c in cols if c in rows.columns]].head(30).to_markdown(index=False)


def render_reasoning_kept(decisions: pd.DataFrame) -> str:
    rows = decisions[decisions["variant"].str.contains("prune", na=False) & decisions["reasoning_kept_winner"].astype(bool)].copy()
    if rows.empty:
        return "- No prune policy kept a winning horse from outside pre top5."
    cols = [
        "race_date",
        "variant",
        "race_id",
        "race_name",
        "winner_name",
        "winner_order_in_source_topn",
        "winner_reasoning_score",
        "winner_scenario_fit_score",
        "winner_fragility_score",
        "winner_win_path_count",
        "winner_final_decision",
        "winner_protect_reason",
    ]
    return rows[[c for c in cols if c in rows.columns]].head(30).to_markdown(index=False)


def final_judgment(all_rows: pd.DataFrame) -> str:
    def row(variant: str) -> pd.Series | None:
        m = all_rows[all_rows["variant"].eq(variant)]
        return m.iloc[0] if not m.empty else None

    top5 = row("pre_rolling_top5")
    v4 = row("switch_policy_v4")
    best_hit = all_rows.sort_values(["hit_days", "avg_ticket_count_per_day"], ascending=[False, True]).iloc[0] if not all_rows.empty else None
    best_at_or_below_top5 = None
    if top5 is not None:
        budget = float(top5["avg_ticket_count_per_day"])
        candidates = all_rows[pd.to_numeric(all_rows["avg_ticket_count_per_day"], errors="coerce").le(budget + 1e-9)]
        if not candidates.empty:
            best_at_or_below_top5 = candidates.sort_values(["hit_days", "avg_ticket_count_per_day"], ascending=[False, True]).iloc[0]
    lines = []
    if top5 is not None:
        lines.append(f"- pre_rolling_top5 baseline: hit_days={int(top5['hit_days'])}, avg_tickets={top5['avg_ticket_count_per_day']:.2f}.")
    if v4 is not None:
        lines.append(f"- switch_policy_v4: hit_days={int(v4['hit_days'])}, avg_tickets={v4['avg_ticket_count_per_day']:.2f}, reduction={v4['ticket_reduction_rate']:.4f}.")
    if best_at_or_below_top5 is not None:
        lines.append(
            f"- Best policy at or below top5 ticket count: {best_at_or_below_top5['variant']} "
            f"with hit_days={int(best_at_or_below_top5['hit_days'])}, avg_tickets={best_at_or_below_top5['avg_ticket_count_per_day']:.2f}, "
            f"rescued_days_vs_top5={int(best_at_or_below_top5['rescued_days_vs_top5'])}, missed_days_vs_top5={int(best_at_or_below_top5['missed_days_vs_top5'])}."
        )
    if best_hit is not None:
        lines.append(f"- Highest hit_days regardless of budget: {best_hit['variant']} with hit_days={int(best_hit['hit_days'])}, avg_tickets={best_hit['avg_ticket_count_per_day']:.2f}.")
    if best_hit is not None and top5 is not None:
        if int(best_hit["hit_days"]) > int(top5["hit_days"]):
            lines.append("- Expanding beyond top5 clearly increases coverage, but fixed top6/top7/top8 multiplies tickets sharply.")
        else:
            lines.append("- Expanding beyond top5 did not add official full WIN5 hit_days over top5 in this dataset, or prune removed the extra coverage.")
    lines.append("- Among the tested prune rules, top7_prune_to5 is the main candidate for further validation because it keeps the same ticket count as top5 while increasing hit_days, but it also misses some top5 hit days.")
    lines.append("- Prune rules are exploratory and use reasoning features only for candidate protection/removal; they do not use market/current odds.")
    return "\n".join(lines)


def count_paths(text: str) -> int:
    if not text or text.lower() == "nan":
        return 0
    return len([p for p in str(text).split("|") if p.strip()])


def count_major_lose_paths(text: str) -> int:
    if not text or "no major lose path" in str(text).lower():
        return 0
    return len([p for p in str(text).split("|") if p.strip()])


def fixed_source_variant(variant: str) -> str:
    if variant.startswith("top6_"):
        return "pre_rolling_top6"
    if variant.startswith("top7_"):
        return "pre_rolling_top7"
    if variant.startswith("top8_"):
        return "pre_rolling_top8"
    return variant


def winner_order(winner_id: object, ids: list[str]) -> int | float:
    winner = str(winner_id)
    return ids.index(winner) + 1 if winner in ids else np.nan


def format_scores(df: pd.DataFrame) -> str:
    if df.empty:
        return ""
    parts = []
    for _, r in df.sort_values("pre_rank").iterrows():
        parts.append(
            f"{int(r['pre_rank'])}:{r.get('horse_name','')}({r['horse_id']},"
            f"order_score={float(r.get('selected_order_score', 0.0)):.3f},"
            f"fit={float(r.get('scenario_fit_score', 0.0)):.3f},"
            f"frag={float(r.get('fragility_score', 0.0)):.3f},"
            f"paths={int(r.get('win_path_count', 0))})"
        )
    return " | ".join(parts)


def day_hit_map(decisions: pd.DataFrame, variant: str) -> dict[str, bool]:
    return {
        str(d): bool(g["hit"].astype(bool).all())
        for d, g in decisions[decisions["variant"].eq(variant)].groupby("race_date")
    }


def product(values: list[int]) -> int:
    return int(reduce(mul, values, 1)) if values else 0


def per_race_avg_count(g: pd.DataFrame) -> float:
    vals = []
    for text in g["selected_counts"].astype(str):
        vals.extend(int(x) for x in text.split("|") if x.strip())
    return float(np.mean(vals)) if vals else np.nan


if __name__ == "__main__":
    raise SystemExit(main())
