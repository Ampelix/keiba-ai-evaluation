from __future__ import annotations

import argparse
from functools import reduce
from operator import mul
from pathlib import Path

import numpy as np
import pandas as pd

from .advanced_failure_policy_analysis import load_race_reasoning, load_thesis, split_ids
from .pre_only_switch_policy import OUT


ROOT = Path(__file__).resolve().parents[2]
CANDIDATE_MATRIX = ROOT / "outputs/win5_candidate_rule_search/candidate_combo_rule_matrix_2023_2025.csv"
STRICT_FULL_DAY = OUT / "full_win5_pre2023_training_day_detail.csv"
STRICT_RACE_EVAL = OUT / "backtest_strict_pre_only_with_pre2023_training.csv"
SELECTED_HIGH_MODEL = "segment_surface_distance_market_score"

SCORE_CANDIDATES = [
    ("segment_surface_distance_market_score", "score", False),
    ("tree_market_score", "score", False),
    ("logistic_market_score", "score", False),
    ("global_market_score", "score", False),
    ("market_rule_score", "score", False),
    ("active_model_score", "score", False),
    ("active_model_rank", "rank", True),
    ("logistic_market_rank", "rank", True),
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Research high-market model backtest with reasoning/confidence/do-not-drop overlays.")
    parser.add_argument("--output-dir", default=str(OUT))
    parser.add_argument("--score-column", default="auto")
    args = parser.parse_args(argv)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    matrix = load_matrix()
    thesis = load_thesis(out_dir)
    race_reasoning = load_race_reasoning(out_dir)

    candidate_perf = evaluate_score_candidates(matrix)
    selected_score = choose_score(candidate_perf) if args.score_column == "auto" else args.score_column
    if selected_score not in matrix.columns:
        selected_score = choose_score(candidate_perf)
    ranked = build_high_ranked(matrix, thesis, selected_score)
    race_detail = build_race_detail(ranked, race_reasoning, selected_score)
    race_summary = summarize_race_level(race_detail, candidate_perf, selected_score)
    full_detail = build_full_detail(race_detail)
    candidate_full_summary = summarize_candidate_full(matrix)
    full_summary = summarize_full(full_detail, candidate_full_summary)
    failure = build_failure(race_detail, full_detail)
    dnd = build_do_not_drop(ranked, race_detail, full_detail)
    policy_detail, policy_summary = build_policy_comparison(race_detail, ranked, full_detail)
    policy_summary = append_full_reference_rows(policy_summary, full_summary)

    race_summary.to_csv(out_dir / "high_model_race_level_backtest.csv", index=False)
    (out_dir / "high_model_race_level_backtest.md").write_text(render_race_report(race_summary, candidate_perf, selected_score, race_detail), encoding="utf-8")
    full_summary.to_csv(out_dir / "high_model_full_win5_backtest.csv", index=False)
    (out_dir / "high_model_full_win5_backtest.md").write_text(render_full_report(full_summary), encoding="utf-8")
    failure.to_csv(out_dir / "high_model_failure_mode_analysis.csv", index=False)
    (out_dir / "high_model_failure_mode_analysis.md").write_text(render_failure_report(failure), encoding="utf-8")
    dnd.to_csv(out_dir / "high_model_do_not_drop_analysis.csv", index=False)
    (out_dir / "high_model_do_not_drop_analysis.md").write_text(render_dnd_report(dnd), encoding="utf-8")
    policy_summary.to_csv(out_dir / "high_model_advanced_policy_comparison.csv", index=False)
    policy_detail.to_csv(out_dir / "high_model_advanced_policy_detail.csv", index=False)
    (out_dir / "high_model_advanced_policy_comparison.md").write_text(
        render_policy_report(policy_summary, race_summary, full_summary, failure, selected_score),
        encoding="utf-8",
    )

    print(f"selected_high_model={selected_score}")
    print(f"wrote {out_dir / 'high_model_advanced_policy_comparison.md'}")
    return 0


def load_matrix() -> pd.DataFrame:
    if not CANDIDATE_MATRIX.exists():
        raise FileNotFoundError(f"{CANDIDATE_MATRIX} not found")
    df = pd.read_csv(CANDIDATE_MATRIX, dtype={"race_id": str, "horse_id": str}, low_memory=False)
    df["race_id"] = df["race_id"].astype(str)
    df["horse_id"] = df["horse_id"].astype(str)
    df["race_date"] = pd.to_datetime(df["race_date"], errors="coerce").dt.date.astype(str)
    df["year"] = pd.to_datetime(df["race_date"], errors="coerce").dt.year.astype("Int64")
    df = df[df["year"].isin([2023, 2024, 2025])].copy()
    df["is_winner"] = df["is_winner"].astype(bool)
    return df


def evaluate_score_candidates(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col, kind, ascending in SCORE_CANDIDATES:
        if col not in df.columns:
            continue
        race_rows = []
        for race_id, g in df.groupby("race_id", sort=False):
            ranked = order_by_col(g, col, ascending)
            if ranked.empty:
                continue
            ids = ranked["horse_id"].astype(str).tolist()
            winner = winner_id(g)
            race_rows.append(
                {
                    "race_id": race_id,
                    "year": int(g["year"].iloc[0]),
                    "top1_hit": winner in set(ids[:1]),
                    "top3_hit": winner in set(ids[:3]),
                    "top5_hit": winner in set(ids[:5]),
                    "top7_hit": winner in set(ids[:7]),
                    "top8_hit": winner in set(ids[:8]),
                }
            )
        rd = pd.DataFrame(race_rows)
        if rd.empty:
            continue
        rows.append(
            {
                "score_column": col,
                "kind": kind,
                "ascending": ascending,
                "races": int(len(rd)),
                "top1_hit_rate": float(rd["top1_hit"].mean()),
                "top3_hit_rate": float(rd["top3_hit"].mean()),
                "top5_hit_rate": float(rd["top5_hit"].mean()),
                "top7_hit_rate": float(rd["top7_hit"].mean()),
                "top8_hit_rate": float(rd["top8_hit"].mean()),
                "hit_rate_per_top5_count": float(rd["top5_hit"].mean() / 5.0),
            }
        )
    return pd.DataFrame(rows).sort_values(["top5_hit_rate", "top3_hit_rate"], ascending=False)


def choose_score(perf: pd.DataFrame) -> str:
    if perf.empty:
        raise ValueError("No high model score candidates found")
    return str(perf.iloc[0]["score_column"])


def build_high_ranked(df: pd.DataFrame, thesis: pd.DataFrame, score_col: str) -> pd.DataFrame:
    ascending = next((asc for col, _, asc in SCORE_CANDIDATES if col == score_col), False)
    parts = []
    for _, g in df.groupby("race_id", sort=False):
        w = order_by_col(g, score_col, ascending).copy()
        w["high_model_score"] = pd.to_numeric(w[score_col], errors="coerce")
        if ascending:
            w["high_model_score_for_gap"] = -w["high_model_score"]
        else:
            w["high_model_score_for_gap"] = w["high_model_score"]
        w["high_model_rank"] = np.arange(1, len(w) + 1)
        vals = w["high_model_score_for_gap"].astype(float).tolist()
        w["score_gap_from_top3"] = score_at(vals, 3) - w["high_model_score_for_gap"] if len(vals) >= 3 else np.nan
        w["score_gap_from_top5"] = score_at(vals, 5) - w["high_model_score_for_gap"] if len(vals) >= 5 else np.nan
        parts.append(w)
    out = pd.concat(parts, ignore_index=True)
    if not thesis.empty:
        keep = ["race_id", "horse_id", "reasoning_score", "scenario_fit_score", "fragility_score", "final_decision", "win_paths", "lose_paths", "evidence_for"]
        out = out.merge(thesis[[c for c in keep if c in thesis.columns]].drop_duplicates(["race_id", "horse_id"]), on=["race_id", "horse_id"], how="left")
    for c in ["reasoning_score", "scenario_fit_score", "fragility_score"]:
        out[c] = pd.to_numeric(out.get(c), errors="coerce").fillna(0.0)
    for c in ["final_decision", "win_paths", "lose_paths", "evidence_for"]:
        out[c] = out.get(c, "").fillna("").astype(str)
    out["win_path_count"] = out["win_paths"].map(count_paths)
    out["lose_path_count"] = out["lose_paths"].map(count_lose_paths)
    out["no_major_lose_path"] = out["lose_path_count"].eq(0) | out["lose_paths"].str.contains("no major lose path", case=False, na=False)
    return out


def build_race_detail(ranked: pd.DataFrame, race_reasoning: pd.DataFrame, score_col: str) -> pd.DataFrame:
    rows = []
    for race_id, g in ranked.groupby("race_id", sort=False):
        g = g.sort_values("high_model_rank")
        ids = g["horse_id"].astype(str).tolist()
        winner = winner_id(g)
        vals = g["high_model_score_for_gap"].astype(float).tolist()
        rows.append(
            {
                "race_id": race_id,
                "race_date": g["race_date"].iloc[0],
                "year": int(g["year"].iloc[0]),
                "race_name": g["race_name"].iloc[0],
                "surface": g["surface"].iloc[0],
                "distance_group": g["distance_group"].iloc[0],
                "class_group": g["class_group"].iloc[0],
                "field_size": int(len(g)),
                "winner_horse_id": winner,
                "winner_name": g[g["horse_id"].astype(str).eq(winner)]["horse_name"].iloc[0] if winner in set(g["horse_id"].astype(str)) else "",
                "score_column": score_col,
                "top1_hit": winner in set(ids[:1]),
                "top3_hit": winner in set(ids[:3]),
                "top5_hit": winner in set(ids[:5]),
                "top7_hit": winner in set(ids[:7]),
                "top8_hit": winner in set(ids[:8]),
                "winner_rank": ids.index(winner) + 1 if winner in ids else np.nan,
                "top3_ids": "|".join(ids[:3]),
                "top5_ids": "|".join(ids[:5]),
                "top7_ids": "|".join(ids[:7]),
                "top8_ids": "|".join(ids[:8]),
                "top1_top3_gap": score_at(vals, 1) - score_at(vals, 3),
                "top3_top5_gap": score_at(vals, 3) - score_at(vals, 5),
                "top5_top7_gap": score_at(vals, 5) - score_at(vals, 7),
                "score_entropy": entropy(vals[:8]),
                "top4_5_max_scenario_fit": float(g[g["high_model_rank"].between(4, 5)]["scenario_fit_score"].max()) if len(g) else 0.0,
                "top4_5_max_win_path_count": safe_int_max(g[g["high_model_rank"].between(4, 5)]["win_path_count"]),
                "top6_8_max_scenario_fit": float(g[g["high_model_rank"].between(6, 8)]["scenario_fit_score"].max()) if len(g) else 0.0,
                "top6_8_max_win_path_count": safe_int_max(g[g["high_model_rank"].between(6, 8)]["win_path_count"]),
                "top6_8_min_fragility": float(g[g["high_model_rank"].between(6, 8)]["fragility_score"].min()) if len(g) else 0.0,
            }
        )
    detail = pd.DataFrame(rows)
    if not race_reasoning.empty:
        cols = ["race_id", "decision_type", "scenario_conflict_score", "favorite_fragility_score"]
        detail = detail.merge(race_reasoning[[c for c in cols if c in race_reasoning.columns]].drop_duplicates("race_id"), on="race_id", how="left")
    for c in ["scenario_conflict_score", "favorite_fragility_score"]:
        detail[c] = pd.to_numeric(detail.get(c), errors="coerce").fillna(0.0)
    return detail


def summarize_race_level(detail: pd.DataFrame, candidate_perf: pd.DataFrame, selected_score: str) -> pd.DataFrame:
    rows = []
    for segment, g in [("ALL", detail)]:
        rows.append(race_summary_row("high_model_selected", selected_score, segment, g))
    for year, g in detail.groupby("year"):
        rows.append(race_summary_row("high_model_selected", selected_score, f"year:{int(year)}", g))
    for col in ["surface", "distance_group", "class_group"]:
        for key, g in detail.groupby(col):
            rows.append(race_summary_row("high_model_selected", selected_score, f"{col}:{key}", g))
    cand = candidate_perf.copy()
    cand["variant"] = "score_candidate"
    cand["segment"] = "ALL"
    cand = cand.rename(columns={"score_column": "model"})
    selected = pd.DataFrame(rows)
    return pd.concat([cand, selected], ignore_index=True, sort=False)


def race_summary_row(variant: str, model: str, segment: str, g: pd.DataFrame) -> dict[str, object]:
    return {
        "variant": variant,
        "model": model,
        "segment": segment,
        "races": int(len(g)),
        "top1_hit_rate": float(g["top1_hit"].mean()),
        "top3_hit_rate": float(g["top3_hit"].mean()),
        "top5_hit_rate": float(g["top5_hit"].mean()),
        "top7_hit_rate": float(g["top7_hit"].mean()),
        "top8_hit_rate": float(g["top8_hit"].mean()),
        "winner_rank_median": float(pd.to_numeric(g["winner_rank"], errors="coerce").median()),
    }


def build_full_detail(detail: pd.DataFrame) -> pd.DataFrame:
    rows = []
    variants = {
        "high_model_top3": ("top3_hit", 3),
        "high_model_top5": ("top5_hit", 5),
        "high_model_top7": ("top7_hit", 7),
        "high_model_top8": ("top8_hit", 8),
    }
    for date, g in detail.groupby("race_date"):
        if len(g) != 5:
            continue
        for variant, (hit_col, count) in variants.items():
            rows.append(
                {
                    "race_date": date,
                    "year": int(g["year"].iloc[0]),
                    "variant": variant,
                    "hit_day": bool(g[hit_col].astype(bool).all()),
                    "selected_count_product": int(count**5),
                    "selected_counts": "|".join([str(count)] * 5),
                    "full_win5_allowed": True,
                }
            )
    return pd.DataFrame(rows)


def summarize_candidate_full(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col, _kind, ascending in SCORE_CANDIDATES:
        if col not in df.columns:
            continue
        day_rows = []
        for date, gd in df.groupby("race_date", sort=False):
            race_hits = []
            if gd["race_id"].nunique() != 5:
                continue
            for _race_id, g in gd.groupby("race_id", sort=False):
                ranked = order_by_col(g, col, ascending)
                ids = ranked["horse_id"].astype(str).tolist()
                race_hits.append(winner_id(g) in set(ids[:5]))
            day_rows.append(
                {
                    "race_date": date,
                    "year": int(gd["year"].iloc[0]),
                    "variant": "previous_best_top5" if col == SELECTED_HIGH_MODEL else f"{col}_top5_reference",
                    "hit_day": bool(all(race_hits)),
                    "selected_count_product": 3125,
                }
            )
        if day_rows:
            dd = pd.DataFrame(day_rows)
            rows.append(full_summary_row(dd, dd["variant"].iloc[0], "ALL"))
    return pd.DataFrame(rows)


def summarize_full(day: pd.DataFrame, candidate_full_summary: pd.DataFrame | None = None) -> pd.DataFrame:
    rows = []
    strict = load_strict_full_reference()
    if not strict.empty:
        rows.extend(strict.to_dict("records"))
    if candidate_full_summary is not None and not candidate_full_summary.empty:
        rows.extend(candidate_full_summary.to_dict("records"))
    for variant, g in day.groupby("variant"):
        rows.append(full_summary_row(g, variant, "ALL"))
        for year, gy in g.groupby("year"):
            rows.append(full_summary_row(gy, variant, f"year:{int(year)}"))
    return pd.DataFrame(rows)


def load_strict_full_reference() -> pd.DataFrame:
    if not STRICT_FULL_DAY.exists():
        return pd.DataFrame()
    day = pd.read_csv(STRICT_FULL_DAY)
    rows = []
    for variant, out_name in [
        ("pre_rolling_top5_current", "current_strict_pre_only_top5"),
        ("pre_rolling_top5_all_past_train", "strict_pre_only_all_past_top5"),
        ("switch_policy_v4_all_past_train", "strict_pre_only_switch_v4"),
    ]:
        g = day[day["variant"].eq(variant)]
        if g.empty:
            continue
        rows.append(full_summary_row(g, out_name, "ALL"))
    return pd.DataFrame(rows)


def full_summary_row(g: pd.DataFrame, variant: str, segment: str) -> dict[str, object]:
    tickets = pd.to_numeric(g["selected_count_product"], errors="coerce")
    hits = g["hit_day"].astype(bool)
    return {
        "variant": variant,
        "segment": segment,
        "full_win5_days": int(len(g)),
        "hit_days": int(hits.sum()),
        "hit_day_rate": float(hits.mean()) if len(g) else np.nan,
        "total_ticket_count": int(tickets.sum()),
        "avg_ticket_count": float(tickets.mean()) if len(g) else np.nan,
        "cost_per_hit": float(tickets.sum() / hits.sum()) if hits.sum() else np.nan,
    }


def build_failure(detail: pd.DataFrame, full_detail: pd.DataFrame) -> pd.DataFrame:
    top5_hit_days = set(full_detail[full_detail["variant"].eq("high_model_top5") & full_detail["hit_day"].astype(bool)]["race_date"].astype(str))
    rows = []
    for _, r in detail.iterrows():
        ft = classify_failure(r)
        rows.append(
            {
                **r.to_dict(),
                "failure_type": ft,
                "top5_miss": not bool(r["top5_hit"]),
                "top5_to_top7_rescue_possible": bool((not r["top5_hit"]) and r["top7_hit"]),
                "top5_to_top8_rescue_possible": bool((not r["top5_hit"]) and r["top8_hit"]),
                "on_high_model_top5_hit_day": str(r["race_date"]) in top5_hit_days,
            }
        )
    return pd.DataFrame(rows)


def classify_failure(r: pd.Series) -> str:
    if bool(r["top3_hit"]):
        return "HIT_TOP3"
    if bool(r["top5_hit"]):
        return "HIT_TOP5_TAIL"
    if bool(r["top7_hit"]):
        return "RESCUABLE_TOP7"
    if bool(r["top8_hit"]):
        return "RESCUABLE_TOP8"
    return "UNRESCUABLE_OUTSIDE_TOP8"


def build_do_not_drop(ranked: pd.DataFrame, detail: pd.DataFrame, full_detail: pd.DataFrame) -> pd.DataFrame:
    hit_days = set(full_detail[full_detail["variant"].eq("high_model_top5") & full_detail["hit_day"].astype(bool)]["race_date"].astype(str))
    d = ranked[ranked["high_model_rank"].between(4, 8)].copy()
    d["do_not_drop"] = d["is_winner"].astype(bool)
    d["critical_add"] = d["do_not_drop"] & d["high_model_rank"].between(6, 8)
    d["redundant_add"] = (~d["do_not_drop"]) & d["high_model_rank"].between(6, 8)
    d["win5_hit_day_affected"] = d["race_date"].astype(str).isin(hit_days) & d["do_not_drop"] & d["high_model_rank"].between(4, 8)
    d["keep_rule_slim"] = (
        d["high_model_rank"].le(5)
        | (d["scenario_fit_score"] >= 0.70)
        | (d["win_path_count"] >= 3)
        | ((d["final_decision"].isin(["core", "backup"])) & (d["fragility_score"] <= 0.10))
    )
    d["keep_rule_wide"] = (
        d["high_model_rank"].le(5)
        | (d["scenario_fit_score"] >= 0.58)
        | (d["win_path_count"] >= 2)
        | d["final_decision"].isin(["core", "backup"])
        | d["score_gap_from_top5"].abs().le(0.05)
    )
    return d


def build_policy_comparison(detail: pd.DataFrame, ranked: pd.DataFrame, full_base: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for _, r in detail.iterrows():
        policy_ids = {
            "high_model_top5_fixed": str(r["top5_ids"]),
            "high_model_top7_fixed": str(r["top7_ids"]),
            "high_model_top8_fixed": str(r["top8_ids"]),
            "high_model_confidence_policy_3_5_7": confidence_ids(r),
            "high_model_recovery_policy_top5_to_top7": str(r["top7_ids"] if recovery_rule(r) else r["top5_ids"]),
            "high_model_do_not_drop_policy": do_not_drop_ids(r, ranked, slim=False),
            "high_model_do_not_drop_slim": do_not_drop_ids(r, ranked, slim=True),
            "high_model_reasoning_protection": reasoning_protection_ids(r),
            "high_model_v5_safe_guard_like_policy": v5_like_ids(r),
        }
        for variant, ids_text in policy_ids.items():
            ids = split_ids(ids_text)
            rows.append(
                {
                    "race_id": r["race_id"],
                    "race_date": r["race_date"],
                    "year": r["year"],
                    "variant": variant,
                    "selected_horse_ids": "|".join(ids),
                    "count": len(ids),
                    "hit": str(r["winner_horse_id"]) in set(ids),
                    "top5_hit": bool(r["top5_hit"]),
                    "rescued_vs_top5": bool((not r["top5_hit"]) and str(r["winner_horse_id"]) in set(ids)),
                    "missed_vs_top5": bool(r["top5_hit"] and str(r["winner_horse_id"]) not in set(ids)),
                }
            )
    policy = pd.DataFrame(rows)
    race_summary = policy.groupby("variant").agg(
        races=("race_id", "count"),
        race_hit_rate=("hit", "mean"),
        avg_race_count=("count", "mean"),
        rescued_races_vs_high_top5=("rescued_vs_top5", "sum"),
        missed_races_vs_high_top5=("missed_vs_top5", "sum"),
    ).reset_index()
    full = summarize_policy_full(policy)
    summary = race_summary.merge(full, on="variant", how="left")
    strict_refs = load_strict_full_reference()
    if not strict_refs.empty:
        strict_refs = strict_refs.rename(columns={"avg_ticket_count": "avg_race_count"})
        strict_refs["race_hit_rate"] = np.nan
        strict_refs["rescued_races_vs_high_top5"] = np.nan
        strict_refs["missed_races_vs_high_top5"] = np.nan
        summary = pd.concat([strict_refs, summary], ignore_index=True, sort=False)
    return policy, summary


def append_full_reference_rows(policy_summary: pd.DataFrame, full_summary: pd.DataFrame) -> pd.DataFrame:
    existing = set(policy_summary["variant"].astype(str)) if not policy_summary.empty else set()
    refs = full_summary[
        full_summary["segment"].eq("ALL")
        & (
            full_summary["variant"].astype(str).eq("previous_best_top5")
            | full_summary["variant"].astype(str).str.endswith("_top5_reference")
            | full_summary["variant"].astype(str).isin(["high_model_top3", "high_model_top5", "high_model_top7", "high_model_top8"])
        )
        & ~full_summary["variant"].astype(str).isin(existing)
    ].copy()
    if refs.empty:
        return policy_summary
    refs = refs.rename(columns={"avg_ticket_count": "avg_race_count"})
    refs["race_hit_rate"] = np.nan
    refs["rescued_races_vs_high_top5"] = np.nan
    refs["missed_races_vs_high_top5"] = np.nan
    refs["races"] = np.nan
    refs["rescued_days_vs_high_model_top5"] = np.nan
    refs["missed_days_vs_high_model_top5"] = np.nan
    refs["critical_miss_count"] = np.nan
    return pd.concat([refs, policy_summary], ignore_index=True, sort=False)


def summarize_policy_full(policy: pd.DataFrame) -> pd.DataFrame:
    base = {}
    for date, g in policy[policy["variant"].eq("high_model_top5_fixed")].groupby("race_date"):
        base[date] = bool(g["hit"].astype(bool).all())
    rows = []
    for variant, gv in policy.groupby("variant"):
        tickets = []
        hits = []
        missed = rescued = critical = 0
        for date, g in gv.groupby("race_date"):
            if len(g) != 5:
                continue
            hit = bool(g["hit"].astype(bool).all())
            prod = product(pd.to_numeric(g["count"], errors="coerce").fillna(0).astype(int).tolist())
            tickets.append(prod)
            hits.append(hit)
            missed += int(base.get(date, False) and not hit)
            rescued += int((not base.get(date, False)) and hit)
            critical += int((not hit) and base.get(date, False))
        rows.append(
            {
                "variant": variant,
                "full_win5_days": len(hits),
                "hit_days": int(sum(hits)),
                "hit_day_rate": float(np.mean(hits)) if hits else np.nan,
                "avg_ticket_count": float(np.mean(tickets)) if tickets else np.nan,
                "total_ticket_count": int(sum(tickets)),
                "cost_per_hit": float(sum(tickets) / sum(hits)) if sum(hits) else np.nan,
                "rescued_days_vs_high_model_top5": rescued,
                "missed_days_vs_high_model_top5": missed,
                "critical_miss_count": critical,
            }
        )
    return pd.DataFrame(rows)


def confidence_ids(r: pd.Series) -> str:
    safe3 = (
        pd.to_numeric(r.get("top1_top3_gap"), errors="coerce") >= 0.18
        and pd.to_numeric(r.get("scenario_conflict_score"), errors="coerce") <= 0.55
        and pd.to_numeric(r.get("favorite_fragility_score"), errors="coerce") <= 0.45
        and pd.to_numeric(r.get("top4_5_max_scenario_fit"), errors="coerce") < 0.70
        and pd.to_numeric(r.get("top4_5_max_win_path_count"), errors="coerce") < 2
    )
    if safe3:
        return str(r["top3_ids"])
    if recovery_rule(r):
        return str(r["top7_ids"])
    return str(r["top5_ids"])


def recovery_rule(r: pd.Series) -> bool:
    return bool(
        (pd.to_numeric(r.get("top5_top7_gap"), errors="coerce") <= 0.04)
        or (pd.to_numeric(r.get("top6_8_max_scenario_fit"), errors="coerce") >= 0.70)
        or (pd.to_numeric(r.get("top6_8_max_win_path_count"), errors="coerce") >= 3)
    )


def do_not_drop_ids(r: pd.Series, ranked: pd.DataFrame, slim: bool) -> str:
    g = ranked[ranked["race_id"].eq(str(r["race_id"]))].sort_values("high_model_rank")
    keep = g[g["high_model_rank"].le(5)]
    if slim:
        extra = g[
            g["high_model_rank"].between(6, 8)
            & (
                (g["scenario_fit_score"] >= 0.70)
                | (g["win_path_count"] >= 3)
                | ((g["final_decision"].isin(["core", "backup"])) & (g["fragility_score"] <= 0.10))
            )
        ]
        max_n = 7
    else:
        extra = g[
            g["high_model_rank"].between(6, 8)
            & (
                (g["scenario_fit_score"] >= 0.58)
                | (g["win_path_count"] >= 2)
                | g["final_decision"].isin(["core", "backup"])
                | (g["score_gap_from_top5"].abs() <= 0.05)
            )
        ]
        max_n = 8
    out = pd.concat([keep, extra]).drop_duplicates("horse_id").sort_values("high_model_rank").head(max_n)
    return "|".join(out["horse_id"].astype(str).tolist())


def reasoning_protection_ids(r: pd.Series) -> str:
    trim = (
        str(r.get("distance_group")) == "sprint"
        and str(r.get("class_group")) != "g2_g3"
        and pd.to_numeric(r.get("top4_5_max_scenario_fit"), errors="coerce") < 0.70
        and pd.to_numeric(r.get("top4_5_max_win_path_count"), errors="coerce") < 2
        and pd.to_numeric(r.get("scenario_conflict_score"), errors="coerce") < 0.70
    )
    return str(r["top3_ids"] if trim else r["top5_ids"])


def v5_like_ids(r: pd.Series) -> str:
    g1_words = ["フェブラリー", "高松宮記念", "大阪杯", "桜花賞", "皐月賞", "天皇賞", "ＮＨＫ", "ヴィクトリア", "優駿牝馬", "東京優駿", "安田記念", "宝塚記念", "スプリンターズ", "秋華賞", "菊花賞", "エリザベス", "マイルチャンピオン", "ジャパンカップ", "チャンピオンズ", "阪神ジュベナイル", "朝日杯", "有馬記念", "ホープフル"]
    protected_tail = pd.to_numeric(r.get("top4_5_max_scenario_fit"), errors="coerce") >= 0.70 or pd.to_numeric(r.get("top4_5_max_win_path_count"), errors="coerce") >= 2
    is_g1 = any(w in str(r.get("race_name", "")) for w in g1_words)
    trim = (
        not is_g1
        and not protected_tail
        and (str(r.get("class_group")) == "other_or_unknown" or (str(r.get("class_group")) != "g2_g3" and str(r.get("distance_group")) == "sprint"))
    )
    return str(r["top3_ids"] if trim else r["top5_ids"])


def render_race_report(summary: pd.DataFrame, candidate_perf: pd.DataFrame, selected_score: str, detail: pd.DataFrame) -> str:
    selected = summary[summary["variant"].eq("high_model_selected")]
    rank_dist = pd.cut(pd.to_numeric(detail["winner_rank"], errors="coerce"), bins=[0, 1, 3, 5, 7, 8, 99], labels=["1", "2-3", "4-5", "6-7", "8", "9+"]).value_counts().sort_index().reset_index()
    rank_dist.columns = ["winner_rank_band", "races"]
    return "\n".join(
        [
            "# High Model Race Level Backtest",
            "",
            "Live-valid constraints are intentionally ignored in this research run. Winner/finish/is_winner direct target columns are not used for ranking, only for labels.",
            "",
            f"- selected_high_model: `{selected_score}`",
            "",
            "## Score Candidate Comparison",
            "",
            candidate_perf.to_markdown(index=False),
            "",
            "## Selected High Model By Segment",
            "",
            selected.to_markdown(index=False),
            "",
            "## Winner Rank Distribution",
            "",
            rank_dist.to_markdown(index=False),
        ]
    )


def render_full_report(summary: pd.DataFrame) -> str:
    return "\n".join(["# High Model Full WIN5 Backtest", "", summary.to_markdown(index=False)])


def render_failure_report(failure: pd.DataFrame) -> str:
    by_type = failure.groupby("failure_type").agg(races=("race_id", "count"), share=("race_id", lambda s: len(s) / len(failure))).reset_index()
    miss = failure[failure["top5_miss"].astype(bool)]
    top7 = int(miss["top5_to_top7_rescue_possible"].sum())
    top8 = int(miss["top5_to_top8_rescue_possible"].sum())
    return "\n".join(
        [
            "# High Model Failure Mode Analysis",
            "",
            "## Summary",
            "",
            f"- high_model_top5_miss_races: {len(miss)}",
            f"- top7_rescuable: {top7} ({top7 / len(miss):.3f})" if len(miss) else "- top7_rescuable: NA",
            f"- top8_rescuable: {top8} ({top8 / len(miss):.3f})" if len(miss) else "- top8_rescuable: NA",
            "",
            "## Failure Types",
            "",
            by_type.to_markdown(index=False),
            "",
            "## By Year",
            "",
            failure.groupby(["year", "failure_type"]).size().reset_index(name="races").to_markdown(index=False),
        ]
    )


def render_dnd_report(dnd: pd.DataFrame) -> str:
    summary = pd.DataFrame(
        [
            {
                "rank4_8_rows": len(dnd),
                "rank4_8_winners": int(dnd["do_not_drop"].sum()),
                "rank6_8_winner_rescue_candidates": int(dnd["critical_add"].sum()),
                "slim_keep_rate_for_rank4_8_winners": float(dnd[dnd["do_not_drop"]]["keep_rule_slim"].mean()) if dnd["do_not_drop"].any() else np.nan,
                "wide_keep_rate_for_rank4_8_winners": float(dnd[dnd["do_not_drop"]]["keep_rule_wide"].mean()) if dnd["do_not_drop"].any() else np.nan,
                "win5_hit_day_affected_winner_rows": int(dnd["win5_hit_day_affected"].sum()),
            }
        ]
    )
    return "\n".join(["# High Model Do-not-drop Analysis", "", summary.to_markdown(index=False), "", "## Rank4-8 Winner Examples", "", dnd[dnd["do_not_drop"]].head(80).to_markdown(index=False)])


def render_policy_report(policy: pd.DataFrame, race_summary: pd.DataFrame, full_summary: pd.DataFrame, failure: pd.DataFrame, selected_score: str) -> str:
    miss = failure[failure["top5_miss"].astype(bool)]
    best_hits = policy.sort_values(["hit_days", "avg_ticket_count"], ascending=[False, True]).head(5)
    best_eff = policy.dropna(subset=["cost_per_hit"]).sort_values(["cost_per_hit", "hit_days"], ascending=[True, False]).head(5)
    return "\n".join(
        [
            "# High Model Advanced Policy Comparison",
            "",
            f"- selected_high_model: `{selected_score}`",
            "- This run intentionally allows market/current odds and post-race market-like artifacts for research comparison.",
            "",
            "## Final Comparison",
            "",
            policy.to_markdown(index=False),
            "",
            "## Best By Hit Days",
            "",
            best_hits.to_markdown(index=False),
            "",
            "## Best By Cost Per Hit",
            "",
            best_eff.to_markdown(index=False),
            "",
            "## Answers",
            "",
            f"1. High-model top5 race hit rate: {float(race_summary[(race_summary['variant'].eq('high_model_selected')) & (race_summary['segment'].eq('ALL'))]['top5_hit_rate'].iloc[0]):.4f}.",
            f"2. Top5 miss races: {len(miss)}; top7救済可能={int(miss['top5_to_top7_rescue_possible'].sum())}; top8救済可能={int(miss['top5_to_top8_rescue_possible'].sum())}.",
            "3. Reasoning is useful as protection/recovery metadata when it increases hit_days or lowers cost without missing high_model_top5 hit days; see policy table.",
            "4. Fixed top7/top8 increases hit_days but ticket cost rises sharply; dynamic control is required for operation.",
            "5. Use hit_days first, then cost_per_hit, to choose the research policy.",
        ]
    )


def order_by_col(g: pd.DataFrame, col: str, ascending: bool) -> pd.DataFrame:
    w = g.copy()
    w[col] = pd.to_numeric(w[col], errors="coerce")
    return w.dropna(subset=[col]).sort_values([col, "horse_id"], ascending=[ascending, True])


def winner_id(g: pd.DataFrame) -> str:
    w = g[g["is_winner"].astype(bool)]
    return str(w["horse_id"].iloc[0]) if not w.empty else ""


def score_at(vals: list[float], n: int) -> float:
    return float(vals[n - 1]) if len(vals) >= n else np.nan


def entropy(vals: list[float]) -> float:
    arr = np.array(vals, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return np.nan
    arr = arr - arr.min() + 1e-9
    p = arr / arr.sum() if arr.sum() else np.ones_like(arr) / len(arr)
    return float(-(p * np.log(p)).sum())


def safe_int_max(s: pd.Series) -> int:
    val = pd.to_numeric(s, errors="coerce").max()
    return int(val) if not pd.isna(val) else 0


def count_paths(text: str) -> int:
    return len([x for x in str(text).split("|") if x.strip()]) if text and str(text).lower() != "nan" else 0


def count_lose_paths(text: str) -> int:
    if not text or "no major lose path" in str(text).lower():
        return 0
    return count_paths(text)


def product(values: list[int]) -> int:
    return int(reduce(mul, values, 1)) if values else 0


if __name__ == "__main__":
    raise SystemExit(main())
