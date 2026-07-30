from __future__ import annotations

import argparse
from functools import reduce
from operator import mul
from pathlib import Path

import numpy as np
import pandas as pd

from .high_market_model_analysis import (
    build_high_ranked,
    choose_score,
    evaluate_score_candidates,
    load_matrix,
)
from .advanced_failure_policy_analysis import load_thesis
from .high_model_buy_filter import common_race_features
from .high_model_roi_analysis import PAYOUT_DEFAULT, load_payouts
from .pre_only_switch_policy import OUT


BUILDER_DEFAULT = OUT / "high_model_reasoning_candidate_builder_detail.csv"
BUDGETS = [100, 300, 500, 1000, 2000, 3000, 5000, 10000]
RANK_CUM_PRIOR = {
    1: 0.24052004333694474,
    2: 0.41386782231852653,
    3: 0.5406283856988082,
    4: 0.638136511375948,
    5: 0.7031419284940412,
    6: 0.7692307692307693,
    7: 0.8266522210184182,
    8: 0.8624052004333694,
}


def product(values: list[int]) -> int:
    return int(reduce(mul, [int(v) for v in values], 1))


def boolish(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s
    return s.astype(str).str.lower().isin(["true", "1", "yes"])


def load_high_model_runners(out_dir: Path, score_column: str = "auto", use_cache: bool = True) -> pd.DataFrame:
    cache = out_dir / "high_model_budget_compression_ranked_runners.csv"
    if use_cache and cache.exists():
        cached = pd.read_csv(cache, dtype={"race_id": str, "horse_id": str}, low_memory=False)
        if {"high_model_rank", "race_date", "race_id", "horse_id"}.issubset(cached.columns):
            return cached
    matrix = load_matrix()
    perf = evaluate_score_candidates(matrix)
    selected_score = choose_score(perf) if score_column == "auto" else score_column
    if selected_score not in matrix.columns:
        selected_score = choose_score(perf)
    thesis = load_thesis(out_dir)
    ranked = build_high_ranked(matrix, thesis, selected_score)
    ranked["selected_high_model_score_column"] = selected_score
    return ranked


def prepare_runners(ranked: pd.DataFrame, builder: pd.DataFrame) -> pd.DataFrame:
    d = ranked.copy()
    for c in [
        "high_model_rank",
        "high_model_score",
        "scenario_fit_score",
        "win_path_count",
        "fragility_score",
        "reasoning_score",
        "score_gap_from_top3",
        "score_gap_from_top5",
    ]:
        d[c] = pd.to_numeric(d.get(c), errors="coerce")
    for c in ["is_winner", "no_major_lose_path"]:
        d[c] = boolish(d[c]) if c in d.columns else False
    d["do_not_drop"] = d["is_winner"].astype(bool) & d["high_model_rank"].between(4, 8)
    final_decision = d.get("final_decision", "").fillna("").astype(str)
    d["keep_rule_slim"] = (
        d["high_model_rank"].le(5)
        | d["scenario_fit_score"].ge(0.70)
        | d["win_path_count"].ge(3)
        | (final_decision.isin(["core", "backup"]) & d["fragility_score"].le(0.10))
    )
    d["keep_rule_wide"] = (
        d["high_model_rank"].le(5)
        | d["scenario_fit_score"].ge(0.58)
        | d["win_path_count"].ge(2)
        | final_decision.isin(["core", "backup"])
        | d["score_gap_from_top5"].abs().le(0.05)
    )
    race_feats = common_race_features(builder)
    d = d.merge(race_feats, on=["race_date", "race_id"], how="left", suffixes=("", "_race"))
    for c in ["race_risk_score", "top5_top7_gap", "rank6_7_reasoning_keep_count", "favorite_fragility_score", "scenario_conflict_score"]:
        d[c] = pd.to_numeric(d.get(c), errors="coerce").fillna(0.0)
    d["marginal_value"] = d.apply(candidate_marginal_value, axis=1)
    return d[d["high_model_rank"].between(1, 8)].copy()


def candidate_marginal_value(r: pd.Series) -> float:
    rank = int(r.get("high_model_rank", 99) or 99)
    rank_prior = {1: 3.0, 2: 1.25, 3: 1.05, 4: 0.82, 5: 0.70, 6: 0.62, 7: 0.56, 8: 0.50}.get(rank, 0.0)
    decision = str(r.get("final_decision", ""))
    race_decision = str(r.get("decision_type", ""))
    score = rank_prior
    score += float(r.get("scenario_fit_score", 0) or 0) * 0.45
    score += float(r.get("win_path_count", 0) or 0) * 0.13
    score += float(r.get("reasoning_score", 0) or 0) * 0.10
    score -= float(r.get("fragility_score", 0) or 0) * 0.42
    score += 0.18 if bool(r.get("no_major_lose_path", False)) else 0.0
    score += 0.18 if decision in {"core", "backup"} else 0.0
    score += 0.22 if bool(r.get("do_not_drop", False) or r.get("keep_rule_wide", False)) else 0.0
    score += float(r.get("race_risk_score", 0) or 0) * 0.10
    score += float(r.get("scenario_conflict_score", 0) or 0) * 0.24
    score += float(r.get("favorite_fragility_score", 0) or 0) * 0.12
    score += 0.16 if race_decision in {"chaotic_wide", "upset_target"} else 0.0
    gap = abs(float(r.get("score_gap_from_top5", 0) or 0))
    if rank >= 6:
        score += max(0.0, 0.22 - min(gap, 0.22)) * 0.8
    return float(score)


def no_cap_max_counts(builder: pd.DataFrame) -> pd.DataFrame:
    b = builder[builder["variant"].eq("high_model_reasoning_builder_no_cap")].copy()
    if b.empty:
        b = builder.drop_duplicates(["race_date", "race_id"]).copy()
        b["selected_count"] = 8
    return b[["race_date", "race_id", "selected_count"]].rename(columns={"selected_count": "no_cap_count"})


def allocate_day(day: pd.DataFrame, budget: int) -> tuple[dict[str, int], dict[str, str]]:
    return allocate_day_many(day, [budget])[budget]


def allocate_day_many(day: pd.DataFrame, budgets: list[int]) -> dict[int, tuple[dict[str, int], dict[str, str]]]:
    return allocate_day_many_tail_prune(day, budgets)


def allocate_day_many_tail_prune(day: pd.DataFrame, budgets: list[int]) -> dict[int, tuple[dict[str, int], dict[str, str]]]:
    race_ids = sorted(day["race_id"].astype(str).unique())
    race_groups = {rid: day[day["race_id"].astype(str).eq(rid)].sort_values("high_model_rank") for rid in race_ids}
    max_counts = {
        rid: max(1, min(8, int(pd.to_numeric(rg["no_cap_count"], errors="coerce").max())))
        for rid, rg in race_groups.items()
    }
    out: dict[int, tuple[dict[str, int], dict[str, str]]] = {}
    for budget in sorted(int(b) for b in budgets):
        counts = dict(max_counts)
        reasons = {rid: f"tail_prune_from_no_cap_top{counts[rid]}" for rid in race_ids}
        floor = 3 if budget >= 1000 else 2 if budget >= 300 else 1
        while product(list(counts.values())) > budget:
            current_product = product(list(counts.values()))
            candidates = []
            for rid in race_ids:
                count = int(counts[rid])
                if count <= 1:
                    continue
                if count <= floor and any(c > floor for c in counts.values()):
                    continue
                rg = race_groups[rid]
                h = rg[rg["high_model_rank"].eq(count)]
                if h.empty:
                    loss = 0.01
                else:
                    loss = prune_loss(h.iloc[0], count)
                new_product = current_product // count * (count - 1)
                saving = max(current_product - new_product, 1)
                candidates.append((loss / saving, loss, -saving, rid, count))
            if not candidates:
                break
            _, loss, _, rid, removed_rank = sorted(candidates)[0]
            counts[rid] = int(counts[rid]) - 1
            reasons[rid] = f"tail_pruned rank{removed_rank}; loss={loss:.3f}; final_top{counts[rid]}"
        out[budget] = (counts, reasons)
    return out


def prune_loss(h: pd.Series, rank: int) -> float:
    prev_prior = RANK_CUM_PRIOR.get(max(1, rank - 1), RANK_CUM_PRIOR[1])
    current_prior = RANK_CUM_PRIOR.get(rank, RANK_CUM_PRIOR[8])
    loss = max(current_prior - prev_prior, 0.005) * 5.5
    loss += float(h.get("marginal_value", 0) or 0) * 0.10
    loss += float(h.get("scenario_fit_score", 0) or 0) * 0.18
    loss += float(h.get("win_path_count", 0) or 0) * 0.055
    loss -= float(h.get("fragility_score", 0) or 0) * 0.10
    if bool(h.get("no_major_lose_path", False)):
        loss += 0.08
    if str(h.get("final_decision", "")) in {"core", "backup"}:
        loss += 0.08
    if rank >= 8 and (float(h.get("scenario_fit_score", 0) or 0) >= 0.70 or float(h.get("win_path_count", 0) or 0) >= 4):
        loss += 0.45
    if rank >= 7 and float(h.get("race_risk_score", 0) or 0) >= 2.0:
        loss += 0.16
    return float(max(loss, 0.001))


def allocate_day_many_dp(day: pd.DataFrame, budgets: list[int]) -> dict[int, tuple[dict[str, int], dict[str, str]]]:
    race_ids = sorted(day["race_id"].astype(str).unique())
    per_race_options: list[list[tuple[int, float, str]]] = []
    for rid in race_ids:
        rg = day[day["race_id"].astype(str).eq(rid)].sort_values("high_model_rank")
        max_count = min(8, int(pd.to_numeric(rg["no_cap_count"], errors="coerce").max()))
        max_count = max(1, max_count)
        values = {int(r["high_model_rank"]): float(r["marginal_value"]) for _, r in rg.iterrows() if pd.notna(r["high_model_rank"])}
        option_rows = []
        running = 0.0
        for count in range(1, max_count + 1):
            running += values.get(count, 0.0)
            tail_bonus = 0.0
            if count >= 6:
                tail = rg[rg["high_model_rank"].between(6, count)]
                tail_bonus += float(tail["scenario_fit_score"].max() or 0) * 0.20 if not tail.empty else 0.0
                tail_bonus += float(tail["win_path_count"].max() or 0) * 0.08 if not tail.empty else 0.0
                tail_bonus += float(rg["scenario_conflict_score"].max() or 0) * 0.12
            if count >= 8:
                r8 = rg[rg["high_model_rank"].eq(8)]
                if not r8.empty:
                    h8 = r8.iloc[0]
                    r8_fit = float(h8.get("scenario_fit_score", 0) or 0)
                    r8_paths = float(h8.get("win_path_count", 0) or 0)
                    r8_fragility = float(h8.get("fragility_score", 0) or 0)
                    r8_risk = float(h8.get("race_risk_score", 0) or 0)
                    if r8_fit >= 0.70 or r8_paths >= 4:
                        tail_bonus += 0.42
                    if r8_risk >= 2.0:
                        tail_bonus += 0.22
                    if r8_fragility <= 0.08:
                        tail_bonus += 0.12
                    if str(h8.get("decision_type", "")) in {"chaotic_wide", "upset_target"}:
                        tail_bonus += 0.12
            rank_probability_score = float(np.log(max(RANK_CUM_PRIOR.get(count, RANK_CUM_PRIOR[8]), 1e-6)))
            reasoning_shape_score = min(running, 9.5) * 0.045 + tail_bonus
            option_rows.append((count, rank_probability_score + reasoning_shape_score, allocation_reason_for_count(rg, count)))
        per_race_options.append(option_rows)

    sorted_budgets = sorted(int(b) for b in budgets)
    max_budget = sorted_budgets[-1]
    states: dict[int, tuple[float, tuple[tuple[int, float, str], ...]]] = {1: (0.0, tuple())}
    for options in per_race_options:
        next_states: dict[int, tuple[float, tuple[tuple[int, float, str], ...]]] = {}
        for current_tickets, (current_score, current_combo) in states.items():
            for option in options:
                new_tickets = current_tickets * int(option[0])
                if new_tickets > max_budget:
                    continue
                new_score = current_score + float(option[1])
                existing = next_states.get(new_tickets)
                if existing is None or new_score > existing[0]:
                    next_states[new_tickets] = (new_score, current_combo + (option,))
        states = next_states

    best_by_budget: dict[int, tuple[float, int, tuple[tuple[int, float, str], ...]]] = {}
    for budget in sorted_budgets:
        best_score = -1e18
        best_tickets = 0
        best_combo: tuple[tuple[int, float, str], ...] = tuple()
        for tickets, (score, combo) in states.items():
            if tickets > budget:
                continue
            adjusted = score + np.log1p(tickets) * 0.025
            combo_counts = [int(x[0]) for x in combo]
            if budget >= 1000:
                adjusted -= sum(max(0, 3 - c) for c in combo_counts) * 0.95
            if budget >= 3000:
                adjusted -= sum(max(0, 4 - c) for c in combo_counts) * 0.28
            if budget >= 5000:
                adjusted -= sum(1 for c in combo_counts if c <= 2) * 0.55
            if 0.70 <= tickets / max(float(budget), 1.0) <= 1.0:
                adjusted += 0.08
            if adjusted > best_score or (np.isclose(adjusted, best_score) and tickets > best_tickets):
                best_score = adjusted
                best_tickets = tickets
                best_combo = combo
        best_by_budget[budget] = (best_score, best_tickets, best_combo)
    fallback = tuple(opts[0] for opts in per_race_options)
    out: dict[int, tuple[dict[str, int], dict[str, str]]] = {}
    for budget in sorted_budgets:
        combo = best_by_budget[budget][2] or fallback
        counts_out = {rid: int(item[0]) for rid, item in zip(race_ids, combo)}
        reasons = {rid: str(item[2]) for rid, item in zip(race_ids, combo)}
        out[budget] = (counts_out, reasons)
    return out


def allocation_reason_for_count(rg: pd.DataFrame, count: int) -> str:
    selected_tail = rg[rg["high_model_rank"].between(max(1, count - 1), count)]
    if selected_tail.empty:
        return f"top{count}"
    h = selected_tail.sort_values("high_model_rank").iloc[-1]
    return (
        f"top{count} optimized; tail_rank={int(h['high_model_rank'])}; "
        f"fit={float(h.get('scenario_fit_score', 0) or 0):.2f}, "
        f"win_paths={float(h.get('win_path_count', 0) or 0):.0f}, "
        f"fragility={float(h.get('fragility_score', 0) or 0):.2f}, "
        f"risk={float(h.get('race_risk_score', 0) or 0):.2f}"
    )


def build_budget_detail(runners: pd.DataFrame, payouts: pd.DataFrame, budgets: list[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    max_counts = no_cap_max_counts(pd.read_csv(BUILDER_DEFAULT, dtype={"race_id": str}, low_memory=False))
    runners = runners.merge(max_counts, on=["race_date", "race_id"], how="left")
    runners["no_cap_count"] = pd.to_numeric(runners["no_cap_count"], errors="coerce").fillna(8).astype(int)
    rows = []
    race_rows = []
    for date, g_day_all in runners.groupby("race_date", sort=True):
        race_ids = sorted(g_day_all["race_id"].astype(str).unique())
        if len(race_ids) != 5:
            continue
        allocations = allocate_day_many(g_day_all, budgets)
        for budget in budgets:
            counts, reasons = allocations[int(budget)]
            ticket_count = product(list(counts.values()))
            hit_day = True
            selected_patterns = []
            selected_horses = []
            for rid in race_ids:
                count = int(counts.get(rid, 1))
                rg = g_day_all[g_day_all["race_id"].astype(str).eq(rid)].copy()
                winner = rg[rg["is_winner"]]
                winner_rank = int(winner["high_model_rank"].iloc[0]) if len(winner) else 999
                race_hit = winner_rank <= count
                hit_day = hit_day and race_hit
                selected_patterns.append(str(count))
                selected = rg[rg["high_model_rank"].le(count)].sort_values("high_model_rank")
                selected_horses.append(f"{rid}:{'|'.join(selected['horse_name'].astype(str).tolist())}")
                race_rows.append(
                    {
                        "budget_points": budget,
                        "race_date": date,
                        "race_id": rid,
                        "race_name": rg["race_name"].iloc[0],
                        "selected_count": count,
                        "winner_rank": winner_rank,
                        "race_hit": race_hit,
                        "allocation_reason": reasons.get(rid, ""),
                        "race_risk_score": float(rg["race_risk_score"].max()),
                        "scenario_conflict_score": float(rg["scenario_conflict_score"].max()),
                        "favorite_fragility_score": float(rg["favorite_fragility_score"].max()),
                    }
                )
            rows.append(
                {
                    "budget_points": budget,
                    "race_date": date,
                    "year": int(pd.to_datetime(date).year),
                    "ticket_count": ticket_count,
                    "stake_yen": ticket_count * 100.0,
                    "hit_day": hit_day,
                    "selected_count_pattern": "|".join(selected_patterns),
                    "selected_horses_by_race": " / ".join(selected_horses),
                }
            )
    day = pd.DataFrame(rows).merge(payouts, on="race_date", how="left")
    day["return_yen"] = np.where(day["hit_day"], day["win5_payout_yen"].fillna(0.0), 0.0)
    day["profit_yen"] = day["return_yen"] - day["stake_yen"]
    day["actual_roi"] = np.where(day["stake_yen"].gt(0), day["return_yen"] / day["stake_yen"], np.nan)
    return day, pd.DataFrame(race_rows)


def summarize(day: pd.DataFrame) -> pd.DataFrame:
    rows = []
    no_cap = pd.read_csv(OUT / "high_model_buy_filter_daily_results.csv", low_memory=False)
    no_cap = no_cap[no_cap["variant"].eq("high_model_reasoning_builder_no_cap")].copy()
    no_cap_high_dates = set(no_cap[no_cap["hit_day"].astype(bool) & no_cap["actual_roi"].gt(1.0)]["race_date"].astype(str))
    for budget, g in day.groupby("budget_points", sort=True):
        stake = float(g["stake_yen"].sum())
        ret = float(g["return_yen"].sum())
        hit_dates = set(g[g["hit_day"].astype(bool)]["race_date"].astype(str))
        rows.append(
            {
                "budget_points": int(budget),
                "full_win5_days": int(len(g)),
                "hit_days": int(g["hit_day"].sum()),
                "hit_day_rate": float(g["hit_day"].mean()),
                "avg_ticket_count": float(g["ticket_count"].mean()),
                "max_ticket_count": int(g["ticket_count"].max()),
                "total_stake_yen": stake,
                "total_return_yen": ret,
                "net_profit_yen": ret - stake,
                "roi": ret / stake if stake else np.nan,
                "roi_percent": 100.0 * ret / stake if stake else np.nan,
                "skipped_high_payout_hit_days": len(no_cap_high_dates - hit_dates),
                "kept_high_payout_hit_days": len(no_cap_high_dates & hit_dates),
            }
        )
    return pd.DataFrame(rows)


def high_payout_detail(day: pd.DataFrame) -> pd.DataFrame:
    no_cap = pd.read_csv(OUT / "high_model_buy_filter_daily_results.csv", low_memory=False)
    no_cap = no_cap[no_cap["variant"].eq("high_model_reasoning_builder_no_cap")].copy()
    high = no_cap[no_cap["hit_day"].astype(bool) & no_cap["actual_roi"].gt(1.0)][
        ["race_date", "win5_payout_yen", "actual_roi"]
    ].drop_duplicates()
    rows = []
    for _, h in high.iterrows():
        for budget, g in day[day["race_date"].astype(str).eq(str(h["race_date"]))].groupby("budget_points"):
            r = g.iloc[0]
            rows.append(
                {
                    "race_date": h["race_date"],
                    "budget_points": int(budget),
                    "kept": bool(r["hit_day"]),
                    "ticket_count": int(r["ticket_count"]),
                    "selected_count_pattern": r["selected_count_pattern"],
                    "win5_payout_yen": h["win5_payout_yen"],
                    "no_cap_actual_roi": h["actual_roi"],
                }
            )
    return pd.DataFrame(rows)


def render_report(summary: pd.DataFrame, high_detail: pd.DataFrame) -> str:
    return "\n".join(
        [
            "# High Model Budget Compression",
            "",
            "## Method",
            "",
            "- Start each WIN5 race at one high_model candidate.",
            "- Add rank2-rank8 candidates by marginal value per added ticket cost until the daily budget cap is reached.",
            "- Marginal value uses high_model rank plus reasoning features, race risk, scenario conflict, favorite fragility, and do-not-drop flags.",
            "- The budget allocator uses all high_model ranks rebuilt from the candidate matrix; rank4-8 diagnostic files are not used as the runner source.",
            "- Winner and payout are used only for evaluation.",
            "",
            "## Budget Summary",
            "",
            summary.to_markdown(index=False),
            "",
            "## High Payout Tail Preservation",
            "",
            high_detail.head(120).to_markdown(index=False) if not high_detail.empty else "No high payout tail days.",
            "",
            "## Initial Judgment",
            "",
            "- Check `skipped_high_payout_hit_days` first: a practical budget policy must preserve no_cap's tail hits.",
            "- 1000/3000/5000 budgets show whether tail capture survives realistic stake constraints.",
        ]
    ) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Budget constrained high_model WIN5 compression.")
    parser.add_argument("--builder-detail", default=str(BUILDER_DEFAULT))
    parser.add_argument("--payouts", default=str(PAYOUT_DEFAULT))
    parser.add_argument("--output-dir", default=str(OUT))
    parser.add_argument("--score-column", default="auto")
    parser.add_argument("--rebuild-ranked", action="store_true")
    args = parser.parse_args(argv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    builder = pd.read_csv(args.builder_detail, dtype={"race_id": str}, low_memory=False)
    payouts = load_payouts(Path(args.payouts))
    ranked = load_high_model_runners(out_dir, args.score_column, use_cache=not args.rebuild_ranked)
    if {"marginal_value", "race_risk_score", "no_major_lose_path"}.issubset(ranked.columns):
        runners = ranked.copy()
    else:
        runners = prepare_runners(ranked, builder)
    runners.to_csv(out_dir / "high_model_budget_compression_ranked_runners.csv", index=False)
    day, race = build_budget_detail(runners, payouts, BUDGETS)
    summary = summarize(day)
    high_detail = high_payout_detail(day)
    day.to_csv(out_dir / "high_model_budget_compression_daily.csv", index=False)
    race.to_csv(out_dir / "high_model_budget_compression_race_detail.csv", index=False)
    summary.to_csv(out_dir / "high_model_budget_compression_summary.csv", index=False)
    high_detail.to_csv(out_dir / "high_model_budget_compression_high_payout_detail.csv", index=False)
    (out_dir / "high_model_budget_compression.md").write_text(render_report(summary, high_detail), encoding="utf-8")
    print(out_dir / "high_model_budget_compression.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
