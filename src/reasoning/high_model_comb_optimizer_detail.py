from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .high_model_10y_budget_backtest import (
    OUT,
    allocate_tail_prune,
    boolish,
    build_day_features,
    load_payouts,
    max_drawdown,
    product,
    roi_excluding_top_payouts,
    summary_row,
)
from .high_model_research_modules import (
    PAYOUT_DEFAULT,
    best_pattern_by_objective,
    best_pattern_by_objective_v2,
    budget_base5000_tail_down,
    budget_tail_payout_guard,
    kelly_budget,
    race_count_condition_table,
    render_comb_report,
    high_payout_pattern_capture,
    missed_high_payout_diagnosis,
    summarize_pattern_roi,
)


COMB_VARIANTS = [
    "combinatorial_optimizer",
    "combinatorial_optimizer_buy_no_bet_filter",
    "combinatorial_optimizer_tail_payout_guard",
    "combinatorial_optimizer_scenario_features",
    "combinatorial_optimizer_fractional_kelly_sizing",
    "improved_comb_optimizer_v2",
]


def evaluate_comb_variants(
    ranked: pd.DataFrame,
    race_features: pd.DataFrame,
    fixed: pd.DataFrame,
    payouts: pd.DataFrame,
    sim_race: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    day_features = build_day_features(race_features, fixed)
    day_map = day_features.set_index("race_date")
    sim_day = sim_race.groupby("race_date").agg(
        rank6_8_rescue_prob_max=("rank6_8_rescue_prob", "max"),
        rank8_needed_prob_max=("rank8_needed_prob", "max"),
    ).reset_index().set_index("race_date")
    rows = []
    race_rows = []
    payout_map = payouts.set_index("race_date")
    for date, day in ranked.groupby("race_date", sort=True):
        race_ids = sorted(day["race_id"].astype(str).unique())
        if len(race_ids) != 5 or date not in day_map.index:
            continue
        dfrow = day_map.loc[date]
        simrow = sim_day.loc[date] if date in sim_day.index else None
        base_budget = budget_base5000_tail_down(dfrow)
        for variant in COMB_VARIANTS:
            if variant == "combinatorial_optimizer":
                budget = base_budget
                counts, reason = best_pattern_by_objective(day, budget, sim_race)
            elif variant == "combinatorial_optimizer_buy_no_bet_filter":
                budget = base_budget
                if float(dfrow.get("tail_day_score", 0) or 0) < 0.12 and int(dfrow.get("solid_anchor_race_count", 0) or 0) >= 5:
                    budget = 0
                counts, reason = best_pattern_by_objective(day, budget, sim_race) if budget > 0 else ({rid: 0 for rid in race_ids}, "comb_no_bet_low_tail")
            elif variant == "combinatorial_optimizer_tail_payout_guard":
                budget = budget_tail_payout_guard(dfrow, base_budget, simrow)
                counts, reason = best_pattern_by_objective(day, budget, sim_race)
                reason = "comb_tail_guard; " + reason
            elif variant == "combinatorial_optimizer_scenario_features":
                budget = base_budget
                counts, reason = best_pattern_by_objective_v2(day, budget, sim_race)
                reason = "comb_scenario_v2; " + reason
            elif variant == "combinatorial_optimizer_fractional_kelly_sizing":
                budget = kelly_budget(dfrow, simrow)
                counts, reason = best_pattern_by_objective_v2(day, budget, sim_race)
                reason = "comb_kelly; " + reason
            else:
                budget = budget_tail_payout_guard(dfrow, base_budget, simrow)
                counts, reason = best_pattern_by_objective_v2(day, budget, sim_race)
                reason = "improved_comb_v2; " + reason
            hit = True
            pattern = []
            for rid in race_ids:
                count = int(counts.get(rid, 0))
                rg = day[day["race_id"].astype(str).eq(rid)].sort_values("high_model_rank")
                winner_rank = int(rg.loc[boolish(rg["is_winner"]), "high_model_rank"].iloc[0]) if boolish(rg["is_winner"]).any() else 999
                race_hit = budget > 0 and winner_rank <= count
                hit = hit and race_hit
                pattern.append(str(count))
                race_rows.append(
                    {
                        "variant": variant,
                        "race_date": date,
                        "race_id": rid,
                        "race_name": rg["race_name"].iloc[0],
                        "selected_count": count,
                        "winner_rank": winner_rank,
                        "race_hit": race_hit,
                        "pattern_reason": reason,
                        "budget_points": budget,
                        **sim_fields(sim_race, rid),
                    }
                )
            tickets = product([max(1, int(counts.get(rid, 0))) for rid in race_ids]) if budget > 0 else 0
            payout = float(payout_map.loc[date].get("win5_payout_yen", 0.0)) if date in payout_map.index else 0.0
            stake = tickets * 100.0
            ret = payout if hit else 0.0
            rows.append(
                {
                    "variant": variant,
                    "race_date": date,
                    "year": int(pd.to_datetime(date).year),
                    "budget_points": budget,
                    "ticket_count": tickets,
                    "stake_yen": stake,
                    "hit_day": bool(hit),
                    "return_yen": ret,
                    "profit_yen": ret - stake,
                    "actual_roi": ret / stake if stake else np.nan,
                    "selected_count_pattern": "|".join(pattern),
                    "win5_payout_yen": payout,
                    "budget_decision_reason": reason,
                    "tail_day_score": float(dfrow.get("tail_day_score", np.nan)),
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(race_rows)


def sim_fields(sim_race: pd.DataFrame, race_id: str) -> dict[str, object]:
    sr = sim_race[sim_race["race_id"].astype(str).eq(str(race_id))]
    if sr.empty:
        return {}
    r = sr.iloc[0]
    return {
        "primary_scenario": r.get("primary_scenario", ""),
        "race_entropy": float(r.get("race_entropy", np.nan)),
        "favorite_collapse_prob": float(r.get("favorite_collapse_prob", np.nan)),
        "rank6_8_rescue_prob": float(r.get("rank6_8_rescue_prob", np.nan)),
        "rank8_needed_prob": float(r.get("rank8_needed_prob", np.nan)),
        "tail_race_score": float(r.get("tail_race_score", np.nan)),
        "sim_recommended_count": int(r.get("recommended_count", 0) or 0),
    }


def summarize_all(daily: pd.DataFrame, fixed: pd.DataFrame) -> pd.DataFrame:
    high_dates = set(
        fixed[
            fixed["budget_points"].eq(10000)
            & boolish(fixed["hit_day"])
            & pd.to_numeric(fixed["actual_roi"], errors="coerce").gt(1.0)
        ]["race_date"].astype(str)
    )
    rows = []
    for variant, g in daily.groupby("variant", sort=False):
        rows.append(summary_row(g, variant, high_dates))
    return pd.DataFrame(rows)


def yearly_summary(daily: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (year, variant), g in daily.groupby(["year", "variant"], sort=True):
        stake = float(pd.to_numeric(g["stake_yen"], errors="coerce").fillna(0).sum())
        ret = float(pd.to_numeric(g["return_yen"], errors="coerce").fillna(0).sum())
        rows.append(
            {
                "year": int(year),
                "variant": variant,
                "days": int(len(g)),
                "hit_days": int(boolish(g["hit_day"]).sum()),
                "avg_ticket_count": float(pd.to_numeric(g["ticket_count"], errors="coerce").mean()),
                "total_stake_yen": stake,
                "total_return_yen": ret,
                "net_profit_yen": ret - stake,
                "roi_percent": 100.0 * ret / stake if stake else np.nan,
                "roi_ex_top1_payout_percent": roi_excluding_top_payouts(g, 1),
                "roi_ex_top3_payout_percent": roi_excluding_top_payouts(g, 3),
                "roi_ex_top5_payout_percent": roi_excluding_top_payouts(g, 5),
                "max_drawdown_yen": max_drawdown(g.sort_values("race_date")["profit_yen"]),
            }
        )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Detailed combinatorial optimizer analysis.")
    parser.add_argument("--output-dir", default=str(OUT))
    parser.add_argument("--payouts", default=str(PAYOUT_DEFAULT))
    args = parser.parse_args(argv)
    out = Path(args.output_dir)

    ranked = pd.read_csv(out / "high_model_10y_ranked_runners.csv", dtype={"race_id": str, "horse_id": str}, low_memory=False)
    race_features = pd.read_csv(out / "high_model_10y_race_features.csv", dtype={"race_id": str}, low_memory=False)
    fixed = pd.read_csv(out / "high_model_10y_fixed_budget_daily.csv", low_memory=False)
    sim_race = pd.read_csv(out / "scenario_simulation_race_metrics.csv", dtype={"race_id": str}, low_memory=False)
    payouts = load_payouts(Path(args.payouts))

    existing_daily = pd.read_csv(out / "daily_budget_decisions.csv", low_memory=False)
    existing_race = pd.read_csv(out / "race_allocation_decisions.csv", dtype={"race_id": str}, low_memory=False)
    new_daily, new_race = evaluate_comb_variants(ranked, race_features, fixed, payouts, sim_race)
    keep_existing = existing_daily[existing_daily["variant"].isin(["fixed_1000", "fixed_5000", "variable_budget_base5000_tail_down"])]
    daily = pd.concat([keep_existing, new_daily], ignore_index=True)
    race = pd.concat([existing_race[existing_race["variant"].eq("variable_budget_base5000_tail_down")], new_race], ignore_index=True)
    summary = summarize_all(daily, fixed)
    patterns = summarize_pattern_roi(daily)
    capture = high_payout_pattern_capture(daily, fixed)
    missed = missed_high_payout_diagnosis(daily, race, fixed)
    count_conditions = race_count_condition_table(race)
    years = yearly_summary(daily)

    daily.to_csv(out / "combinatorial_daily_budget_decisions.csv", index=False)
    race.to_csv(out / "combinatorial_race_allocation_decisions.csv", index=False)
    summary.to_csv(out / "combinatorial_policy_comparison.csv", index=False)
    patterns.to_csv(out / "combinatorial_pattern_roi_table.csv", index=False)
    capture.to_csv(out / "combinatorial_high_payout_capture_by_pattern.csv", index=False)
    missed.to_csv(out / "combinatorial_missed_high_payout_diagnosis.csv", index=False)
    count_conditions.to_csv(out / "combinatorial_selected_count_conditions.csv", index=False)
    years.to_csv(out / "combinatorial_yearly_summary.csv", index=False)
    (out / "combinatorial_optimizer_detail_analysis.md").write_text(
        render_comb_report(summary, patterns, capture, missed, count_conditions),
        encoding="utf-8",
    )
    print(out / "combinatorial_optimizer_detail_analysis.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
