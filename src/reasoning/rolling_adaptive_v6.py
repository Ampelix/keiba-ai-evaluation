from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .feature_effectiveness_report import variant_metrics
from .high_model_10y_budget_backtest import boolish, max_drawdown, roi_excluding_top_payouts
from .v3_light_tail_guard_decomposition import (
    BASE_VARIANT,
    build_threshold_variants,
    contribution_summary,
    guard_contribution,
)


OUT = Path("outputs/reasoning")
STATIC_POLICIES = [
    BASE_VARIANT,
    "v3_light_tail_guard_top40",
    "v3_light_tail_guard_top50",
    "v3_light_tail_guard_top60",
    "v3_light_tail_guard_trimmed",
]
ADAPTIVE_VARIANTS = [
    "rolling_adaptive_1y",
    "rolling_adaptive_2y",
    "rolling_adaptive_3y",
    "rolling_adaptive_all_past",
    "feature_rule_adaptive",
    "hybrid_rolling_feature_adaptive",
]


def num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def losing_streak(g: pd.DataFrame) -> int:
    best = cur = 0
    for _, r in g.sort_values("race_date").iterrows():
        if float(r.get("profit_yen", 0) or 0) < 0:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return int(best)


def summarize_window(g: pd.DataFrame) -> dict[str, float]:
    if g.empty:
        return {
            "days": 0,
            "roi": np.nan,
            "roi_ex_top5": np.nan,
            "avg_ticket_count": np.nan,
            "max_drawdown": np.nan,
            "hit_rate": np.nan,
        }
    stake = float(num(g["stake_yen"]).fillna(0).sum())
    ret = float(num(g["return_yen"]).fillna(0).sum())
    return {
        "days": int(len(g)),
        "roi": 100.0 * ret / stake if stake else np.nan,
        "roi_ex_top5": roi_excluding_top_payouts(g, 5),
        "avg_ticket_count": float(num(g["ticket_count"]).mean()),
        "max_drawdown": max_drawdown(g.sort_values("race_date")["profit_yen"]),
        "hit_rate": float(boolish(g["hit_day"]).mean()),
    }


def rolling_score(stats: dict[str, float]) -> float:
    if int(stats.get("days", 0) or 0) < 20:
        return -1e9
    roi_ex = float(stats.get("roi_ex_top5") or 0)
    roi = float(stats.get("roi") or 0)
    avg = float(stats.get("avg_ticket_count") or 0)
    dd = float(stats.get("max_drawdown") or 0)
    avg_penalty = max(0.0, (avg - 2600.0) / 800.0) * 20.0
    dd_penalty = max(0.0, (abs(dd) - 7_000_000.0) / 1_000_000.0) * 8.0
    return roi_ex + 0.30 * roi - avg_penalty - dd_penalty


def get_window(daily: pd.DataFrame, date: str, years: int | None) -> pd.DataFrame:
    d = pd.to_datetime(date)
    prior = daily[pd.to_datetime(daily["race_date"]) < d].copy()
    if years is not None:
        prior = prior[pd.to_datetime(prior["race_date"]) >= d - pd.Timedelta(days=365 * years)]
    return prior


def choose_rolling_policy(static_daily: pd.DataFrame, date: str, years: int | None) -> tuple[str, str, dict[str, dict[str, float]]]:
    prior = get_window(static_daily, date, years)
    stats_by_policy: dict[str, dict[str, float]] = {}
    for policy in STATIC_POLICIES:
        stats_by_policy[policy] = summarize_window(prior[prior["variant"].eq(policy)])
    eligible = {p: s for p, s in stats_by_policy.items() if int(s.get("days", 0) or 0) >= 20}
    if not eligible:
        return BASE_VARIANT, "fallback_base; insufficient_prior_days", stats_by_policy
    chosen = max(eligible, key=lambda p: rolling_score(eligible[p]))
    reason = f"rolling_drawdown_adjusted; chosen_score={rolling_score(eligible[chosen]):.3f}"
    return chosen, reason, stats_by_policy


def choose_feature_policy(
    static_daily: pd.DataFrame,
    debug: pd.DataFrame,
    date: str,
    rolling_policy: str | None = None,
) -> tuple[str, str, dict[str, float]]:
    prior_debug = debug[pd.to_datetime(debug["race_date"]) < pd.to_datetime(date)].copy()
    today = debug[debug["race_date"].astype(str).eq(str(date))].copy()
    if prior_debug.empty or today.empty:
        return BASE_VARIANT, "feature_fallback_base; insufficient_prior_debug", {}
    # Use only base/top40/top50/top60 rows from prior/today. Thresholds are learned from past debug rows.
    base_today = today[today["variant"].eq("v3_light_tail_guard_top40")]
    if base_today.empty:
        return BASE_VARIANT, "feature_fallback_base; missing_today_debug", {}
    r = base_today.iloc[0]
    prior_tail = prior_debug.drop_duplicates("race_date")
    tail_q60 = float(num(prior_tail["tail_day_score"]).quantile(0.60))
    tail_q50 = float(num(prior_tail["tail_day_score"]).quantile(0.50))
    tail_q40 = float(num(prior_tail["tail_day_score"]).quantile(0.40))
    rank68_q75 = float(num(prior_debug["max_rank6_8_rescue_prob"]).quantile(0.75))
    rank8_q75 = float(num(prior_debug["max_rank8_needed_prob"]).quantile(0.75))
    tail_score = float(r.get("tail_day_score", 0) or 0)
    add40 = int(r.get("added_ticket_count_if_tail", 0) or 0)
    max68 = float(r.get("max_rank6_8_rescue_prob", 0) or 0)
    max8 = float(r.get("max_rank8_needed_prob", 0) or 0)
    base_pattern = str(r.get("base_pattern", ""))
    thin_count = sum(1 for x in base_pattern.split("|") if x and int(float(x)) <= 3)
    diagnostics = {
        "tail_q60": tail_q60,
        "tail_q50": tail_q50,
        "tail_q40": tail_q40,
        "rank68_q75": rank68_q75,
        "rank8_q75": rank8_q75,
        "tail_day_score": tail_score,
        "added_ticket_count_if_top40": add40,
        "thin_race_count": thin_count,
        "max_rank6_8_rescue_prob": max68,
        "max_rank8_needed_prob": max8,
    }
    if tail_score >= tail_q60 and add40 <= 2200:
        return "v3_light_tail_guard_top40", "feature_top40; high_tail_small_added_cost", diagnostics
    if tail_score >= tail_q50 and thin_count >= 2 and (max68 >= rank68_q75 or max8 >= rank8_q75) and add40 <= 2600:
        return "v3_light_tail_guard_top50", "feature_top50; high_tail_thin_base_rank68_signal", diagnostics
    if tail_score >= tail_q40 and thin_count >= 3 and (max68 >= rank68_q75 and max8 >= rank8_q75) and add40 <= 3200:
        return "v3_light_tail_guard_top60", "feature_top60; broad_tail_with_strong_rank68_rank8_signal", diagnostics
    if rolling_policy and rolling_policy != BASE_VARIANT and tail_score >= tail_q60:
        return rolling_policy, "feature_accept_rolling_guard; high_tail", diagnostics
    return BASE_VARIANT, "feature_base; low_tail_or_expensive_guard", diagnostics


def build_adaptive(
    daily: pd.DataFrame,
    race: pd.DataFrame,
    debug: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    static_daily = daily[daily["variant"].isin(STATIC_POLICIES)].copy()
    static_race = race[race["variant"].isin(STATIC_POLICIES)].copy()
    daily_map = {(str(r["race_date"]), str(r["variant"])): r for _, r in static_daily.iterrows()}
    race_map = {(str(date), str(var)): g.copy() for (date, var), g in static_race.groupby(["race_date", "variant"])}
    dates = sorted(static_daily["race_date"].astype(str).unique())
    adaptive_daily: list[pd.Series] = []
    adaptive_race: list[pd.DataFrame] = []
    debug_rows: list[dict[str, object]] = []
    rolling_best_cache: dict[tuple[str, int | None], tuple[str, str, dict[str, dict[str, float]]]] = {}

    def append_variant(date: str, variant: str, selected_policy: str, reason: str, extra: dict[str, object]) -> None:
        source = daily_map.get((date, selected_policy))
        if source is None:
            source = daily_map.get((date, BASE_VARIANT))
        if source is None:
            return
        drow = source.copy()
        base = daily_map.get((date, BASE_VARIANT))
        drow["variant"] = variant
        adaptive_daily.append(drow)
        rr = race_map.get((date, selected_policy))
        if rr is None:
            rr = race_map.get((date, BASE_VARIANT), pd.DataFrame())
        rr = rr.copy()
        if not rr.empty:
            rr["variant"] = variant
            adaptive_race.append(rr)
        dbg_top40 = debug[(debug["variant"].eq("v3_light_tail_guard_top40")) & (debug["race_date"].astype(str).eq(date))]
        dbg = dbg_top40.iloc[0].to_dict() if not dbg_top40.empty else {}
        base_ticket = int(base["ticket_count"]) if base is not None else np.nan
        selected_ticket = int(source["ticket_count"])
        actual_inc_return = float(source["return_yen"]) - (float(base["return_yen"]) if base is not None else 0.0)
        debug_rows.append(
            {
                "race_date": date,
                "selected_policy": selected_policy,
                "variant": variant,
                "reason": reason,
                "tail_day_score": dbg.get("tail_day_score", np.nan),
                "max_rank6_8_rescue_prob": dbg.get("max_rank6_8_rescue_prob", np.nan),
                "max_rank8_needed_prob": dbg.get("max_rank8_needed_prob", np.nan),
                "base_pattern": base["selected_count_pattern"] if base is not None else "",
                "selected_pattern": source["selected_count_pattern"],
                "base_ticket_count": base_ticket,
                "selected_ticket_count": selected_ticket,
                "added_ticket_count": selected_ticket - base_ticket if pd.notna(base_ticket) else np.nan,
                "rolling_window": extra.get("rolling_window", ""),
                "rolling_best_policy": extra.get("rolling_best_policy", ""),
                "rolling_roi_ex_top5_by_policy": extra.get("rolling_roi_ex_top5_by_policy", ""),
                "rolling_incremental_roi_by_policy": extra.get("rolling_incremental_roi_by_policy", ""),
                "expected_wasted_guard_risk": extra.get("expected_wasted_guard_risk", np.nan),
                "expected_under_expand_risk": extra.get("expected_under_expand_risk", np.nan),
                "actual_hit": bool(source["hit_day"]),
                "actual_payout_yen": float(source["win5_payout_yen"]),
                "actual_incremental_return_yen": actual_inc_return,
            }
        )

    for date in dates:
        for variant, years in [
            ("rolling_adaptive_1y", 1),
            ("rolling_adaptive_2y", 2),
            ("rolling_adaptive_3y", 3),
            ("rolling_adaptive_all_past", None),
        ]:
            selected, reason, stats = choose_rolling_policy(static_daily, date, years)
            rolling_best_cache[(date, years)] = (selected, reason, stats)
            stats_json = json.dumps({p: round(float(s.get("roi_ex_top5") or np.nan), 3) for p, s in stats.items()}, ensure_ascii=False)
            inc_json = json.dumps({p: round(rolling_score(s), 3) for p, s in stats.items()}, ensure_ascii=False)
            append_variant(
                date,
                variant,
                selected,
                reason,
                {
                    "rolling_window": "all_past" if years is None else f"{years}y",
                    "rolling_best_policy": selected,
                    "rolling_roi_ex_top5_by_policy": stats_json,
                    "rolling_incremental_roi_by_policy": inc_json,
                },
            )
        roll_selected, _, roll_stats = rolling_best_cache[(date, 3)]
        feat_selected, feat_reason, fdiag = choose_feature_policy(static_daily, debug, date)
        append_variant(
            date,
            "feature_rule_adaptive",
            feat_selected,
            feat_reason,
            {
                "rolling_window": "feature_rule",
                "rolling_best_policy": "",
                "expected_wasted_guard_risk": 1.0 if fdiag.get("added_ticket_count_if_top40", 0) > 2600 else 0.0,
                "expected_under_expand_risk": float(fdiag.get("max_rank6_8_rescue_prob", 0) or 0)
                + float(fdiag.get("max_rank8_needed_prob", 0) or 0),
            },
        )
        hybrid_selected, hybrid_reason, hdiag = choose_feature_policy(static_daily, debug, date, rolling_policy=roll_selected)
        # Hybrid refuses heavy rolling choices unless feature diagnostics also support the guard.
        if hybrid_selected == BASE_VARIANT and roll_selected in {"v3_light_tail_guard_top40", "v3_light_tail_guard_top50"}:
            if float(hdiag.get("tail_day_score", 0) or 0) >= float(hdiag.get("tail_q60", np.inf)) and int(hdiag.get("added_ticket_count_if_top40", 99999)) <= 2200:
                hybrid_selected = roll_selected
                hybrid_reason = "hybrid_accept_rolling; feature_high_tail_small_cost"
        append_variant(
            date,
            "hybrid_rolling_feature_adaptive",
            hybrid_selected,
            hybrid_reason,
            {
                "rolling_window": "3y+feature",
                "rolling_best_policy": roll_selected,
                "rolling_roi_ex_top5_by_policy": json.dumps(
                    {p: round(float(s.get("roi_ex_top5") or np.nan), 3) for p, s in roll_stats.items()}, ensure_ascii=False
                ),
                "rolling_incremental_roi_by_policy": json.dumps({p: round(rolling_score(s), 3) for p, s in roll_stats.items()}, ensure_ascii=False),
                "expected_wasted_guard_risk": 1.0 if hdiag.get("added_ticket_count_if_top40", 0) > 2600 else 0.0,
                "expected_under_expand_risk": float(hdiag.get("max_rank6_8_rescue_prob", 0) or 0)
                + float(hdiag.get("max_rank8_needed_prob", 0) or 0),
            },
        )
    return pd.DataFrame(adaptive_daily), pd.concat(adaptive_race, ignore_index=True), pd.DataFrame(debug_rows)


def contribution_rows(daily: pd.DataFrame, race: pd.DataFrame, variants: list[str]) -> pd.DataFrame:
    rows = []
    empty_debug = pd.DataFrame(columns=["variant", "race_date"])
    for v in variants:
        contrib = guard_contribution(daily, race, empty_debug, v)
        row = contribution_summary(contrib, v)
        rows.append(row)
    return pd.DataFrame(rows)


def render_report(metrics: pd.DataFrame, contrib: pd.DataFrame, debug: pd.DataFrame) -> str:
    show = [
        "variant",
        "hit_days",
        "avg_ticket_count",
        "net_profit_yen",
        "roi_percent",
        "roi_ex_top5_payout_percent",
        "max_drawdown_yen",
        "longest_losing_streak",
        "objective_realization_proxy",
        "expand_when_needed_rate",
        "avoid_useless_expand_rate",
        "high_payout_capture_rate_3m",
        "rank6_8_cover_rate",
    ]
    best = metrics.sort_values(["roi_ex_top5_payout_percent", "roi_percent"], ascending=False).iloc[0]
    static40 = metrics[metrics["variant"].eq("v3_light_tail_guard_top40")].iloc[0]
    chosen_counts = debug.groupby(["variant", "selected_policy"]).size().reset_index(name="days")
    lines = [
        "# Rolling Adaptive Policy Report",
        "",
        "## 1. Executive Summary",
        "",
        f"- Best by robust ROI: `{best['variant']}` roi_ex_top5 {best['roi_ex_top5_payout_percent']:.2f}%, ROI {best['roi_percent']:.2f}%, avg tickets {best['avg_ticket_count']:.1f}.",
        f"- Static top40 reference: ROI {static40['roi_percent']:.2f}%, roi_ex_top5 {static40['roi_ex_top5_payout_percent']:.2f}%, avg tickets {static40['avg_ticket_count']:.1f}.",
        "- V5 scenario/candidate rechecks are excluded from adoption because their incremental_return_yen was zero.",
        "",
        "## 2. Current Best Static Policy",
        "",
        "- `v3_light_tail_guard_top40` is the strongest static decomposition result.",
        "- It applies the tail guard only to the top 40% tail_day_score days.",
        "",
        "## 3. Why Static Top40 May Be Overfit",
        "",
        "- The top40 threshold was chosen after seeing the full 2016-2025 proxy result.",
        "- Rolling policies below choose among base/top40/top50/top60/trimmed using only dates before the target day.",
        "",
        "## 4. Rolling Adaptive Policy Design",
        "",
        "- Rolling variants use 1y/2y/3y/all-past windows and a drawdown-adjusted score based on rolling roi_ex_top5, ROI, average tickets, and drawdown.",
        "- Feature-rule adaptive uses only prior quantiles of tail_day_score and rank6-8/rank8 risk features.",
        "- Hybrid adaptive lets feature diagnostics veto expensive rolling guard choices.",
        "",
        "## 5. Policy Comparison",
        "",
        metrics[show].sort_values(["roi_ex_top5_payout_percent", "roi_percent"], ascending=False).to_markdown(index=False),
        "",
        "## 6. Adaptive Selection Diagnostics",
        "",
        chosen_counts.to_markdown(index=False),
        "",
        "## 7. Which Policy Was Chosen When",
        "",
        debug.head(40).to_markdown(index=False),
        "",
        "## 8. Guard Contribution Analysis",
        "",
        contrib.to_markdown(index=False),
        "",
        "## 9. Failure Cases",
        "",
        "- Inspect `adaptive_policy_decision_debug.csv` where `actual_incremental_return_yen <= 0` and `added_ticket_count > 0` for wasted guard decisions.",
        "- Inspect days where selected_policy is base but static top40/top60 hit to identify under-expansion misses.",
        "",
        "## 10. Recommendation",
        "",
        f"- Static top40 remains the benchmark unless a rolling/adaptive row exceeds roi_ex_top5 {static40['roi_ex_top5_payout_percent']:.2f}% with comparable drawdown and tickets.",
        "- If rolling adaptive does not beat static top40, use static top40 as the research V6 policy and validate on the full reasoning stack next.",
        "",
        "## 11. Next Step: Full Reasoning Stack Port",
        "",
        "- The port should map proxy high_model rank to active_model_score/high_model_score and reuse the same count-pattern selector.",
        "- Reasoning fields should stay as guard diagnostics, not direct score additions.",
    ]
    return "\n".join(lines)


def write_port_plan(out: Path) -> None:
    lines = [
        "# Full Reasoning Stack Porting Plan",
        "",
        "## Score Mapping",
        "",
        "| 10y proxy field | full reasoning stack candidate | use |",
        "|---|---|---|",
        "| high_model_rank / high_model_score | active_model_score, high_model_score | primary ranking |",
        "| tail_day_score | race_risk/tail_day aggregate from reasoning reports | day guard selector |",
        "| rank6_8_rescue_prob | scenario/rank6-8 rescue diagnostics | guard diagnostic |",
        "| rank8_needed_prob | rank8/tail rescue diagnostic | guard diagnostic |",
        "| selected_count_pattern | combinatorial optimizer count pattern | final WIN5 allocation |",
        "",
        "## Port Steps",
        "",
        "1. Build 2023-2025 full stack day/race tables with five WIN5 races per day.",
        "2. Rank runners by active_model_score or high_model_score.",
        "3. Recompute base combinatorial patterns and top40 guard patterns without V5 rechecks.",
        "4. Evaluate static top40 and rolling adaptive with the same metrics as the proxy report.",
        "5. Keep payout/winner only for evaluation columns.",
        "",
        "## Current Status",
        "",
        "- This run prepared the policy logic and output schema.",
        "- Full-stack evaluation is not mixed into the 10-year proxy report to avoid schema drift.",
    ]
    (out / "full_reasoning_porting_plan.md").write_text("\n".join(lines), encoding="utf-8")
    pd.DataFrame(
        [
            {
                "proxy_column": "high_model_score/high_model_rank",
                "full_stack_column_candidates": "active_model_score,high_model_score",
                "status": "mapping_required",
            },
            {
                "proxy_column": "tail_day_score",
                "full_stack_column_candidates": "race_risk_score,tail_race_score,scenario_conflict_score aggregate",
                "status": "mapping_required",
            },
            {
                "proxy_column": "rank6_8_rescue_prob/rank8_needed_prob",
                "full_stack_column_candidates": "reasoning scenario diagnostics",
                "status": "mapping_required",
            },
        ]
    ).to_csv(out / "full_reasoning_policy_comparison_2023_2025.csv", index=False)
    (out / "full_reasoning_adaptive_policy_report.md").write_text(
        "# Full Reasoning Adaptive Policy Report\n\nDiagnostic porting plan created. Full-stack backtest should be run after schema mapping is confirmed.\n",
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build rolling adaptive V6 policy from V3 light-tail variants.")
    parser.add_argument("--output-dir", default=str(OUT))
    args = parser.parse_args(argv)
    out = Path(args.output_dir)

    daily, race, debug = build_threshold_variants(out)
    # Keep official static names and add the current best static aliases.
    static_daily = daily[daily["variant"].isin(STATIC_POLICIES)].copy()
    static_race = race[race["variant"].isin(STATIC_POLICIES)].copy()
    adaptive_daily, adaptive_race, decision_debug = build_adaptive(static_daily, static_race, debug)
    all_daily = pd.concat([static_daily, adaptive_daily], ignore_index=True)
    all_race = pd.concat([static_race, adaptive_race], ignore_index=True)
    fixed = pd.read_csv(out / "high_model_10y_fixed_budget_daily.csv", low_memory=False)
    fixed["race_date"] = fixed["race_date"].astype(str)

    metrics = variant_metrics(all_daily, all_race, fixed)
    metrics["objective_realization_proxy"] = metrics[
        ["expand_when_needed_rate", "avoid_useless_expand_rate", "high_payout_capture_rate_3m", "rank6_8_cover_rate"]
    ].mean(axis=1)
    contrib = contribution_rows(all_daily, all_race, STATIC_POLICIES[1:] + ADAPTIVE_VARIANTS)
    metrics.to_csv(out / "rolling_adaptive_policy_comparison.csv", index=False)
    decision_debug.to_csv(out / "adaptive_policy_decision_debug.csv", index=False)
    contrib.to_csv(out / "rolling_adaptive_guard_contribution.csv", index=False)
    (out / "rolling_adaptive_policy_report.md").write_text(render_report(metrics, contrib, decision_debug), encoding="utf-8")
    write_port_plan(out)
    print(out / "rolling_adaptive_policy_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
