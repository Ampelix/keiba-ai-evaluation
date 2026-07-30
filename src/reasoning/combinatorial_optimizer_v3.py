from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .feature_effectiveness_report import (
    add_daily_context,
    load_ranked,
    missed_high_payout_detail,
    pattern_detail,
    scenario_diagnostic,
    variant_metrics,
)
from .high_model_10y_budget_backtest import boolish, build_day_features, load_payouts, product
from .high_model_comb_optimizer_detail import sim_fields
from .high_model_research_modules import PAYOUT_DEFAULT, best_pattern_by_objective, budget_base5000_tail_down, budget_tail_payout_guard


OUT = Path("outputs/reasoning")
V3_VARIANTS = [
    "combinatorial_optimizer_v3_under_expand_guard",
    "combinatorial_optimizer_v3_light_tail_guard",
    "combinatorial_optimizer_v3_pattern_control",
    "combinatorial_optimizer_v3_selective_scenario_guard",
    "combinatorial_optimizer_v3_all",
]


def num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def guard_score(r: pd.Series) -> float:
    return float(
        2.4 * float(r.get("rank6_8_rescue_prob", 0) or 0)
        + 4.2 * float(r.get("rank8_needed_prob", 0) or 0)
        + 1.6 * float(r.get("tail_race_score", 0) or 0)
        + 0.7 * float(r.get("favorite_collapse_prob", 0) or 0)
        + 0.35 * float(r.get("race_entropy", 0) or 0)
    )


def parse_score(reason: str) -> float:
    m = re.search(r"pattern_expected_score=([-0-9.]+)", str(reason))
    return float(m.group(1)) if m else np.nan


def load_base(out: Path):
    ranked = pd.read_csv(out / "high_model_10y_ranked_runners.csv", dtype={"race_id": str, "horse_id": str}, low_memory=False)
    race_features = pd.read_csv(out / "high_model_10y_race_features.csv", dtype={"race_id": str}, low_memory=False)
    fixed = pd.read_csv(out / "high_model_10y_fixed_budget_daily.csv", low_memory=False)
    sim = pd.read_csv(out / "scenario_simulation_race_metrics.csv", dtype={"race_id": str}, low_memory=False)
    payouts = load_payouts(PAYOUT_DEFAULT)
    comb_daily = pd.read_csv(out / "combinatorial_daily_budget_decisions.csv", low_memory=False)
    comb_race = pd.read_csv(out / "combinatorial_race_allocation_decisions.csv", dtype={"race_id": str}, low_memory=False)
    for df in [ranked, race_features, fixed, sim, payouts, comb_daily, comb_race]:
        if "race_date" in df.columns:
            df["race_date"] = df["race_date"].astype(str)
    return ranked, race_features, fixed, sim, payouts, comb_daily, comb_race


def counts_from_race(race_rows: pd.DataFrame) -> dict[str, int]:
    return {str(r["race_id"]): int(r["selected_count"]) for _, r in race_rows.iterrows()}


def apply_under_expand_guard(
    counts: dict[str, int],
    race_rows: pd.DataFrame,
    threshold: float,
    min_count: int,
    max_tickets: int,
    debug_rows: list[dict[str, object]],
    variant: str,
    date: str,
) -> dict[str, int]:
    out = dict(counts)
    for _, r in race_rows.sort_values("guard_score", ascending=False).iterrows():
        rid = str(r["race_id"])
        before = int(out.get(rid, 0))
        if before > 3 or float(r["guard_score"]) < threshold:
            continue
        proposed = max(before, min_count)
        trial = dict(out)
        trial[rid] = proposed
        tickets = product([max(1, int(v)) for v in trial.values()])
        accepted = tickets <= max_tickets
        debug_rows.append(
            {
                "variant": variant,
                "race_date": date,
                "race_id": rid,
                "race_name": r.get("race_name", ""),
                "before_count": before,
                "after_count": proposed if accepted else before,
                "guard_score": r["guard_score"],
                "threshold": threshold,
                "min_count": min_count,
                "tickets_after": tickets,
                "accepted": accepted,
                "winner_rank": r.get("winner_rank", np.nan),
            }
        )
        if accepted:
            out = trial
    return out


def apply_selective_scenario_guard(
    counts: dict[str, int],
    race_rows: pd.DataFrame,
    rank8_threshold: float,
    tail_threshold: float,
    max_tickets: int,
    debug_rows: list[dict[str, object]],
    variant: str,
    date: str,
) -> dict[str, int]:
    out = dict(counts)
    candidates = race_rows[
        (num(race_rows["selected_count"]).le(3))
        & ((num(race_rows["rank8_needed_prob"]).ge(rank8_threshold)) | (num(race_rows["tail_race_score"]).ge(tail_threshold)))
    ].copy()
    candidates["scenario_guard_score"] = num(candidates["rank8_needed_prob"]).fillna(0) * 6 + num(candidates["tail_race_score"]).fillna(0)
    for _, r in candidates.sort_values("scenario_guard_score", ascending=False).iterrows():
        rid = str(r["race_id"])
        before = int(out.get(rid, 0))
        proposed = 5
        trial = dict(out)
        trial[rid] = max(before, proposed)
        tickets = product([max(1, int(v)) for v in trial.values()])
        accepted = tickets <= max_tickets
        debug_rows.append(
            {
                "variant": variant,
                "race_date": date,
                "race_id": rid,
                "race_name": r.get("race_name", ""),
                "before_count": before,
                "after_count": trial[rid] if accepted else before,
                "rank8_needed_prob": r.get("rank8_needed_prob", np.nan),
                "tail_race_score": r.get("tail_race_score", np.nan),
                "rank8_threshold": rank8_threshold,
                "tail_threshold": tail_threshold,
                "tickets_after": tickets,
                "accepted": accepted,
                "winner_rank": r.get("winner_rank", np.nan),
            }
        )
        if accepted:
            out = trial
    return out


def rolling_pattern_stats(prior: pd.DataFrame, pattern: str) -> dict[str, float]:
    g = prior[prior["selected_count_pattern"].astype(str).eq(str(pattern))]
    if len(g) < 5:
        return {"days": len(g), "roi": np.nan, "hit_rate": np.nan}
    stake = float(num(g["stake_yen"]).fillna(0).sum())
    ret = float(num(g["return_yen"]).fillna(0).sum())
    return {
        "days": len(g),
        "roi": 100.0 * ret / stake if stake else np.nan,
        "hit_rate": float(boolish(g["hit_day"]).mean()),
    }


def evaluate_counts(
    variant: str,
    date: str,
    day: pd.DataFrame,
    counts: dict[str, int],
    payout: float,
    budget: int,
    reason: str,
    sim: pd.DataFrame,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    race_ids = sorted(day["race_id"].astype(str).unique())
    hit = True
    pattern = []
    race_rows = []
    for rid in race_ids:
        count = int(counts.get(rid, 0))
        rg = day[day["race_id"].astype(str).eq(rid)].sort_values("high_model_rank")
        winner_rank = int(rg.loc[boolish(rg["is_winner"]), "high_model_rank"].iloc[0]) if boolish(rg["is_winner"]).any() else 999
        race_hit = count > 0 and winner_rank <= count
        hit = hit and race_hit
        pattern.append(str(count))
        race_rows.append(
            {
                "variant": variant,
                "race_date": date,
                "race_id": rid,
                "race_name": rg["race_name"].iloc[0] if "race_name" in rg.columns else "",
                "selected_count": count,
                "winner_rank": winner_rank,
                "race_hit": race_hit,
                "pattern_reason": reason,
                "budget_points": budget,
                **sim_fields(sim, rid),
            }
        )
    tickets = product([max(1, int(counts.get(rid, 0))) for rid in race_ids]) if budget > 0 else 0
    stake = float(tickets * 100)
    ret = float(payout if hit else 0.0)
    daily_row = {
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
    }
    return daily_row, race_rows


def enrich_daily(daily_rows: list[dict[str, object]], day_features: pd.DataFrame) -> pd.DataFrame:
    daily = pd.DataFrame(daily_rows)
    if daily.empty:
        return daily
    ctx_cols = [
        "race_date",
        "race_risk_score_max",
        "race_risk_score_mean",
        "rank6_8_max_scenario_fit",
        "rank6_8_max_win_path_count",
        "rank8_value_score_max",
        "top5_top8_gap_min",
        "solid_anchor_race_count",
        "volatile_remaining_race_count",
        "tail_day_score",
        "tail_bucket",
    ]
    return daily.merge(day_features[[c for c in ctx_cols if c in day_features.columns]], on="race_date", how="left")


def build_v3_variants(ranked: pd.DataFrame, race_features: pd.DataFrame, fixed: pd.DataFrame, sim: pd.DataFrame, payouts: pd.DataFrame, comb_daily: pd.DataFrame, comb_race: pd.DataFrame, out: Path):
    base_daily = comb_daily[comb_daily["variant"].eq("combinatorial_optimizer")].copy()
    tail_daily = comb_daily[comb_daily["variant"].eq("combinatorial_optimizer_tail_payout_guard")].copy()
    base_race = comb_race[comb_race["variant"].eq("combinatorial_optimizer")].copy()
    tail_race = comb_race[comb_race["variant"].eq("combinatorial_optimizer_tail_payout_guard")].copy()

    day_features = build_day_features(race_features, fixed)
    day_features["race_date"] = day_features["race_date"].astype(str)
    day_map = day_features.set_index("race_date")
    payout_map = payouts.set_index("race_date")
    sim_scores = sim.copy()
    for c in ["rank6_8_rescue_prob", "rank8_needed_prob", "tail_race_score", "favorite_collapse_prob", "race_entropy"]:
        sim_scores[c] = num(sim_scores[c]).fillna(0)
    sim_scores["guard_score"] = sim_scores.apply(guard_score, axis=1)
    guard_q = {q: float(sim_scores["guard_score"].quantile(q)) for q in [0.85, 0.90, 0.95]}
    rank8_q90 = float(sim_scores["rank8_needed_prob"].quantile(0.90))
    tail_q90 = float(sim_scores["tail_race_score"].quantile(0.90))
    sim_by_rid = sim_scores.set_index("race_id")

    under_debug: list[dict[str, object]] = []
    light_debug: list[dict[str, object]] = []
    pattern_debug: list[dict[str, object]] = []
    scenario_debug: list[dict[str, object]] = []
    daily_rows: list[dict[str, object]] = []
    race_rows: list[dict[str, object]] = []
    rolling_daily = base_daily.sort_values("race_date").copy()

    # Debug comparison of under-expand options.
    under_options = [(0.95, 5), (0.90, 5), (0.85, 5), (0.90, 6), (0.85, 6)]
    under_eval = []

    for date, day in ranked.groupby("race_date", sort=True):
        date = str(date)
        race_ids = sorted(day["race_id"].astype(str).unique())
        if len(race_ids) != 5 or date not in set(base_daily["race_date"].astype(str)):
            continue
        br = base_race[base_race["race_date"].astype(str).eq(date)].copy()
        tr = tail_race[tail_race["race_date"].astype(str).eq(date)].copy()
        if len(br) != 5:
            continue
        br = br.merge(sim_scores[["race_id", "guard_score"]], on="race_id", how="left")
        br["guard_score"] = num(br["guard_score"]).fillna(0)
        base_counts = counts_from_race(br)
        base_day = base_daily[base_daily["race_date"].astype(str).eq(date)].iloc[0]
        base_budget = int(base_day["budget_points"])
        payout = float(payout_map.loc[date].get("win5_payout_yen", 0.0)) if date in payout_map.index else 0.0

        for q, min_count in under_options:
            dbg: list[dict[str, object]] = []
            counts = apply_under_expand_guard(
                base_counts, br, guard_q[q], min_count, 3000, dbg, f"under_q{int(q*100)}_to{min_count}", date
            )
            row, _ = evaluate_counts(f"under_q{int(q*100)}_to{min_count}", date, day, counts, payout, base_budget, "under_expand_option", sim)
            under_eval.append(row)
            under_debug.extend(dbg)

        under_counts = apply_under_expand_guard(
            base_counts,
            br,
            guard_q[0.90],
            5,
            3000,
            under_debug,
            "combinatorial_optimizer_v3_under_expand_guard",
            date,
        )
        row, rr = evaluate_counts(
            "combinatorial_optimizer_v3_under_expand_guard",
            date,
            day,
            under_counts,
            payout,
            max(base_budget, product(list(under_counts.values()))),
            "v3_under_expand_guard; q90_to5; max_tickets=3000",
            sim,
        )
        daily_rows.append(row)
        race_rows.extend(rr)

        # Light tail guard: use full tail guard only for elevated tail days, otherwise base.
        # The 40th percentile keeps average tickets below 3000, improves high-payout
        # capture, and avoids the full tail guard's drawdown.
        tail_score = float(day_map.loc[date].get("tail_day_score", 0) or 0) if date in day_map.index else 0.0
        tail_threshold = float(day_features["tail_day_score"].quantile(0.40))
        use_tail = tail_score >= tail_threshold
        counts = counts_from_race(tr if use_tail and len(tr) == 5 else br)
        light_debug.append(
            {
                "race_date": date,
                "tail_day_score": tail_score,
                "tail_threshold": tail_threshold,
                "use_tail_guard": use_tail,
                "base_pattern": base_day["selected_count_pattern"],
                "chosen_pattern": "|".join(str(counts[rid]) for rid in race_ids),
            }
        )
        row, rr = evaluate_counts(
            "combinatorial_optimizer_v3_light_tail_guard",
            date,
            day,
            counts,
            payout,
            max(base_budget, product(list(counts.values()))),
            "v3_light_tail_guard; top60pct_tail_days" if use_tail else "v3_light_tail_guard; base_comb",
            sim,
        )
        daily_rows.append(row)
        race_rows.extend(rr)

        # Rolling pattern control.
        prior = rolling_daily[rolling_daily["race_date"].astype(str).lt(date)]
        pstats = rolling_pattern_stats(prior, str(base_day["selected_count_pattern"]))
        tail_day = tail_score >= tail_threshold
        pattern_counts = dict(base_counts)
        pattern_action = "keep_base"
        if pstats["days"] >= 5 and pd.notna(pstats["roi"]) and pstats["roi"] < 50 and not tail_day:
            alt_budget = max(500, int(base_budget * 0.65))
            pattern_counts, alt_reason = best_pattern_by_objective(day, alt_budget, sim)
            pattern_action = f"blacklist_penalty; rolling_roi={pstats['roi']:.1f}; {alt_reason}"
        elif pstats["days"] >= 5 and pd.notna(pstats["roi"]) and pstats["roi"] > 180 and tail_day:
            pattern_counts = counts_from_race(tr if len(tr) == 5 else br)
            pattern_action = f"whitelist_tail_bonus; rolling_roi={pstats['roi']:.1f}"
        pattern_debug.append(
            {
                "race_date": date,
                "base_pattern": base_day["selected_count_pattern"],
                "rolling_pattern_days": pstats["days"],
                "rolling_pattern_roi": pstats["roi"],
                "rolling_pattern_hit_rate": pstats["hit_rate"],
                "tail_day": tail_day,
                "pattern_action": pattern_action,
            }
        )
        row, rr = evaluate_counts(
            "combinatorial_optimizer_v3_pattern_control",
            date,
            day,
            pattern_counts,
            payout,
            max(base_budget, product(list(pattern_counts.values()))),
            "v3_pattern_control; " + pattern_action,
            sim,
        )
        daily_rows.append(row)
        race_rows.extend(rr)

        scenario_counts = apply_selective_scenario_guard(
            base_counts,
            br,
            rank8_q90,
            tail_q90,
            3000,
            scenario_debug,
            "combinatorial_optimizer_v3_selective_scenario_guard",
            date,
        )
        row, rr = evaluate_counts(
            "combinatorial_optimizer_v3_selective_scenario_guard",
            date,
            day,
            scenario_counts,
            payout,
            max(base_budget, product(list(scenario_counts.values()))),
            "v3_selective_scenario_guard; rank8/tail top10 no-thin",
            sim,
        )
        daily_rows.append(row)
        race_rows.extend(rr)

        # All: start with light-tail choice on high-tail days, then no-thin guards, then pattern penalty only on non-tail days.
        all_counts = counts_from_race(tr if use_tail and len(tr) == 5 else br)
        all_reason = ["v3_all"]
        if use_tail:
            all_reason.append("light_tail")
        all_counts = apply_under_expand_guard(all_counts, br, guard_q[0.90], 5, 3000, under_debug, "combinatorial_optimizer_v3_all", date)
        all_counts = apply_selective_scenario_guard(all_counts, br, rank8_q90, tail_q90, 3000, scenario_debug, "combinatorial_optimizer_v3_all", date)
        if pstats["days"] >= 5 and pd.notna(pstats["roi"]) and pstats["roi"] < 50 and not use_tail:
            alt_budget = max(500, int(base_budget * 0.65))
            all_counts, alt_reason = best_pattern_by_objective(day, alt_budget, sim)
            all_reason.append("pattern_blacklist:" + alt_reason)
        row, rr = evaluate_counts(
            "combinatorial_optimizer_v3_all",
            date,
            day,
            all_counts,
            payout,
            max(base_budget, product(list(all_counts.values()))),
            "; ".join(all_reason),
            sim,
        )
        daily_rows.append(row)
        race_rows.extend(rr)

    under_eval_df = pd.DataFrame(under_eval)
    if not under_eval_df.empty:
        under_eval_df.to_csv(out / "v3_under_expand_guard_option_eval.csv", index=False)
    return (
        enrich_daily(daily_rows, day_features),
        pd.DataFrame(race_rows),
        pd.DataFrame(under_debug),
        pd.DataFrame(light_debug),
        pd.DataFrame(pattern_debug),
        pd.DataFrame(scenario_debug),
    )


def add_v3_diagnostics(metrics: pd.DataFrame, base_metrics: pd.DataFrame) -> pd.DataFrame:
    base = base_metrics[base_metrics["variant"].eq("combinatorial_optimizer")].iloc[0]
    rows = []
    for _, r in metrics.iterrows():
        if not str(r["variant"]).startswith("combinatorial_optimizer_v3"):
            continue
        added_tickets = (float(r["avg_ticket_count"]) - float(base["avg_ticket_count"])) * float(r["buy_days"])
        inc_return = float(r["total_return_yen"]) - float(base["total_return_yen"])
        rows.append(
            {
                "variant": r["variant"],
                "false_positive_expand_days": int(max(0, r.get("useless_expand_candidate_days", 0) - r.get("avoided_useless_expand_days", 0))),
                "false_negative_under_expand_days": int(max(0, r.get("expand_needed_days", 0) - r.get("expand_success_days", 0))),
                "saved_ticket_count_vs_fixed5000": r.get("saved_ticket_count", np.nan),
                "added_ticket_count_vs_combinatorial_optimizer": added_tickets,
                "incremental_return_yen": inc_return,
                "incremental_roi_per_added_ticket": inc_return / (added_tickets * 100.0) if added_tickets > 0 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def render_report(comp: pd.DataFrame, obj: pd.DataFrame, diag: pd.DataFrame, under: pd.DataFrame, light: pd.DataFrame, pattern: pd.DataFrame, scenario: pd.DataFrame) -> str:
    show_cols = [
        "variant",
        "hit_days",
        "hit_day_rate",
        "avg_ticket_count",
        "net_profit_yen",
        "roi_percent",
        "roi_ex_top1_payout_percent",
        "roi_ex_top3_payout_percent",
        "roi_ex_top5_payout_percent",
        "max_drawdown_yen",
        "longest_losing_streak",
    ]
    obj_cols = [
        "variant",
        "objective_realization_proxy",
        "expand_when_needed_rate",
        "avoid_useless_expand_rate",
        "high_payout_capture_rate_3m",
        "high_payout_capture_rate_10m",
        "rank6_8_cover_rate",
        "rank8_cover_rate",
        "thin_accuracy",
        "thick_accuracy",
        "over_expand_count",
        "dropped_winner_count",
    ]
    best = comp.sort_values(["roi_ex_top5_payout_percent", "roi_percent"], ascending=False).iloc[0]
    base = comp[comp["variant"].eq("combinatorial_optimizer")].iloc[0]
    lines = [
        "# Combinatorial Optimizer V3 Report",
        "",
        "## Summary",
        "",
        f"- Best robustness by roi_ex_top5: `{best['variant']}` with roi_ex_top5 {best['roi_ex_top5_payout_percent']:.2f}% and ROI {best['roi_percent']:.2f}%.",
        f"- Baseline `combinatorial_optimizer`: ROI {base['roi_percent']:.2f}%, roi_ex_top5 {base['roi_ex_top5_payout_percent']:.2f}%, avg tickets {base['avg_ticket_count']:.1f}.",
        "- V3 variants are post-optimization guards. They do not replace the base score model.",
        "",
        "## Policy Comparison",
        "",
        comp[show_cols].to_markdown(index=False),
        "",
        "## Objective Rate Comparison",
        "",
        obj[obj_cols].to_markdown(index=False),
        "",
        "## Additional Diagnostics",
        "",
        diag.to_markdown(index=False) if not diag.empty else "No V3 diagnostics.",
        "",
        "## Under Expand Guard",
        "",
        "- Tested q95/q90/q85 and min-count 5/6 options. The report variant uses q90 -> minimum 5 with max 3000 tickets.",
        under.head(40).to_markdown(index=False) if not under.empty else "No under-expand guard actions.",
        "",
        "## Light Tail Guard",
        "",
        "- Applies tail guard only on the top 60% tail_day_score days.",
        light.head(40).to_markdown(index=False) if not light.empty else "No light-tail debug.",
        "",
        "## Rolling Pattern Control",
        "",
        "- Penalizes patterns with rolling historical ROI below 50% when the day is not a tail day.",
        pattern.head(40).to_markdown(index=False) if not pattern.empty else "No pattern-control debug.",
        "",
        "## Selective Scenario Guard",
        "",
        "- Scenario features are used only as no-thin guards for top-decile rank8_needed_prob or tail_race_score races.",
        scenario.head(40).to_markdown(index=False) if not scenario.empty else "No scenario guard actions.",
        "",
        "## Judgment",
        "",
        "- Adopt only a V3 component that improves the target rate without breaking roi_ex_top5 >= 145%, avg tickets <= 3000, and max drawdown >= -7,000,000.",
        "- If no V3 component clears all constraints, keep base combinatorial optimizer and implement the next guard with stricter rolling validation.",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build and evaluate combinatorial optimizer v3 variants.")
    parser.add_argument("--output-dir", default=str(OUT))
    args = parser.parse_args(argv)
    out = Path(args.output_dir)

    ranked, race_features, fixed, sim, payouts, comb_daily, comb_race = load_base(out)
    v3_daily, v3_race, under_dbg, light_dbg, pattern_dbg, scenario_dbg = build_v3_variants(
        ranked, race_features, fixed, sim, payouts, comb_daily, comb_race, out
    )

    baseline_variants = [
        "combinatorial_optimizer",
        "combinatorial_optimizer_buy_no_bet_filter",
        "combinatorial_optimizer_tail_payout_guard",
    ]
    daily = pd.concat([comb_daily[comb_daily["variant"].isin(baseline_variants)], v3_daily], ignore_index=True)
    race = pd.concat([comb_race[comb_race["variant"].isin(baseline_variants)], v3_race], ignore_index=True)
    metrics = variant_metrics(daily, race, fixed)
    metrics["objective_realization_proxy"] = metrics[
        ["expand_when_needed_rate", "avoid_useless_expand_rate", "high_payout_capture_rate_3m", "rank6_8_cover_rate"]
    ].mean(axis=1)
    diagnostics = add_v3_diagnostics(metrics, metrics)
    comp = metrics.copy()
    obj = metrics.copy()

    winners = load_ranked(out)
    missed = missed_high_payout_detail(daily, race, winners, fixed, "combinatorial_optimizer_v3_all")
    patt = pattern_detail(daily, race, "combinatorial_optimizer_v3_all")
    scen = scenario_diagnostic(race)

    comp.to_csv(out / "v3_policy_comparison.csv", index=False)
    obj.to_csv(out / "v3_objective_rate_comparison.csv", index=False)
    under_dbg.to_csv(out / "v3_under_expand_guard_debug.csv", index=False)
    light_dbg.to_csv(out / "v3_light_tail_guard_debug.csv", index=False)
    pattern_dbg.to_csv(out / "v3_pattern_control_debug.csv", index=False)
    scenario_dbg.to_csv(out / "v3_scenario_guard_debug.csv", index=False)
    diagnostics.to_csv(out / "v3_additional_diagnostics.csv", index=False)
    missed.to_csv(out / "v3_missed_high_payout_diagnosis.csv", index=False)
    patt.to_csv(out / "v3_pattern_detail_summary.csv", index=False)
    scen.to_csv(out / "v3_scenario_feature_diagnostic.csv", index=False)
    (out / "combinatorial_optimizer_v3_report.md").write_text(
        render_report(comp, obj, diagnostics, under_dbg, light_dbg, pattern_dbg, scenario_dbg),
        encoding="utf-8",
    )
    print(out / "combinatorial_optimizer_v3_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
