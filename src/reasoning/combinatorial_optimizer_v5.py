from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .combinatorial_optimizer_v3 import (
    OUT,
    counts_from_race,
    enrich_daily,
    evaluate_counts,
    load_base,
)
from .combinatorial_optimizer_v4 import candidate_score, pattern_expected_value, scenario_candidate_rids
from .feature_effectiveness_report import variant_metrics
from .high_model_10y_budget_backtest import boolish, build_day_features, product


V5_VARIANTS = [
    "v5_light_tail_plus_scenario_efficiency",
    "v5_light_tail_plus_candidate_efficiency",
    "v5_light_tail_plus_both_efficiency",
    "v5_module_selector_v2",
]


def num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def v3_light_counts(date: str, base_counts: dict[str, int], tail_counts: dict[str, int], tail_day_score: float, tail_threshold: float) -> tuple[dict[str, int], str]:
    if tail_day_score >= tail_threshold:
        return dict(tail_counts), "v3_light_tail_guard; top60pct_tail_days"
    return dict(base_counts), "v3_light_tail_guard; base_comb"


def high_efficiency_recheck(
    day: pd.DataFrame,
    counts: dict[str, int],
    candidate_rids: list[str],
    sim_by_rid: pd.DataFrame,
    max_tickets: int,
    debug: list[dict[str, object]],
    variant: str,
    date: str,
    reason_prefix: str,
    mode: str,
) -> tuple[dict[str, int], str]:
    out = dict(counts)
    race_ids = sorted(out.keys())
    actions: list[str] = []
    for _ in range(2):
        current_tickets = product([max(1, out[rid]) for rid in race_ids])
        base_score = pattern_expected_value(day, out, sim_by_rid)
        options = []
        for rid in candidate_rids:
            before = int(out.get(rid, 0))
            if before >= 8:
                continue
            after_options = []
            if before <= 3:
                after_options = [4, 5]
            elif before == 4:
                after_options = [5]
            elif before in (5, 6):
                after_options = [before + 1]
            elif before == 7:
                after_options = [8]
            for after in after_options:
                if after <= before or after > 8:
                    continue
                trial = dict(out)
                trial[rid] = after
                tickets = product([max(1, trial[x]) for x in race_ids])
                if tickets > max_tickets:
                    continue
                score = pattern_expected_value(day, trial, sim_by_rid)
                added = max(tickets - current_tickets, 1)
                gain = score - base_score
                efficiency = gain / added
                cscore = candidate_score(day, rid, after)
                under_thin_bonus = 0.00035 if before <= 4 and after <= 5 else 0.0
                rank68_bonus = 0.00025 if after >= 6 else 0.0
                adjusted_eff = efficiency + under_thin_bonus + rank68_bonus + max(cscore, 0) * 0.00004
                options.append((adjusted_eff, efficiency, gain, added, rid, before, after, tickets, cscore))
        if not options:
            break
        adjusted_eff, efficiency, gain, added, rid, before, after, tickets, cscore = sorted(options, reverse=True)[0]
        is_under_thin = before <= 4 and after <= 5
        strict_tail = before >= 6
        accepted = adjusted_eff >= 0.0012 and gain > 0.0005
        if strict_tail:
            accepted = adjusted_eff >= 0.0018 and gain > 0.025 and added <= 350
        if added > 200 and not is_under_thin:
            accepted = accepted and adjusted_eff >= 0.0018
        debug.append(
            {
                "variant": variant,
                "race_date": date,
                "race_id": rid,
                "before_count": before,
                "after_count": after if accepted else before,
                "gain": gain,
                "added_ticket_cost": added,
                "efficiency": efficiency,
                "adjusted_efficiency": adjusted_eff,
                "candidate_score": cscore,
                "tickets_after": tickets,
                "accepted": accepted,
                "mode": mode,
                "reason": reason_prefix,
            }
        )
        if not accepted:
            break
        out[rid] = after
        actions.append(f"{rid}:{before}->{after}")
    return out, f"{reason_prefix}; actions={','.join(actions) if actions else 'none'}"


def candidate_rids_by_add_value(day: pd.DataFrame, base_counts: dict[str, int], max_rids: int = 2) -> list[str]:
    scores = []
    for rid, count in base_counts.items():
        rg = day[day["race_id"].astype(str).eq(str(rid))]
        tail = rg[num(rg["high_model_rank"]).between(max(count + 1, 4), 8, inclusive="both")]
        if tail.empty:
            continue
        value = (
            num(tail.get("marginal_value", pd.Series(0, index=tail.index))).fillna(0)
            + 0.5 * num(tail.get("scenario_fit_score", pd.Series(0, index=tail.index))).fillna(0)
            + 0.18 * num(tail.get("win_path_count", pd.Series(0, index=tail.index))).fillna(0)
            + 0.12 * num(tail.get("reasoning_score", pd.Series(0, index=tail.index))).fillna(0)
            - 0.5 * num(tail.get("fragility_score", pd.Series(0, index=tail.index))).fillna(0)
        ).max()
        if value > 0.55:
            scores.append((float(value), str(rid)))
    return [rid for _, rid in sorted(scores, reverse=True)[:max_rids]]


def module_action_v2(tail_day_score: float, scenario_triggers: int, add_triggers: int, recent: pd.DataFrame) -> str:
    # Selector chooses only whether to add a strict helper on top of V3 light.
    if len(recent) >= 80 and float(recent["profit_yen"].tail(20).sum()) < -1_500_000 and tail_day_score < 0.45:
        return "light_tail_only"
    if tail_day_score >= 0.55 and scenario_triggers >= 1 and add_triggers >= 1:
        return "light_tail+both"
    if scenario_triggers >= 2 and tail_day_score >= 0.35:
        return "light_tail+scenario"
    if add_triggers >= 1 and tail_day_score >= 0.45:
        return "light_tail+candidate"
    return "light_tail_only"


def build_v5_variants(ranked: pd.DataFrame, race_features: pd.DataFrame, fixed: pd.DataFrame, sim: pd.DataFrame, payouts: pd.DataFrame, comb_daily: pd.DataFrame, comb_race: pd.DataFrame):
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
    sim_by_rid = sim_scores.set_index("race_id")
    tail_threshold = float(day_features["tail_day_score"].quantile(0.40))

    daily_rows: list[dict[str, object]] = []
    race_rows: list[dict[str, object]] = []
    scenario_debug: list[dict[str, object]] = []
    candidate_debug: list[dict[str, object]] = []
    module_debug: list[dict[str, object]] = []
    rolling_light_rows: list[dict[str, object]] = []

    base_dates = set(base_daily["race_date"].astype(str))
    for i, (date, day) in enumerate(ranked.groupby("race_date", sort=True), start=1):
        if i % 100 == 0:
            print(f"v5 processing date {i}: {date}", flush=True)
        date = str(date)
        race_ids = sorted(day["race_id"].astype(str).unique())
        if len(race_ids) != 5 or date not in base_dates:
            continue
        br = base_race[base_race["race_date"].astype(str).eq(date)].copy()
        tr = tail_race[tail_race["race_date"].astype(str).eq(date)].copy()
        if len(br) != 5 or len(tr) != 5:
            continue
        base_counts = counts_from_race(br)
        tail_counts = counts_from_race(tr)
        dfrow = day_map.loc[date] if date in day_map.index else pd.Series(dtype=object)
        tail_day_score = float(dfrow.get("tail_day_score", 0) or 0)
        light_counts, light_reason = v3_light_counts(date, base_counts, tail_counts, tail_day_score, tail_threshold)
        payout = float(payout_map.loc[date].get("win5_payout_yen", 0.0)) if date in payout_map.index else 0.0
        scenario_rids = scenario_candidate_rids(br, sim_scores, 0.92)
        add_rids = candidate_rids_by_add_value(day, light_counts, 2)

        counts, reason = high_efficiency_recheck(
            day, light_counts, scenario_rids, sim_by_rid, 3000, scenario_debug,
            "v5_light_tail_plus_scenario_efficiency", date, light_reason + "; scenario_eff", "scenario",
        )
        row, rr = evaluate_counts("v5_light_tail_plus_scenario_efficiency", date, day, counts, payout, product(list(counts.values())), reason, sim)
        daily_rows.append(row); race_rows.extend(rr)

        counts, reason = high_efficiency_recheck(
            day, light_counts, add_rids, sim_by_rid, 3000, candidate_debug,
            "v5_light_tail_plus_candidate_efficiency", date, light_reason + "; candidate_eff", "candidate",
        )
        row, rr = evaluate_counts("v5_light_tail_plus_candidate_efficiency", date, day, counts, payout, product(list(counts.values())), reason, sim)
        daily_rows.append(row); race_rows.extend(rr)

        both_rids = sorted(set(scenario_rids + add_rids))
        counts, reason = high_efficiency_recheck(
            day, light_counts, both_rids, sim_by_rid, 3000, scenario_debug,
            "v5_light_tail_plus_both_efficiency", date, light_reason + "; both_eff", "both",
        )
        row, rr = evaluate_counts("v5_light_tail_plus_both_efficiency", date, day, counts, payout, product(list(counts.values())), reason, sim)
        daily_rows.append(row); race_rows.extend(rr)

        recent = pd.DataFrame(rolling_light_rows)
        action = module_action_v2(tail_day_score, len(scenario_rids), len(add_rids), recent)
        if action == "light_tail+scenario":
            final_counts, reason = high_efficiency_recheck(
                day, light_counts, scenario_rids, sim_by_rid, 3000, scenario_debug,
                "v5_module_selector_v2", date, light_reason + "; selector_scenario", "selector_scenario",
            )
        elif action == "light_tail+candidate":
            final_counts, reason = high_efficiency_recheck(
                day, light_counts, add_rids, sim_by_rid, 3000, candidate_debug,
                "v5_module_selector_v2", date, light_reason + "; selector_candidate", "selector_candidate",
            )
        elif action == "light_tail+both":
            final_counts, reason = high_efficiency_recheck(
                day, light_counts, both_rids, sim_by_rid, 3000, scenario_debug,
                "v5_module_selector_v2", date, light_reason + "; selector_both", "selector_both",
            )
        else:
            final_counts, reason = dict(light_counts), light_reason + "; selector_light_only"
        module_debug.append(
            {
                "race_date": date,
                "action": action,
                "tail_day_score": tail_day_score,
                "scenario_trigger_count": len(scenario_rids),
                "candidate_trigger_count": len(add_rids),
                "selected_pattern": "|".join(str(final_counts[rid]) for rid in race_ids),
                "ticket_count": product([final_counts[rid] for rid in race_ids]),
            }
        )
        row, rr = evaluate_counts("v5_module_selector_v2", date, day, final_counts, payout, product(list(final_counts.values())), reason, sim)
        daily_rows.append(row); race_rows.extend(rr)
        rolling_light_rows.append(row)

    return (
        enrich_daily(daily_rows, day_features),
        pd.DataFrame(race_rows),
        pd.DataFrame(scenario_debug),
        pd.DataFrame(candidate_debug),
        pd.DataFrame(module_debug),
    )


def add_v5_diagnostics(metrics: pd.DataFrame) -> pd.DataFrame:
    base = metrics[metrics["variant"].eq("combinatorial_optimizer_v3_light_tail_guard")].iloc[0]
    rows = []
    for _, r in metrics.iterrows():
        if not str(r["variant"]).startswith("v5_"):
            continue
        added_tickets = (float(r["avg_ticket_count"]) - float(base["avg_ticket_count"])) * float(r["buy_days"])
        inc_return = float(r["total_return_yen"]) - float(base["total_return_yen"])
        rows.append(
            {
                "variant": r["variant"],
                "false_positive_expand_days": int(max(0, r.get("useless_expand_candidate_days", 0) - r.get("avoided_useless_expand_days", 0))),
                "false_negative_under_expand_days": int(max(0, r.get("expand_needed_days", 0) - r.get("expand_success_days", 0))),
                "incremental_return_yen": inc_return,
                "added_ticket_count_vs_v3_light": added_tickets,
                "incremental_roi_per_added_ticket": inc_return / (added_tickets * 100.0) if added_tickets > 0 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def render_report(metrics: pd.DataFrame, diag: pd.DataFrame, scenario: pd.DataFrame, candidate: pd.DataFrame, module: pd.DataFrame) -> str:
    cols = [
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
        "high_payout_capture_rate_10m",
        "rank6_8_cover_rate",
        "rank8_cover_rate",
    ]
    best = metrics.sort_values(["roi_ex_top5_payout_percent", "roi_percent"], ascending=False).iloc[0]
    return "\n".join(
        [
            "# Combinatorial Optimizer V5 Efficiency Recheck Report",
            "",
            "## Summary",
            "",
            f"- Best by roi_ex_top5: `{best['variant']}` with ROI {best['roi_percent']:.2f}% and roi_ex_top5 {best['roi_ex_top5_payout_percent']:.2f}%.",
            "- V5 starts from `combinatorial_optimizer_v3_light_tail_guard` and allows only high-efficiency scenario/candidate rechecks.",
            "",
            "## Policy Comparison",
            "",
            metrics[cols].to_markdown(index=False),
            "",
            "## Incremental Diagnostics vs V3 Light",
            "",
            diag.to_markdown(index=False) if not diag.empty else "No diagnostics.",
            "",
            "## Scenario Efficiency Debug",
            "",
            scenario.head(80).to_markdown(index=False) if not scenario.empty else "No scenario recheck actions.",
            "",
            "## Candidate Efficiency Debug",
            "",
            candidate.head(80).to_markdown(index=False) if not candidate.empty else "No candidate recheck actions.",
            "",
            "## Module Selector V2 Debug",
            "",
            module.head(100).to_markdown(index=False) if not module.empty else "No module selector rows.",
            "",
            "## Judgment",
            "",
            "- Scenario/candidate helpers are useful only when their added-ticket efficiency is high and they do not push avg tickets above 2800.",
            "- If a helper improves rank6-8 coverage but lowers roi_ex_top5, it remains diagnostic rather than adoption.",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate v5 high-efficiency helper modules on top of V3 light tail guard.")
    parser.add_argument("--output-dir", default=str(OUT))
    args = parser.parse_args(argv)
    out = Path(args.output_dir)

    ranked, race_features, fixed, sim, payouts, comb_daily, comb_race = load_base(out)
    v5_daily, v5_race, scenario_dbg, candidate_dbg, module_dbg = build_v5_variants(
        ranked, race_features, fixed, sim, payouts, comb_daily, comb_race
    )

    baseline_daily = comb_daily[comb_daily["variant"].isin(["combinatorial_optimizer"])].copy()
    baseline_race = comb_race[comb_race["variant"].isin(["combinatorial_optimizer"])].copy()
    # Reuse v3 summary rows for comparison. V5 metrics need daily/race rows.
    daily = pd.concat([baseline_daily, v5_daily], ignore_index=True)
    race = pd.concat([baseline_race, v5_race], ignore_index=True)
    metrics = variant_metrics(daily, race, fixed)
    metrics["objective_realization_proxy"] = metrics[
        ["expand_when_needed_rate", "avoid_useless_expand_rate", "high_payout_capture_rate_3m", "rank6_8_cover_rate"]
    ].mean(axis=1)
    v3_path = out / "v3_policy_comparison.csv"
    if v3_path.exists():
        v3 = pd.read_csv(v3_path)
        v3_keep = v3[v3["variant"].isin(["combinatorial_optimizer_v3_light_tail_guard", "combinatorial_optimizer_v3_all"])]
        metrics = pd.concat([metrics, v3_keep], ignore_index=True, sort=False)
    diag = add_v5_diagnostics(metrics)

    metrics.to_csv(out / "v5_policy_comparison.csv", index=False)
    metrics.to_csv(out / "v5_objective_rate_comparison.csv", index=False)
    scenario_dbg.to_csv(out / "v5_scenario_efficiency_debug.csv", index=False)
    candidate_dbg.to_csv(out / "v5_candidate_efficiency_debug.csv", index=False)
    module_dbg.to_csv(out / "v5_module_selector_debug.csv", index=False)
    diag.to_csv(out / "v5_incremental_diagnostics.csv", index=False)
    (out / "combinatorial_optimizer_v5_report.md").write_text(
        render_report(metrics, diag, scenario_dbg, candidate_dbg, module_dbg),
        encoding="utf-8",
    )
    print(out / "combinatorial_optimizer_v5_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
