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
    guard_score,
    load_base,
)
from .feature_effectiveness_report import variant_metrics
from .high_model_10y_budget_backtest import boolish, build_day_features, product


V4_VARIANTS = [
    "v4_scenario_recheck",
    "v4_candidate_add_value_pattern",
    "v4_staged_light_tail_guard",
    "v4_kelly_cap_only",
    "v4_module_selection_bandit",
    "v4_all",
]


def num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def count_pattern(counts: dict[str, int], race_ids: list[str]) -> str:
    return "|".join(str(int(counts.get(rid, 0))) for rid in race_ids)


def candidate_score(day: pd.DataFrame, rid: str, new_count: int) -> float:
    rg = day[day["race_id"].astype(str).eq(str(rid))]
    h = rg[num(rg["high_model_rank"]).eq(new_count)]
    if h.empty:
        return -1.0
    r = h.iloc[0]
    return float(
        0.40 * float(r.get("marginal_value", 0) or 0)
        + 0.28 * float(r.get("scenario_fit_score", 0) or 0)
        + 0.13 * float(r.get("win_path_count", 0) or 0)
        + 0.10 * float(r.get("reasoning_score", 0) or 0)
        - 0.20 * float(r.get("fragility_score", 0) or 0)
        - 0.05 * max(new_count - 5, 0)
    )


def pattern_expected_value(day: pd.DataFrame, counts: dict[str, int], sim_by_rid: pd.DataFrame) -> float:
    priors = {1: 0.31, 2: 0.49, 3: 0.65, 4: 0.74, 5: 0.82, 6: 0.87, 7: 0.91, 8: 0.94}
    score = 0.0
    for rid, c in counts.items():
        c = int(c)
        tail = rank8 = entropy = 0.0
        if str(rid) in sim_by_rid.index:
            sr = sim_by_rid.loc[str(rid)]
            tail = float(sr.get("rank6_8_rescue_prob", 0) or 0)
            rank8 = float(sr.get("rank8_needed_prob", 0) or 0)
            entropy = float(sr.get("race_entropy", 0) or 0)
        score += np.log(max(priors.get(c, 0.94), 1e-6))
        score += tail * max(c - 5, 0) * 0.22 + rank8 * (1.0 if c >= 8 else 0.0) * 0.40 + entropy * c * 0.012
        score += candidate_score(day, rid, c) * max(c - 3, 0) * 0.015
        score -= np.log(max(c, 1)) * 0.030
    return float(score)


def local_recheck(
    day: pd.DataFrame,
    base_counts: dict[str, int],
    candidate_rids: list[str],
    sim_by_rid: pd.DataFrame,
    max_tickets: int,
    max_added_steps: int,
    debug: list[dict[str, object]],
    variant: str,
    date: str,
    reason_prefix: str,
    max_increment: int = 3,
) -> tuple[dict[str, int], str]:
    counts = dict(base_counts)
    race_ids = sorted(counts.keys())
    base_score = pattern_expected_value(day, counts, sim_by_rid)
    actions = []
    for _ in range(max_added_steps):
        current_tickets = product([max(1, counts[rid]) for rid in race_ids])
        options = []
        for rid in candidate_rids:
            before = int(counts.get(rid, 0))
            for inc in range(1, max_increment + 1):
                after = min(8, before + inc)
                if after <= before:
                    continue
                trial = dict(counts)
                trial[rid] = after
                tickets = product([max(1, trial[x]) for x in race_ids])
                if tickets > max_tickets:
                    continue
                score = pattern_expected_value(day, trial, sim_by_rid)
                added = max(tickets - current_tickets, 1)
                gain = score - base_score
                efficiency = gain / added
                options.append((efficiency, gain, added, rid, before, after, tickets, score))
        if not options:
            break
        efficiency, gain, added, rid, before, after, tickets, score = sorted(options, reverse=True)[0]
        accepted = gain > 0.0005 and efficiency > -0.000001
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
                "tickets_after": tickets,
                "accepted": accepted,
                "reason": reason_prefix,
            }
        )
        if not accepted:
            break
        counts[rid] = after
        base_score = score
        actions.append(f"{rid}:{before}->{after}")
    return counts, f"{reason_prefix}; actions={','.join(actions) if actions else 'none'}"


def scenario_candidate_rids(race_rows: pd.DataFrame, sim_scores: pd.DataFrame, q: float = 0.90) -> list[str]:
    rank8_th = float(sim_scores["rank8_needed_prob"].quantile(q))
    tail_th = float(sim_scores["tail_race_score"].quantile(q))
    entropy_th = float(sim_scores["race_entropy"].quantile(q))
    x = race_rows[
        (num(race_rows["rank8_needed_prob"]).ge(rank8_th))
        | (num(race_rows["rank6_8_rescue_prob"]).ge(float(sim_scores["rank6_8_rescue_prob"].quantile(q))))
        | (num(race_rows["tail_race_score"]).ge(tail_th))
        | (num(race_rows["race_entropy"]).ge(entropy_th))
    ]
    return x["race_id"].astype(str).tolist()


def staged_budget_cap(tail_day_score: float) -> tuple[int, int]:
    if tail_day_score >= 0.75:
        return 10_000, 3
    if tail_day_score >= 0.55:
        return 5_000, 2
    if tail_day_score >= 0.35:
        return 3_000, 2
    return 3_000, 0


def kelly_cap(counts: dict[str, int], day_row: pd.Series, debug: list[dict[str, object]], date: str) -> tuple[dict[str, int], str]:
    # Kelly is used only as a cap: if tail score is weak and the pattern is already large,
    # reduce the least valuable thick race by one step.
    out = dict(counts)
    tickets = product([max(1, v) for v in out.values()])
    weak_ev = float(day_row.get("tail_day_score", 0) or 0) < 0.18 and float(day_row.get("race_risk_score_mean", 0) or 0) < 0.30
    if not weak_ev or tickets <= 3000:
        return out, "kelly_cap_only; no_cap_needed"
    rid = sorted(out, key=lambda r: out[r], reverse=True)[0]
    before = out[rid]
    if before > 3:
        out[rid] = before - 1
    debug.append(
        {
            "race_date": date,
            "race_id": rid,
            "before_count": before,
            "after_count": out[rid],
            "tail_day_score": day_row.get("tail_day_score", np.nan),
            "race_risk_score_mean": day_row.get("race_risk_score_mean", np.nan),
            "tickets_before": tickets,
            "tickets_after": product([max(1, v) for v in out.values()]),
        }
    )
    return out, "kelly_cap_only; capped_weak_ev_day"


def rolling_module_action(prior: pd.DataFrame, tail_day_score: float, scenario_count: int) -> str:
    if len(prior) < 60:
        if tail_day_score >= 0.55:
            return "staged_light_tail_guard"
        return "base_only"
    recent = prior.tail(120)
    dd_sensitive = float(recent["profit_yen"].tail(20).sum()) < 0
    if dd_sensitive and tail_day_score < 0.35:
        return "kelly_cap"
    if tail_day_score >= 0.55 and scenario_count >= 1:
        return "staged_light_tail_guard+scenario_recheck"
    if scenario_count >= 2:
        return "scenario_recheck"
    if tail_day_score >= 0.35:
        return "staged_light_tail_guard"
    return "base_only"


def build_v4_variants(ranked: pd.DataFrame, race_features: pd.DataFrame, fixed: pd.DataFrame, sim: pd.DataFrame, payouts: pd.DataFrame, comb_daily: pd.DataFrame, comb_race: pd.DataFrame):
    base_daily = comb_daily[comb_daily["variant"].eq("combinatorial_optimizer")].copy()
    base_race = comb_race[comb_race["variant"].eq("combinatorial_optimizer")].copy()
    v3_daily = pd.read_csv(OUT / "v3_policy_comparison.csv") if (OUT / "v3_policy_comparison.csv").exists() else pd.DataFrame()
    day_features = build_day_features(race_features, fixed)
    day_features["race_date"] = day_features["race_date"].astype(str)
    day_map = day_features.set_index("race_date")
    payout_map = payouts.set_index("race_date")
    sim_scores = sim.copy()
    for c in ["rank6_8_rescue_prob", "rank8_needed_prob", "tail_race_score", "favorite_collapse_prob", "race_entropy"]:
        sim_scores[c] = num(sim_scores[c]).fillna(0)
    sim_scores["guard_score"] = sim_scores.apply(guard_score, axis=1)
    sim_by_rid = sim_scores.set_index("race_id")

    daily_rows: list[dict[str, object]] = []
    race_rows: list[dict[str, object]] = []
    recheck_debug: list[dict[str, object]] = []
    add_debug: list[dict[str, object]] = []
    staged_debug: list[dict[str, object]] = []
    kelly_debug: list[dict[str, object]] = []
    bandit_debug: list[dict[str, object]] = []
    rolling_daily = base_daily.sort_values("race_date").copy()

    base_dates = set(base_daily["race_date"].astype(str))
    for i, (date, day) in enumerate(ranked.groupby("race_date", sort=True), start=1):
        if i % 100 == 0:
            print(f"v4 processing date {i}: {date}", flush=True)
        date = str(date)
        race_ids = sorted(day["race_id"].astype(str).unique())
        if len(race_ids) != 5 or date not in base_dates:
            continue
        br = base_race[base_race["race_date"].astype(str).eq(date)].copy()
        if len(br) != 5:
            continue
        base_counts = counts_from_race(br)
        base_day = base_daily[base_daily["race_date"].astype(str).eq(date)].iloc[0]
        dfrow = day_map.loc[date] if date in day_map.index else pd.Series(dtype=object)
        tail_day_score = float(dfrow.get("tail_day_score", 0) or 0)
        payout = float(payout_map.loc[date].get("win5_payout_yen", 0.0)) if date in payout_map.index else 0.0
        candidate_rids = scenario_candidate_rids(br, sim_scores, 0.90)

        # Scenario recheck: local pattern search only around triggered races.
        counts, reason = local_recheck(day, base_counts, candidate_rids, sim_by_rid, 3000, 2, recheck_debug, "v4_scenario_recheck", date, "scenario_recheck")
        row, rr = evaluate_counts("v4_scenario_recheck", date, day, counts, payout, product(list(counts.values())), reason, sim)
        daily_rows.append(row); race_rows.extend(rr)

        # Candidate add value v2: pattern-level marginal contribution for rank4-8 candidates.
        add_candidates = []
        for rid in race_ids:
            start = int(base_counts[rid])
            rg = day[day["race_id"].astype(str).eq(rid)]
            tail = rg[num(rg["high_model_rank"]).between(max(start + 1, 4), 8, inclusive="both")]
            if not tail.empty:
                best_tail_value = (
                    num(tail.get("marginal_value", pd.Series(0, index=tail.index))).fillna(0)
                    + num(tail.get("scenario_fit_score", pd.Series(0, index=tail.index))).fillna(0)
                    + 0.15 * num(tail.get("win_path_count", pd.Series(0, index=tail.index))).fillna(0)
                    - num(tail.get("fragility_score", pd.Series(0, index=tail.index))).fillna(0)
                ).max()
                if best_tail_value > 0.35:
                    add_candidates.append(rid)
        counts, reason = local_recheck(
            day,
            base_counts,
            sorted(set(add_candidates)),
            sim_by_rid,
            2900,
            1,
            add_debug,
            "v4_candidate_add_value_pattern",
            date,
            "candidate_add_value_pattern",
            max_increment=2,
        )
        row, rr = evaluate_counts("v4_candidate_add_value_pattern", date, day, counts, payout, product(list(counts.values())), reason, sim)
        daily_rows.append(row); race_rows.extend(rr)

        # Staged light tail guard.
        max_tickets, steps = staged_budget_cap(tail_day_score)
        counts, reason = local_recheck(day, base_counts, candidate_rids or race_ids, sim_by_rid, max_tickets, steps, staged_debug, "v4_staged_light_tail_guard", date, f"staged_light_tail_guard; max={max_tickets}; steps={steps}")
        row, rr = evaluate_counts("v4_staged_light_tail_guard", date, day, counts, payout, product(list(counts.values())), reason, sim)
        daily_rows.append(row); race_rows.extend(rr)

        # Kelly cap only.
        counts, reason = kelly_cap(base_counts, dfrow, kelly_debug, date)
        row, rr = evaluate_counts("v4_kelly_cap_only", date, day, counts, payout, product(list(counts.values())), reason, sim)
        daily_rows.append(row); race_rows.extend(rr)

        # Module selection bandit: choose helper module, not budget.
        prior = rolling_daily[rolling_daily["race_date"].astype(str).lt(date)]
        action = rolling_module_action(prior, tail_day_score, len(candidate_rids))
        if action == "base_only":
            counts, reason = dict(base_counts), "module_selector;base_only"
        elif action == "kelly_cap":
            counts, reason = kelly_cap(base_counts, dfrow, kelly_debug, date)
            reason = "module_selector;" + reason
        elif action == "scenario_recheck":
            counts, reason = local_recheck(day, base_counts, candidate_rids, sim_by_rid, 3000, 2, recheck_debug, "v4_module_selection_bandit", date, "module_selector;scenario_recheck")
        elif action == "staged_light_tail_guard+scenario_recheck":
            max_tickets, steps = staged_budget_cap(tail_day_score)
            counts, reason = local_recheck(day, base_counts, candidate_rids or race_ids, sim_by_rid, max_tickets, steps, staged_debug, "v4_module_selection_bandit", date, "module_selector;staged+scenario")
        else:
            max_tickets, steps = staged_budget_cap(tail_day_score)
            counts, reason = local_recheck(day, base_counts, candidate_rids or race_ids, sim_by_rid, max_tickets, steps, staged_debug, "v4_module_selection_bandit", date, "module_selector;staged")
        bandit_debug.append(
            {
                "race_date": date,
                "action": action,
                "tail_day_score": tail_day_score,
                "scenario_trigger_count": len(candidate_rids),
                "selected_pattern": count_pattern(counts, race_ids),
                "ticket_count": product(list(counts.values())),
            }
        )
        row, rr = evaluate_counts("v4_module_selection_bandit", date, day, counts, payout, product(list(counts.values())), reason, sim)
        daily_rows.append(row); race_rows.extend(rr)

        # V4 all: staged recheck, then cap only if weak EV and oversized.
        max_tickets, steps = staged_budget_cap(tail_day_score)
        counts, reason1 = local_recheck(day, base_counts, candidate_rids or race_ids, sim_by_rid, min(max_tickets, 2900), steps, staged_debug, "v4_all", date, "v4_all;staged_recheck")
        counts, reason2 = kelly_cap(counts, dfrow, kelly_debug, date)
        reason = reason1 + ";" + reason2
        row, rr = evaluate_counts("v4_all", date, day, counts, payout, product(list(counts.values())), reason, sim)
        daily_rows.append(row); race_rows.extend(rr)

    return (
        enrich_daily(daily_rows, day_features),
        pd.DataFrame(race_rows),
        pd.DataFrame(recheck_debug),
        pd.DataFrame(add_debug),
        pd.DataFrame(staged_debug),
        pd.DataFrame(kelly_debug),
        pd.DataFrame(bandit_debug),
    )


def add_v4_diagnostics(metrics: pd.DataFrame) -> pd.DataFrame:
    base = metrics[metrics["variant"].eq("combinatorial_optimizer")].iloc[0]
    rows = []
    for _, r in metrics.iterrows():
        if not str(r["variant"]).startswith("v4_"):
            continue
        added_tickets = (float(r["avg_ticket_count"]) - float(base["avg_ticket_count"])) * float(r["buy_days"])
        inc_return = float(r["total_return_yen"]) - float(base["total_return_yen"])
        rows.append(
            {
                "variant": r["variant"],
                "false_positive_expand_days": int(max(0, r.get("useless_expand_candidate_days", 0) - r.get("avoided_useless_expand_days", 0))),
                "false_negative_under_expand_days": int(max(0, r.get("expand_needed_days", 0) - r.get("expand_success_days", 0))),
                "incremental_return_yen": inc_return,
                "added_ticket_count_vs_combinatorial_optimizer": added_tickets,
                "incremental_roi_per_added_ticket": inc_return / (added_tickets * 100.0) if added_tickets > 0 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def render_report(metrics: pd.DataFrame, diag: pd.DataFrame, recheck: pd.DataFrame, add: pd.DataFrame, staged: pd.DataFrame, kelly: pd.DataFrame, bandit: pd.DataFrame) -> str:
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
        "rank6_8_cover_rate",
        "rank8_cover_rate",
    ]
    best = metrics.sort_values(["roi_ex_top5_payout_percent", "roi_percent"], ascending=False).iloc[0]
    return "\n".join(
        [
            "# Combinatorial Optimizer V4 Auxiliary Module Report",
            "",
            "## Summary",
            "",
            f"- Best robustness by roi_ex_top5: `{best['variant']}` with ROI {best['roi_percent']:.2f}% and roi_ex_top5 {best['roi_ex_top5_payout_percent']:.2f}%.",
            "- V4 treats previously weak modules as restricted guard/recheck/cap/module-selector layers after the base combinatorial optimizer.",
            "",
            "## Policy Comparison",
            "",
            metrics[cols].to_markdown(index=False),
            "",
            "## Incremental Diagnostics",
            "",
            diag.to_markdown(index=False) if not diag.empty else "No diagnostics.",
            "",
            "## Scenario Recheck Debug",
            "",
            recheck.head(60).to_markdown(index=False) if not recheck.empty else "No scenario recheck actions.",
            "",
            "## Candidate Add Value Pattern Debug",
            "",
            add.head(60).to_markdown(index=False) if not add.empty else "No add-value actions.",
            "",
            "## Staged Light Tail Guard Debug",
            "",
            staged.head(60).to_markdown(index=False) if not staged.empty else "No staged-tail actions.",
            "",
            "## Kelly Cap Only Debug",
            "",
            kelly.head(60).to_markdown(index=False) if not kelly.empty else "No Kelly cap actions.",
            "",
            "## Module Selection Debug",
            "",
            bandit.head(80).to_markdown(index=False) if not bandit.empty else "No module selector rows.",
            "",
            "## Judgment",
            "",
            "- Adopt a V4 layer only if it improves roi_ex_top5 or target rates without increasing avg tickets above 2900.",
            "- Scenario and candidate add value are acceptable only as localized rechecks; they should not become primary allocators.",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate auxiliary v4 modules after combinatorial optimizer.")
    parser.add_argument("--output-dir", default=str(OUT))
    args = parser.parse_args(argv)
    out = Path(args.output_dir)

    ranked, race_features, fixed, sim, payouts, comb_daily, comb_race = load_base(out)
    v4_daily, v4_race, recheck_dbg, add_dbg, staged_dbg, kelly_dbg, bandit_dbg = build_v4_variants(
        ranked, race_features, fixed, sim, payouts, comb_daily, comb_race
    )

    baseline = [
        "combinatorial_optimizer",
        "combinatorial_optimizer_buy_no_bet_filter",
        "combinatorial_optimizer_tail_payout_guard",
    ]
    daily = pd.concat([comb_daily[comb_daily["variant"].isin(baseline)], v4_daily], ignore_index=True)
    race = pd.concat([comb_race[comb_race["variant"].isin(baseline)], v4_race], ignore_index=True)
    metrics = variant_metrics(daily, race, fixed)
    metrics["objective_realization_proxy"] = metrics[
        ["expand_when_needed_rate", "avoid_useless_expand_rate", "high_payout_capture_rate_3m", "rank6_8_cover_rate"]
    ].mean(axis=1)
    v3_path = out / "v3_policy_comparison.csv"
    if v3_path.exists():
        v3_metrics = pd.read_csv(v3_path)
        v3_keep = v3_metrics[v3_metrics["variant"].isin(["combinatorial_optimizer_v3_light_tail_guard", "combinatorial_optimizer_v3_all"])]
        metrics = pd.concat([metrics, v3_keep], ignore_index=True, sort=False)
    diag = add_v4_diagnostics(metrics)

    metrics.to_csv(out / "v4_policy_comparison.csv", index=False)
    metrics.to_csv(out / "v4_objective_rate_comparison.csv", index=False)
    recheck_dbg.to_csv(out / "v4_scenario_recheck_debug.csv", index=False)
    add_dbg.to_csv(out / "v4_candidate_add_value_pattern_debug.csv", index=False)
    staged_dbg.to_csv(out / "v4_staged_light_tail_guard_debug.csv", index=False)
    kelly_dbg.to_csv(out / "v4_kelly_cap_only_debug.csv", index=False)
    bandit_dbg.to_csv(out / "v4_module_selection_bandit_debug.csv", index=False)
    diag.to_csv(out / "v4_incremental_diagnostics.csv", index=False)
    (out / "combinatorial_optimizer_v4_report.md").write_text(
        render_report(metrics, diag, recheck_dbg, add_dbg, staged_dbg, kelly_dbg, bandit_dbg),
        encoding="utf-8",
    )
    print(out / "combinatorial_optimizer_v4_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
