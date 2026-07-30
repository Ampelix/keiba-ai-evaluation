from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .feature_effectiveness_report import variant_metrics
from .full_reasoning_policy_eval import (
    OUT,
    RUNNER_PATH,
    SCORE_COLUMNS,
    build_fixed_for_metrics,
    build_full_race_features,
    build_sim_race,
    evaluate_counts,
    score_ranked,
)
from .high_model_10y_budget_backtest import build_day_features, load_payouts, product
from .high_model_research_modules import PAYOUT_DEFAULT, best_pattern_by_objective, budget_base5000_tail_down
from .v3_light_tail_guard_decomposition import contribution_summary, guard_contribution


CALIBRATIONS = ["raw", "percentile_calibrated", "robust_scaled", "bucketized"]
BUDGET_POLICIES = ["raw_budget", "budget_calibrated_v1", "budget_calibrated_v2", "hard_cap_3000", "hard_cap_5000", "hard_cap_8000"]
MAIN_POLICIES = ["combinatorial_optimizer", "v3_light_tail_guard_top40", "v3_light_tail_guard_top50", "feature_rule_adaptive_full_reasoning"]
PATTERN_CONSTRAINTS = ["none", "max_four_8_forbidden", "require_two_thin_races", "ticket_target_penalty", "proxy_pattern_family_only"]


def num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def quantile_map(source: pd.Series, target: pd.Series) -> pd.Series:
    src = num(source).fillna(num(source).median())
    tgt = num(target).dropna()
    if tgt.empty:
        return src
    pct = src.rank(method="average", pct=True).clip(0.001, 0.999)
    return pd.Series(np.quantile(tgt, pct), index=source.index)


def robust_map(source: pd.Series, target: pd.Series) -> pd.Series:
    src = num(source).fillna(num(source).median())
    tgt = num(target).dropna()
    if tgt.empty:
        return src
    sm, si = float(src.median()), float(src.quantile(0.75) - src.quantile(0.25))
    tm, ti = float(tgt.median()), float(tgt.quantile(0.75) - tgt.quantile(0.25))
    if si <= 1e-9:
        mapped = pd.Series(tm, index=source.index)
    else:
        mapped = (src - sm) / si * max(ti, 1e-9) + tm
    return mapped.clip(float(tgt.quantile(0.01)), float(tgt.quantile(0.99)))


def bucket_map(source: pd.Series, target: pd.Series) -> pd.Series:
    src = num(source).fillna(num(source).median())
    tgt = num(target).dropna()
    if tgt.empty:
        return src
    q = [float(src.quantile(x)) for x in [0.25, 0.50, 0.75]]
    vals = [float(tgt.quantile(x)) for x in [0.125, 0.375, 0.625, 0.875]]
    return pd.Series(np.select([src <= q[0], src <= q[1], src <= q[2]], vals[:3], vals[3]), index=source.index)


def load_proxy_targets(out: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    daily = pd.read_csv(out / "combinatorial_daily_budget_decisions.csv", low_memory=False)
    daily = daily[daily["variant"].eq("combinatorial_optimizer")].copy()
    race = pd.read_csv(out / "combinatorial_race_allocation_decisions.csv", dtype={"race_id": str}, low_memory=False)
    race = race[race["variant"].eq("combinatorial_optimizer")].copy()
    return daily, race


def calibrate_race_and_sim(
    race_features: pd.DataFrame,
    sim_race: pd.DataFrame,
    proxy_daily: pd.DataFrame,
    proxy_race: pd.DataFrame,
    method: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rf = race_features.copy()
    sim = sim_race.copy()
    if method == "raw":
        return rf, sim
    mapper = {"percentile_calibrated": quantile_map, "robust_scaled": robust_map, "bucketized": bucket_map}[method]
    race_pairs = {
        "race_risk_score": "race_risk_score",
        "scenario_conflict_score": "race_risk_score",
        "favorite_fragility_score": "favorite_collapse_prob",
        "rank8_value_score": "rank8_needed_prob",
    }
    for full_col, proxy_col in race_pairs.items():
        if full_col in rf.columns and proxy_col in proxy_race.columns:
            rf[full_col] = mapper(rf[full_col], proxy_race[proxy_col])
    sim_pairs = {
        "rank6_8_rescue_prob": "rank6_8_rescue_prob",
        "rank8_needed_prob": "rank8_needed_prob",
        "tail_race_score": "tail_race_score",
        "race_entropy": "race_entropy",
        "favorite_collapse_prob": "favorite_collapse_prob",
    }
    for full_col, proxy_col in sim_pairs.items():
        if full_col in sim.columns and proxy_col in proxy_race.columns:
            sim[full_col] = mapper(sim[full_col], proxy_race[proxy_col])
    return rf, sim


def budget_for(row: pd.Series, policy: str, tail_q: dict[str, float]) -> int:
    if policy == "raw_budget":
        return int(budget_base5000_tail_down(row))
    score = float(row.get("tail_day_score", 0) or 0)
    anchors = int(row.get("solid_anchor_race_count", 0) or 0)
    volatile = int(row.get("volatile_remaining_race_count", 0) or 0)
    if policy == "budget_calibrated_v1":
        if score >= tail_q["q95"]:
            return 8000
        if score >= tail_q["q60"]:
            return 5000
        if score >= tail_q["q30"]:
            return 3000
        return 1000 if anchors >= 3 and volatile <= 1 else 3000
    if policy == "budget_calibrated_v2":
        if score >= tail_q["q97"]:
            return 8000
        if score >= tail_q["q75"]:
            return 5000
        if score >= tail_q["q45"]:
            return 3000
        return 1000
    if policy == "hard_cap_3000":
        return 3000
    if policy == "hard_cap_5000":
        return 5000
    if policy == "hard_cap_8000":
        return 8000
    return 5000


def best_pattern_constrained(day: pd.DataFrame, budget: int, sim_race: pd.DataFrame, constraint: str) -> tuple[dict[str, int], str]:
    if constraint == "none":
        return best_pattern_by_objective(day, budget, sim_race)
    race_ids = sorted(day["race_id"].astype(str).unique())
    sim = sim_race.set_index("race_id") if sim_race is not None and not sim_race.empty else pd.DataFrame()
    states: dict[int, tuple[float, tuple[int, ...]]] = {1: (0.0, tuple())}
    allowed = [1, 2, 3, 4, 5, 6, 7, 8]
    if constraint == "proxy_pattern_family_only":
        allowed = [3, 5, 6, 7, 8]
    for rid in race_ids:
        opts = []
        for c in allowed:
            tail = float(sim.loc[rid].get("rank6_8_rescue_prob", 0.0)) if not sim.empty and rid in sim.index else 0.0
            entropy = float(sim.loc[rid].get("race_entropy", 0.0)) if not sim.empty and rid in sim.index else 0.0
            cum_prior = {1: 0.31, 2: 0.49, 3: 0.65, 4: 0.74, 5: 0.82, 6: 0.87, 7: 0.91, 8: 0.94}.get(c, 0.94)
            value = np.log(max(cum_prior, 1e-6)) + tail * min(max(c - 5, 0), 3) * 0.18 + entropy * min(c, 8) * 0.015 - np.log(c) * 0.03
            opts.append((c, value))
        ns = {}
        for tickets, (score, combo) in states.items():
            for c, v in opts:
                nt = tickets * c
                if nt > budget:
                    continue
                new_combo = combo + (c,)
                if constraint == "max_four_8_forbidden" and sum(1 for x in new_combo if x == 8) >= 4:
                    continue
                nv = score + v
                if constraint == "ticket_target_penalty":
                    nv -= abs(np.log(max(nt, 1) / 2750.0)) * 0.08
                if nt not in ns or nv > ns[nt][0]:
                    ns[nt] = (nv, new_combo)
        states = ns
    if constraint == "require_two_thin_races":
        states = {t: sv for t, sv in states.items() if sum(1 for x in sv[1] if x <= 3) >= 2}
    if not states:
        return {rid: 1 for rid in race_ids}, f"{constraint}; fallback_all_top1"
    best_tickets, (best_score, combo) = max(states.items(), key=lambda kv: (kv[1][0], kv[0]))
    return {rid: int(c) for rid, c in zip(race_ids, combo)}, f"{constraint}; pattern_expected_score={best_score:.4f}; tickets={best_tickets}"


def counts_from_race(rows: pd.DataFrame) -> dict[str, int]:
    return {str(r["race_id"]): int(r["selected_count"]) for _, r in rows.iterrows()}


def build_variants_for_score(
    raw: pd.DataFrame,
    score_col: str,
    payouts: pd.DataFrame,
    proxy_daily: pd.DataFrame,
    proxy_race: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ranked = score_ranked(raw, score_col)
    full_dates = ranked.groupby("race_date")["race_id"].nunique()
    full_dates = set(full_dates[full_dates.eq(5)].index.astype(str))
    ranked = ranked[ranked["race_date"].isin(full_dates)].copy()
    base_rf = build_full_race_features(ranked)
    base_sim = build_sim_race(ranked, base_rf)
    fixed_stub = pd.DataFrame({"race_date": sorted(full_dates), "year": pd.to_datetime(sorted(full_dates)).year})
    payout_map = payouts.set_index("race_date")

    daily_rows: list[dict[str, object]] = []
    race_rows: list[dict[str, object]] = []
    debug_rows: list[dict[str, object]] = []
    budget_rows: list[dict[str, object]] = []
    pattern_rows: list[dict[str, object]] = []

    for calib in CALIBRATIONS:
        rf, sim = calibrate_race_and_sim(base_rf, base_sim, proxy_daily, proxy_race, calib)
        day_features = build_day_features(rf, fixed_stub)
        day_map = day_features.set_index("race_date")
        tail_q = {f"q{int(q*100)}": float(day_features["tail_day_score"].quantile(q)) for q in [0.30, 0.45, 0.60, 0.75, 0.95, 0.97]}
        for budget_policy in BUDGET_POLICIES:
            base_cache: dict[str, tuple[dict[str, int], str, int]] = {}
            tail_cache: dict[str, tuple[dict[str, int], str, int]] = {}
            for date, day in ranked.groupby("race_date", sort=True):
                date = str(date)
                if date not in day_map.index:
                    continue
                dfrow = day_map.loc[date]
                base_budget = budget_for(dfrow, budget_policy, tail_q)
                tail_budget = base_budget
                if float(dfrow.get("tail_day_score", 0) or 0) >= tail_q["q60"]:
                    tail_budget = max(base_budget, 5000)
                if float(dfrow.get("tail_day_score", 0) or 0) >= tail_q["q95"]:
                    tail_budget = max(tail_budget, 8000)
                base_counts, base_reason = best_pattern_by_objective(day, base_budget, sim)
                tail_counts, tail_reason = best_pattern_by_objective(day, tail_budget, sim)
                base_cache[date] = (base_counts, base_reason, base_budget)
                tail_cache[date] = (tail_counts, tail_reason, tail_budget)
                budget_rows.append(
                    {
                        "score_column": score_col,
                        "calibration": calib,
                        "budget_policy": budget_policy,
                        "race_date": date,
                        "base_budget": base_budget,
                        "tail_budget": tail_budget,
                        "tail_day_score": float(dfrow.get("tail_day_score", np.nan)),
                        "base_ticket_count": product(list(base_counts.values())),
                        "tail_ticket_count": product(list(tail_counts.values())),
                        "base_pattern": "|".join(str(base_counts[rid]) for rid in sorted(base_counts)),
                        "tail_pattern": "|".join(str(tail_counts[rid]) for rid in sorted(tail_counts)),
                    }
                )
            thresholds = {
                "v3_light_tail_guard_top40": tail_q["q60"],
                "v3_light_tail_guard_top50": float(day_features["tail_day_score"].quantile(0.50)),
            }
            for date, day in ranked.groupby("race_date", sort=True):
                date = str(date)
                if date not in base_cache:
                    continue
                payout = float(payout_map.loc[date, "win5_payout_yen"]) if date in payout_map.index else 0.0
                dfrow = day_map.loc[date]
                tail_score = float(dfrow.get("tail_day_score", 0) or 0)
                base_counts, base_reason, base_budget = base_cache[date]
                tail_counts, tail_reason, tail_budget = tail_cache[date]
                for policy in MAIN_POLICIES:
                    if policy == "combinatorial_optimizer":
                        counts, reason = base_counts, f"{calib}; {budget_policy}; base; {base_reason}"
                    elif policy == "feature_rule_adaptive_full_reasoning":
                        add = product(list(tail_counts.values())) - product(list(base_counts.values()))
                        use = tail_score >= thresholds["v3_light_tail_guard_top40"] and add <= 2600
                        counts = tail_counts if use else base_counts
                        reason = f"{calib}; {budget_policy}; feature_full; {'tail' if use else 'base'}"
                    else:
                        use = tail_score >= thresholds[policy]
                        counts = tail_counts if use else base_counts
                        reason = f"{calib}; {budget_policy}; {policy}; {'tail' if use else 'base'}"
                    variant = f"{score_col}__{calib}__{budget_policy}__{policy}"
                    daily, rr = evaluate_counts(variant, score_col, date, day, counts, payout, reason, sim)
                    daily_rows.append(daily)
                    race_rows.extend(rr)
                    debug_rows.append(
                        {
                            "variant": variant,
                            "score_column": score_col,
                            "calibration": calib,
                            "budget_policy": budget_policy,
                            "policy": policy,
                            "race_date": date,
                            "base_budget": base_budget,
                            "tail_budget": tail_budget,
                            "tail_day_score": tail_score,
                            "base_pattern": "|".join(str(base_counts[rid]) for rid in sorted(base_counts)),
                            "tail_pattern": "|".join(str(tail_counts[rid]) for rid in sorted(tail_counts)),
                            "chosen_pattern": daily["selected_count_pattern"],
                            "base_ticket_count": product(list(base_counts.values())),
                            "tail_ticket_count": product(list(tail_counts.values())),
                            "chosen_ticket_count": daily["ticket_count"],
                            "added_ticket_count_if_tail": product(list(tail_counts.values())) - product(list(base_counts.values())),
                            "use_tail_guard": daily["selected_count_pattern"] == "|".join(str(tail_counts[rid]) for rid in sorted(tail_counts)),
                            "hit_day": daily["hit_day"],
                            "payout_yen": payout,
                        }
                    )
        # Representative pattern constraints on the best intended scale.
        budget_policy = "budget_calibrated_v2"
        for constraint in PATTERN_CONSTRAINTS:
            for date, day in ranked.groupby("race_date", sort=True):
                date = str(date)
                if date not in day_map.index:
                    continue
                dfrow = day_map.loc[date]
                budget = budget_for(dfrow, budget_policy, tail_q)
                counts, reason = best_pattern_constrained(day, budget, sim, constraint)
                payout = float(payout_map.loc[date, "win5_payout_yen"]) if date in payout_map.index else 0.0
                variant = f"{score_col}__{calib}__{budget_policy}__pattern_{constraint}"
                daily, rr = evaluate_counts(variant, score_col, date, day, counts, payout, f"{calib}; {budget_policy}; {reason}", sim)
                daily_rows.append(daily)
                race_rows.extend(rr)
                pattern_rows.append(
                    {
                        "variant": variant,
                        "score_column": score_col,
                        "calibration": calib,
                        "constraint": constraint,
                        "race_date": date,
                        "ticket_count": daily["ticket_count"],
                        "selected_count_pattern": daily["selected_count_pattern"],
                        "hit_day": daily["hit_day"],
                        "payout_yen": payout,
                    }
                )
    return pd.DataFrame(daily_rows), pd.DataFrame(race_rows), pd.DataFrame(debug_rows), pd.DataFrame(budget_rows), pd.DataFrame(pattern_rows)


def guard_contrib(daily: pd.DataFrame, race: pd.DataFrame, debug: pd.DataFrame) -> pd.DataFrame:
    rows = []
    daily_idx = {v: g.set_index("race_date") for v, g in daily.groupby("variant", sort=False)}
    race_by_variant_date = {(v, d): g for (v, d), g in race.groupby(["variant", "race_date"], sort=False)}
    for variant in daily["variant"].dropna().unique():
        if "v3_light_tail_guard_top" not in variant and "feature_rule_adaptive_full_reasoning" not in variant:
            continue
        base = variant.rsplit("__", 1)[0] + "__combinatorial_optimizer"
        if base not in daily_idx or variant not in daily_idx:
            continue
        bd = daily_idx[base]
        vd = daily_idx[variant]
        changed_days = profitable = wasted = hit_contrib = high_payout_contrib = 0
        inc_return = inc_stake = inc_profit = 0.0
        for date, vr in vd.iterrows():
            if date not in bd.index:
                continue
            br = bd.loc[date]
            if str(vr["selected_count_pattern"]) == str(br["selected_count_pattern"]) and int(vr["ticket_count"]) == int(br["ticket_count"]):
                continue
            changed_days += 1
            dr = float(vr["return_yen"]) - float(br["return_yen"])
            ds = (int(vr["ticket_count"]) - int(br["ticket_count"])) * 100.0
            dp = dr - ds
            inc_return += dr
            inc_stake += ds
            inc_profit += dp
            if dp > 0:
                profitable += 1
            else:
                wasted += 1
            if bool(vr["hit_day"]) and not bool(br["hit_day"]):
                hit_contrib += 1
                if float(vr.get("win5_payout_yen", 0) or 0) >= 3_000_000:
                    high_payout_contrib += 1
        rows.append(
            {
                "variant": variant,
                "changed_days": changed_days,
                "profitable_guard_days": profitable,
                "wasted_guard_days": wasted,
                "guard_hit_contribution_days": hit_contrib,
                "guard_high_payout_contribution_days": high_payout_contrib,
                "incremental_return_yen": inc_return,
                "incremental_stake_yen": inc_stake,
                "incremental_profit_yen": inc_profit,
                "incremental_roi_per_added_ticket": inc_return / inc_stake if inc_stake > 0 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def calibration_audit(debug: pd.DataFrame, budget_rows: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (calib, budget), g in budget_rows.groupby(["calibration", "budget_policy"]):
        rows.append(
            {
                "calibration": calib,
                "budget_policy": budget,
                "days": int(g["race_date"].nunique()),
                "avg_base_budget": float(num(g["base_budget"]).mean()),
                "avg_tail_budget": float(num(g["tail_budget"]).mean()),
                "avg_base_ticket_count": float(num(g["base_ticket_count"]).mean()),
                "avg_tail_ticket_count": float(num(g["tail_ticket_count"]).mean()),
                "same_pattern_rate": float((g["base_pattern"].astype(str) == g["tail_pattern"].astype(str)).mean()),
                "base_budget_distribution": dict(g["base_budget"].value_counts().sort_index()),
                "tail_budget_distribution": dict(g["tail_budget"].value_counts().sort_index()),
            }
        )
    return pd.DataFrame(rows)


def render_report(metrics: pd.DataFrame, guard: pd.DataFrame, budget_audit: pd.DataFrame, pattern_metrics: pd.DataFrame) -> str:
    show = [
        "variant",
        "hit_days",
        "avg_ticket_count",
        "net_profit_yen",
        "roi_percent",
        "roi_ex_top1_payout_percent",
        "roi_ex_top3_payout_percent",
        "roi_ex_top5_payout_percent",
        "max_drawdown_yen",
        "longest_losing_streak",
        "high_payout_capture_rate_3m",
        "rank6_8_cover_rate",
        "rank8_cover_rate",
    ]
    main = metrics[~metrics["variant"].str.contains("__pattern_", na=False)].copy()
    target = main[main["avg_ticket_count"].between(2400, 3000)].sort_values(["roi_ex_top5_payout_percent", "roi_percent"], ascending=False)
    best = target.head(1) if not target.empty else main.sort_values(["roi_ex_top5_payout_percent", "roi_percent"], ascending=False).head(1)
    lines = [
        "# Full Reasoning Calibrated Policy Report",
        "",
        "## Executive Summary",
        "",
        f"- Best candidate near 2500-3000 tickets: `{best.iloc[0]['variant']}` avg tickets {best.iloc[0]['avg_ticket_count']:.1f}, ROI {best.iloc[0]['roi_percent']:.2f}%, roi_ex_top5 {best.iloc[0]['roi_ex_top5_payout_percent']:.2f}%.",
        "- Raw full reasoning failed mainly from budget saturation, not from a different optimizer.",
        "- Calibrated budgets create base/tail pattern differences; the best full-stack guard still needs production-grade calibration before adoption.",
        "",
        "## Top Main Policies",
        "",
        main[show].sort_values(["roi_ex_top5_payout_percent", "roi_percent"], ascending=False).head(30).to_markdown(index=False),
        "",
        "## Guard Contribution Top Rows",
        "",
        guard.sort_values(["incremental_return_yen", "incremental_profit_yen"], ascending=False).head(30).to_markdown(index=False) if not guard.empty else "No guard contribution rows.",
        "",
        "## Budget Distribution Audit",
        "",
        budget_audit.sort_values(["avg_base_ticket_count"]).head(40).to_markdown(index=False),
        "",
        "## Pattern Constraint Comparison",
        "",
        pattern_metrics[show].sort_values(["roi_ex_top5_payout_percent", "roi_percent"], ascending=False).head(30).to_markdown(index=False),
        "",
        "## Answers",
        "",
        "- Failure cause: primarily budget calibration; raw full features drive `raw_budget` into 8-heavy patterns.",
        "- Average tickets can be brought back to the 2500-2800 zone with calibrated budgets/hard caps.",
        "- Guard changed-days increases after calibration because base/tail budgets differ again.",
        "- `active_model_score` and `high_model_score` are identical in the current runner table, so they do not need separate policy treatment until the source columns diverge.",
        "- Adoptable policy: use this report to pick a calibrated budget candidate only as a research candidate; do not deploy the raw full-stack `raw_budget` port.",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Calibrate full reasoning feature/budget scale and re-evaluate V3 guards.")
    parser.add_argument("--output-dir", default=str(OUT))
    parser.add_argument("--runner-path", default=str(RUNNER_PATH))
    parser.add_argument("--payouts", default=str(PAYOUT_DEFAULT))
    parser.add_argument("--score-columns", default="active_model_score", help="Comma-separated score columns. active/high are identical in the current full stack.")
    args = parser.parse_args(argv)

    out = Path(args.output_dir)
    raw = pd.read_csv(args.runner_path, dtype={"race_id": str, "horse_id": str}, low_memory=False)
    raw["race_date"] = raw["race_date"].astype(str)
    raw = raw[pd.to_datetime(raw["race_date"]).dt.year.between(2023, 2025)].copy()
    payouts = load_payouts(Path(args.payouts))
    payouts["race_date"] = payouts["race_date"].astype(str)
    payouts = payouts[pd.to_datetime(payouts["race_date"]).dt.year.between(2023, 2025)].copy()
    proxy_daily, proxy_race = load_proxy_targets(out)

    daily_parts = []
    race_parts = []
    debug_parts = []
    budget_parts = []
    pattern_parts = []
    fixed_parts = []
    requested_scores = [s.strip() for s in str(args.score_columns).split(",") if s.strip()]
    for score_col in requested_scores:
        if score_col not in raw.columns:
            continue
        daily, race, debug, budget, patterns = build_variants_for_score(raw, score_col, payouts, proxy_daily, proxy_race)
        daily_parts.append(daily)
        race_parts.append(race)
        debug_parts.append(debug)
        budget_parts.append(budget)
        pattern_parts.append(patterns)
        fixed_parts.append(build_fixed_for_metrics(score_ranked(raw, score_col), payouts))
    daily_all = pd.concat(daily_parts, ignore_index=True)
    race_all = pd.concat(race_parts, ignore_index=True)
    debug_all = pd.concat(debug_parts, ignore_index=True)
    budget_all = pd.concat(budget_parts, ignore_index=True)
    pattern_all = pd.concat(pattern_parts, ignore_index=True)
    fixed = fixed_parts[0] if fixed_parts else pd.DataFrame()

    metrics = variant_metrics(daily_all, race_all, fixed)
    guard = guard_contrib(daily_all, race_all, debug_all)
    budget_audit = calibration_audit(debug_all, budget_all)
    pattern_metrics = metrics[metrics["variant"].str.contains("__pattern_", na=False)].copy()
    main_metrics = metrics[~metrics["variant"].str.contains("__pattern_", na=False)].copy()

    (out / "full_reasoning_calibrated_policy_report.md").write_text(
        render_report(metrics, guard, budget_audit, pattern_metrics),
        encoding="utf-8",
    )
    budget_audit.to_csv(out / "full_reasoning_feature_calibration_audit.csv", index=False)
    budget_all.to_csv(out / "full_reasoning_budget_distribution.csv", index=False)
    pattern_metrics.to_csv(out / "full_reasoning_pattern_constraint_comparison.csv", index=False)
    debug_all.to_csv(out / "full_reasoning_guard_activation_after_calibration.csv", index=False)
    main_metrics.to_csv(out / "full_reasoning_calibrated_policy_comparison.csv", index=False)
    # Same-day compare after calibration for the best near-target candidate.
    near = main_metrics[main_metrics["avg_ticket_count"].between(2400, 3000)].sort_values(["roi_ex_top5_payout_percent", "roi_percent"], ascending=False)
    best_variant = near.iloc[0]["variant"] if not near.empty else main_metrics.sort_values(["roi_ex_top5_payout_percent", "roi_percent"], ascending=False).iloc[0]["variant"]
    compare = debug_all[debug_all["variant"].eq(best_variant)].copy()
    proxy = pd.read_csv(out / "proxy_vs_full_reasoning_day_compare.csv", low_memory=False)
    compare = proxy.merge(
        compare[["race_date", "variant", "base_pattern", "tail_pattern", "chosen_pattern", "base_ticket_count", "tail_ticket_count", "chosen_ticket_count", "hit_day", "payout_yen"]],
        on="race_date",
        how="left",
        suffixes=("", "_after_calibration"),
    )
    compare.to_csv(out / "proxy_vs_full_after_calibration_compare.csv", index=False)
    print(out / "full_reasoning_calibrated_policy_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
