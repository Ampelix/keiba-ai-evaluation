from __future__ import annotations

import argparse
import re
from functools import reduce
from operator import mul
from pathlib import Path

import numpy as np
import pandas as pd

from .full_reasoning_calibrated_policy_eval import (
    OUT,
    RUNNER_PATH,
    budget_for,
    calibrate_race_and_sim,
    load_proxy_targets,
)
from .full_reasoning_pattern_adjusted_optimizer import (
    CUM_PRIOR,
    STRENGTHS,
    adjusted_pattern,
    boolish,
    evaluate_day,
    num,
    pattern_str,
    race_adjustment_features,
    summarize,
)
from .full_reasoning_policy_eval import build_full_race_features, build_sim_race, score_ranked
from .high_model_10y_budget_backtest import PAYOUT_DEFAULT, load_payouts
from .high_model_research_modules import best_pattern_by_objective


def product(values: list[int]) -> int:
    return int(reduce(mul, [int(v) for v in values], 1))


def parse_score(reason: str) -> float:
    m = re.search(r"score=([-0-9.]+)", str(reason))
    return float(m.group(1)) if m else np.nan


def pattern_counts_tuple(counts: dict[str, int]) -> tuple[int, ...]:
    return tuple(int(counts[r]) for r in sorted(counts))


def pattern_score(
    day: pd.DataFrame,
    counts: dict[str, int],
    sim_day: pd.DataFrame,
    tail_day_score: float,
    rank8_threshold: float,
    strength: str,
) -> float:
    """Score an existing pattern under the reasoning-adjusted objective.

    This intentionally scores race-level pattern choices, not horse scores.
    """
    weights = STRENGTHS[strength]
    adj = race_adjustment_features(day, sim_day, tail_day_score, rank8_threshold).set_index("race_id")
    score = 0.0
    tickets = 1
    for rid in sorted(day["race_id"].astype(str).unique()):
        c = int(counts.get(str(rid), 1))
        tickets *= c
        r = adj.loc[str(rid)] if str(rid) in adj.index else pd.Series(dtype=object)
        value = np.log(max(CUM_PRIOR.get(c, CUM_PRIOR[8]), 1e-6)) - np.log(c) * weights["ticket_penalty"]
        tail_evidence = (
            float(r.get("rank4_8_reasoning_strength", 0.0)) * 0.50
            + min(float(r.get("rank4_8_max_scenario_fit", 0.0)), 1.0) * 0.35
            + min(float(r.get("rank4_8_max_win_path_count", 0.0)) / 4.0, 1.0) * 0.35
        )
        if c <= 3:
            value -= weights["under_thin"] * tail_evidence
        if c >= 5:
            value += weights["under_thin"] * tail_evidence * 0.30
        if c <= 2:
            value -= weights["fragile_fav"] * min(float(r.get("top2_max_fragility", 0.0)) / 0.24, 1.0)
        if bool(r.get("is_chaotic", False)) and c >= 5:
            value += weights["chaotic"] * min(c - 4, 4) / 4.0
        dnd_rank = int(r.get("do_not_drop_rank", 999) or 999)
        if dnd_rank <= 8 and c < dnd_rank:
            value -= weights["do_not_drop"] * (dnd_rank - c) / 4.0
        if bool(r.get("rank8_extreme_day", False)):
            rank8_strength = max(float(r.get("rank8_strength", 0.0)), 0.0)
            if c < 8:
                value -= weights["rank8_extreme"] * rank8_strength
            elif c == 8:
                value += weights["rank8_extreme"] * rank8_strength * 0.40
        score += float(value)
    score -= abs(np.log(max(tickets, 1) / 2700.0)) * 0.025
    return float(score)


def count_diff(base: dict[str, int], adjusted: dict[str, int]) -> tuple[int, int, int]:
    changed = 0
    added = 0
    widened = 0
    for rid in sorted(base):
        b = int(base[rid])
        a = int(adjusted.get(rid, b))
        if a != b:
            changed += 1
        if a > b:
            widened += 1
            added += a - b
    return changed, widened, added


def day_reasoning_features(day: pd.DataFrame, sim_day: pd.DataFrame, tail_day_score: float) -> dict[str, float | int]:
    ranks = pd.to_numeric(day["high_model_rank"], errors="coerce")
    rank48 = day[ranks.between(4, 8, inclusive="both")]
    top2 = day[ranks.le(2)]
    dnd_count = int(boolish(rank48["do_not_drop"]).sum()) if "do_not_drop" in rank48.columns else 0
    high_reasoning_count = int(
        (
            num(rank48.get("reasoning_score", pd.Series(dtype=float))).fillna(0)
            >= num(day.get("reasoning_score", pd.Series(dtype=float))).fillna(0).quantile(0.75)
        ).sum()
    ) if len(rank48) and "reasoning_score" in day.columns else 0
    high_fit_count = int((num(rank48.get("scenario_fit_score", pd.Series(dtype=float))).fillna(0) >= 0.70).sum()) if "scenario_fit_score" in day.columns else 0
    multi_path_count = int((num(rank48.get("win_path_count", pd.Series(dtype=float))).fillna(0) >= 2).sum()) if "win_path_count" in day.columns else 0
    fragile_fav_count = int((num(top2.get("fragility_score", pd.Series(dtype=float))).fillna(0) >= 0.14).sum()) if "fragility_score" in day.columns else 0
    dt = day.groupby("race_id")["decision_type"].first() if "decision_type" in day.columns else pd.Series(dtype=object)
    chaotic_count = int(dt.isin(["chaotic_wide", "upset_target"]).sum()) if not dt.empty else 0
    return {
        "tail_day_score": float(tail_day_score),
        "max_rank6_8_rescue_prob": float(num(sim_day.get("rank6_8_rescue_prob", pd.Series([0.0]))).fillna(0).max()),
        "max_rank8_needed_prob": float(num(sim_day.get("rank8_needed_prob", pd.Series([0.0]))).fillna(0).max()),
        "max_tail_race_score": float(num(sim_day.get("tail_race_score", pd.Series([0.0]))).fillna(0).max()),
        "do_not_drop_count": dnd_count,
        "high_reasoning_rank4_8_count": high_reasoning_count,
        "high_fit_rank4_8_count": high_fit_count,
        "multi_path_rank4_8_count": multi_path_count,
        "fragile_favorite_count": fragile_fav_count,
        "chaotic_wide_count": chaotic_count,
    }


def partial_adjustment(
    base_counts: dict[str, int],
    target_counts: dict[str, int],
    race_priority: pd.DataFrame,
    budget: int,
    max_changes: int = 2,
) -> dict[str, int]:
    counts = {str(k): int(v) for k, v in base_counts.items()}
    base_tickets = product(list(counts.values()))
    candidates = []
    for rid, b in counts.items():
        t = int(target_counts.get(rid, b))
        if t == b:
            continue
        # Local changes only. Large rewrites are intentionally blocked.
        # The all-day strong optimizer often swaps risk between races
        # (for example 8->5 and 3->5).  Partial adjustment therefore allows
        # one-step narrowing as well as widening, then keeps only the best
        # one or two race changes under the original budget.
        allowed_targets = [t]
        if b <= 3 and t >= 5:
            allowed_targets.extend([5, 6])
        elif b == 4 and t >= 5:
            allowed_targets.append(5)
        elif b == 5 and t >= 6:
            allowed_targets.append(6)
        elif b == 6 and t >= 8:
            allowed_targets.append(8)
        elif b == 7 and t >= 8:
            allowed_targets.append(8)
        if b >= 8 and t <= 6:
            allowed_targets.extend([6, 5])
        elif b >= 6 and t <= 4:
            allowed_targets.extend([5, 4])
        allowed_targets = sorted({x for x in allowed_targets if x != b and 1 <= x <= 8})
        pr = race_priority[race_priority["race_id"].astype(str).eq(str(rid))]
        priority = float(pr["priority"].iloc[0]) if not pr.empty else 0.0
        for nt in allowed_targets:
            new_tickets = int(base_tickets / max(b, 1) * nt)
            if new_tickets > budget:
                continue
            cost = max(new_tickets - base_tickets, 1)
            # Narrowing changes get a mild bonus because they can free budget
            # without increasing the day-level ticket count.
            if new_tickets < base_tickets:
                cost = 1
                priority += 0.15
            candidates.append((priority / cost, priority, rid, nt, new_tickets))
    for _, _, rid, nt, _ in sorted(candidates, reverse=True)[:max_changes]:
        counts[str(rid)] = int(nt)
    return counts


def build_race_priority(day: pd.DataFrame, sim_day: pd.DataFrame) -> pd.DataFrame:
    rows = []
    sim_idx = sim_day.set_index("race_id") if not sim_day.empty else pd.DataFrame()
    for rid, g in day.groupby("race_id", sort=False):
        ranks = pd.to_numeric(g["high_model_rank"], errors="coerce")
        rank48 = g[ranks.between(4, 8, inclusive="both")]
        sim_row = sim_idx.loc[str(rid)] if not sim_idx.empty and str(rid) in sim_idx.index else pd.Series(dtype=object)
        priority = (
            float(num(rank48.get("scenario_fit_score", pd.Series(dtype=float))).fillna(0).max() if len(rank48) else 0) * 0.7
            + min(float(num(rank48.get("win_path_count", pd.Series(dtype=float))).fillna(0).max() if len(rank48) else 0) / 4.0, 1.0) * 0.5
            + float(sim_row.get("rank6_8_rescue_prob", 0.0) or 0.0) * 0.7
            + float(sim_row.get("rank8_needed_prob", 0.0) or 0.0) * 0.4
        )
        if "do_not_drop" in rank48.columns and boolish(rank48["do_not_drop"]).any():
            priority += 0.5
        if "decision_type" in g.columns and str(g["decision_type"].iloc[0]) in {"chaotic_wide", "upset_target"}:
            priority += 0.2
        rows.append({"race_id": str(rid), "priority": float(priority)})
    return pd.DataFrame(rows)


def render_report(output_dir: Path, summary: pd.DataFrame, diagnosis: pd.DataFrame, trigger_debug: pd.DataFrame, partial_debug: pd.DataFrame) -> None:
    cols = [
        "variant",
        "hit_days",
        "avg_ticket_count",
        "roi_percent",
        "roi_ex_top5_payout_percent",
        "max_drawdown_yen",
        "high_payout_capture_rate_3m",
        "rank6_8_cover_rate",
        "rank8_cover_rate",
        "changed_days",
        "profitable_guard_days",
        "wasted_guard_days",
        "incremental_return_yen",
        "incremental_stake_yen",
        "incremental_roi_per_added_ticket",
    ]
    target = summary[summary["avg_ticket_count"].between(2500, 2800)].copy()
    selective = target[target["changed_days"].fillna(9999).between(40, 80, inclusive="both")]
    best_selective = selective.sort_values(["roi_percent", "roi_ex_top5_payout_percent"], ascending=False).head(1)
    best_any = target.sort_values(["roi_percent", "roi_ex_top5_payout_percent"], ascending=False).head(1)
    lines = [
        "# Full Reasoning Selective Pattern Adjustment Report",
        "",
        "## Executive Summary",
        "",
    ]
    if not best_any.empty:
        r = best_any.iloc[0]
        lines.append(f"- Best target-ticket variant: `{r['variant']}` ROI {r['roi_percent']:.2f}%, roi_ex_top5 {r['roi_ex_top5_payout_percent']:.2f}%, avg tickets {r['avg_ticket_count']:.1f}, changed_days {r['changed_days']}.")
    if not best_selective.empty:
        r = best_selective.iloc[0]
        lines.append(f"- Best selective variant with changed_days 40-80: `{r['variant']}` ROI {r['roi_percent']:.2f}%, roi_ex_top5 {r['roi_ex_top5_payout_percent']:.2f}%, changed_days {int(r['changed_days'])}.")
    else:
        lines.append("- No variant in the 2500-2800 ticket band also kept changed_days in 40-80 with strong ROI.")
    lines.extend(
        [
            "- Reasoning adjustment is still pattern-level only; horse score ranking is unchanged.",
            "",
            "## Policy Comparison",
            "",
            summary[[c for c in cols if c in summary.columns]].sort_values(["roi_percent", "roi_ex_top5_payout_percent"], ascending=False).to_markdown(index=False),
            "",
            "## Profitable vs Wasted Adjustment Diagnosis",
            "",
            diagnosis.head(60).to_markdown(index=False) if not diagnosis.empty else "No changed-day diagnosis rows.",
            "",
            "## Partial Adjustment Debug",
            "",
            partial_debug.head(60).to_markdown(index=False) if not partial_debug.empty else "No partial adjustment rows.",
            "",
            "## Answers",
            "",
            "- reasoning adjustment は全日使うべきか: 全日strongは利益改善が大きいが、全日変更に近く過剰。選択的triggerで使うべき。",
            "- changed_daysを40〜80程度に抑えてROI 120%以上を保てるか: 比較表のselective variantsで確認。未達ならfull reasoning単独は本番候補外。",
            "- どのtriggerが利益貢献日を拾い、無駄日を避けたか: trigger comparisonとdiagnosis CSVを参照。",
            "- full reasoning版を本番候補にできるか: ROI/roi_ex_top5/changed_daysの3条件を同時に満たすvariantがない限り、診断・補助候補に留める。",
        ]
    )
    (output_dir / "full_reasoning_selective_pattern_adjustment_report.md").write_text("\n".join(lines), encoding="utf-8")


def run(output_dir: Path, runner_path: Path, payout_path: Path) -> pd.DataFrame:
    raw = pd.read_csv(runner_path, dtype={"race_id": str, "horse_id": str}, low_memory=False)
    raw["race_date"] = raw["race_date"].astype(str)
    raw = raw[pd.to_datetime(raw["race_date"]).dt.year.between(2023, 2025)].copy()
    payouts = load_payouts(payout_path)
    payouts["race_date"] = payouts["race_date"].astype(str)
    payouts = payouts[pd.to_datetime(payouts["race_date"]).dt.year.between(2023, 2025)].copy()
    payout_map = payouts.set_index("race_date")
    proxy_daily, proxy_race = load_proxy_targets(output_dir)
    ranked = score_ranked(raw, "active_model_score")
    full_dates = ranked.groupby("race_date")["race_id"].nunique()
    ranked = ranked[ranked["race_date"].isin(set(full_dates[full_dates.eq(5)].index.astype(str)))].copy()
    rf = build_full_race_features(ranked)
    sim = build_sim_race(ranked, rf)
    rf, sim = calibrate_race_and_sim(rf, sim, proxy_daily, proxy_race, "bucketized")
    day_features = pd.read_csv(output_dir / "full_reasoning_guard_activation_after_calibration.csv", low_memory=False)
    day_features = day_features[
        day_features["score_column"].eq("active_model_score")
        & day_features["calibration"].eq("bucketized")
        & day_features["budget_policy"].eq("budget_calibrated_v2")
        & day_features["policy"].eq("combinatorial_optimizer")
    ].copy()
    tail_scores = day_features.set_index("race_date")["tail_day_score"].astype(float)
    tail_q = {f"q{int(q*100)}": float(tail_scores.quantile(q)) for q in [0.45, 0.75, 0.80, 0.90, 0.97]}

    day_cache: dict[str, dict[str, object]] = {}
    for date, day in ranked.groupby("race_date", sort=True):
        date = str(date)
        if date not in tail_scores.index:
            continue
        dfrow = pd.Series({"tail_day_score": tail_scores.loc[date], "solid_anchor_race_count": 0, "volatile_remaining_race_count": 0})
        budget = budget_for(dfrow, "budget_calibrated_v2", tail_q)
        sim_day = sim[sim["race_id"].astype(str).isin(day["race_id"].astype(str).unique())].copy()
        payout = float(payout_map.loc[date, "win5_payout_yen"]) if date in payout_map.index else 0.0
        base_counts, base_reason = best_pattern_by_objective(day, budget, sim)
        medium_counts, medium_reason = adjusted_pattern(day, budget, sim_day, float(tail_scores.loc[date]), tail_q["q90"], "medium")
        strong_counts, strong_reason = adjusted_pattern(day, budget, sim_day, float(tail_scores.loc[date]), tail_q["q90"], "strong")
        base_score = pattern_score(day, base_counts, sim_day, float(tail_scores.loc[date]), tail_q["q90"], "strong")
        strong_score = pattern_score(day, strong_counts, sim_day, float(tail_scores.loc[date]), tail_q["q90"], "strong")
        changed_races, widened_races, added_counts = count_diff(base_counts, strong_counts)
        base_tickets = product(list(base_counts.values()))
        strong_tickets = product(list(strong_counts.values()))
        feats = day_reasoning_features(day, sim_day, float(tail_scores.loc[date]))
        day_cache[date] = {
            "day": day,
            "sim_day": sim_day,
            "budget": budget,
            "payout": payout,
            "base_counts": base_counts,
            "base_reason": base_reason,
            "medium_counts": medium_counts,
            "medium_reason": medium_reason,
            "strong_counts": strong_counts,
            "strong_reason": strong_reason,
            "base_score": base_score,
            "strong_score": strong_score,
            "score_gain": strong_score - base_score,
            "changed_race_count": changed_races,
            "widened_race_count": widened_races,
            "added_count_sum": added_counts,
            "base_ticket_count": base_tickets,
            "strong_ticket_count": strong_tickets,
            "ticket_delta": strong_tickets - base_tickets,
            **feats,
        }

    metrics = pd.DataFrame([{k: v for k, v in d.items() if k not in {"day", "sim_day", "base_counts", "medium_counts", "strong_counts"}} | {"race_date": date} for date, d in day_cache.items()])
    gain_q = {f"q{p}": float(metrics["score_gain"].quantile(p / 100)) for p in [70, 80, 90]}
    tail_thresholds = {"top10": float(tail_scores.quantile(0.90)), "top20": float(tail_scores.quantile(0.80)), "top30": float(tail_scores.quantile(0.70)), "top40": float(tail_scores.quantile(0.60))}

    def choose_counts(name: str, d: dict[str, object]) -> tuple[dict[str, int], str]:
        base = d["base_counts"]
        strong = d["strong_counts"]
        medium = d["medium_counts"]
        if name == "bucketized__base":
            return base, "base"
        if name == "reasoning_pattern_adjusted_strong":
            return strong, d["strong_reason"]
        if name == "reasoning_pattern_adjusted_medium":
            return medium, d["medium_reason"]
        if name == "medium_plus_top5_guard":
            return (medium, "medium_top5_guard") if float(d["tail_day_score"]) >= float(tail_scores.quantile(0.95)) else (base, "base")
        if name.startswith("selective_reasoning_adjustment_top"):
            top = re.search(r"top(\d+)", name).group(1)
            return (strong, f"tail_top{top}_trigger") if float(d["tail_day_score"]) >= tail_thresholds[f"top{top}"] else (base, "base")
        if name == "selective_reasoning_adjustment_gain_trigger":
            trigger = float(d["score_gain"]) >= gain_q["q80"] and int(d["ticket_delta"]) <= 1500
            return (strong, "gain_q80_ticket_cap1500") if trigger else (base, "base")
        if name == "selective_reasoning_adjustment_ticket_cap":
            trigger = int(d["changed_race_count"]) <= 2 and abs(int(d["ticket_delta"])) <= 1000 and float(d["score_gain"]) >= gain_q["q70"]
            return (strong, "diff_le2_ticket_cap1000_gain_q70") if trigger else (base, "base")
        if name == "selective_reasoning_adjustment_hybrid":
            signal = (
                int(d["do_not_drop_count"]) >= 1
                or int(d["high_fit_rank4_8_count"]) >= 2
                or int(d["multi_path_rank4_8_count"]) >= 2
                or int(d["fragile_favorite_count"]) >= 1
                or int(d["chaotic_wide_count"]) >= 2
            )
            trigger = float(d["score_gain"]) >= gain_q["q70"] and signal and abs(int(d["ticket_delta"])) <= 1500
            return (strong, "hybrid_gain_signal_ticket_cap1500") if trigger else (base, "base")
        if name == "selective_reasoning_adjustment_dnd_tail040":
            trigger = float(d["tail_day_score"]) >= 0.40 and int(d["do_not_drop_count"]) >= 2
            return (strong, "tail_score_ge040_and_dnd_ge2") if trigger else (base, "base")
        if name == "selective_reasoning_adjustment_dnd_tail060":
            trigger = float(d["tail_day_score"]) >= 0.60 and int(d["do_not_drop_count"]) >= 2
            return (strong, "tail_score_ge060_and_dnd_ge2") if trigger else (base, "base")
        if name == "selective_reasoning_adjustment_dnd_tail070":
            trigger = float(d["tail_day_score"]) >= 0.70 and int(d["do_not_drop_count"]) >= 2
            return (strong, "tail_score_ge070_and_dnd_ge2") if trigger else (base, "base")
        if name == "selective_reasoning_adjustment_dnd_gain":
            trigger = float(d["score_gain"]) >= 0.30 and int(d["do_not_drop_count"]) >= 2
            return (strong, "score_gain_ge030_and_dnd_ge2") if trigger else (base, "base")
        if name == "partial_reasoning_adjustment_hybrid":
            signal = (
                float(d["score_gain"]) >= gain_q["q70"]
                and (int(d["do_not_drop_count"]) >= 1 or int(d["high_fit_rank4_8_count"]) >= 1 or int(d["fragile_favorite_count"]) >= 1)
            )
            if not signal:
                return base, "base"
            race_priority = build_race_priority(d["day"], d["sim_day"])
            counts = partial_adjustment(base, strong, race_priority, int(d["budget"]), max_changes=2)
            return counts, "partial_hybrid_max2"
        return base, "base"

    variants = [
        "bucketized__base",
        "reasoning_pattern_adjusted_strong",
        "reasoning_pattern_adjusted_medium",
        "medium_plus_top5_guard",
        "selective_reasoning_adjustment_top10",
        "selective_reasoning_adjustment_top20",
        "selective_reasoning_adjustment_top30",
        "selective_reasoning_adjustment_top40",
        "selective_reasoning_adjustment_gain_trigger",
        "selective_reasoning_adjustment_ticket_cap",
        "selective_reasoning_adjustment_hybrid",
        "selective_reasoning_adjustment_dnd_tail040",
        "selective_reasoning_adjustment_dnd_tail060",
        "selective_reasoning_adjustment_dnd_tail070",
        "selective_reasoning_adjustment_dnd_gain",
        "partial_reasoning_adjustment_hybrid",
    ]

    daily_rows: list[dict[str, object]] = []
    race_rows: list[dict[str, object]] = []
    trigger_rows: list[dict[str, object]] = []
    partial_rows: list[dict[str, object]] = []
    for date, d in day_cache.items():
        for variant in variants:
            counts, reason = choose_counts(variant, d)
            daily, rr = evaluate_day(variant, date, d["day"], counts, float(d["payout"]), reason)
            daily_rows.append(daily)
            race_rows.extend(rr)
            if variant != "bucketized__base":
                changed, widened, added = count_diff(d["base_counts"], counts)
                trigger_rows.append(
                    {
                        "variant": variant,
                        "race_date": date,
                        "triggered": changed > 0,
                        "base_pattern": pattern_str(d["base_counts"]),
                        "adjusted_pattern": pattern_str(counts),
                        "changed_race_count": changed,
                        "widened_race_count": widened,
                        "added_count_sum": added,
                        "base_ticket_count": d["base_ticket_count"],
                        "adjusted_ticket_count": product(list(counts.values())),
                        "ticket_delta": product(list(counts.values())) - int(d["base_ticket_count"]),
                        "score_gain": d["score_gain"],
                        "tail_day_score": d["tail_day_score"],
                        "max_rank6_8_rescue_prob": d["max_rank6_8_rescue_prob"],
                        "max_rank8_needed_prob": d["max_rank8_needed_prob"],
                        "do_not_drop_count": d["do_not_drop_count"],
                        "fragile_favorite_count": d["fragile_favorite_count"],
                        "chaotic_wide_count": d["chaotic_wide_count"],
                        "payout": d["payout"],
                        "reason": reason,
                    }
                )
                if variant == "partial_reasoning_adjustment_hybrid" and changed > 0:
                    partial_rows.append(trigger_rows[-1])

    daily = pd.DataFrame(daily_rows)
    race = pd.DataFrame(race_rows)
    summary = summarize(daily, race, "bucketized__base")
    trigger_debug = pd.DataFrame(trigger_rows)
    base_daily = daily[daily["variant"].eq("bucketized__base")].set_index("race_date")
    diag = trigger_debug[trigger_debug["triggered"].astype(bool)].merge(
        daily[["variant", "race_date", "hit_day", "return_yen", "stake_yen", "profit_yen", "win5_payout_yen", "selected_count_pattern"]],
        on=["variant", "race_date"],
        how="left",
    )
    if not diag.empty:
        diag["base_return_yen"] = diag["race_date"].map(base_daily["return_yen"])
        diag["base_stake_yen"] = diag["race_date"].map(base_daily["stake_yen"])
        diag["incremental_return_yen"] = diag["return_yen"].fillna(0) - diag["base_return_yen"].fillna(0)
        diag["incremental_stake_yen"] = diag["stake_yen"].fillna(0) - diag["base_stake_yen"].fillna(0)
        diag["adjustment_profitability"] = np.where(
            diag["incremental_return_yen"] - diag["incremental_stake_yen"] > 0,
            "profitable_adjustment_days",
            "wasted_adjustment_days",
        )
    partial_debug = pd.DataFrame(partial_rows)
    summary.to_csv(output_dir / "reasoning_adjustment_trigger_comparison.csv", index=False)
    diag.to_csv(output_dir / "profitable_vs_wasted_adjustment_diagnosis.csv", index=False)
    partial_debug.to_csv(output_dir / "partial_adjustment_debug.csv", index=False)
    render_report(output_dir, summary, diag, trigger_debug, partial_debug)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate selective full reasoning pattern adjustment triggers.")
    parser.add_argument("--output-dir", default=str(OUT))
    parser.add_argument("--runner-path", default=str(RUNNER_PATH))
    parser.add_argument("--payouts", default=str(PAYOUT_DEFAULT))
    args = parser.parse_args(argv)
    run(Path(args.output_dir), Path(args.runner_path), Path(args.payouts))
    print(Path(args.output_dir) / "full_reasoning_selective_pattern_adjustment_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
