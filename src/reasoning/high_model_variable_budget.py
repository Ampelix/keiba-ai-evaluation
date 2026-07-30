from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .high_model_budget_compression import (
    BUDGETS,
    allocate_day_many_dp,
    no_cap_max_counts,
    product,
)
from .pre_only_switch_policy import OUT


BUDGET_DAILY_DEFAULT = OUT / "high_model_budget_compression_daily.csv"
BUILDER_DEFAULT = OUT / "high_model_reasoning_candidate_builder_detail.csv"
RUNNERS_DEFAULT = OUT / "high_model_budget_compression_ranked_runners.csv"
BUY_FILTER_DEFAULT = OUT / "high_model_buy_filter_daily_results.csv"
RACE_DETAIL_DEFAULT = OUT / "high_model_budget_compression_race_detail.csv"
DIAGNOSIS_DATES = {
    "2023-11-12",
    "2024-02-18",
    "2024-03-24",
    "2024-06-02",
    "2024-07-14",
    "2024-07-28",
    "2024-12-07",
    "2025-11-09",
}


def boolish(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s
    return s.astype(str).str.lower().isin(["true", "1", "yes"])


def max_drawdown(profits: pd.Series) -> float:
    equity = pd.to_numeric(profits, errors="coerce").fillna(0.0).cumsum()
    peak = equity.cummax()
    dd = equity - peak
    return float(dd.min()) if len(dd) else 0.0


def longest_losing_streak(day: pd.DataFrame) -> int:
    longest = current = 0
    for _, r in day.sort_values("race_date").iterrows():
        if float(r.get("profit_yen", 0) or 0) < 0:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return int(longest)


def roi_excluding_top_payouts(day: pd.DataFrame, n: int) -> float:
    d = day.copy()
    stake = float(pd.to_numeric(d["stake_yen"], errors="coerce").fillna(0.0).sum())
    if stake <= 0:
        return np.nan
    hit_idx = (
        d[pd.to_numeric(d["return_yen"], errors="coerce").fillna(0.0).gt(0)]
        .sort_values("return_yen", ascending=False)
        .head(n)
        .index
    )
    ret = float(pd.to_numeric(d.drop(index=hit_idx)["return_yen"], errors="coerce").fillna(0.0).sum())
    return ret / stake


def equity_curve(day: pd.DataFrame, variant: str) -> pd.DataFrame:
    d = day.sort_values("race_date").copy()
    d["variant"] = variant
    d["profit_yen"] = pd.to_numeric(d["profit_yen"], errors="coerce").fillna(0.0)
    d["equity_yen"] = d["profit_yen"].cumsum()
    d["peak_equity_yen"] = d["equity_yen"].cummax()
    d["drawdown_yen"] = d["equity_yen"] - d["peak_equity_yen"]
    return d[[
        "variant",
        "race_date",
        "year",
        "selected_budget_points",
        "ticket_count",
        "stake_yen",
        "hit_day",
        "return_yen",
        "profit_yen",
        "equity_yen",
        "drawdown_yen",
        "win5_payout_yen",
    ]].copy()


def normalize(s: pd.Series) -> pd.Series:
    x = pd.to_numeric(s, errors="coerce").fillna(0.0)
    lo = float(x.quantile(0.05))
    hi = float(x.quantile(0.95))
    if hi <= lo:
        return pd.Series(0.0, index=s.index)
    return ((x - lo) / (hi - lo)).clip(0.0, 1.0)


def build_tail_day_features(builder: pd.DataFrame, runners: pd.DataFrame) -> pd.DataFrame:
    b = builder[builder["variant"].eq("high_model_reasoning_builder_no_cap")].copy()
    if b.empty:
        b = builder.copy()
    for c in [
        "race_risk_score",
        "scenario_conflict_score",
        "favorite_fragility_score",
        "top5_top7_gap",
        "rank8_scenario_fit",
        "rank8_win_path_count",
        "rank8_fragility",
        "rank8_reasoning_score",
        "rank8_score_gap_from_top5",
        "top8_value_score",
        "selected_count",
    ]:
        b[c] = pd.to_numeric(b.get(c), errors="coerce").fillna(0.0)
    b["very_high_risk_flag"] = b.get("race_risk_level", "").fillna("").astype(str).eq("very_high")
    b["chaotic_wide_flag"] = b.get("decision_type", "").fillna("").astype(str).eq("chaotic_wide")
    b["upset_target_flag"] = b.get("decision_type", "").fillna("").astype(str).eq("upset_target")
    b["solid_anchor_flag"] = (
        b["race_risk_score"].le(1.55)
        & b["scenario_conflict_score"].le(0.58)
        & b["favorite_fragility_score"].le(0.45)
        & b["selected_count"].le(5)
    )
    b["volatile_remaining_flag"] = (
        b["selected_count"].ge(7)
        | b["race_risk_score"].ge(2.0)
        | b["top8_value_score"].ge(0.95)
    )
    r = runners.copy()
    for c in [
        "high_model_rank",
        "scenario_fit_score",
        "win_path_count",
        "fragility_score",
        "current_popularity",
        "score_gap_from_top5",
        "marginal_value",
    ]:
        r[c] = pd.to_numeric(r.get(c), errors="coerce")
    tail = r[r["high_model_rank"].between(6, 8)].copy()
    tail["low_pop_tail_flag"] = tail["current_popularity"].ge(6)
    tail["strong_tail_flag"] = (
        tail["scenario_fit_score"].ge(0.70)
        | tail["win_path_count"].ge(4)
        | (tail["fragility_score"].le(0.08) & tail["score_gap_from_top5"].abs().le(0.12))
    )
    tail_agg = tail.groupby("race_date").agg(
        rank6_8_max_scenario_fit=("scenario_fit_score", "max"),
        rank6_8_max_win_path_count=("win_path_count", "max"),
        rank6_8_min_fragility=("fragility_score", "min"),
        low_popularity_tail_count=("low_pop_tail_flag", "sum"),
        strong_tail_candidate_count=("strong_tail_flag", "sum"),
        rank6_8_max_add_value=("marginal_value", "max"),
        top5_top8_gap_min=("score_gap_from_top5", "min"),
        top5_top8_gap_mean=("score_gap_from_top5", "mean"),
    ).reset_index()
    day = b.groupby("race_date").agg(
        year=("year", "first"),
        very_high_risk_race_count=("very_high_risk_flag", "sum"),
        chaotic_wide_count=("chaotic_wide_flag", "sum"),
        upset_target_count=("upset_target_flag", "sum"),
        race_risk_score_max=("race_risk_score", "max"),
        race_risk_score_mean=("race_risk_score", "mean"),
        scenario_conflict_score_max=("scenario_conflict_score", "max"),
        scenario_conflict_score_mean=("scenario_conflict_score", "mean"),
        favorite_fragility_score_max=("favorite_fragility_score", "max"),
        favorite_fragility_score_mean=("favorite_fragility_score", "mean"),
        rank8_value_score_max=("top8_value_score", "max"),
        rank8_value_score_mean=("top8_value_score", "mean"),
        rank8_scenario_fit_max=("rank8_scenario_fit", "max"),
        rank8_win_path_count_max=("rank8_win_path_count", "max"),
        top5_top7_gap_min=("top5_top7_gap", "min"),
        top5_top7_gap_mean=("top5_top7_gap", "mean"),
        solid_anchor_race_count=("solid_anchor_flag", "sum"),
        volatile_remaining_race_count=("volatile_remaining_flag", "sum"),
    ).reset_index()
    day = day.merge(tail_agg, on="race_date", how="left")
    for c in day.columns:
        if c not in {"race_date"}:
            day[c] = pd.to_numeric(day[c], errors="coerce").fillna(0.0)
    day["tail_day_score"] = (
        normalize(day["very_high_risk_race_count"]) * 0.11
        + normalize(day["chaotic_wide_count"]) * 0.08
        + normalize(day["upset_target_count"]) * 0.06
        + normalize(day["race_risk_score_max"]) * 0.13
        + normalize(day["race_risk_score_mean"]) * 0.08
        + normalize(day["scenario_conflict_score_max"]) * 0.09
        + normalize(day["favorite_fragility_score_max"]) * 0.06
        + normalize(day["rank6_8_max_scenario_fit"]) * 0.10
        + normalize(day["rank6_8_max_win_path_count"]) * 0.07
        + normalize(day["rank8_value_score_max"]) * 0.13
        + normalize(-day["top5_top7_gap_min"]) * 0.04
        + normalize(day["volatile_remaining_race_count"]) * 0.07
        + normalize(day["low_popularity_tail_count"]) * 0.05
        + normalize(day["strong_tail_candidate_count"]) * 0.08
        - normalize(day["solid_anchor_race_count"]) * 0.05
    ).clip(0.0, 1.0)
    day["tail_bucket"] = pd.cut(
        day["tail_day_score"],
        bins=[-0.001, 0.35, 0.50, 0.65, 0.80, 1.001],
        labels=["very_low", "low", "medium", "high", "very_high"],
    ).astype(str)
    day["rank8_needed_signal"] = (
        day["rank8_value_score_max"].ge(1.05)
        | (day["rank8_scenario_fit_max"].ge(0.70) & day["rank8_win_path_count_max"].ge(4))
        | (day["very_high_risk_race_count"].ge(3) & day["strong_tail_candidate_count"].ge(4))
    )
    return day.sort_values("race_date")


def add_labels(features: pd.DataFrame, fixed_daily: pd.DataFrame, no_cap_daily: pd.DataFrame) -> pd.DataFrame:
    rows = []
    no_cap = no_cap_daily[no_cap_daily["variant"].eq("high_model_reasoning_builder_no_cap")].copy()
    no_cap["hit_day"] = boolish(no_cap["hit_day"])
    no_cap_map = no_cap.set_index("race_date")
    fixed_pivot = fixed_daily.pivot_table(index="race_date", columns="budget_points", values="hit_day", aggfunc="first")
    for _, r in features.iterrows():
        date = str(r["race_date"])
        nc = no_cap_map.loc[date] if date in no_cap_map.index else pd.Series(dtype=object)
        top5_hit = bool(fixed_pivot.loc[date, 5000]) if date in fixed_pivot.index and 5000 in fixed_pivot.columns else False
        hit_no_cap = bool(nc.get("hit_day", False))
        winner_requires_rank6_8 = bool(hit_no_cap and not top5_hit)
        row = r.to_dict()
        payout = float(nc.get("win5_payout_yen", np.nan))
        actual_roi = float(nc.get("actual_roi", np.nan))
        row.update(
            {
                "no_cap_hit_day": hit_no_cap,
                "no_cap_actual_roi": actual_roi,
                "payout_yen": payout,
                "label_roi_gt1": bool(hit_no_cap and actual_roi > 1.0),
                "label_roi_gt3": bool(hit_no_cap and actual_roi > 3.0),
                "label_payout_gt3m": bool(hit_no_cap and payout > 3_000_000),
                "label_payout_gt10m": bool(hit_no_cap and payout > 10_000_000),
                "label_rank6_8_rescue_day": winner_requires_rank6_8,
                "label_rank8_needed_day": bool(hit_no_cap and not (date in fixed_pivot.index and 7000 in fixed_pivot.columns and fixed_pivot.loc[date, 7000])),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def heuristic_budget(row: pd.Series) -> int:
    score = float(row.get("tail_day_score", 0) or 0)
    if score >= 0.82 and bool(row.get("rank8_needed_signal", False)):
        return 10000
    if score >= 0.72:
        return 5000
    if score >= 0.62:
        return 3000
    if score >= 0.52:
        return 1000
    if score >= 0.42:
        return 500
    if score >= 0.32:
        return 300
    if int(row.get("solid_anchor_race_count", 0) or 0) >= 4 and score < 0.25:
        return 0
    return 100


def choose_variable_budget(row: pd.Series, past_features: pd.DataFrame, fixed_daily: pd.DataFrame) -> tuple[int, str, float, float, float]:
    fallback = heuristic_budget(row)
    date = str(row["race_date"])
    past = past_features[past_features["race_date"].astype(str).lt(date)].copy()
    if len(past) < 25:
        return fallback, f"heuristic_no_history_tail_score={row['tail_day_score']:.3f}", np.nan, np.nan, np.nan

    score = float(row["tail_day_score"])
    similar = past[(past["tail_day_score"].sub(score).abs() <= 0.10)]
    if len(similar) < 15:
        similar = past[past["tail_bucket"].eq(row["tail_bucket"])]
    if len(similar) < 12:
        similar = past
    similar_dates = set(similar["race_date"].astype(str))
    candidates = [0, 100, 300, 500, 1000, 3000, 5000, 10000]
    best_budget = fallback
    best_utility = -1e18
    best_hit = best_roi = best_payout = np.nan
    for budget in candidates:
        if budget == 0:
            expected_hit = 0.0
            expected_return = 0.0
            expected_stake = 0.0
            expected_roi = 0.0
            utility = 0.0
        else:
            g = fixed_daily[fixed_daily["budget_points"].eq(budget) & fixed_daily["race_date"].astype(str).isin(similar_dates)]
            if len(g) < 8:
                continue
            expected_hit = float(boolish(g["hit_day"]).mean())
            expected_stake = float(pd.to_numeric(g["stake_yen"], errors="coerce").mean())
            expected_return = float(pd.to_numeric(g["return_yen"], errors="coerce").mean())
            expected_roi = expected_return / expected_stake if expected_stake else 0.0
            hit_payouts = pd.to_numeric(g.loc[boolish(g["hit_day"]), "win5_payout_yen"], errors="coerce").dropna()
            tail_return = float(hit_payouts.quantile(0.75)) if len(hit_payouts) else 0.0
            high_tail_prob = float((pd.to_numeric(g["actual_roi"], errors="coerce") > 3.0).mean())
            utility = expected_return - expected_stake * 0.72 + high_tail_prob * tail_return * 0.18
            if score >= 0.72 and budget >= 5000:
                utility += expected_stake * 0.18
            if score < 0.42 and budget >= 1000:
                utility -= expected_stake * 0.15
        if utility > best_utility:
            best_utility = utility
            best_budget = budget
            best_hit = expected_hit
            best_roi = expected_roi
            best_payout = expected_return / expected_hit if expected_hit else 0.0

    # Tail protection: do not skip/underfund days with strong rank8 or many tail candidates.
    if bool(row.get("rank8_needed_signal", False)) and score >= 0.76:
        best_budget = max(best_budget, 10000)
    elif int(row.get("strong_tail_candidate_count", 0) or 0) >= 6 and score >= 0.62:
        best_budget = max(best_budget, 5000)
    elif score >= 0.55 and best_budget == 0:
        best_budget = 300
    reason = (
        f"rolling_similar_days={len(similar)}; tail_score={score:.3f}; "
        f"tail_bucket={row['tail_bucket']}; utility={best_utility:.1f}"
    )
    return int(best_budget), reason, best_hit, best_payout, best_roi


def tail_guard_min_budget(row: pd.Series) -> tuple[int, str]:
    score = float(row.get("tail_day_score", 0) or 0)
    very_high = int(row.get("very_high_risk_race_count", 0) or 0)
    chaotic = int(row.get("chaotic_wide_count", 0) or 0)
    upset = int(row.get("upset_target_count", 0) or 0)
    rank8_signal = bool(row.get("rank8_needed_signal", False))
    rank8_value = float(row.get("rank8_value_score_max", 0) or 0)
    scenario = float(row.get("scenario_conflict_score_max", 0) or 0)
    fragility = float(row.get("favorite_fragility_score_max", 0) or 0)
    strong_tail = int(row.get("strong_tail_candidate_count", 0) or 0)
    rank8_paths = float(row.get("rank8_win_path_count_max", 0) or 0)
    volatile = int(row.get("volatile_remaining_race_count", 0) or 0)
    if (
        score >= 0.78
        and (rank8_signal or rank8_value >= 1.05)
        and (very_high >= 2 or chaotic + upset >= 4 or strong_tail >= 7)
    ):
        return 10000, "tail_guard_10000: high tail_day_score with rank8/tail evidence"
    if (
        score >= 0.75
        or very_high >= 3
        or chaotic + upset >= 5
        or (scenario >= 0.70 and fragility >= 0.45 and strong_tail >= 5)
        or (rank8_paths >= 5 and volatile >= 4)
    ):
        return 5000, "tail_guard_5000: high payout potential/rank6-8 rescue risk"
    return 0, ""


def apply_tail_guard_budget(row: pd.Series, budget: int, reason: str) -> tuple[int, str]:
    guard_budget, guard_reason = tail_guard_min_budget(row)
    if guard_budget > budget:
        return guard_budget, f"{reason}; {guard_reason}"
    return budget, reason


def build_variable_daily(features: pd.DataFrame, fixed_daily: pd.DataFrame) -> pd.DataFrame:
    rows = []
    features = features.sort_values("race_date").reset_index(drop=True)
    fixed_map = {(str(r["race_date"]), int(r["budget_points"])): r for _, r in fixed_daily.iterrows()}
    for idx, row in features.iterrows():
        budget, reason, expected_hit, expected_payout, expected_roi = choose_variable_budget(row, features.iloc[:idx], fixed_daily)
        if budget == 0:
            fixed_any = fixed_daily[fixed_daily["race_date"].astype(str).eq(str(row["race_date"]))].iloc[0]
            out = {
                "race_date": row["race_date"],
                "year": int(row["year"]),
                "selected_budget_points": 0,
                "ticket_count": 0,
                "stake_yen": 0.0,
                "hit_day": False,
                "return_yen": 0.0,
                "profit_yen": 0.0,
                "actual_roi": np.nan,
                "selected_count_pattern": "NO_BET",
                "win5_payout_yen": fixed_any.get("win5_payout_yen", np.nan),
            }
        else:
            src = fixed_map[(str(row["race_date"]), budget)]
            out = {
                "race_date": row["race_date"],
                "year": int(row["year"]),
                "selected_budget_points": budget,
                "ticket_count": int(src["ticket_count"]),
                "stake_yen": float(src["stake_yen"]),
                "hit_day": bool(src["hit_day"]),
                "return_yen": float(src["return_yen"]),
                "profit_yen": float(src["profit_yen"]),
                "actual_roi": float(src["actual_roi"]),
                "selected_count_pattern": src["selected_count_pattern"],
                "win5_payout_yen": float(src.get("win5_payout_yen", np.nan)),
            }
        out.update(row.to_dict())
        out.update(
            {
                "budget_decision_reason": reason,
                "expected_hit_probability": expected_hit,
                "expected_payout": expected_payout,
                "expected_roi": expected_roi,
                "buy_flag": budget > 0,
                "no_bet_reason": "" if budget > 0 else reason,
            }
        )
        rows.append(out)
    return pd.DataFrame(rows)


def build_variable_daily_tail_guard(features: pd.DataFrame, fixed_daily: pd.DataFrame) -> pd.DataFrame:
    rows = []
    features = features.sort_values("race_date").reset_index(drop=True)
    fixed_map = {(str(r["race_date"]), int(r["budget_points"])): r for _, r in fixed_daily.iterrows()}
    for idx, row in features.iterrows():
        budget, reason, expected_hit, expected_payout, expected_roi = choose_variable_budget(row, features.iloc[:idx], fixed_daily)
        budget, reason = apply_tail_guard_budget(row, budget, reason)
        if budget == 0:
            fixed_any = fixed_daily[fixed_daily["race_date"].astype(str).eq(str(row["race_date"]))].iloc[0]
            out = {
                "race_date": row["race_date"],
                "year": int(row["year"]),
                "selected_budget_points": 0,
                "ticket_count": 0,
                "stake_yen": 0.0,
                "hit_day": False,
                "return_yen": 0.0,
                "profit_yen": 0.0,
                "actual_roi": np.nan,
                "selected_count_pattern": "NO_BET",
                "win5_payout_yen": fixed_any.get("win5_payout_yen", np.nan),
            }
        else:
            src = fixed_map[(str(row["race_date"]), budget)]
            out = {
                "race_date": row["race_date"],
                "year": int(row["year"]),
                "selected_budget_points": budget,
                "ticket_count": int(src["ticket_count"]),
                "stake_yen": float(src["stake_yen"]),
                "hit_day": bool(src["hit_day"]),
                "return_yen": float(src["return_yen"]),
                "profit_yen": float(src["profit_yen"]),
                "actual_roi": float(src["actual_roi"]),
                "selected_count_pattern": src["selected_count_pattern"],
                "win5_payout_yen": float(src.get("win5_payout_yen", np.nan)),
            }
        out.update(row.to_dict())
        out.update(
            {
                "budget_decision_reason": reason,
                "expected_hit_probability": expected_hit,
                "expected_payout": expected_payout,
                "expected_roi": expected_roi,
                "buy_flag": budget > 0,
                "no_bet_reason": "" if budget > 0 else reason,
            }
        )
        rows.append(out)
    return pd.DataFrame(rows)


def build_dp_budget_daily(features: pd.DataFrame, runners: pd.DataFrame, builder: pd.DataFrame, fixed_daily: pd.DataFrame) -> pd.DataFrame:
    max_counts = no_cap_max_counts(builder)
    r = runners.merge(max_counts, on=["race_date", "race_id"], how="left")
    r["no_cap_count"] = pd.to_numeric(r["no_cap_count"], errors="coerce").fillna(8).astype(int)
    fixed_first = fixed_daily.drop_duplicates("race_date").set_index("race_date")
    fixed_map = {(str(r["race_date"]), int(r["budget_points"])): r for _, r in fixed_daily.iterrows()}
    rows = []
    features = features.sort_values("race_date").reset_index(drop=True)
    for idx, row in features.iterrows():
        budget, reason, expected_hit, expected_payout, expected_roi = choose_variable_budget(row, features.iloc[:idx], fixed_daily)
        budget, reason = apply_tail_guard_budget(row, budget, reason)
        date = str(row["race_date"])
        g_day = r[r["race_date"].astype(str).eq(date)].copy()
        if budget == 0 or g_day["race_id"].astype(str).nunique() != 5:
            payout = float(fixed_first.loc[date].get("win5_payout_yen", np.nan)) if date in fixed_first.index else np.nan
            out = {
                "race_date": row["race_date"],
                "year": int(row["year"]),
                "selected_budget_points": 0,
                "ticket_count": 0,
                "stake_yen": 0.0,
                "hit_day": False,
                "return_yen": 0.0,
                "profit_yen": 0.0,
                "actual_roi": np.nan,
                "selected_count_pattern": "NO_BET",
                "win5_payout_yen": payout,
            }
        else:
            fixed_src = fixed_map[(date, int(budget))]
            fixed_counts = [int(x) for x in str(fixed_src["selected_count_pattern"]).split("|") if str(x).strip()]
            counts, reasons = allocate_day_many_dp(g_day, [int(budget)])[int(budget)]
            race_ids = sorted(g_day["race_id"].astype(str).unique())
            unsafe_reallocation = False
            for pos, rid in enumerate(race_ids):
                fixed_count = fixed_counts[pos] if pos < len(fixed_counts) else 1
                dp_count = int(counts.get(rid, 1))
                rg = g_day[g_day["race_id"].astype(str).eq(rid)]
                rank8 = rg[pd.to_numeric(rg["high_model_rank"], errors="coerce").eq(8)]
                rank8_fit = float(pd.to_numeric(rank8.get("scenario_fit_score"), errors="coerce").max()) if not rank8.empty else 0.0
                rank8_paths = float(pd.to_numeric(rank8.get("win_path_count"), errors="coerce").max()) if not rank8.empty else 0.0
                race_risk = float(pd.to_numeric(rg.get("race_risk_score"), errors="coerce").max())
                conflict = float(pd.to_numeric(rg.get("scenario_conflict_score"), errors="coerce").max())
                strong_rank8_or_risk = (
                    fixed_count >= 6
                    and (rank8_fit >= 0.70 or rank8_paths >= 4 or race_risk >= 2.0 or conflict >= 0.70)
                )
                if dp_count < fixed_count and strong_rank8_or_risk:
                    unsafe_reallocation = True
                    break
            if unsafe_reallocation:
                out = {
                    "race_date": row["race_date"],
                    "year": int(row["year"]),
                    "selected_budget_points": budget,
                    "ticket_count": int(fixed_src["ticket_count"]),
                    "stake_yen": float(fixed_src["stake_yen"]),
                    "hit_day": bool(fixed_src["hit_day"]),
                    "return_yen": float(fixed_src["return_yen"]),
                    "profit_yen": float(fixed_src["profit_yen"]),
                    "actual_roi": float(fixed_src["actual_roi"]),
                    "selected_count_pattern": fixed_src["selected_count_pattern"],
                    "win5_payout_yen": float(fixed_src.get("win5_payout_yen", np.nan)),
                    "allocation_detail": "fallback_tail_prune: dp would thin protected high-risk/rank8 race",
                }
                out.update(row.to_dict())
                out.update(
                    {
                        "budget_decision_reason": f"{reason}; allocator=dp_v2_safe_fallback",
                        "expected_hit_probability": expected_hit,
                        "expected_payout": expected_payout,
                        "expected_roi": expected_roi,
                        "buy_flag": budget > 0,
                        "no_bet_reason": "",
                    }
                )
                rows.append(out)
                continue
            ticket_count = product(list(counts.values()))
            hit_day = True
            pattern = []
            allocation_reasons = []
            for rid in race_ids:
                count = int(counts.get(rid, 1))
                rg = g_day[g_day["race_id"].astype(str).eq(rid)]
                winner = rg[boolish(rg["is_winner"])]
                winner_rank = int(winner["high_model_rank"].iloc[0]) if len(winner) else 999
                hit_day = hit_day and winner_rank <= count
                pattern.append(str(count))
                allocation_reasons.append(f"{rid}:{reasons.get(rid, '')}")
            payout = float(fixed_first.loc[date].get("win5_payout_yen", np.nan)) if date in fixed_first.index else np.nan
            stake = ticket_count * 100.0
            ret = payout if hit_day else 0.0
            out = {
                "race_date": row["race_date"],
                "year": int(row["year"]),
                "selected_budget_points": budget,
                "ticket_count": ticket_count,
                "stake_yen": stake,
                "hit_day": hit_day,
                "return_yen": ret,
                "profit_yen": ret - stake,
                "actual_roi": ret / stake if stake else np.nan,
                "selected_count_pattern": "|".join(pattern),
                "win5_payout_yen": payout,
                "allocation_detail": " / ".join(allocation_reasons),
            }
        out.update(row.to_dict())
        out.update(
            {
                "budget_decision_reason": f"{reason}; allocator=dp_v2",
                "expected_hit_probability": expected_hit,
                "expected_payout": expected_payout,
                "expected_roi": expected_roi,
                "buy_flag": budget > 0,
                "no_bet_reason": "" if budget > 0 else reason,
            }
        )
        rows.append(out)
    return pd.DataFrame(rows)


def summarize_policy(day: pd.DataFrame, variant: str, high_dates: set[str]) -> dict[str, object]:
    bought = day[pd.to_numeric(day["stake_yen"], errors="coerce").gt(0)].copy()
    stake = float(pd.to_numeric(day["stake_yen"], errors="coerce").sum())
    ret = float(pd.to_numeric(day["return_yen"], errors="coerce").sum())
    hit = boolish(day["hit_day"])
    hit_dates = set(day.loc[hit, "race_date"].astype(str))
    skipped_high = len(high_dates - hit_dates)
    return {
        "variant": variant,
        "win5_days": int(len(day)),
        "buy_days": int(len(bought)),
        "hit_days": int(hit.sum()),
        "hit_day_rate": float(hit.mean()) if len(day) else np.nan,
        "hit_day_rate_bought": float(boolish(bought["hit_day"]).mean()) if len(bought) else np.nan,
        "avg_ticket_count": float(pd.to_numeric(bought["ticket_count"], errors="coerce").mean()) if len(bought) else 0.0,
        "total_stake_yen": stake,
        "total_return_yen": ret,
        "net_profit_yen": ret - stake,
        "roi": ret / stake if stake else np.nan,
        "roi_percent": 100.0 * ret / stake if stake else np.nan,
        "roi_ex_top1_payout_percent": 100.0 * roi_excluding_top_payouts(day, 1),
        "roi_ex_top3_payout_percent": 100.0 * roi_excluding_top_payouts(day, 3),
        "roi_ex_top5_payout_percent": 100.0 * roi_excluding_top_payouts(day, 5),
        "kept_high_payout_hit_days": len(high_dates & hit_dates),
        "skipped_high_payout_hit_days": skipped_high,
        "max_drawdown_yen": max_drawdown(day.sort_values("race_date")["profit_yen"]),
        "longest_losing_streak": longest_losing_streak(day),
    }


def build_comparison(
    fixed_daily: pd.DataFrame,
    variable_daily: pd.DataFrame,
    no_cap_daily: pd.DataFrame,
    tail_guard_daily: pd.DataFrame | None = None,
    allocator_v2_daily: pd.DataFrame | None = None,
) -> pd.DataFrame:
    high_dates = set(
        no_cap_daily[
            no_cap_daily["variant"].eq("high_model_reasoning_builder_no_cap")
            & boolish(no_cap_daily["hit_day"])
            & pd.to_numeric(no_cap_daily["actual_roi"], errors="coerce").gt(1.0)
        ]["race_date"].astype(str)
    )
    rows = []
    for budget, g in fixed_daily.groupby("budget_points", sort=True):
        d = g.rename(columns={"budget_points": "selected_budget_points"}).copy()
        rows.append(summarize_policy(d, f"fixed_{int(budget)}", high_dates))
    nc = no_cap_daily[no_cap_daily["variant"].eq("high_model_reasoning_builder_no_cap")].copy()
    nc = nc.rename(columns={"return_yen_all": "return_yen", "profit_yen_all": "profit_yen", "ticket_count": "ticket_count"})
    rows.append(summarize_policy(nc, "reasoning_builder_no_cap", high_dates))
    tail = nc.copy()
    tail["stake_yen"] = np.where(boolish(tail["tail_protected_buy_flag"]), tail["stake_yen"], 0.0)
    tail["return_yen"] = np.where(boolish(tail["tail_protected_buy_flag"]), tail["return_yen"], 0.0)
    tail["profit_yen"] = np.where(boolish(tail["tail_protected_buy_flag"]), tail["profit_yen"], 0.0)
    tail["hit_day"] = boolish(tail["hit_day"]) & boolish(tail["tail_protected_buy_flag"])
    rows.append(summarize_policy(tail, "no_cap_tail_protected_buy_filter", high_dates))
    rows.append(summarize_policy(variable_daily, "variable_budget_tail_score", high_dates))
    if tail_guard_daily is not None:
        rows.append(summarize_policy(tail_guard_daily, "improved_variable_budget_tail_guard", high_dates))
    if allocator_v2_daily is not None:
        rows.append(summarize_policy(allocator_v2_daily, "improved_variable_budget_allocator_v2", high_dates))
    return pd.DataFrame(rows)


def summarize_period(day: pd.DataFrame, period: str) -> pd.DataFrame:
    d = day.copy()
    d["race_date_dt"] = pd.to_datetime(d["race_date"])
    d["period"] = d["race_date_dt"].dt.to_period(period).astype(str)
    rows = []
    for key, g in d.groupby("period", sort=True):
        stake = float(pd.to_numeric(g["stake_yen"], errors="coerce").fillna(0.0).sum())
        ret = float(pd.to_numeric(g["return_yen"], errors="coerce").fillna(0.0).sum())
        rows.append(
            {
                "period": key,
                "days": int(len(g)),
                "hit_days": int(boolish(g["hit_day"]).sum()),
                "total_stake_yen": stake,
                "total_return_yen": ret,
                "net_profit_yen": ret - stake,
                "roi_percent": 100.0 * ret / stake if stake else np.nan,
            }
        )
    return pd.DataFrame(rows)


def analyze_tail_scores(features: pd.DataFrame) -> pd.DataFrame:
    rows = []
    labels = [
        "no_cap_hit_day",
        "label_roi_gt1",
        "label_roi_gt3",
        "label_payout_gt3m",
        "label_payout_gt10m",
        "label_rank6_8_rescue_day",
        "label_rank8_needed_day",
    ]
    for bucket, g in features.groupby("tail_bucket", sort=False):
        row = {"tail_bucket": bucket, "days": int(len(g)), "avg_tail_day_score": float(g["tail_day_score"].mean())}
        for label in labels:
            row[f"{label}_rate"] = float(boolish(g[label]).mean()) if label in g.columns else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def high_payout_capture(variable_daily: pd.DataFrame, no_cap_daily: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    no_cap = no_cap_daily[no_cap_daily["variant"].eq("high_model_reasoning_builder_no_cap")].copy()
    high = no_cap[boolish(no_cap["hit_day"]) & pd.to_numeric(no_cap["actual_roi"], errors="coerce").gt(1.0)][
        ["race_date", "win5_payout_yen", "actual_roi", "ticket_count"]
    ].rename(columns={"actual_roi": "no_cap_actual_roi", "ticket_count": "no_cap_ticket_count"})
    out = high.merge(variable_daily, on="race_date", how="left", suffixes=("_no_cap", ""))
    out["kept_by_variable"] = boolish(out["hit_day"])
    skipped = out[~out["kept_by_variable"]].copy()
    return out, skipped


def build_missed_high_payout_diagnosis(
    variable_daily: pd.DataFrame,
    fixed_race_detail: pd.DataFrame,
    runners: pd.DataFrame,
    no_cap_daily: pd.DataFrame,
) -> pd.DataFrame:
    no_cap = no_cap_daily[no_cap_daily["variant"].eq("high_model_reasoning_builder_no_cap")].copy()
    high = no_cap[
        boolish(no_cap["hit_day"])
        & pd.to_numeric(no_cap["actual_roi"], errors="coerce").gt(1.0)
    ][["race_date", "win5_payout_yen", "actual_roi"]].drop_duplicates()
    var = variable_daily.merge(high, on="race_date", how="inner", suffixes=("", "_no_cap"))
    var["hit_day"] = boolish(var["hit_day"])
    missed_dates = set(var.loc[~var["hit_day"], "race_date"].astype(str)) | DIAGNOSIS_DATES
    rows = []
    fixed_race_detail["race_date"] = fixed_race_detail["race_date"].astype(str)
    runners["race_date"] = runners["race_date"].astype(str)
    for date in sorted(missed_dates):
        day = variable_daily[variable_daily["race_date"].astype(str).eq(date)]
        if day.empty:
            continue
        d = day.iloc[0]
        budget = int(d.get("selected_budget_points", 0) or 0)
        race_rows = fixed_race_detail[
            fixed_race_detail["race_date"].eq(date)
            & pd.to_numeric(fixed_race_detail["budget_points"], errors="coerce").eq(budget)
        ]
        for _, rr in race_rows.iterrows():
            rid = str(rr["race_id"])
            rg = runners[runners["race_date"].eq(date) & runners["race_id"].astype(str).eq(rid)]
            winner = rg[boolish(rg["is_winner"])]
            w = winner.iloc[0] if len(winner) else pd.Series(dtype=object)
            selected_count = int(rr.get("selected_count", 0) or 0)
            winner_rank = int(w.get("high_model_rank", rr.get("winner_rank", 999)) or 999)
            rows.append(
                {
                    "race_date": date,
                    "selected_budget_points": budget,
                    "selected_count_pattern": d.get("selected_count_pattern", ""),
                    "ticket_count": int(d.get("ticket_count", 0) or 0),
                    "win5_payout_yen": float(d.get("win5_payout_yen", np.nan)),
                    "day_hit": bool(d.get("hit_day", False)),
                    "race_id": rid,
                    "race_name": rr.get("race_name", w.get("race_name", "")),
                    "selected_count": selected_count,
                    "race_hit": bool(rr.get("race_hit", False)),
                    "winner_name": w.get("horse_name", ""),
                    "winner_rank_by_race": winner_rank,
                    "dropped_winner": winner_rank > selected_count,
                    "winner_high_model_rank": winner_rank,
                    "reasoning_score": float(w.get("reasoning_score", np.nan)),
                    "scenario_fit_score": float(w.get("scenario_fit_score", np.nan)),
                    "win_path_count": float(w.get("win_path_count", np.nan)),
                    "fragility_score": float(w.get("fragility_score", np.nan)),
                    "rank8_value_score": float(d.get("rank8_value_score_max", np.nan)),
                    "race_risk_score": float(rr.get("race_risk_score", np.nan)),
                    "scenario_conflict_score": float(rr.get("scenario_conflict_score", np.nan)),
                    "favorite_fragility_score": float(rr.get("favorite_fragility_score", np.nan)),
                    "allocation_reason": rr.get("allocation_reason", ""),
                    "why_allocator_not_thick": rr.get("allocation_reason", ""),
                    "budget_decision_reason": d.get("budget_decision_reason", ""),
                }
            )
    return pd.DataFrame(rows)


def render_report(
    summary: pd.DataFrame,
    tail_analysis: pd.DataFrame,
    high_capture: pd.DataFrame,
    skipped: pd.DataFrame,
    yearly: pd.DataFrame,
    monthly: pd.DataFrame,
    diagnosis: pd.DataFrame,
) -> str:
    return "\n".join(
        [
            "# Variable Budget High Model Compression",
            "",
            "## Method",
            "",
            "- Build a daily `tail_day_score` from race risk, scenario conflict, favorite fragility, rank6-8 reasoning evidence, rank8 value, solid anchors, and remaining long-tail candidates.",
            "- Choose among no_bet, 100, 300, 500, 1000, 3000, 5000, 10000 points using rolling similar-day ROI plus tail protection.",
            "- Race-level candidate allocation is inherited from the budget-specific tail-prune allocator.",
            "- Winner and payout are used only for labels/evaluation, not for same-day budget selection.",
            "",
            "## Budget Policy Summary",
            "",
            summary.to_markdown(index=False),
            "",
            "## Variable Budget Tail Score: Top Payout Dependence",
            "",
            summary[summary["variant"].eq("variable_budget_tail_score")][[
                "variant",
                "roi_percent",
                "roi_ex_top1_payout_percent",
                "roi_ex_top3_payout_percent",
                "roi_ex_top5_payout_percent",
                "max_drawdown_yen",
                "longest_losing_streak",
            ]].to_markdown(index=False),
            "",
            "## Variable Budget Yearly ROI",
            "",
            yearly.to_markdown(index=False),
            "",
            "## Variable Budget Monthly ROI",
            "",
            monthly.to_markdown(index=False),
            "",
            "## Tail Day Score Analysis",
            "",
            tail_analysis.to_markdown(index=False),
            "",
            "## High Payout Capture",
            "",
            high_capture[[
                "race_date",
                "selected_budget_points",
                "ticket_count",
                "selected_count_pattern",
                "win5_payout_yen_no_cap",
                "no_cap_actual_roi",
                "kept_by_variable",
                "tail_day_score",
                "budget_decision_reason",
            ]].head(80).to_markdown(index=False),
            "",
            "## Skipped High Payout Hits",
            "",
            skipped[[
                "race_date",
                "selected_budget_points",
                "ticket_count",
                "win5_payout_yen_no_cap",
                "no_cap_actual_roi",
                "tail_day_score",
                "tail_bucket",
                "budget_decision_reason",
            ]].to_markdown(index=False) if not skipped.empty else "None.",
            "",
            "## Missed High Payout Diagnosis",
            "",
            diagnosis[[
                "race_date",
                "race_id",
                "race_name",
                "winner_name",
                "selected_budget_points",
                "selected_count",
                "winner_high_model_rank",
                "dropped_winner",
                "reasoning_score",
                "scenario_fit_score",
                "win_path_count",
                "fragility_score",
                "rank8_value_score",
                "allocation_reason",
            ]].head(120).to_markdown(index=False) if not diagnosis.empty else "None.",
            "",
            "## Initial Judgment",
            "",
            "- Fixed 300 remains sample-fragile despite strong ROI.",
            "- Variable budget should be judged by top-payout sensitivity, high-payout preservation, and drawdown, not hit rate alone.",
            "- `improved_variable_budget_tail_guard` raises minimum budget on high tail-risk days.",
            "- `improved_variable_budget_allocator_v2` also changes race allocation to a DP optimizer so the same daily budget is spent on races with better rank6-8 value.",
        ]
    ) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Variable daily budget selector for high_model WIN5 compression.")
    parser.add_argument("--budget-daily", default=str(BUDGET_DAILY_DEFAULT))
    parser.add_argument("--builder-detail", default=str(BUILDER_DEFAULT))
    parser.add_argument("--ranked-runners", default=str(RUNNERS_DEFAULT))
    parser.add_argument("--buy-filter-daily", default=str(BUY_FILTER_DEFAULT))
    parser.add_argument("--race-detail", default=str(RACE_DETAIL_DEFAULT))
    parser.add_argument("--output-dir", default=str(OUT))
    args = parser.parse_args(argv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fixed_daily = pd.read_csv(args.budget_daily, low_memory=False)
    fixed_daily["hit_day"] = boolish(fixed_daily["hit_day"])
    builder = pd.read_csv(args.builder_detail, dtype={"race_id": str}, low_memory=False)
    runners = pd.read_csv(args.ranked_runners, dtype={"race_id": str, "horse_id": str}, low_memory=False)
    no_cap_daily = pd.read_csv(args.buy_filter_daily, low_memory=False)
    race_detail = pd.read_csv(args.race_detail, dtype={"race_id": str}, low_memory=False)

    features = build_tail_day_features(builder, runners)
    features = add_labels(features, fixed_daily, no_cap_daily)
    variable_daily = build_variable_daily(features, fixed_daily)
    tail_guard_daily = build_variable_daily_tail_guard(features, fixed_daily)
    allocator_v2_daily = build_dp_budget_daily(features, runners, builder, fixed_daily)
    summary = build_comparison(fixed_daily, variable_daily, no_cap_daily, tail_guard_daily, allocator_v2_daily)
    tail_analysis = analyze_tail_scores(features)
    high_capture, skipped = high_payout_capture(variable_daily, no_cap_daily)
    yearly = summarize_period(variable_daily, "Y")
    monthly = summarize_period(variable_daily, "M")
    curve = equity_curve(variable_daily, "variable_budget_tail_score")
    diagnosis = build_missed_high_payout_diagnosis(variable_daily, race_detail, runners, no_cap_daily)

    summary.to_csv(out_dir / "high_model_variable_budget_policy_summary.csv", index=False)
    variable_daily.to_csv(out_dir / "high_model_variable_budget_daily_decision.csv", index=False)
    tail_guard_daily.to_csv(out_dir / "high_model_improved_variable_budget_tail_guard_daily.csv", index=False)
    allocator_v2_daily.to_csv(out_dir / "high_model_improved_variable_budget_allocator_v2_daily.csv", index=False)
    features.to_csv(out_dir / "high_model_tail_day_score_analysis.csv", index=False)
    high_capture.to_csv(out_dir / "high_model_variable_budget_high_payout_capture_analysis.csv", index=False)
    skipped.to_csv(out_dir / "high_model_variable_budget_skipped_high_payout_analysis.csv", index=False)
    yearly.to_csv(out_dir / "high_model_variable_budget_yearly_roi.csv", index=False)
    monthly.to_csv(out_dir / "high_model_variable_budget_monthly_roi.csv", index=False)
    curve.to_csv(out_dir / "high_model_variable_budget_equity_curve.csv", index=False)
    diagnosis.to_csv(out_dir / "high_model_variable_budget_missed_high_payout_diagnosis.csv", index=False)
    summary.to_csv(out_dir / "budget_policy_summary.csv", index=False)
    variable_daily.to_csv(out_dir / "daily_budget_decision.csv", index=False)
    features.to_csv(out_dir / "tail_day_score_analysis.csv", index=False)
    high_capture.to_csv(out_dir / "high_payout_capture_analysis.csv", index=False)
    skipped.to_csv(out_dir / "skipped_high_payout_analysis.csv", index=False)
    (out_dir / "high_model_variable_budget_policy.md").write_text(
        render_report(summary, tail_analysis, high_capture, skipped, yearly, monthly, diagnosis),
        encoding="utf-8",
    )
    print(out_dir / "high_model_variable_budget_policy.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
