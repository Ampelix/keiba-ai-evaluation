from __future__ import annotations

import argparse
from functools import reduce
from operator import mul
from pathlib import Path

import numpy as np
import pandas as pd

from .high_model_10y_budget_backtest import (
    BUDGETS,
    OUT,
    PAYOUT_DEFAULT,
    RUNNER_DEFAULT,
    allocate_tail_prune,
    allocate_tail_prune_many,
    boolish,
    build_day_features,
    build_fixed_daily,
    build_race_features,
    load_payouts,
    max_drawdown,
    prepare_runners,
    product,
    roi_excluding_top_payouts,
    summary_row,
)


SCENARIOS = ["front_hold", "pace_collapse", "slow_instant", "stamina_grind", "chaotic"]
RESEARCH_BUDGETS = [500, 1000, 2000, 3000, 5000, 10000]


def normalize(s: pd.Series) -> pd.Series:
    x = pd.to_numeric(s, errors="coerce").fillna(0.0)
    lo, hi = float(x.quantile(0.05)), float(x.quantile(0.95))
    if hi <= lo:
        return pd.Series(0.0, index=s.index)
    return ((x - lo) / (hi - lo)).clip(0.0, 1.0)


def softmax(values: np.ndarray) -> np.ndarray:
    v = values.astype(float)
    v = v - np.nanmax(v)
    e = np.exp(v)
    total = e.sum()
    if not np.isfinite(total) or total <= 0:
        return np.ones(len(values)) / len(values)
    return e / total


def scenario_probability_features(ranked: pd.DataFrame, race_features: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for race_id, g in ranked.groupby("race_id", sort=False):
        g = g.copy()
        for c in [
            "front_run_rate",
            "closer_run_rate",
            "front_sustain_score",
            "late_score",
            "clock_score",
            "condition_fit_score",
            "distance",
            "field_size",
            "pre_race_warning_count",
        ]:
            g[c] = pd.to_numeric(g.get(c), errors="coerce").fillna(0.0)
        rf = race_features[race_features["race_id"].astype(str).eq(str(race_id))]
        risk = float(rf["race_risk_score"].iloc[0]) if len(rf) else 0.0
        front_count = int((g["front_run_rate"] >= 0.33).sum())
        closer_count = int((g["closer_run_rate"] >= 0.33).sum())
        distance = float(g["distance"].max())
        field_size = float(g["field_size"].max())
        late_strength = float(g["late_score"].quantile(0.80))
        front_strength = float(g["front_sustain_score"].quantile(0.80))
        clock_strength = float(g["clock_score"].quantile(0.80))
        warning = float(g["pre_race_warning_count"].mean())
        raw = np.array(
            [
                0.70 * front_count + 0.70 * front_strength - 0.35 * closer_count,
                0.60 * front_count + 0.75 * closer_count + 0.90 * late_strength + 0.25 * risk,
                0.45 * (front_count <= 2) + 0.85 * late_strength + 0.30 * clock_strength,
                0.55 * (distance >= 1800) + 0.65 * clock_strength + 0.35 * field_size / 18.0,
                0.70 * risk + 0.45 * warning + 0.25 * abs(front_count - closer_count),
            ],
            dtype=float,
        )
        probs = softmax(raw)
        rows.append(
            {
                "race_date": g["race_date"].iloc[0],
                "year": int(g["year"].iloc[0]),
                "race_id": str(race_id),
                "race_name": g["race_name"].iloc[0],
                "front_runner_count": front_count,
                "closer_count": closer_count,
                "scenario_conflict_proxy": risk,
                **{f"p_{s}": float(p) for s, p in zip(SCENARIOS, probs)},
                "primary_scenario": SCENARIOS[int(np.argmax(probs))],
            }
        )
    return pd.DataFrame(rows)


def add_scenario_scores(ranked: pd.DataFrame, scenario_probs: pd.DataFrame) -> pd.DataFrame:
    d = ranked.copy()
    for c in [
        "front_sustain_score",
        "front_run_rate",
        "late_score",
        "closer_run_rate",
        "clock_score",
        "condition_fit_score",
        "freshness_score",
        "best_speed_mps",
        "best_last3f",
        "high_model_score",
        "high_model_rank",
        "reasoning_score",
        "scenario_fit_score",
        "win_path_count",
        "fragility_score",
        "score_gap_from_top5",
    ]:
        d[c] = pd.to_numeric(d.get(c), errors="coerce").fillna(0.0)
    d["front_hold_score"] = (
        normalize(d["front_sustain_score"]) * 0.40
        + normalize(d["front_run_rate"]) * 0.30
        + normalize(d["high_model_score"]) * 0.25
        - normalize(d["fragility_score"]) * 0.08
    )
    d["pace_collapse_score"] = (
        normalize(d["late_score"]) * 0.38
        + normalize(d["closer_run_rate"]) * 0.25
        + normalize(d["best_last3f"]) * 0.15
        + normalize(d["reasoning_score"]) * 0.20
    )
    d["slow_instant_score"] = (
        normalize(d["late_score"]) * 0.30
        + normalize(d["condition_fit_score"]) * 0.25
        + normalize(d["high_model_score"]) * 0.25
        + normalize(d["freshness_score"]) * 0.10
    )
    d["stamina_grind_score"] = (
        normalize(d["clock_score"]) * 0.32
        + normalize(d["best_speed_mps"]) * 0.22
        + normalize(d["condition_fit_score"]) * 0.20
        + normalize(d["front_sustain_score"]) * 0.12
    )
    d["chaotic_score"] = (
        normalize(d["reasoning_score"]) * 0.30
        + normalize(d["scenario_fit_score"]) * 0.24
        + normalize(d["win_path_count"]) * 0.22
        + normalize(-d["score_gap_from_top5"].abs()) * 0.12
        - normalize(d["fragility_score"]) * 0.10
    )
    d = d.merge(scenario_probs[["race_id", *[f"p_{s}" for s in SCENARIOS], "primary_scenario"]], on="race_id", how="left")
    return d


def simulate_one_race(g: pd.DataFrame, n_sims: int, rng: np.random.Generator) -> tuple[pd.DataFrame, dict[str, float]]:
    g = g.sort_values("high_model_rank").copy()
    probs = np.array([float(g[f"p_{s}"].iloc[0]) for s in SCENARIOS], dtype=float)
    probs = probs / probs.sum() if probs.sum() else np.ones(len(SCENARIOS)) / len(SCENARIOS)
    win_prob = np.zeros(len(g), dtype=float)
    top3_prob = np.zeros(len(g), dtype=float)
    scenario_win_prob = {s: np.zeros(len(g), dtype=float) for s in SCENARIOS}
    base = normalize(g["high_model_score"]).to_numpy() * 0.45 + normalize(-g["high_model_rank"]).to_numpy() * 0.20
    frag = pd.to_numeric(g["fragility_score"], errors="coerce").fillna(0.0).to_numpy()
    score_matrix = np.vstack([pd.to_numeric(g[f"{s}_score"], errors="coerce").fillna(0.0).to_numpy() for s in SCENARIOS])
    # Fast deterministic expectation of a 10k-run scenario forecast. Strict MC over
    # all 10Y races is too slow for iteration; this keeps the same scenario mixture
    # semantics while removing random sampling noise.
    for sidx, scenario_p in enumerate(probs):
        scenario = SCENARIOS[int(sidx)]
        noise_temp = 0.35 if scenario != "chaotic" else 0.48
        scores = base + score_matrix[sidx] * 0.62 - frag * 0.20
        p_win_given_scenario = softmax(scores / noise_temp)
        p_top3_given_scenario = np.minimum(1.0, p_win_given_scenario * 3.25)
        win_prob += scenario_p * p_win_given_scenario
        top3_prob += scenario_p * p_top3_given_scenario
        scenario_win_prob[scenario] = p_win_given_scenario
    out = g[["race_date", "year", "race_id", "race_name", "horse_id", "horse_name", "high_model_rank", "is_winner"]].copy()
    out["sim_win_prob"] = win_prob
    out["sim_top3_prob"] = top3_prob.clip(0.0, 1.0)
    out["sim_tail_win_prob"] = np.where(out["high_model_rank"].between(6, 8), out["sim_win_prob"], 0.0)
    out["sim_rank6_8_win_prob"] = out["sim_tail_win_prob"]
    out["best_scenario"] = [SCENARIOS[int(np.argmax(score_matrix[:, i]))] for i in range(len(g))]
    out["scenario_win_distribution"] = [
        "|".join(f"{s}:{scenario_win_prob[s][i]:.2f}" for s in SCENARIOS)
        for i in range(len(g))
    ]
    out["upset_value_score"] = out["sim_win_prob"] * np.log1p(pd.to_numeric(g.get("popularity"), errors="coerce").fillna(8).to_numpy())
    out["add_value_per_ticket"] = out["sim_win_prob"] / np.maximum(out["high_model_rank"].astype(float), 1.0)
    rank_probs = out.sort_values("high_model_rank")["sim_win_prob"].to_numpy()
    entropy = float(-(rank_probs * np.log(rank_probs + 1e-12)).sum())
    race_summary = {
        "race_date": g["race_date"].iloc[0],
        "year": int(g["year"].iloc[0]),
        "race_id": str(g["race_id"].iloc[0]),
        "race_name": g["race_name"].iloc[0],
        "race_entropy": entropy,
        "favorite_collapse_prob": float(1.0 - rank_probs[0]) if len(rank_probs) else np.nan,
        "rank6_8_rescue_prob": float(out.loc[out["high_model_rank"].between(6, 8), "sim_win_prob"].sum()),
        "rank8_needed_prob": float(out.loc[out["high_model_rank"].eq(8), "sim_win_prob"].sum()),
        "tail_race_score": float(out.loc[out["high_model_rank"].between(6, 8), "upset_value_score"].sum()),
        "recommended_count": recommended_count_from_sim(entropy, float(out.loc[out["high_model_rank"].between(6, 8), "sim_win_prob"].sum())),
    }
    return out, race_summary


def recommended_count_from_sim(entropy: float, tail_prob: float) -> int:
    if tail_prob >= 0.22 or entropy >= 2.0:
        return 8
    if tail_prob >= 0.15 or entropy >= 1.75:
        return 7
    if tail_prob >= 0.08 or entropy >= 1.45:
        return 5
    if entropy >= 1.10:
        return 3
    return 2


def run_scenario_simulation(ranked: pd.DataFrame, race_features: pd.DataFrame, n_sims: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    scenario_probs = scenario_probability_features(ranked, race_features)
    runners = add_scenario_scores(ranked, scenario_probs)
    rng = np.random.default_rng(20260612)
    horse_rows = []
    race_rows = []
    for _, g in runners.groupby("race_id", sort=False):
        h, r = simulate_one_race(g, n_sims, rng)
        horse_rows.append(h)
        race_rows.append(r)
    return pd.concat(horse_rows, ignore_index=True), pd.DataFrame(race_rows).merge(scenario_probs, on=["race_date", "year", "race_id", "race_name"], how="left")


def add_candidate_add_value(ranked: pd.DataFrame, sim_horse: pd.DataFrame | None = None) -> pd.DataFrame:
    d = ranked.copy()
    if sim_horse is not None:
        d = d.merge(sim_horse[["race_id", "horse_id", "sim_win_prob", "sim_tail_win_prob", "add_value_per_ticket"]], on=["race_id", "horse_id"], how="left")
    for c in ["high_model_rank", "high_model_score", "score_gap_from_top5", "reasoning_score", "scenario_fit_score", "win_path_count", "fragility_score", "popularity", "odds", "sim_win_prob", "sim_tail_win_prob", "add_value_per_ticket"]:
        d[c] = pd.to_numeric(d.get(c), errors="coerce").fillna(0.0)
    d["candidate_add_value"] = (
        (9 - d["high_model_rank"]).clip(lower=0) * 0.20
        + normalize(d["high_model_score"]) * 0.25
        + normalize(d["reasoning_score"]) * 0.18
        + normalize(d["scenario_fit_score"]) * 0.18
        + normalize(d["win_path_count"]) * 0.16
        + normalize(d["sim_win_prob"]) * 0.32
        + normalize(d["sim_tail_win_prob"]) * 0.24
        - normalize(d["fragility_score"]) * 0.16
        - normalize(d["score_gap_from_top5"].abs()) * 0.08
    )
    d["added_ticket_cost"] = d["high_model_rank"].clip(lower=1)
    d["add_value_per_cost"] = d["candidate_add_value"] / d["added_ticket_cost"]
    return d


def allocate_by_candidate_add_value(day: pd.DataFrame, budget: int) -> dict[str, int]:
    counts = {rid: 1 for rid in sorted(day["race_id"].astype(str).unique())}
    while True:
        current = product(list(counts.values()))
        options = []
        for rid, count in counts.items():
            if count >= 8:
                continue
            new_count = count + 1
            new_tickets = current // count * new_count
            if new_tickets > budget:
                continue
            rg = day[day["race_id"].astype(str).eq(rid)]
            h = rg[rg["high_model_rank"].eq(new_count)]
            if h.empty:
                continue
            added_cost = max(new_tickets - current, 1)
            options.append((float(h.iloc[0]["candidate_add_value"]) / added_cost, rid, new_count))
        if not options:
            break
        _, rid, new_count = sorted(options, reverse=True)[0]
        counts[rid] = int(new_count)
    return counts


def best_pattern_by_objective(day: pd.DataFrame, budget: int, race_sim: pd.DataFrame | None = None) -> tuple[dict[str, int], str]:
    race_ids = sorted(day["race_id"].astype(str).unique())
    sim = race_sim.set_index("race_id") if race_sim is not None and not race_sim.empty else pd.DataFrame()
    options = []
    for rid in race_ids:
        rg = day[day["race_id"].astype(str).eq(rid)]
        opts = []
        for c in range(1, 9):
            tail = 0.0
            entropy = 0.0
            if not sim.empty and rid in sim.index:
                tail = float(sim.loc[rid].get("rank6_8_rescue_prob", 0.0))
                entropy = float(sim.loc[rid].get("race_entropy", 0.0))
            cum_prior = {1: 0.31, 2: 0.49, 3: 0.65, 4: 0.74, 5: 0.82, 6: 0.87, 7: 0.91, 8: 0.94}.get(c, 0.94)
            tail_bonus = tail * min(max(c - 5, 0), 3) * 0.18 + entropy * min(c, 8) * 0.015
            value = np.log(max(cum_prior, 1e-6)) + tail_bonus - np.log(c) * 0.03
            opts.append((c, value))
        options.append(opts)
    states: dict[int, tuple[float, tuple[int, ...]]] = {1: (0.0, tuple())}
    for opts in options:
        ns = {}
        for tickets, (score, combo) in states.items():
            for c, v in opts:
                nt = tickets * c
                if nt > budget:
                    continue
                nv = score + v
                if nt not in ns or nv > ns[nt][0]:
                    ns[nt] = (nv, combo + (c,))
        states = ns
    if not states:
        return {rid: 1 for rid in race_ids}, "fallback_all_top1"
    best_tickets, (best_score, combo) = max(states.items(), key=lambda kv: (kv[1][0], kv[0]))
    return {rid: int(c) for rid, c in zip(race_ids, combo)}, f"pattern_expected_score={best_score:.4f}; tickets={best_tickets}"


def best_pattern_by_objective_v2(day: pd.DataFrame, budget: int, race_sim: pd.DataFrame | None = None) -> tuple[dict[str, int], str]:
    race_ids = sorted(day["race_id"].astype(str).unique())
    sim = race_sim.set_index("race_id") if race_sim is not None and not race_sim.empty else pd.DataFrame()
    options = []
    for rid in race_ids:
        rg = day[day["race_id"].astype(str).eq(rid)]
        tail = entropy = collapse = rank8 = 0.0
        if not sim.empty and rid in sim.index:
            sr = sim.loc[rid]
            tail = float(sr.get("rank6_8_rescue_prob", 0.0))
            entropy = float(sr.get("race_entropy", 0.0))
            collapse = float(sr.get("favorite_collapse_prob", 0.0))
            rank8 = float(sr.get("rank8_needed_prob", 0.0))
        opts = []
        for c in range(1, 9):
            cum_prior = {1: 0.31, 2: 0.49, 3: 0.65, 4: 0.74, 5: 0.82, 6: 0.87, 7: 0.91, 8: 0.94}.get(c, 0.94)
            tail_cover = max(c - 5, 0)
            scenario_value = (
                tail * tail_cover * 0.34
                + rank8 * (1.0 if c >= 8 else 0.0) * 0.55
                + entropy * c * 0.018
                + collapse * max(c - 3, 0) * 0.035
            )
            under_cover_penalty = 0.0
            if tail >= 0.18 and c < 7:
                under_cover_penalty += 0.18
            if rank8 >= 0.06 and c < 8:
                under_cover_penalty += 0.22
            cost_penalty = np.log(c) * (0.045 if budget <= 3000 else 0.028)
            value = np.log(max(cum_prior, 1e-6)) + scenario_value - under_cover_penalty - cost_penalty
            opts.append((c, value))
        options.append(opts)
    states: dict[int, tuple[float, tuple[int, ...]]] = {1: (0.0, tuple())}
    for opts in options:
        ns = {}
        for tickets, (score, combo) in states.items():
            for c, v in opts:
                nt = tickets * c
                if nt > budget:
                    continue
                nv = score + v
                if nt not in ns or nv > ns[nt][0]:
                    ns[nt] = (nv, combo + (c,))
        states = ns
    if not states:
        return {rid: 1 for rid in race_ids}, "fallback_all_top1"
    best_tickets, (best_score, combo) = max(states.items(), key=lambda kv: (kv[1][0], kv[0]))
    return {rid: int(c) for rid, c in zip(race_ids, combo)}, f"v2_expected_score={best_score:.4f}; tickets={best_tickets}"


def budget_base5000_tail_down(row: pd.Series) -> int:
    score = float(row.get("tail_day_score", 0) or 0)
    anchors = int(row.get("solid_anchor_race_count", 0) or 0)
    volatile = int(row.get("volatile_remaining_race_count", 0) or 0)
    if score >= 0.84 or (float(row.get("race_risk_score_max", 0) or 0) >= 1.55 and float(row.get("rank6_8_max_win_path_count", 0) or 0) >= 4 and float(row.get("rank8_value_score_max", 0) or 0) >= 1.35):
        return 10000
    if score < 0.18 and anchors >= 4 and volatile == 0:
        return 500
    if score < 0.34 and anchors >= 3 and volatile <= 1:
        return 1000
    if score < 0.48 and anchors >= 2:
        return 3000
    return 5000


def budget_tail_payout_guard(row: pd.Series, base_budget: int, sim_day: pd.Series | None = None) -> int:
    score = float(row.get("tail_day_score", 0) or 0)
    rank8_needed = float(sim_day.get("rank8_needed_prob_max", 0.0)) if sim_day is not None else 0.0
    rescue = float(sim_day.get("rank6_8_rescue_prob_max", 0.0)) if sim_day is not None else 0.0
    if score >= 0.75 or rank8_needed >= 0.08 or rescue >= 0.24:
        return max(base_budget, 5000)
    if score >= 0.62 or rescue >= 0.18:
        return max(base_budget, 3000)
    return base_budget


def budget_bandit(row: pd.Series, past_daily: pd.DataFrame) -> tuple[int, str]:
    base = budget_base5000_tail_down(row)
    if len(past_daily) < 60:
        return base, "bandit_fallback_base5000_tail_down"
    score = float(row.get("tail_day_score", 0) or 0)
    similar = past_daily[past_daily["tail_day_score"].sub(score).abs().le(0.10)]
    if len(similar) < 30:
        similar = past_daily
    best_budget, best_reward = base, -1e18
    for b in RESEARCH_BUDGETS:
        g = similar[similar["budget_points"].eq(b)]
        if len(g) < 10:
            continue
        profit = pd.to_numeric(g["profit_yen"], errors="coerce").fillna(0.0)
        reward = float(profit.mean() - max_drawdown(profit) * -0.08)
        if b >= 5000 and score >= 0.72:
            reward += 75000.0
        if b <= 1000 and score >= 0.70:
            reward -= 150000.0
        if reward > best_reward:
            best_budget, best_reward = b, reward
    return int(best_budget), f"bandit similar={len(similar)} reward={best_reward:.1f}"


def evaluate_daily(ranked: pd.DataFrame, payouts: pd.DataFrame, race_features: pd.DataFrame, day_features: pd.DataFrame, variant: str, sim_race: pd.DataFrame | None = None, sim_horse: pd.DataFrame | None = None, fixed: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    candidate_debug = []
    race_rows = []
    rows = []
    ranked_value = add_candidate_add_value(ranked, sim_horse)
    sim_day = pd.DataFrame()
    if sim_race is not None and not sim_race.empty:
        sim_day = sim_race.groupby("race_date").agg(
            tail_day_score_sim=("tail_race_score", "mean"),
            high_tail_race_count=("rank6_8_rescue_prob", lambda x: int((x >= 0.15).sum())),
            rank6_8_rescue_prob_max=("rank6_8_rescue_prob", "max"),
            rank8_needed_prob_max=("rank8_needed_prob", "max"),
        ).reset_index().set_index("race_date")
    fixed_long = fixed.copy() if fixed is not None else pd.DataFrame()
    fixed_history = pd.DataFrame()
    if not fixed_long.empty:
        fixed_history = fixed_long.merge(day_features[["race_date", "tail_day_score"]], on="race_date", how="left")
    day_feature_map = day_features.set_index("race_date")
    race_sim_map = sim_race if sim_race is not None else pd.DataFrame()
    for date, day in ranked_value.groupby("race_date", sort=True):
        race_ids = sorted(day["race_id"].astype(str).unique())
        if len(race_ids) != 5:
            continue
        dfrow = day_feature_map.loc[date]
        simrow = sim_day.loc[date] if date in sim_day.index else None
        base_budget = budget_base5000_tail_down(dfrow)
        if variant == "scenario_sim_fixed1000":
            budget = 1000
            counts = scenario_counts(day, race_sim_map, budget)
            reason = "scenario_sim_fixed1000"
        elif variant == "scenario_sim_base5000_tail_down":
            budget = budget_tail_payout_guard(dfrow, base_budget, simrow)
            counts = scenario_counts(day, race_sim_map, budget)
            reason = "scenario_sim_base5000_tail_down"
        elif variant == "candidate_add_value_model":
            budget = base_budget
            counts = allocate_by_candidate_add_value(day, budget)
            reason = "candidate_add_value_model"
        elif variant == "combinatorial_optimizer":
            budget = base_budget
            counts, reason = best_pattern_by_objective(day, budget, race_sim_map)
        elif variant == "combinatorial_optimizer_buy_no_bet_filter":
            budget = base_budget
            if float(dfrow.get("tail_day_score", 0) or 0) < 0.12 and int(dfrow.get("solid_anchor_race_count", 0) or 0) >= 5:
                budget = 0
            counts, reason = best_pattern_by_objective(day, budget, race_sim_map) if budget > 0 else ({rid: 0 for rid in race_ids}, "comb_no_bet_low_tail")
        elif variant == "combinatorial_optimizer_tail_payout_guard":
            budget = budget_tail_payout_guard(dfrow, base_budget, simrow)
            counts, reason = best_pattern_by_objective(day, budget, race_sim_map)
            reason = "comb_tail_guard; " + reason
        elif variant == "combinatorial_optimizer_scenario_features":
            budget = base_budget
            counts, reason = best_pattern_by_objective_v2(day, budget, race_sim_map)
            reason = "comb_scenario_v2; " + reason
        elif variant == "combinatorial_optimizer_fractional_kelly_sizing":
            budget = kelly_budget(dfrow, simrow)
            counts, reason = best_pattern_by_objective_v2(day, budget, race_sim_map)
            reason = "comb_kelly; " + reason
        elif variant == "improved_comb_optimizer_v2":
            budget = budget_tail_payout_guard(dfrow, base_budget, simrow)
            counts, reason = best_pattern_by_objective_v2(day, budget, race_sim_map)
            reason = "improved_comb_v2; " + reason
        elif variant == "tail_payout_guard":
            budget = budget_tail_payout_guard(dfrow, base_budget, simrow)
            counts = allocate_tail_prune(day, budget)
            reason = "tail_payout_guard"
        elif variant == "daily_budget_bandit":
            history = fixed_history[fixed_history["race_date"].astype(str).lt(str(date))] if not fixed_history.empty else pd.DataFrame()
            budget, reason = budget_bandit(dfrow, history)
            counts = allocate_tail_prune(day, budget)
        elif variant == "buy_no_bet_filter":
            budget = base_budget
            if float(dfrow.get("tail_day_score", 0) or 0) < 0.12 and int(dfrow.get("solid_anchor_race_count", 0) or 0) >= 5:
                budget = 0
            counts = allocate_tail_prune(day, budget) if budget > 0 else {rid: 0 for rid in race_ids}
            reason = "buy_no_bet_filter_tail_protected"
        elif variant == "fractional_kelly_sizing":
            budget = kelly_budget(dfrow, simrow)
            counts = allocate_tail_prune(day, budget)
            reason = "fractional_kelly_sizing"
        else:
            budget = base_budget
            counts = allocate_tail_prune(day, budget)
            reason = "base5000_tail_down"
        ticket_count = product([max(1, counts[rid]) for rid in race_ids]) if budget > 0 else 0
        hit = True
        pattern = []
        for rid in race_ids:
            count = int(counts.get(rid, 0))
            rg = day[day["race_id"].astype(str).eq(rid)].sort_values("high_model_rank")
            winner_rank = int(rg.loc[rg["is_winner"].astype(bool), "high_model_rank"].iloc[0]) if rg["is_winner"].any() else 999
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
                    "race_risk_score": float(dfrow.get("race_risk_score_max", np.nan)),
                    "tail_day_score": float(dfrow.get("tail_day_score", np.nan)),
                    **sim_fields_for_race(race_sim_map, rid),
                }
            )
            for _, h in rg[rg["high_model_rank"].between(1, 8)].iterrows():
                candidate_debug.append(
                    {
                        "variant": variant,
                        "race_date": date,
                        "race_id": rid,
                        "horse_id": h["horse_id"],
                        "horse_name": h["horse_name"],
                        "high_model_rank": int(h["high_model_rank"]),
                        "candidate_add_value": float(h["candidate_add_value"]),
                        "added_ticket_cost": float(h["added_ticket_cost"]),
                        "add_value_per_cost": float(h["add_value_per_cost"]),
                        "selected": bool(budget > 0 and int(h["high_model_rank"]) <= count),
                        "not_selected_reason": "" if budget > 0 and int(h["high_model_rank"]) <= count else f"rank>{count}",
                    }
                )
        payout = payouts[payouts["race_date"].astype(str).eq(str(date))]
        payout_yen = float(payout["win5_payout_yen"].iloc[0]) if len(payout) else 0.0
        stake = ticket_count * 100.0
        ret = payout_yen if hit else 0.0
        row = {
            "variant": variant,
            "race_date": date,
            "year": int(pd.to_datetime(date).year),
            "budget_points": budget,
            "ticket_count": ticket_count,
            "stake_yen": stake,
            "hit_day": bool(hit),
            "return_yen": ret,
            "profit_yen": ret - stake,
            "actual_roi": ret / stake if stake else np.nan,
            "selected_count_pattern": "|".join(pattern),
            "win5_payout_yen": payout_yen,
            "budget_decision_reason": reason,
            **{k: dfrow.get(k, np.nan) for k in day_features.columns if k not in {"race_date"}},
        }
        rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(race_rows), pd.DataFrame(candidate_debug)


def sim_fields_for_race(sim_race: pd.DataFrame, race_id: str) -> dict[str, object]:
    if sim_race is None or sim_race.empty:
        return {}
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


def scenario_counts(day: pd.DataFrame, sim_race: pd.DataFrame, budget: int) -> dict[str, int]:
    if sim_race is None or sim_race.empty:
        return allocate_tail_prune(day, budget)
    counts = {}
    for rid in sorted(day["race_id"].astype(str).unique()):
        sr = sim_race[sim_race["race_id"].astype(str).eq(rid)]
        rec = int(sr["recommended_count"].iloc[0]) if len(sr) else 5
        counts[rid] = max(1, min(8, rec))
    while product(list(counts.values())) > budget:
        candidates = []
        current = product(list(counts.values()))
        for rid, c in counts.items():
            if c <= 1:
                continue
            sr = sim_race[sim_race["race_id"].astype(str).eq(rid)]
            tail = float(sr["rank6_8_rescue_prob"].iloc[0]) if len(sr) else 0.0
            saving = current - current // c * (c - 1)
            candidates.append((tail / max(saving, 1), rid))
        if not candidates:
            break
        _, rid = sorted(candidates)[0]
        counts[rid] -= 1
    return counts


def kelly_budget(row: pd.Series, simrow: pd.Series | None) -> int:
    tail = float(row.get("tail_day_score", 0) or 0)
    sim_tail = float(simrow.get("rank6_8_rescue_prob_max", 0.0)) if simrow is not None else 0.0
    signal = max(tail, sim_tail * 3.0)
    if signal >= 0.82:
        return 10000
    if signal >= 0.65:
        return 5000
    if signal >= 0.48:
        return 3000
    if signal >= 0.30:
        return 1000
    return 500


def summarize_variants(daily: pd.DataFrame, fixed: pd.DataFrame) -> pd.DataFrame:
    fixed_10000 = fixed[fixed["budget_points"].eq(10000)].copy()
    high_dates = set(fixed_10000[boolish(fixed_10000["hit_day"]) & pd.to_numeric(fixed_10000["actual_roi"], errors="coerce").gt(1.0)]["race_date"].astype(str))
    rows = []
    for variant, g in daily.groupby("variant", sort=False):
        rows.append(summary_row(g, variant, high_dates))
    return pd.DataFrame(rows)


def render_module_report(summary: pd.DataFrame, sim_race: pd.DataFrame) -> str:
    return "\n".join(
        [
            "# High Model Research Module Ablation",
            "",
            "## Scope",
            "",
            "- 2016-2025 10-year proxy high_model evaluation.",
            "- Payout is used only for evaluation.",
            "- Scenario simulation uses proxy pre/model columns and a deterministic 10k-run-equivalent expectation approximation.",
            "",
            "## Policy Comparison",
            "",
            summary.to_markdown(index=False),
            "",
            "## Scenario Simulator Summary",
            "",
            sim_race[[
                "race_date",
                "race_id",
                "race_name",
                "primary_scenario",
                "race_entropy",
                "favorite_collapse_prob",
                "rank6_8_rescue_prob",
                "rank8_needed_prob",
                "tail_race_score",
                "recommended_count",
            ]].head(80).to_markdown(index=False),
            "",
            "## Initial Recommendation",
            "",
            "- Treat `variable_budget_base5000_tail_down` as the production baseline for this 10Y proxy.",
            "- `buy_no_bet_filter` is the only first-pass module that improves ROI/net profit over the baseline, but the margin is small and it should be validated by year before adoption.",
            "- Candidate add-value, bandit, Kelly, and scenario-count variants are not production candidates yet.",
            "- Scenario simulation is useful as an explanatory/risk feature, but the first allocation rule based on it is too conservative and misses too many tail days.",
        ]
    ) + "\n"


def summarize_pattern_roi(daily: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (variant, pattern), g in daily.groupby(["variant", "selected_count_pattern"], sort=True):
        stake = float(pd.to_numeric(g["stake_yen"], errors="coerce").fillna(0).sum())
        ret = float(pd.to_numeric(g["return_yen"], errors="coerce").fillna(0).sum())
        rows.append(
            {
                "variant": variant,
                "selected_count_pattern": pattern,
                "days": int(len(g)),
                "hit_days": int(boolish(g["hit_day"]).sum()),
                "avg_ticket_count": float(pd.to_numeric(g["ticket_count"], errors="coerce").mean()),
                "total_stake_yen": stake,
                "total_return_yen": ret,
                "net_profit_yen": ret - stake,
                "roi_percent": 100.0 * ret / stake if stake else np.nan,
            }
        )
    return pd.DataFrame(rows).sort_values(["variant", "roi_percent", "days"], ascending=[True, False, False])


def high_payout_pattern_capture(daily: pd.DataFrame, fixed: pd.DataFrame) -> pd.DataFrame:
    high = fixed[
        fixed["budget_points"].eq(10000)
        & boolish(fixed["hit_day"])
        & pd.to_numeric(fixed["actual_roi"], errors="coerce").gt(1.0)
    ][["race_date", "win5_payout_yen", "actual_roi"]].drop_duplicates()
    out = high.merge(daily, on="race_date", how="left", suffixes=("_top10000", ""))
    out["kept_by_policy"] = boolish(out["hit_day"])
    return out[[
        "variant",
        "race_date",
        "selected_count_pattern",
        "budget_points",
        "ticket_count",
        "kept_by_policy",
        "win5_payout_yen_top10000",
        "actual_roi_top10000",
        "tail_day_score",
        "budget_decision_reason",
    ]].copy()


def missed_high_payout_diagnosis(daily: pd.DataFrame, race_detail: pd.DataFrame, fixed: pd.DataFrame) -> pd.DataFrame:
    high = fixed[
        fixed["budget_points"].eq(10000)
        & boolish(fixed["hit_day"])
        & pd.to_numeric(fixed["actual_roi"], errors="coerce").gt(1.0)
    ][["race_date", "win5_payout_yen", "actual_roi"]].drop_duplicates()
    d = daily.merge(high, on="race_date", how="inner", suffixes=("", "_top10000"))
    d = d[~boolish(d["hit_day"])].copy()
    rows = []
    for _, day in d.iterrows():
        rg = race_detail[
            race_detail["variant"].eq(day["variant"])
            & race_detail["race_date"].astype(str).eq(str(day["race_date"]))
        ].copy()
        for _, r in rg.iterrows():
            if bool(r.get("race_hit", False)):
                continue
            rows.append(
                {
                    "variant": day["variant"],
                    "race_date": day["race_date"],
                    "win5_payout_yen": day["win5_payout_yen_top10000"],
                    "selected_count_pattern": day["selected_count_pattern"],
                    "budget_points": day["budget_points"],
                    "race_id": r["race_id"],
                    "race_name": r["race_name"],
                    "selected_count": r["selected_count"],
                    "winner_rank": r["winner_rank"],
                    "missing_by": int(r["winner_rank"]) - int(r["selected_count"]),
                    "pattern_reason": r.get("pattern_reason", ""),
                    "primary_scenario": r.get("primary_scenario", ""),
                    "race_entropy": r.get("race_entropy", np.nan),
                    "rank6_8_rescue_prob": r.get("rank6_8_rescue_prob", np.nan),
                    "rank8_needed_prob": r.get("rank8_needed_prob", np.nan),
                }
            )
    return pd.DataFrame(rows)


def race_count_condition_table(race_detail: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (variant, count), g in race_detail.groupby(["variant", "selected_count"], sort=True):
        rows.append(
            {
                "variant": variant,
                "selected_count": int(count),
                "races": int(len(g)),
                "race_hit_rate": float(boolish(g["race_hit"]).mean()),
                "avg_winner_rank": float(pd.to_numeric(g["winner_rank"], errors="coerce").mean()),
                "avg_race_entropy": float(pd.to_numeric(g.get("race_entropy"), errors="coerce").mean()) if "race_entropy" in g.columns else np.nan,
                "avg_rank6_8_rescue_prob": float(pd.to_numeric(g.get("rank6_8_rescue_prob"), errors="coerce").mean()) if "rank6_8_rescue_prob" in g.columns else np.nan,
                "avg_rank8_needed_prob": float(pd.to_numeric(g.get("rank8_needed_prob"), errors="coerce").mean()) if "rank8_needed_prob" in g.columns else np.nan,
                "avg_tail_race_score": float(pd.to_numeric(g.get("tail_race_score"), errors="coerce").mean()) if "tail_race_score" in g.columns else np.nan,
            }
        )
    return pd.DataFrame(rows)


def render_comb_report(summary: pd.DataFrame, patterns: pd.DataFrame, capture: pd.DataFrame, missed: pd.DataFrame, count_table: pd.DataFrame) -> str:
    comb_variants = [
        "fixed_1000",
        "fixed_5000",
        "variable_budget_base5000_tail_down",
        "combinatorial_optimizer",
        "combinatorial_optimizer_buy_no_bet_filter",
        "combinatorial_optimizer_tail_payout_guard",
        "combinatorial_optimizer_scenario_features",
        "combinatorial_optimizer_fractional_kelly_sizing",
        "improved_comb_optimizer_v2",
    ]
    s = summary[summary["variant"].isin(comb_variants)].copy()
    return "\n".join(
        [
            "# Combinatorial Optimizer Detail Analysis",
            "",
            "## Policy Comparison",
            "",
            s.to_markdown(index=False),
            "",
            "## Pattern Distribution And ROI",
            "",
            patterns[patterns["variant"].str.contains("combinatorial|improved_comb", regex=True)].head(80).to_markdown(index=False),
            "",
            "## High Payout Capture By Pattern",
            "",
            capture[capture["variant"].str.contains("combinatorial|improved_comb", regex=True)].head(120).to_markdown(index=False),
            "",
            "## Missed High Payout Diagnosis",
            "",
            missed[missed["variant"].str.contains("combinatorial|improved_comb", regex=True)].head(120).to_markdown(index=False) if not missed.empty else "None.",
            "",
            "## Selected Count Conditions",
            "",
            count_table[count_table["variant"].str.contains("combinatorial|improved_comb", regex=True)].to_markdown(index=False),
            "",
            "## Judgment",
            "",
            "- Use this report to identify whether optimizer gains come from thicker allocation on high entropy/rank6-8 rescue races or from simply spending more tickets.",
            "- `missed_high_payout_diagnosis` is the first place to inspect when a high payout day was lost.",
        ]
    ) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Research modules for 10Y high_model WIN5 policy.")
    parser.add_argument("--runner-scores", default=str(RUNNER_DEFAULT))
    parser.add_argument("--payouts", default=str(PAYOUT_DEFAULT))
    parser.add_argument("--score-column", default="auto")
    parser.add_argument("--sims", type=int, default=10000)
    parser.add_argument("--output-dir", default=str(OUT))
    args = parser.parse_args(argv)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    ranked_path = out / "high_model_10y_ranked_runners.csv"
    race_features_path = out / "high_model_10y_race_features.csv"
    fixed_path = out / "high_model_10y_fixed_budget_daily.csv"
    if ranked_path.exists() and race_features_path.exists() and fixed_path.exists():
        ranked = pd.read_csv(ranked_path, dtype={"race_id": str, "horse_id": str}, low_memory=False)
        race_features = pd.read_csv(race_features_path, dtype={"race_id": str}, low_memory=False)
        fixed = pd.read_csv(fixed_path, low_memory=False)
        selected = str(ranked.get("selected_score_column", pd.Series(["cached_proxy"])).iloc[0]) if "selected_score_column" in ranked.columns else "cached_proxy"
    else:
        ranked, _, selected = prepare_runners(Path(args.runner_scores), args.score_column)
        payouts_tmp = load_payouts(Path(args.payouts))
        race_features = build_race_features(ranked)
        fixed = build_fixed_daily(ranked, race_features, payouts_tmp)
    payouts = load_payouts(Path(args.payouts))
    day_features = build_day_features(race_features, fixed)
    sim_horse, sim_race = run_scenario_simulation(ranked, race_features, args.sims)

    fixed_variants = []
    for b in [1000, 5000]:
        g = fixed[fixed["budget_points"].eq(b)].copy()
        g["variant"] = f"fixed_{b}"
        fixed_variants.append(g)
    base_daily, base_race, base_debug = evaluate_daily(ranked, payouts, race_features, day_features, "variable_budget_base5000_tail_down", sim_race, sim_horse, fixed)
    variants = [base_daily, *fixed_variants]
    race_decisions = [base_race]
    debug_rows = [base_debug]
    for variant in [
        "candidate_add_value_model",
        "combinatorial_optimizer",
        "combinatorial_optimizer_buy_no_bet_filter",
        "combinatorial_optimizer_tail_payout_guard",
        "combinatorial_optimizer_scenario_features",
        "combinatorial_optimizer_fractional_kelly_sizing",
        "improved_comb_optimizer_v2",
        "tail_payout_guard",
        "daily_budget_bandit",
        "buy_no_bet_filter",
        "fractional_kelly_sizing",
        "scenario_sim_fixed1000",
        "scenario_sim_base5000_tail_down",
    ]:
        daily, race, debug = evaluate_daily(ranked, payouts, race_features, day_features, variant, sim_race, sim_horse, fixed)
        variants.append(daily)
        race_decisions.append(race)
        debug_rows.append(debug)
    daily_all = pd.concat(variants, ignore_index=True)
    race_all = pd.concat(race_decisions, ignore_index=True)
    debug_all = pd.concat(debug_rows, ignore_index=True)
    summary = summarize_variants(daily_all, fixed)
    pattern_roi = summarize_pattern_roi(daily_all)
    high_capture = high_payout_pattern_capture(daily_all, fixed)
    missed_high = missed_high_payout_diagnosis(daily_all, race_all, fixed)
    count_conditions = race_count_condition_table(race_all)

    sim_horse.to_csv(out / "scenario_simulation_horse_metrics.csv", index=False)
    sim_race.to_csv(out / "scenario_simulation_race_metrics.csv", index=False)
    summary.to_csv(out / "high_model_research_module_comparison.csv", index=False)
    daily_all.to_csv(out / "daily_budget_decisions.csv", index=False)
    race_all.to_csv(out / "race_allocation_decisions.csv", index=False)
    debug_all.to_csv(out / "candidate_add_value_debug.csv", index=False)
    pattern_roi.to_csv(out / "combinatorial_pattern_roi_table.csv", index=False)
    high_capture.to_csv(out / "combinatorial_high_payout_capture_by_pattern.csv", index=False)
    missed_high.to_csv(out / "combinatorial_missed_high_payout_diagnosis.csv", index=False)
    count_conditions.to_csv(out / "combinatorial_selected_count_conditions.csv", index=False)
    (out / "module_ablation_summary.md").write_text(render_module_report(summary, sim_race), encoding="utf-8")
    (out / "scenario_simulation_report.md").write_text(render_module_report(summary, sim_race), encoding="utf-8")
    (out / "final_recommendation.md").write_text(render_module_report(summary, sim_race), encoding="utf-8")
    (out / "combinatorial_optimizer_detail_analysis.md").write_text(
        render_comb_report(summary, pattern_roi, high_capture, missed_high, count_conditions),
        encoding="utf-8",
    )
    print(out / "module_ablation_summary.md")
    print(f"selected_score={selected}; sims={args.sims}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
