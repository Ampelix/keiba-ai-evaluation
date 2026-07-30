from __future__ import annotations

import pandas as pd

from .schemas import RaceScenario
from .utils import bool_series, clip, get_col, numeric_coalesce, numeric_series


def infer_race_scenarios(race: pd.DataFrame) -> list[RaceScenario]:
    if race.empty:
        return []

    rank = numeric_series(
        race,
        [
            "base_rank",
            "model_rank",
            "pure_rank_in_race",
            "multidim_rank",
            "horse_power_rank",
            "adjusted_rank",
            "performance_profile_rank_v2_in_race",
            "performance_profile_rank_in_race",
            "spec_sum_rank_in_race",
            "spec_flexible_rank_in_race",
        ],
        99.0,
    )
    popularity = numeric_series(race, ["popularity", "current_popularity", "predicted_popularity"], 99.0)
    odds = numeric_series(race, ["odds", "current_win_odds", "predicted_win_odds"], 0.0)
    frame = numeric_series(race, ["frame_no"], 0.0)
    distance = numeric_series(race, ["distance", "target_distance"], 0.0)
    positive = numeric_series(race, ["positive_signal_count", "positive_signal_count_pastdef", "good_count_top5", "good_count_top8", "weapon_count_top3"], 0.0)
    rescue = numeric_series(race, ["rescue_signal_count"], 0.0)
    core = numeric_series(race, ["core_signal_count", "weapon_count_top3", "good_count_top5"], 0.0)
    pace_rank = numeric_series(
        race,
        [
            "pace_fit_overall_score_rank",
            "flow_creator_weekend_proxy_rank",
            "best_first3f_percentile_rank_in_race",
            "avg_4corner_pos_rate_rank_in_race",
        ],
        99.0,
    )
    front_rank = numeric_series(
        race,
        [
            "dominant_front_score_rank",
            "front_sustain_run_count_rank_in_race",
            "forward_fast_late_run_count_rank_in_race",
            "avg_4corner_pos_rate_rank_in_race",
        ],
        99.0,
    )
    model_score = numeric_coalesce(
        race,
        [
            "model_score",
            "multidim_score",
            "candidate_score",
            "final_adjusted_score",
            "pure_rank_score",
            "performance_profile_score_v2",
            "performance_profile_score",
        ],
        0.0,
    )
    high_late = bool_series(race, ["has_high_late_run", "elite_closing", "has_elite_late_run", "has_elite_closing_run", "has_elite_late_position_gain_run"], False)
    front = bool_series(race, ["front_sustain", "dominant_front_1", "forward_fast_late", "has_front_sustain_run", "has_forward_fast_late_run"], False)

    field_size = max(len(race), 1)
    top_gap = _top_gap(model_score, rank)
    front_count = int((front | front_rank.le(3)).sum())
    closer_count = int((high_late | pace_rank.le(3)).sum())
    top_pop = race[rank.eq(rank.min())]
    top_has_evidence = bool((core.loc[top_pop.index].fillna(0) >= 4).any() or (positive.loc[top_pop.index] >= 6).any())
    top_popular = bool((popularity.loc[top_pop.index] <= 2).any() or (odds.loc[top_pop.index].between(1.0, 4.0)).any())
    top_fragility = (not top_has_evidence) or bool((rescue.loc[top_pop.index] <= 1).any() and top_gap < 0.08)

    scenarios: list[RaceScenario] = []
    slow_score = clip(0.25 + 0.20 * (front_count <= 2) + 0.20 * (frame.le(3).any()) + 0.15 * (distance.mean() >= 1800) + 0.20 * (top_gap >= 0.10))
    scenarios.append(
        RaceScenario(
            "slow_front_bias",
            "Slow front bias",
            slow_score,
            slow_score,
            "Pace may stay controlled and favor forward or inside-positioned runners.",
            ["inside draw", "front sustain", "longer distance control"],
            ["deep closer in slow pace"],
            _ev([front_count <= 2, frame.le(3).any(), distance.mean() >= 1800], ["few clear front runners", "inside frames present", "longer distance"]),
        )
    )

    high_score = clip(0.20 + 0.18 * (front_count >= 4) + 0.20 * (closer_count >= 3) + 0.18 * ((front & popularity.le(4)).sum() >= 2) + 0.16 * (rescue.max() >= 3))
    scenarios.append(
        RaceScenario(
            "high_pace_closer",
            "High pace closer",
            high_score,
            high_score,
            "Pressure near the lead can make late-run or rescue profiles more relevant.",
            ["late run", "pace fit", "rescue profile"],
            ["front runner likely pressured"],
            _ev([front_count >= 4, closer_count >= 3, (front & popularity.le(4)).sum() >= 2], ["many forward runners", "multiple closing/pace-fit runners", "popular runners are forward-biased"]),
        )
    )

    favorite_score = clip(0.20 + 0.25 * top_popular + 0.25 * top_has_evidence + 0.20 * (top_gap >= 0.12) - 0.25 * top_fragility)
    scenarios.append(
        RaceScenario(
            "favorite_stable",
            "Favorite stable",
            favorite_score,
            favorite_score,
            "The leading runner has enough model and evidence support to be treated as a stable axis.",
            ["top rank support", "core evidence", "score gap"],
            ["thin evidence favorite"],
            _ev([top_popular, top_has_evidence, top_gap >= 0.12], ["favorite or short odds near top", "top horse has evidence", "top score gap is meaningful"]),
        )
    )

    fragile_score = clip(0.20 + 0.25 * top_popular + 0.25 * top_fragility + 0.18 * (top_gap < 0.08) + 0.12 * (rescue.max() >= 3))
    fragile_description = "The leading or popular runner has enough fragility that alternatives should be considered."
    fragile_evidence = _ev([top_popular, top_fragility, top_gap < 0.08, rescue.max() >= 3], ["favorite/top runner exists", "top runner evidence is thin", "top score gap is small", "rescue candidates exist"])
    if favorite_score >= 0.55 and fragile_score >= 0.55:
        if top_has_evidence and top_gap < 0.08:
            fragile_evidence.append("ability_stable_but_scenario_fragile: ability evidence exists, but score gap/scenario spread is narrow")
            fragile_description = "Stable ability signals coexist with scenario fragility, so the favorite is usable but not safe as a pure single."
        elif top_popular:
            fragile_evidence.append("market_stable_but_pace_fragile: market support exists, but pace/rescue alternatives create risk")
            fragile_description = "Market support coexists with pace or rescue fragility, so upset coverage remains relevant."
    scenarios.append(
        RaceScenario(
            "favorite_fragile",
            "Favorite fragile",
            fragile_score,
            fragile_score,
            fragile_description,
            ["upset path", "scenario alternative"],
            ["favorite lacks evidence", "small score gap"],
            fragile_evidence,
        )
    )

    chaotic_score = clip(0.15 + 0.25 * (top_gap < 0.06) + 0.20 * (positive.std(ddof=0) < 2.0) + 0.20 * (rescue.ge(2).sum() >= max(2, field_size // 4)) + 0.15 * (len([s for s in [slow_score, high_score, favorite_score, fragile_score] if s >= 0.45]) >= 2))
    scenarios.append(
        RaceScenario(
            "chaotic_race",
            "Chaotic race",
            chaotic_score,
            chaotic_score,
            "Signals are spread across runners or scenarios, so a wide candidate set may be needed.",
            ["multiple live scenarios", "small score gap"],
            ["single-axis confidence"],
            _ev([top_gap < 0.06, positive.std(ddof=0) < 2.0, rescue.ge(2).sum() >= max(2, field_size // 4)], ["top score gap is very small", "positive signals are evenly distributed", "many rescue candidates"]),
        )
    )

    total = sum(s.confidence for s in scenarios) or 1.0
    for s in scenarios:
        s.probability = clip(s.confidence / total)
    return sorted(scenarios, key=lambda s: s.confidence, reverse=True)


def scenario_frame(df: pd.DataFrame) -> pd.DataFrame:
    race_col = get_col(df, ["race_id", "target_race_id"])
    if race_col is None:
        raise ValueError("input must contain race_id or target_race_id")
    rows = []
    for race_id, race in df.groupby(race_col, sort=False):
        for s in infer_race_scenarios(race):
            rows.append({"race_id": str(race_id), **s.__dict__})
    return pd.DataFrame(rows)


def _top_gap(score: pd.Series, rank: pd.Series) -> float:
    order = pd.DataFrame({"score": score, "rank": rank}).sort_values(["rank", "score"], ascending=[True, False])
    if len(order) < 2:
        return 1.0
    return float(order["score"].iloc[0] - order["score"].iloc[1])


def _ev(flags: list[bool], labels: list[str]) -> list[str]:
    return [label for flag, label in zip(flags, labels) if bool(flag)] or ["No decisive scenario evidence; kept as low-confidence prior"]
