from __future__ import annotations

import pandas as pd

from .scenario_layer import infer_race_scenarios
from .config import load_reasoning_weights
from .utils import bool_series, clip, get_col, join_reasons, numeric_coalesce, numeric_series, string_series


WEIGHTS = load_reasoning_weights()


def build_horse_thesis(df: pd.DataFrame) -> pd.DataFrame:
    race_col = get_col(df, ["race_id", "target_race_id"])
    if race_col is None:
        raise ValueError("input must contain race_id or target_race_id")
    rows: list[dict[str, object]] = []
    for race_id, race in df.groupby(race_col, sort=False):
        scenarios = infer_race_scenarios(race)
        rows.extend(_race_theses(str(race_id), race, scenarios))
    return pd.DataFrame(rows)


def _race_theses(race_id: str, race: pd.DataFrame, scenarios: list) -> list[dict[str, object]]:
    horse_col = get_col(race, ["horse_id"])
    if horse_col is None:
        raise ValueError("input must contain horse_id")
    active_scenarios = [s.scenario_id for s in scenarios[:3] if s.confidence >= 0.35]
    primary_scenario = active_scenarios[:1]
    secondary_scenarios = active_scenarios[1:3]
    scenario_conf = {s.scenario_id: float(s.confidence) for s in scenarios}
    name = string_series(race, ["horse_name"], "")
    base_score_candidates = [
        "base_score",
        "model_score",
        "multidim_score",
        "candidate_score",
        "final_adjusted_score",
        "pure_rank_score",
        "performance_profile_score_v2",
        "performance_profile_score",
        "best_time_percentile",
        "best_last3f_percentile",
    ]
    base_score_col = get_col(race, base_score_candidates)
    base_score = numeric_coalesce(race, base_score_candidates, 0.0)
    base_rank_cols = [
        "base_rank",
        "model_rank",
        "pure_rank_in_race",
        "multidim_rank",
        "adjusted_rank",
        "horse_power_rank",
        "performance_profile_rank_v2_in_race",
        "performance_profile_rank_in_race",
        "spec_sum_rank_in_race",
        "spec_flexible_rank_in_race",
    ]
    base_rank_col = get_col(race, base_rank_cols)
    base_rank = numeric_series(race, base_rank_cols, 99.0)
    win_prob_col = get_col(race, ["win_probability", "model_win_prob", "win_rate", "win5_first_pick_prob"])
    win_prob = numeric_series(race, ["win_probability", "model_win_prob", "win_rate", "win5_first_pick_prob"], 0.0)
    popularity_col = get_col(race, ["popularity", "current_popularity", "predicted_popularity"])
    popularity = numeric_series(race, ["popularity", "current_popularity", "predicted_popularity"], 99.0)
    odds_col = get_col(race, ["odds", "current_win_odds", "predicted_win_odds"])
    odds = numeric_series(race, ["odds", "current_win_odds", "predicted_win_odds"], 0.0)
    positive_col = get_col(race, ["positive_signal_count", "positive_signal_count_pastdef", "good_count_top5", "good_count_top8", "weapon_count_top3"])
    positive = numeric_series(race, ["positive_signal_count", "positive_signal_count_pastdef", "good_count_top5", "good_count_top8", "weapon_count_top3"], 0.0)
    core_col = get_col(race, ["core_signal_count", "weapon_count_top3", "good_count_top5"])
    core = numeric_series(race, ["core_signal_count", "weapon_count_top3", "good_count_top5"], 0.0)
    rescue_col = get_col(race, ["rescue_signal_count"])
    rescue = numeric_series(race, ["rescue_signal_count"], 0.0)
    ability_col = get_col(race, ["ability_signal_count"])
    ability = numeric_series(race, ["ability_signal_count"], 0.0)
    frame_col = get_col(race, ["frame_no"])
    frame = numeric_series(race, ["frame_no"], 0.0)
    high_late_col = get_col(race, ["has_high_late_run", "elite_closing", "has_elite_late_run", "has_elite_closing_run", "has_elite_late_position_gain_run"])
    high_late = bool_series(race, ["has_high_late_run", "elite_closing", "has_elite_late_run", "has_elite_closing_run", "has_elite_late_position_gain_run"], False)
    elite_closing_col = get_col(race, ["elite_closing", "has_elite_late_run", "has_elite_closing_run", "has_elite_late_position_gain_run"])
    elite_closing = bool_series(race, ["elite_closing", "has_elite_late_run", "has_elite_closing_run", "has_elite_late_position_gain_run"], False)
    high_clock_col = get_col(race, ["has_high_clock_run", "has_elite_clock_run"])
    high_clock = bool_series(race, ["has_high_clock_run", "has_elite_clock_run"], False)
    elite_clock_col = get_col(race, ["has_elite_clock_run"])
    elite_clock = bool_series(race, ["has_elite_clock_run"], False)
    clock_rank_col = get_col(race, ["high_clock_run_count_rank_in_race", "elite_clock_run_count_rank_in_race", "best_time_percentile_rank_in_race", "best_adjusted_time_percentile_rank_in_race"])
    clock_rank = numeric_series(race, ["high_clock_run_count_rank_in_race", "elite_clock_run_count_rank_in_race", "best_time_percentile_rank_in_race", "best_adjusted_time_percentile_rank_in_race"], 99.0)
    clock_score_col = get_col(race, ["best_time_percentile", "best_adjusted_time_percentile", "best_same_distance_time_percentile"])
    clock_score = numeric_series(race, ["best_time_percentile", "best_adjusted_time_percentile", "best_same_distance_time_percentile"], 0.0)
    front_col = get_col(race, ["front_sustain", "dominant_front_1", "forward_fast_late", "has_front_sustain_run", "has_forward_fast_late_run"])
    front = bool_series(race, ["front_sustain", "dominant_front_1", "forward_fast_late", "has_front_sustain_run", "has_forward_fast_late_run"], False)
    front_rank_col = get_col(race, ["dominant_front_score_rank", "front_sustain_run_count_rank_in_race", "forward_fast_late_run_count_rank_in_race", "avg_4corner_pos_rate_rank_in_race"])
    front_rank = numeric_series(race, ["dominant_front_score_rank", "front_sustain_run_count_rank_in_race", "forward_fast_late_run_count_rank_in_race", "avg_4corner_pos_rate_rank_in_race"], 99.0)
    pace_rank_col = get_col(race, ["pace_fit_overall_score_rank", "flow_creator_weekend_proxy_rank"])
    pace_rank = numeric_series(race, ["pace_fit_overall_score_rank", "flow_creator_weekend_proxy_rank"], 99.0)
    rating_rank_col = get_col(race, ["rating_rank", "surface_distance_rating_rank_in_race", "recent_rating_rank_in_race", "spec_sum_rank_in_race", "spec_flexible_rank_in_race"])
    rating_rank = numeric_series(race, ["rating_rank", "surface_distance_rating_rank_in_race", "recent_rating_rank_in_race", "spec_sum_rank_in_race", "spec_flexible_rank_in_race"], 99.0)
    last3_rank_col = get_col(race, ["last3_avg_finish_rank_in_race_pastdef", "recent_late_rank", "late_rank", "best_last3f_percentile_rank_in_race", "avg_positive_last3f_gain_rate_rank_in_race", "last3f_top3_count_rank_in_race"])
    last3_rank = numeric_series(race, ["last3_avg_finish_rank_in_race_pastdef", "recent_late_rank", "late_rank", "best_last3f_percentile_rank_in_race", "avg_positive_last3f_gain_rate_rank_in_race", "last3f_top3_count_rank_in_race"], 99.0)
    last3f_col = get_col(race, ["last3f_score", "late_run_score", "closing_score", "agari_score", "best_last3f_percentile", "best_last3f_gain_with_fast_late_score", "best_same_distance_last3f_percentile"])
    last3f_score = numeric_series(race, ["last3f_score", "late_run_score", "closing_score", "agari_score", "best_last3f_percentile", "best_last3f_gain_with_fast_late_score", "best_same_distance_last3f_percentile"], 0.0)
    same_dist_col = get_col(race, ["same_surface_same_distance_count", "same_distance_count"])
    same_dist = numeric_series(race, ["same_surface_same_distance_count", "same_distance_count"], 0.0)
    condition_col = get_col(race, ["condition_fit", "condition_match_tier", "has_same_surface_same_distance", "has_same_surface_near_distance_200"])
    condition_flag = bool_series(race, ["condition_fit", "has_same_surface_same_distance", "has_same_surface_near_distance_200"], False)
    condition_tier = string_series(race, ["condition_match_tier"], "")
    condition = condition_flag | condition_tier.str.lower().isin(
        ["exact_match", "same_surface_near_200", "same_surface_near_400", "surface_switch_same_distance"]
    )
    warnings = string_series(race, ["warning_labels", "warning_badges", "distance_risk_reason"], "")
    reason_labels = string_series(race, ["reason_labels", "reason_badges", "evidence_text", "short_reason"], "")

    score_max = max(float(base_score.max()), 1.0)
    out: list[dict[str, object]] = []
    for idx, row in race.iterrows():
        win_paths: list[str] = []
        lose_paths: list[str] = []
        fav: list[str] = []
        unfav: list[str] = []
        evidence_for: list[str] = []
        evidence_against: list[str] = []

        if base_rank.loc[idx] <= 3:
            win_paths.append(
                f"model-axis path: {_feature(base_rank_col, base_rank.loc[idx])} <= 3"
                + (f", {_feature(base_score_col, base_score.loc[idx])}" if base_score_col else "")
            )
            evidence_for.append(_threshold(base_rank_col, base_rank.loc[idx], "<=", 3, "top model rank support"))
        if core.loc[idx] >= 5:
            win_paths.append(f"core-evidence path: {_feature(core_col, core.loc[idx])} >= 5")
            evidence_for.append(_threshold(core_col, core.loc[idx], ">=", 5, "core signal threshold"))
        if positive.loc[idx] >= 7:
            win_paths.append(f"broad-positive path: {_feature(positive_col, positive.loc[idx])} >= 7")
            evidence_for.append(_threshold(positive_col, positive.loc[idx], ">=", 7, "positive signal threshold"))
        late_strength = (
            bool(high_late.loc[idx])
            and (pace_rank.loc[idx] <= 5 or elite_closing.loc[idx] or last3_rank.loc[idx] <= 5 or last3f_score.loc[idx] >= 0.70)
        )
        if late_strength:
            win_paths.append(
                f"closing path if pace rises: {_feature(high_late_col, high_late.loc[idx])}, "
                f"{_feature(pace_rank_col, pace_rank.loc[idx])}, {_feature(last3_rank_col, last3_rank.loc[idx])}, "
                f"{_feature(last3f_col, last3f_score.loc[idx])}"
            )
            fav.append("high_pace_closer")
            evidence_for.append(
                "late-run evidence matched threshold: "
                f"{_feature(high_late_col, high_late.loc[idx])}, {_feature(elite_closing_col, elite_closing.loc[idx])}, "
                f"{_feature(pace_rank_col, pace_rank.loc[idx])} <= 5 or {_feature(last3_rank_col, last3_rank.loc[idx])} <= 5"
            )
        elif high_late.loc[idx]:
            evidence_for.append(
                f"late flag present but not strong enough for win_path: {_feature(high_late_col, high_late.loc[idx])}, "
                f"{_feature(pace_rank_col, pace_rank.loc[idx])}, {_feature(last3_rank_col, last3_rank.loc[idx])}"
            )
        if front.loc[idx] and (front_rank.loc[idx] <= 5 or frame.loc[idx] <= 4):
            win_paths.append(
                f"front/inside path in slow control: {_feature(front_col, front.loc[idx])}, "
                f"{_feature(front_rank_col, front_rank.loc[idx])}, {_feature(frame_col, frame.loc[idx])}"
            )
            fav.append("slow_front_bias")
            evidence_for.append(
                f"front/inside evidence matched threshold: {_feature(front_rank_col, front_rank.loc[idx])} <= 5 "
                f"or {_feature(frame_col, frame.loc[idx])} <= 4"
            )
        elif front.loc[idx]:
            evidence_for.append(
                f"front flag present but weak support: {_feature(front_col, front.loc[idx])}, "
                f"{_feature(front_rank_col, front_rank.loc[idx])}, {_feature(frame_col, frame.loc[idx])}"
            )
        if condition.loc[idx] and (rating_rank.loc[idx] <= 5 or same_dist.loc[idx] > 0):
            win_paths.append(
                f"condition-match path: {_feature(condition_col, condition.loc[idx])}, "
                f"{_feature(rating_rank_col, rating_rank.loc[idx])}, {_feature(same_dist_col, same_dist.loc[idx])}, "
                f"condition_match_tier={condition_tier.loc[idx]}"
            )
            evidence_for.append(
                f"condition evidence matched threshold: {_feature(condition_col, condition.loc[idx])}, "
                f"{_feature(rating_rank_col, rating_rank.loc[idx])} <= 5 or {_feature(same_dist_col, same_dist.loc[idx])} > 0; "
                f"condition_match_tier={condition_tier.loc[idx]}"
            )
        if high_clock.loc[idx] and (clock_rank.loc[idx] <= 5 or elite_clock.loc[idx] or clock_score.loc[idx] <= 0.15):
            win_paths.append(
                f"clock-speed path: {_feature(high_clock_col, high_clock.loc[idx])}, "
                f"{_feature(elite_clock_col, elite_clock.loc[idx])}, {_feature(clock_rank_col, clock_rank.loc[idx])}, "
                f"{_feature(clock_score_col, clock_score.loc[idx])}"
            )
            evidence_for.append(
                f"clock evidence matched threshold: {_feature(clock_rank_col, clock_rank.loc[idx])} <= 5 "
                f"or {_feature(elite_clock_col, elite_clock.loc[idx])}; {_feature(clock_score_col, clock_score.loc[idx])}"
            )
        if rescue.loc[idx] >= 2:
            win_paths.append(f"scenario-rescue path: {_feature(rescue_col, rescue.loc[idx])} >= 2")
            fav.extend(["favorite_fragile", "chaotic_race"])
            evidence_for.append(f"{_feature(rescue_col, rescue.loc[idx])} supports alternate/favorite-fragile scenario")

        if scenario_conf.get("high_pace_closer", 0.0) >= 0.45 and front.loc[idx] and not late_strength:
            lose_paths.append(
                f"front-runner pressure risk under high_pace_closer={scenario_conf.get('high_pace_closer', 0.0):.2f}: "
                f"{_feature(front_col, front.loc[idx])}, {_feature(front_rank_col, front_rank.loc[idx])}, no strong late-run cover"
            )
            unfav.append("high_pace_closer")
            evidence_against.append("Active high-pace scenario conflicts with front-only profile")
        if scenario_conf.get("slow_front_bias", 0.0) >= 0.45 and high_late.loc[idx] and not front.loc[idx]:
            if elite_closing.loc[idx] or pace_rank.loc[idx] <= 3 or last3f_score.loc[idx] >= 0.80:
                lose_paths.append(
                    f"slow-front mismatch but mitigated: slow_front_bias={scenario_conf.get('slow_front_bias', 0.0):.2f}, "
                    f"{_feature(pace_rank_col, pace_rank.loc[idx])}, {_feature(elite_closing_col, elite_closing.loc[idx])}, "
                    f"{_feature(last3f_col, last3f_score.loc[idx])}"
                )
                evidence_for.append("Kept despite slow-front scenario because elite closing evidence covers the secondary high-pace path")
            else:
                lose_paths.append(
                    f"closing-only style conflicts with slow_front_bias={scenario_conf.get('slow_front_bias', 0.0):.2f}: "
                    f"{_feature(pace_rank_col, pace_rank.loc[idx])}, {_feature(front_col, front.loc[idx])}"
                )
                evidence_against.append("Active slow-front scenario can blunt closing-only profile")
            unfav.append("slow_front_bias")
        if base_rank.loc[idx] <= 2 and len(win_paths) <= 1:
            lose_paths.append(f"thin-evidence favorite: {_feature(base_rank_col, base_rank.loc[idx])}, win_path_count={len(win_paths)}")
            evidence_against.append(f"Highly ranked runner has only {len(win_paths)} explicit win path(s)")
        if "distance" in warnings.loc[idx].lower() or "risk" in warnings.loc[idx].lower():
            lose_paths.append(f"existing risk label: {warnings.loc[idx]}")
            evidence_against.append(f"Existing warning labels include risk/distance concern: {warnings.loc[idx]}")
        if positive.loc[idx] <= 1 and ability.loc[idx] <= 1 and base_rank.loc[idx] > 5:
            lose_paths.append(
                f"weak supporting evidence: {_feature(positive_col, positive.loc[idx])}, "
                f"{_feature(ability_col, ability.loc[idx])}, {_feature(base_rank_col, base_rank.loc[idx])}"
            )
            evidence_against.append(f"Low positive/ability signals: {_feature(positive_col, positive.loc[idx])}, {_feature(ability_col, ability.loc[idx])}")

        scenario_fit = clip(0.25 + 0.18 * len(set(fav) & set(active_scenarios)) - 0.14 * len(set(unfav) & set(active_scenarios)) + 0.03 * len(win_paths))
        overlay = _overlay(base_rank.loc[idx], popularity.loc[idx], odds.loc[idx], len(win_paths))
        fragility = clip(0.08 * len(lose_paths) + 0.10 * (base_rank.loc[idx] <= 2 and len(win_paths) <= 1) + 0.06 * (len(set(fav) & set(active_scenarios)) <= 1 and len(unfav) > 0))
        upset = 0.12 if popularity.loc[idx] >= 6 and rescue.loc[idx] >= 2 and scenario_fit >= 0.35 else 0.0
        normalized_base = float(base_score.loc[idx]) / score_max if score_max else 0.0
        reasoning = clip(
            WEIGHTS["base_score_weight"] * normalized_base
            + WEIGHTS["scenario_fit_weight"] * scenario_fit
            + WEIGHTS["overlay_weight"] * overlay
            - WEIGHTS["fragility_penalty_weight"] * fragility
            + WEIGHTS["upset_bonus_weight"] * upset
        )

        explicit_win_path_count = len(win_paths)
        decision = _horse_decision(
            base_rank.loc[idx],
            reasoning,
            scenario_fit,
            overlay,
            fragility,
            popularity.loc[idx],
            fav,
            unfav,
            active_scenarios,
            explicit_win_path_count,
        )
        if not evidence_for:
            evidence_for.append("Fallback evidence: runner retained with neutral prior because no positive feature columns matched")
        if not evidence_against:
            evidence_against.append("No explicit negative evidence from available columns")
        role_reason = _scenario_role_reason(decision, fav, unfav, active_scenarios, overlay, popularity.loc[idx])
        decision_reason = _decision_reason(
            decision,
            reasoning,
            scenario_fit,
            overlay,
            fragility,
            fav,
            unfav,
            primary_scenario,
            secondary_scenarios,
        )

        out.append(
            {
                "race_id": race_id,
                "horse_id": str(row[horse_col]),
                "horse_name": name.loc[idx],
                "base_score": None if base_score_col is None else float(base_score.loc[idx]),
                "base_rank": None if base_rank.loc[idx] >= 99 else int(base_rank.loc[idx]),
                "win_probability": None if win_prob.loc[idx] == 0 else float(win_prob.loc[idx]),
                "reasoning_score": reasoning,
                "scenario_fit_score": scenario_fit,
                "overlay_score": overlay,
                "fragility_score": fragility,
                "final_decision": decision,
                "win_paths": join_reasons(win_paths),
                "lose_paths": join_reasons(lose_paths or ["no major lose path detected"]),
                "favorable_scenarios": join_reasons(fav),
                "unfavorable_scenarios": join_reasons(unfav),
                "evidence_for": join_reasons(evidence_for + ([reason_labels.loc[idx]] if reason_labels.loc[idx] else [])),
                "evidence_against": join_reasons(evidence_against),
                "decision_reason": decision_reason,
                "scenario_role_reason": role_reason,
                "style_profile": _style_profile(front.loc[idx], high_late.loc[idx], late_strength),
                "_source_order": len(out),
                "_frame_no": float(frame.loc[idx]),
                "_popularity": float(popularity.loc[idx]),
            }
        )
    return out


def _overlay(rank: float, popularity: float, odds: float, n_paths: int) -> float:
    if popularity >= 99 and odds <= 0:
        return 0.0
    value = 0.0
    if rank <= 4 and popularity >= 6:
        value += 0.45
    if odds >= 10 and rank <= 5:
        value += 0.25
    if popularity <= 2 and n_paths <= 1:
        value -= 0.35
    return clip(value, -1.0, 1.0)


def _horse_decision(
    rank: float,
    reasoning: float,
    scenario_fit: float,
    overlay: float,
    fragility: float,
    popularity: float,
    favorable: list[str],
    unfavorable: list[str],
    active_scenarios: list[str],
    win_path_count: int,
) -> str:
    primary = active_scenarios[:1]
    secondary = active_scenarios[1:3]
    fav_set = set(favorable)
    unfav_set = set(unfavorable)
    primary_match = bool(fav_set & set(primary))
    primary_conflict = bool(unfav_set & set(primary))
    secondary_match = bool(fav_set & set(secondary))
    if win_path_count == 0:
        return "exclude"
    if not fav_set and rank > 5 and reasoning < 0.36 and scenario_fit < 0.36:
        return "exclude"
    if reasoning >= 0.64 and scenario_fit >= 0.35 and fragility < 0.28 and primary_match and not primary_conflict:
        return "core"
    if overlay > 0.25 and scenario_fit >= 0.34 and popularity >= 5 and bool(fav_set & set(active_scenarios)):
        return "upset"
    if secondary_match or (primary_conflict and reasoning >= 0.42) or (scenario_fit >= 0.42 and rank <= 5 and fragility < 0.45):
        return "backup"
    if reasoning >= 0.46 and fragility < 0.36 and not primary_conflict:
        return "backup"
    return "exclude"


def _decision_reason(
    decision: str,
    reasoning: float,
    fit: float,
    overlay: float,
    fragility: float,
    favorable: list[str],
    unfavorable: list[str],
    primary: list[str],
    secondary: list[str],
) -> str:
    fav = set(favorable)
    unfav = set(unfavorable)
    primary_match = sorted(fav & set(primary))
    primary_conflict = sorted(unfav & set(primary))
    secondary_match = sorted(fav & set(secondary))
    base = f"{decision}: reasoning={reasoning:.3f}, scenario_fit={fit:.3f}, overlay={overlay:.3f}, fragility={fragility:.3f}"
    if decision == "core":
        return f"{base}; primary scenario win path={primary_match}; low fragility keeps it in core"
    if decision == "backup":
        if primary_conflict and secondary_match:
            return f"{base}; not core because primary scenario conflict={primary_conflict}, remains backup via secondary scenario={secondary_match}"
        if primary_conflict:
            return f"{base}; not core because primary scenario conflict={primary_conflict}, but score/fit remains usable as backup"
        return f"{base}; backup because secondary scenario or score support is present without enough primary dominance"
    if decision == "upset":
        return f"{base}; upset because market overlay is positive and win path is scenario-specific={sorted(fav)}"
    return f"{base}; excluded because primary fit is weak or fragility/conflict is too high"


def _scenario_role_reason(
    decision: str,
    favorable: list[str],
    unfavorable: list[str],
    active_scenarios: list[str],
    overlay: float,
    popularity: float,
) -> str:
    primary = set(active_scenarios[:1])
    secondary = set(active_scenarios[1:3])
    fav = set(favorable)
    unfav = set(unfavorable)
    if decision == "core":
        return f"core because favorable_scenarios={sorted(fav & primary)} matched primary scenario={active_scenarios[:1]}"
    if decision == "backup":
        if fav & secondary:
            return f"backup because favorable_scenarios={sorted(fav & secondary)} matched secondary scenarios={active_scenarios[1:3]}"
        if unfav and fav:
            return f"backup despite scenario conflict; favorable={sorted(fav)}, unfavorable={sorted(unfav)}, active={active_scenarios[:3]}"
        return f"backup because score/rank support remains usable under active scenarios={active_scenarios[:3]}"
    if decision == "upset":
        return f"upset because overlay={overlay:.3f}, popularity={popularity:.0f}, and scenario-specific favorable={sorted(fav & set(active_scenarios))}"
    return f"exclude because no primary/secondary scenario fit was strong enough; favorable={sorted(fav)}, unfavorable={sorted(unfav)}"


def _fmt_rank(value: float) -> str:
    if pd.isna(value) or value >= 99:
        return "NA"
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.2f}"


def _feature(col: str | None, value: object) -> str:
    label = col or "missing_col"
    if isinstance(value, bool):
        rendered = str(value).lower()
    elif isinstance(value, (int, float)) and not pd.isna(value):
        rendered = _fmt_rank(float(value))
    else:
        rendered = str(value)
    return f"{label}={rendered}"


def _threshold(col: str | None, value: float, op: str, threshold: float, label: str) -> str:
    return f"{label}: {_feature(col, value)} {op} {_fmt_rank(threshold)}"


def _style_profile(front: bool, high_late: bool, late_strength: bool) -> str:
    if front and late_strength:
        return "front_with_late_cover"
    if front:
        return "front_only"
    if high_late:
        return "closer"
    return "neutral"
