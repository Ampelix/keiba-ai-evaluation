from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import pandas as pd


def _num(value: object, default: float = np.nan) -> float:
    try:
        if value is None or pd.isna(value):
            return float(default)
        if isinstance(value, str) and not value.strip():
            return float(default)
        return float(value)
    except Exception:
        return float(default)


def _clip01(value: float) -> float:
    if pd.isna(value):
        return np.nan
    return float(np.clip(value, 0.0, 1.0))


def _clip100(value: float) -> float:
    if pd.isna(value):
        return np.nan
    return float(np.clip(value, 0.0, 100.0))


def _score_proxy(row: pd.Series) -> float:
    for col in ("combined_score", "strength_score", "absolute_time_field_score"):
        if col in row.index:
            value = _num(row.get(col), np.nan)
            if np.isfinite(value):
                if 0.0 <= value <= 1.0:
                    return float(value * 100.0)
                if 1.0 < value <= 100.0:
                    return float(value)
    for col in ("model_score", "confidence_score", "win_rate", "top3_rate"):
        if col in row.index:
            value = _num(row.get(col), np.nan)
            if np.isfinite(value):
                if col in {"win_rate", "top3_rate"}:
                    return float(np.clip(value * 100.0, 0.0, 100.0))
                if col == "confidence_score":
                    return float(np.clip(value * 100.0, 0.0, 100.0))
                return float(np.clip(value, 0.0, 100.0))
    return 50.0


def _finish_label(actual_finish_position: object) -> str:
    pos = _num(actual_finish_position, np.nan)
    if not np.isfinite(pos) or pos <= 0:
        return "unknown"
    if pos == 1:
        return "win"
    if pos <= 3:
        return "top3"
    if pos <= 5:
        return "top5"
    return "other"


def _long_run_proxy(row: pd.Series) -> float:
    """
    Larger is better. We only use already available race-result columns.
    """
    last_3f = _num(row.get("last_3f"), np.nan)
    time_sec = _num(row.get("time_sec"), np.nan)
    finish = _num(row.get("actual_finish_position"), np.nan)
    score = 0.0
    if np.isfinite(last_3f):
        score += np.clip((36.0 - last_3f) / 8.0, 0.0, 0.45)
    if np.isfinite(time_sec):
        score += np.clip((120.0 - time_sec) / 30.0, 0.0, 0.35)
    if np.isfinite(finish):
        score += np.clip((6.0 - finish) / 10.0, 0.0, 0.20)
    return float(np.clip(score, 0.0, 1.0))


def _front_bias_proxy(row: pd.Series) -> float:
    first_corner = _num(row.get("first_corner_pos"), np.nan)
    last_corner = _num(row.get("last_corner_pos"), np.nan)
    if not np.isfinite(first_corner) and not np.isfinite(last_corner):
        return np.nan
    if np.isfinite(first_corner) and np.isfinite(last_corner):
        return float(np.clip((4.0 - first_corner) / 4.0 + (4.0 - last_corner) / 4.0, 0.0, 1.0) / 2.0)
    pos = first_corner if np.isfinite(first_corner) else last_corner
    return float(np.clip((4.0 - pos) / 4.0, 0.0, 1.0))


@dataclass
class HorseDistanceState:
    past_race_count: int = 0
    max_distance: float = np.nan
    max_good_distance: float = np.nan
    best_score_1600_or_less: float = np.nan
    best_score_1800_or_more: float = np.nan
    best_score_2000_or_more: float = np.nan
    extension_attempts: int = 0
    extension_successes: int = 0
    shortening_attempts: int = 0
    shortening_successes: int = 0
    extension_finish_sum: float = 0.0
    shortening_finish_sum: float = 0.0
    extension_score_change_sum: float = 0.0
    shortening_score_change_sum: float = 0.0
    first_corner_sum: float = 0.0
    first_corner_count: int = 0
    last_corner_sum: float = 0.0
    last_corner_count: int = 0
    last3f_sum: float = 0.0
    last3f_count: int = 0
    time_sec_sum: float = 0.0
    time_sec_count: int = 0
    finish_sum: float = 0.0
    finish_count: int = 0
    last_distance: float = np.nan
    last_finish: float = np.nan
    last_score: float = np.nan
    last_first_corner: float = np.nan
    last_last_corner: float = np.nan
    last_last3f: float = np.nan
    last_time_sec: float = np.nan

    def update(self, row: pd.Series) -> None:
        distance = _num(row.get("distance"), np.nan)
        finish = _num(row.get("actual_finish_position"), np.nan)
        score = _score_proxy(row)
        first_corner = _num(row.get("first_corner_pos"), np.nan)
        last_corner = _num(row.get("last_corner_pos"), np.nan)
        last_3f = _num(row.get("last_3f"), np.nan)
        time_sec = _num(row.get("time_sec"), np.nan)

        if np.isfinite(distance):
            self.max_distance = distance if not np.isfinite(self.max_distance) else max(self.max_distance, distance)
        if np.isfinite(finish):
            self.finish_sum += finish
            self.finish_count += 1
            if finish <= 3 and np.isfinite(distance):
                self.max_good_distance = distance if not np.isfinite(self.max_good_distance) else max(self.max_good_distance, distance)
        if np.isfinite(score):
            if np.isfinite(distance):
                if distance <= 1600:
                    self.best_score_1600_or_less = score if not np.isfinite(self.best_score_1600_or_less) else max(self.best_score_1600_or_less, score)
                if distance >= 1800:
                    self.best_score_1800_or_more = score if not np.isfinite(self.best_score_1800_or_more) else max(self.best_score_1800_or_more, score)
                if distance >= 2000:
                    self.best_score_2000_or_more = score if not np.isfinite(self.best_score_2000_or_more) else max(self.best_score_2000_or_more, score)

        if np.isfinite(first_corner):
            self.first_corner_sum += first_corner
            self.first_corner_count += 1
        if np.isfinite(last_corner):
            self.last_corner_sum += last_corner
            self.last_corner_count += 1
        if np.isfinite(last_3f):
            self.last3f_sum += last_3f
            self.last3f_count += 1
        if np.isfinite(time_sec):
            self.time_sec_sum += time_sec
            self.time_sec_count += 1

        if np.isfinite(self.last_distance) and np.isfinite(distance):
            delta = distance - self.last_distance
            if delta > 0:
                self.extension_attempts += 1
                if np.isfinite(finish) and finish <= 3:
                    self.extension_successes += 1
                if np.isfinite(finish):
                    self.extension_finish_sum += finish
                if np.isfinite(score) and np.isfinite(self.last_score):
                    self.extension_score_change_sum += score - self.last_score
            elif delta < 0:
                self.shortening_attempts += 1
                if np.isfinite(finish) and finish <= 3:
                    self.shortening_successes += 1
                if np.isfinite(finish):
                    self.shortening_finish_sum += finish
                if np.isfinite(score) and np.isfinite(self.last_score):
                    self.shortening_score_change_sum += score - self.last_score

        self.last_distance = distance
        self.last_finish = finish
        self.last_score = score
        self.last_first_corner = first_corner
        self.last_last_corner = last_corner
        self.last_last3f = last_3f
        self.last_time_sec = time_sec
        self.past_race_count += 1


def normalize_distance_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    rename_map = {
        "target_race_id": "race_id",
        "finish_num": "actual_finish_position",
        "popular_rank": "popularity_rank",
        "odds_rank": "popularity_rank",
        "win_odds": "odds",
        "base_strength_score": "strength_score",
        "base_absolute_time_field_score": "absolute_time_field_score",
    }
    out = out.rename(columns={k: v for k, v in rename_map.items() if k in out.columns})
    required = {"race_id", "horse_id"}
    missing = required - set(out.columns)
    if missing:
        raise ValueError(f"distance feature frame missing required columns: {sorted(missing)}")
    if "race_date" in out.columns:
        out["race_date"] = pd.to_datetime(out["race_date"], errors="coerce")
    else:
        out["race_date"] = pd.NaT
    for col in [
        "distance",
        "first_corner_pos",
        "last_corner_pos",
        "time_sec",
        "last_3f",
        "actual_finish_position",
        "popularity_rank",
        "odds",
        "odds_numeric",
        "combined_score",
        "strength_score",
        "absolute_time_field_score",
        "model_rank",
        "confidence_score",
    ]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    if "popularity_rank" not in out.columns and "popularity" in out.columns:
        out["popularity_rank"] = pd.to_numeric(out["popularity"], errors="coerce")
    if "odds_numeric" not in out.columns and "odds" in out.columns:
        out["odds_numeric"] = pd.to_numeric(out["odds"], errors="coerce")
    if "combined_score" not in out.columns and "strength_score" in out.columns:
        out["combined_score"] = pd.to_numeric(out["strength_score"], errors="coerce")
    if "strength_score" not in out.columns and "combined_score" in out.columns:
        out["strength_score"] = pd.to_numeric(out["combined_score"], errors="coerce")
    if "absolute_time_field_score" not in out.columns:
        out["absolute_time_field_score"] = np.nan
    if "distance" not in out.columns:
        out["distance"] = np.nan
    if "horse_no" in out.columns:
        out["horse_no"] = out["horse_no"].astype(str)
    else:
        out["horse_no"] = ""
    if "horse_name" in out.columns:
        out["horse_name"] = out["horse_name"].astype(str)
    else:
        out["horse_name"] = ""
    return out


def distance_feature_columns() -> list[str]:
    return [
        "current_distance",
        "past_race_count",
        "past_max_distance",
        "past_max_good_distance",
        "distance_gap_to_past_max_distance",
        "distance_gap_to_past_good_distance",
        "best_score_1600_or_less",
        "best_score_1800_or_more",
        "best_score_2000_or_more",
        "distance_extension_count",
        "distance_extension_success_rate",
        "distance_shortening_count",
        "distance_shortening_success_rate",
        "distance_extension_avg_finish",
        "distance_shortening_avg_finish",
        "distance_extension_avg_score_change",
        "distance_shortening_avg_score_change",
        "last_run_distance",
        "last_run_finish",
        "last_run_score",
        "last_run_last_3f",
        "last_run_first_corner_pos",
        "last_run_last_corner_pos",
        "last_run_time_sec",
        "avg_first_corner_pos",
        "avg_last_corner_pos",
        "avg_last_3f",
        "avg_time_sec",
        "avg_finish",
        "corner_gain",
        "front_position_bias",
        "sustained_speed_proxy",
        "settling_proxy",
        "course_distance_factor",
        "distance_extension_score",
        "distance_shortening_score",
        "market_overvaluation_score",
        "base_ability_rating",
        "distance_endurance_score",
        "distance_fade_score",
        "distance_speed_limit_score",
        "distance_profile_label",
        "distance_profile_reason",
        "stamina_score",
        "distance_risk_score",
        "distance_retention_rate",
        "projected_distance_rating",
    ]


def _derive_row_features(row: pd.Series, state: HorseDistanceState) -> dict[str, object]:
    current_distance = _num(row.get("distance"), np.nan)
    current_score = _score_proxy(row)
    current_finish = _num(row.get("actual_finish_position"), np.nan)
    last_distance = state.last_distance
    last_finish = state.last_finish
    last_score = state.last_score
    last_first_corner = state.last_first_corner
    last_last_corner = state.last_last_corner
    last_last3f = state.last_last3f
    last_time_sec = state.last_time_sec
    past_max_distance = state.max_distance
    past_max_good_distance = state.max_good_distance
    best_score_1600_or_less = state.best_score_1600_or_less
    best_score_1800_or_more = state.best_score_1800_or_more
    best_score_2000_or_more = state.best_score_2000_or_more

    if np.isfinite(past_max_distance):
        distance_gap_to_past_max_distance = current_distance - past_max_distance
    else:
        distance_gap_to_past_max_distance = np.nan
    if np.isfinite(past_max_good_distance):
        distance_gap_to_past_good_distance = current_distance - past_max_good_distance
    else:
        distance_gap_to_past_good_distance = np.nan

    past_max_good_distance = past_max_good_distance if np.isfinite(past_max_good_distance) else past_max_distance

    ext_attempts = max(state.extension_attempts, 0)
    sh_attempts = max(state.shortening_attempts, 0)
    ext_success_rate = state.extension_successes / ext_attempts if ext_attempts > 0 else np.nan
    sh_success_rate = state.shortening_successes / sh_attempts if sh_attempts > 0 else np.nan
    ext_avg_finish = state.extension_finish_sum / ext_attempts if ext_attempts > 0 else np.nan
    sh_avg_finish = state.shortening_finish_sum / sh_attempts if sh_attempts > 0 else np.nan
    ext_avg_score_change = state.extension_score_change_sum / ext_attempts if ext_attempts > 0 else np.nan
    sh_avg_score_change = state.shortening_score_change_sum / sh_attempts if sh_attempts > 0 else np.nan

    avg_first_corner_pos = state.first_corner_sum / state.first_corner_count if state.first_corner_count > 0 else np.nan
    avg_last_corner_pos = state.last_corner_sum / state.last_corner_count if state.last_corner_count > 0 else np.nan
    avg_last_3f = state.last3f_sum / state.last3f_count if state.last3f_count > 0 else np.nan
    avg_time_sec = state.time_sec_sum / state.time_sec_count if state.time_sec_count > 0 else np.nan
    avg_finish = state.finish_sum / state.finish_count if state.finish_count > 0 else np.nan

    if np.isfinite(avg_first_corner_pos) and np.isfinite(avg_last_corner_pos):
        corner_gain = avg_first_corner_pos - avg_last_corner_pos
    else:
        corner_gain = np.nan

    if np.isfinite(avg_first_corner_pos):
        front_position_bias = float(np.clip((4.0 - avg_first_corner_pos) / 4.0, 0.0, 1.0))
    else:
        front_position_bias = np.nan

    if np.isfinite(avg_last_3f):
        sustained_speed_proxy = float(np.clip((36.0 - avg_last_3f) / 8.0, 0.0, 1.0))
    else:
        sustained_speed_proxy = np.nan

    if np.isfinite(front_position_bias):
        settling_proxy = float(np.clip(1.0 - 0.55 * front_position_bias + 0.25 * (ext_success_rate if np.isfinite(ext_success_rate) else 0.0), 0.0, 1.0))
    else:
        settling_proxy = float(np.clip(0.55 + 0.25 * (ext_success_rate if np.isfinite(ext_success_rate) else 0.0), 0.0, 1.0))

    if np.isfinite(distance_gap_to_past_good_distance):
        course_distance_factor = float(np.clip(1.0 - max(distance_gap_to_past_good_distance, 0.0) / 1200.0, 0.20, 1.0))
    else:
        course_distance_factor = 0.60 if not np.isfinite(past_max_good_distance) else 0.80

    distance_extension_score = float(np.clip(0.50 + 0.25 * (ext_success_rate if np.isfinite(ext_success_rate) else 0.0) + 0.25 * (sustained_speed_proxy if np.isfinite(sustained_speed_proxy) else 0.0), 0.0, 1.0))
    distance_shortening_score = float(np.clip(0.50 + 0.25 * (sh_success_rate if np.isfinite(sh_success_rate) else 0.0) + 0.25 * (sustained_speed_proxy if np.isfinite(sustained_speed_proxy) else 0.0), 0.0, 1.0))

    base_ability_rating = current_score if np.isfinite(current_score) else 50.0
    if base_ability_rating <= 1.0:
        base_ability_rating *= 100.0
    base_ability_rating = float(np.clip(base_ability_rating, 0.0, 100.0))

    stamina_score = float(
        np.clip(
            100.0
            * (
                0.30 * (0.0 if not np.isfinite(past_max_good_distance) else np.clip(past_max_good_distance / max(current_distance, 1.0), 0.0, 1.0))
                + 0.18 * (ext_success_rate if np.isfinite(ext_success_rate) else 0.40)
                + 0.12 * (sh_success_rate if np.isfinite(sh_success_rate) else 0.40)
                + 0.14 * (sustained_speed_proxy if np.isfinite(sustained_speed_proxy) else 0.50)
                + 0.12 * (settling_proxy if np.isfinite(settling_proxy) else 0.50)
                + 0.10 * (distance_extension_score if np.isfinite(distance_extension_score) else 0.50)
                + 0.04 * (distance_shortening_score if np.isfinite(distance_shortening_score) else 0.50)
            ),
            0.0,
            100.0,
        )
    )

    history_quality = 0.0
    if state.past_race_count > 0:
        history_quality = float(np.clip(state.past_race_count / 6.0, 0.0, 1.0))

    distance_retention_rate = float(
        np.clip(
            0.20
            + 0.25 * (stamina_score / 100.0)
            + 0.15 * (ext_success_rate if np.isfinite(ext_success_rate) else 0.35)
            + 0.10 * (sh_success_rate if np.isfinite(sh_success_rate) else 0.35)
            + 0.15 * (settling_proxy if np.isfinite(settling_proxy) else 0.50)
            + 0.10 * (sustained_speed_proxy if np.isfinite(sustained_speed_proxy) else 0.50)
            + 0.05 * history_quality,
            0.0,
            1.0,
        )
    )

    projected_distance_rating = float(
        np.clip(
            base_ability_rating
            * max(distance_retention_rate, 0.0)
            * max(settling_proxy if np.isfinite(settling_proxy) else 0.6, 0.20)
            * max(sustained_speed_proxy if np.isfinite(sustained_speed_proxy) else 0.6, 0.20)
            * max(course_distance_factor, 0.20),
            0.0,
            100.0,
        )
    )
    distance_risk_score = float(np.clip(100.0 - projected_distance_rating, 0.0, 100.0))

    pop_rank = _num(row.get("popularity_rank"), np.nan)
    odds = _num(row.get("odds_numeric"), np.nan)
    market_pressure = 0.0
    if np.isfinite(pop_rank):
        market_pressure = float(np.clip((7.0 - pop_rank) / 6.0, 0.0, 1.0))
    elif np.isfinite(odds):
        market_pressure = float(np.clip((15.0 - odds) / 12.0, 0.0, 1.0))
    market_overvaluation_score = float(
        np.clip(market_pressure * max(distance_risk_score / 100.0, 0.0), 0.0, 1.0)
    )

    distance_extension_score_change = float(ext_avg_score_change if np.isfinite(ext_avg_score_change) else 0.0)
    distance_shortening_score_change = float(sh_avg_score_change if np.isfinite(sh_avg_score_change) else 0.0)
    current_delta_distance = current_distance - last_distance if np.isfinite(current_distance) and np.isfinite(last_distance) else np.nan
    current_score_delta = current_score - last_score if np.isfinite(current_score) and np.isfinite(last_score) else np.nan

    endurance_parts = [
        stamina_score / 100.0,
        distance_retention_rate,
        settling_proxy if np.isfinite(settling_proxy) else 0.5,
        sustained_speed_proxy if np.isfinite(sustained_speed_proxy) else 0.5,
        distance_extension_score if np.isfinite(distance_extension_score) else 0.5,
    ]
    distance_endurance_score = float(np.clip(np.mean(endurance_parts), 0.0, 1.0))

    fade_parts = [
        1.0 - (ext_success_rate if np.isfinite(ext_success_rate) else 0.35),
        1.0 - (settling_proxy if np.isfinite(settling_proxy) else 0.5),
        1.0 - (sustained_speed_proxy if np.isfinite(sustained_speed_proxy) else 0.5),
        1.0 if np.isfinite(ext_avg_finish) and ext_avg_finish > 5.0 else 0.0,
        1.0 if np.isfinite(ext_avg_score_change) and ext_avg_score_change < -5.0 else 0.0,
    ]
    distance_fade_score = float(np.clip(np.mean(fade_parts), 0.0, 1.0))

    speed_limit_parts = [
        1.0 if np.isfinite(past_max_good_distance) and past_max_good_distance <= 1600 else 0.0,
        1.0 if np.isfinite(best_score_1600_or_less) and best_score_1600_or_less >= 70.0 else 0.0,
        1.0 if np.isfinite(best_score_1800_or_more) and best_score_1800_or_more < 60.0 else 0.0,
        1.0 if np.isfinite(best_score_2000_or_more) and best_score_2000_or_more < 60.0 else 0.0,
        1.0 if np.isfinite(distance_gap_to_past_good_distance) and distance_gap_to_past_good_distance > 400 else 0.0,
    ]
    distance_speed_limit_score = float(np.clip(np.mean(speed_limit_parts), 0.0, 1.0))

    if distance_fade_score >= 0.65 or (
        np.isfinite(current_delta_distance)
        and current_delta_distance > 0
        and np.isfinite(current_finish)
        and current_finish > 5
        and (
            (np.isfinite(current_score_delta) and current_score_delta <= -5.0)
            or (np.isfinite(last_3f) and last_3f >= 37.0)
            or (np.isfinite(distance_gap_to_past_good_distance) and distance_gap_to_past_good_distance >= 400)
        )
    ) or (
        ext_attempts > 0
        and (
            (np.isfinite(ext_avg_finish) and ext_avg_finish >= 5.5)
            or (np.isfinite(ext_avg_score_change) and ext_avg_score_change <= -5.0)
        )
    ):
        distance_profile_label = "fades"
        distance_profile_reason = "延長時に失速しやすい"
    elif (
        np.isfinite(current_delta_distance)
        and current_delta_distance > 0
        and np.isfinite(current_finish)
        and current_finish <= 4
        and np.isfinite(current_distance)
        and current_distance >= 1800
        and (
            (np.isfinite(last_last3f) and last_last3f <= 35.5)
            or (np.isfinite(current_score_delta) and current_score_delta >= -5.0)
        )
    ) or (
        np.isfinite(current_finish)
        and current_finish <= 4
        and distance_endurance_score >= 0.60
        and np.isfinite(current_distance)
        and current_distance >= 1800
        and (np.isfinite(sustained_speed_proxy) and sustained_speed_proxy >= 0.35)
    ):
        distance_profile_label = "still_has_legs"
        distance_profile_reason = "距離をこなしても脚が残る"
    elif distance_endurance_score >= 0.60 and (
        (np.isfinite(sustained_speed_proxy) and sustained_speed_proxy >= 0.40)
        or (np.isfinite(avg_finish) and avg_finish <= 4.0)
        or (np.isfinite(last_finish) and last_finish <= 4.0)
        or (np.isfinite(past_max_good_distance) and past_max_good_distance >= current_distance)
    ):
        distance_profile_label = "still_has_legs"
        distance_profile_reason = "距離をこなしても脚が残る"
    elif distance_speed_limit_score >= 0.40:
        distance_profile_label = "speed_limited"
        distance_profile_reason = "スピード能力はあるが距離裏付けが薄い"
    else:
        distance_profile_label = "unknown"
        distance_profile_reason = "過去走情報だけでは断定しにくい"

    if not np.isfinite(past_max_good_distance):
        distance_warning = "距離実績が薄い"
    elif np.isfinite(distance_gap_to_past_good_distance) and distance_gap_to_past_good_distance > 400:
        distance_warning = "距離延長幅が大きい"
    elif np.isfinite(distance_gap_to_past_good_distance) and distance_gap_to_past_good_distance < -400:
        distance_warning = "大幅短縮"
    else:
        distance_warning = ""

    return {
        "current_distance": current_distance,
        "past_race_count": state.past_race_count,
        "past_max_distance": past_max_distance,
        "past_max_good_distance": past_max_good_distance,
        "distance_gap_to_past_max_distance": distance_gap_to_past_max_distance,
        "distance_gap_to_past_good_distance": distance_gap_to_past_good_distance,
        "best_score_1600_or_less": state.best_score_1600_or_less,
        "best_score_1800_or_more": state.best_score_1800_or_more,
        "best_score_2000_or_more": state.best_score_2000_or_more,
        "distance_extension_count": ext_attempts,
        "distance_extension_success_rate": ext_success_rate,
        "distance_shortening_count": sh_attempts,
        "distance_shortening_success_rate": sh_success_rate,
        "distance_extension_avg_finish": ext_avg_finish,
        "distance_shortening_avg_finish": sh_avg_finish,
        "distance_extension_avg_score_change": ext_avg_score_change,
        "distance_shortening_avg_score_change": sh_avg_score_change,
        "last_run_distance": last_distance,
        "last_run_finish": last_finish,
        "last_run_score": last_score,
        "last_run_last_3f": last_last3f,
        "last_run_first_corner_pos": last_first_corner,
        "last_run_last_corner_pos": last_last_corner,
        "last_run_time_sec": last_time_sec,
        "avg_first_corner_pos": avg_first_corner_pos,
        "avg_last_corner_pos": avg_last_corner_pos,
        "avg_last_3f": avg_last_3f,
        "avg_time_sec": avg_time_sec,
        "avg_finish": avg_finish,
        "corner_gain": corner_gain,
        "front_position_bias": front_position_bias,
        "sustained_speed_proxy": sustained_speed_proxy,
        "settling_proxy": settling_proxy,
        "course_distance_factor": course_distance_factor,
        "distance_extension_score": distance_extension_score,
        "distance_shortening_score": distance_shortening_score,
        "distance_extension_score_change": distance_extension_score_change,
        "distance_shortening_score_change": distance_shortening_score_change,
        "market_overvaluation_score": market_overvaluation_score,
        "base_ability_rating": base_ability_rating,
        "distance_endurance_score": distance_endurance_score,
        "distance_fade_score": distance_fade_score,
        "distance_speed_limit_score": distance_speed_limit_score,
        "distance_profile_label": distance_profile_label,
        "distance_profile_reason": distance_profile_reason,
        "stamina_score": stamina_score,
        "distance_risk_score": distance_risk_score,
        "distance_retention_rate": distance_retention_rate,
        "projected_distance_rating": projected_distance_rating,
        "distance_warning": distance_warning,
        "distance_success_flag": bool(np.isfinite(current_finish) and current_finish <= 3),
        "performance_drop_flag": bool(np.isfinite(last_score) and np.isfinite(current_score) and (last_score - current_score) > 12.0),
        "overbet_failure_flag": bool(np.isfinite(pop_rank) and pop_rank <= 3 and distance_risk_score >= 45.0 and np.isfinite(current_finish) and current_finish > 5),
    }


def compute_distance_history_features(df: pd.DataFrame) -> pd.DataFrame:
    out = normalize_distance_frame(df)
    if out.empty:
        return out
    out = out.sort_values(["race_date", "race_id", "horse_id"]).reset_index(drop=True)
    states: dict[str, HorseDistanceState] = {}
    feature_rows: list[dict[str, object]] = []
    for race_id, race in out.groupby("race_id", sort=False):
        race_indices = list(race.index)
        for idx in race_indices:
            row = out.loc[idx]
            horse_id = str(row.get("horse_id"))
            state = states.setdefault(horse_id, HorseDistanceState())
            feature_rows.append(_derive_row_features(row, state))
        for idx in race_indices:
            row = out.loc[idx]
            horse_id = str(row.get("horse_id"))
            states[horse_id].update(row)
    features = pd.DataFrame(feature_rows, index=out.index)
    # Avoid duplicate column labels when the input frame already contains
    # previously computed distance features.
    out = out.drop(columns=[col for col in features.columns if col in out.columns], errors="ignore")
    return pd.concat([out, features], axis=1)


def summarize_distance_gaps(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    if out.empty:
        return out
    out["distance_warning"] = out.get("distance_warning", "").fillna("").astype(str)
    out["distance_warning"] = out["distance_warning"].replace({"nan": ""})
    return out
