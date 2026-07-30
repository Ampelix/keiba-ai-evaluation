from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from keiba_ai.features.base import normalize_probabilities

CLASS_FACTORS = {
    "newcomer": 0.85,
    "maiden": 0.90,
    "1win": 0.96,
    "2win": 1.00,
    "3win": 1.04,
    "listed": 1.08,
    "g3": 1.12,
    "g2": 1.16,
    "g1": 1.22,
}


def _safe_mean(values: pd.Series) -> float | None:
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    if numeric.empty:
        return None
    return float(numeric.mean())


def _finish_score(finish_position: pd.Series) -> pd.Series:
    finish = pd.to_numeric(finish_position, errors="coerce").clip(lower=1.0, upper=18.0)
    return (12.0 - finish) / 12.0


def _class_factor(race_class: pd.Series) -> pd.Series:
    return (
        race_class.fillna("unknown")
        .astype(str)
        .str.lower()
        .map(CLASS_FACTORS)
        .fillna(1.0)
        .astype(float)
    )


def _distance_time_index(frame: pd.DataFrame) -> pd.Series:
    distance = pd.to_numeric(frame.get("distance_m"), errors="coerce").replace(0, np.nan)
    finish_time = pd.to_numeric(frame.get("finish_time"), errors="coerce").replace(0, np.nan)
    speed = distance / finish_time
    standardized = speed / speed.median(skipna=True) if speed.notna().any() else speed
    return standardized.fillna(0.0).astype(float)


def _position_change_score(passing_positions: pd.Series) -> pd.Series:
    deltas: list[float] = []
    for value in passing_positions.fillna(""):
        tokens = pd.to_numeric(pd.Series(str(value).split("-")), errors="coerce").dropna()
        if len(tokens) < 2:
            deltas.append(0.0)
            continue
        deltas.append(float((tokens.iloc[0] - tokens.iloc[-1]) / max(len(tokens), 1)))
    return pd.Series(deltas, index=passing_positions.index, dtype=float)


def decay_weights(race_dates: pd.Series, anchor: pd.Timestamp, half_life_days: float = 180.0) -> pd.Series:
    dates = pd.to_datetime(race_dates, utc=True, errors="coerce")
    age_days = (anchor - dates).dt.days.clip(lower=0).fillna(365.0).astype(float)
    return pd.Series(np.exp(-np.log(2.0) * age_days / max(half_life_days, 1.0)), index=race_dates.index, dtype=float)


@dataclass
class AbilityFeatureSet:
    overall_ability: float
    early_speed: float | None
    acceleration: float | None
    sustained_speed: float | None
    late_speed: float | None
    deceleration_resistance: float | None
    pace_tolerance: float | None
    positional_flexibility: float | None
    consistency: float | None
    ability_uncertainty: float
    effective_sample_size: float
    warnings: list[str]
    derived_features: dict[str, float | None]


def build_ability_frame(records: list[dict[str, object]], as_of: pd.Timestamp) -> pd.DataFrame:
    frame = pd.DataFrame(records)
    if frame.empty:
        return frame
    frame["race_date"] = pd.to_datetime(frame.get("race_date"), utc=True, errors="coerce")
    frame["finish_score"] = _finish_score(frame.get("finish_position", pd.Series(dtype="float64")))
    frame["class_factor"] = _class_factor(frame.get("race_class", pd.Series(dtype="object")))
    frame["time_index"] = _distance_time_index(frame)
    frame["position_change_score"] = _position_change_score(frame.get("passing_positions", pd.Series(dtype="object")))
    frame["margin_score"] = (-pd.to_numeric(frame.get("margin"), errors="coerce").fillna(0.0)).clip(lower=-2.0, upper=2.0) / 2.0
    frame["field_strength"] = frame["class_factor"] * (1.0 + pd.to_numeric(frame.get("field_size"), errors="coerce").fillna(12.0) / 24.0)
    frame["weights"] = decay_weights(frame["race_date"], as_of)
    frame["class_adjusted_finish_index"] = frame["finish_score"] * frame["class_factor"]
    frame["margin_adjusted_performance"] = 0.7 * frame["finish_score"] + 0.3 * frame["margin_score"]
    frame["time_decay_performance"] = frame["margin_adjusted_performance"] * frame["weights"]
    frame["distance_normalized_time"] = frame["time_index"]
    frame["field_strength_adjusted_performance"] = frame["margin_adjusted_performance"] * frame["field_strength"]
    frame["bad_trip_robust_score"] = frame["margin_adjusted_performance"] + 0.15 * frame["position_change_score"].clip(lower=-1.0, upper=1.0)
    return frame


def summarize_ability(
    frame: pd.DataFrame,
    target_surface: str | None,
    target_going: str | None,
    global_prior: float,
) -> AbilityFeatureSet:
    if frame.empty:
        return AbilityFeatureSet(
            overall_ability=global_prior,
            early_speed=None,
            acceleration=None,
            sustained_speed=None,
            late_speed=None,
            deceleration_resistance=None,
            pace_tolerance=None,
            positional_flexibility=None,
            consistency=None,
            ability_uncertainty=0.95,
            effective_sample_size=0.0,
            warnings=["ability_prior_only"],
            derived_features={},
        )
    weights = pd.to_numeric(frame["weights"], errors="coerce").fillna(0.0)
    total_weight = float(weights.sum())
    squared = float((weights**2).sum())
    ess = 0.0 if squared <= 0 else total_weight**2 / squared

    def weighted_mean(column: str) -> float | None:
        values = pd.to_numeric(frame[column], errors="coerce")
        valid = values.notna() & weights.notna()
        if not valid.any():
            return None
        denom = float(weights.loc[valid].sum())
        if denom <= 0:
            return None
        return float(np.average(values.loc[valid], weights=weights.loc[valid]))

    finish_component = weighted_mean("class_adjusted_finish_index") or global_prior
    margin_component = weighted_mean("margin_adjusted_performance") or 0.0
    time_component = weighted_mean("distance_normalized_time") or 0.0
    field_strength_component = weighted_mean("field_strength_adjusted_performance") or 0.0
    robust_component = weighted_mean("bad_trip_robust_score") or 0.0
    recent_peak = float(pd.to_numeric(frame["field_strength_adjusted_performance"], errors="coerce").tail(3).max()) if not frame.empty else None
    consistency = None
    volatility = None
    performance = pd.to_numeric(frame["field_strength_adjusted_performance"], errors="coerce").dropna()
    if len(performance) >= 2:
        volatility = float(performance.std(ddof=0))
        consistency = float(max(0.0, 1.0 - min(volatility, 1.5)))
    recent_finish = pd.to_numeric(frame["class_adjusted_finish_index"], errors="coerce").tail(min(5, len(frame))).reset_index(drop=True)
    rising_form = None
    if len(recent_finish) >= 2:
        x = np.arange(len(recent_finish), dtype=float)
        rising_form = float(np.polyfit(x, recent_finish.to_numpy(dtype=float), 1)[0])
    surface_adjusted = None
    if target_surface is not None and "surface" in frame.columns:
        surface_rows = frame[frame["surface"].fillna("").astype(str).eq(str(target_surface))]
        surface_adjusted = weighted_mean("field_strength_adjusted_performance") if surface_rows.empty else _safe_mean(surface_rows["field_strength_adjusted_performance"])
    going_adjusted = None
    if target_going is not None and "going" in frame.columns:
        going_rows = frame[frame["going"].fillna("").astype(str).eq(str(target_going))]
        going_adjusted = weighted_mean("field_strength_adjusted_performance") if going_rows.empty else _safe_mean(going_rows["field_strength_adjusted_performance"])
    layoff_gaps = frame["race_date"].sort_values().diff().dt.days.dropna()
    layoff_adjusted = None if layoff_gaps.empty else float(finish_component - min(layoff_gaps.mean(), 180.0) / 720.0)
    overall_raw = (
        0.28 * finish_component
        + 0.12 * margin_component
        + 0.16 * time_component
        + 0.18 * field_strength_component
        + 0.14 * robust_component
        + 0.07 * (recent_peak or 0.0)
        + 0.05 * (rising_form or 0.0)
    )
    shrink = min(0.85, ess / max(ess + 2.0, 1.0))
    overall_ability = float((1.0 - shrink) * global_prior + shrink * overall_raw)
    warnings: list[str] = []
    if ess < 2.0:
        warnings.append("ability_low_sample_shrinkage")
    position_change_value = weighted_mean("position_change_score")
    positional_flexibility = float(np.clip(0.5 + (position_change_value or 0.0), 0.0, 1.0))
    return AbilityFeatureSet(
        overall_ability=overall_ability,
        early_speed=None,
        acceleration=None,
        sustained_speed=time_component,
        late_speed=None,
        deceleration_resistance=None,
        pace_tolerance=None,
        positional_flexibility=positional_flexibility,
        consistency=consistency,
        ability_uncertainty=float(max(0.15, 0.95 - min(ess, 6.0) * 0.09 + (0.05 if volatility is None else 0.0))),
        effective_sample_size=ess,
        warnings=warnings,
        derived_features={
            "class_adjusted_finish_index": finish_component,
            "margin_adjusted_performance": margin_component,
            "time_decay_performance": weighted_mean("time_decay_performance"),
            "distance_normalized_time": time_component,
            "field_strength_adjusted_performance": field_strength_component,
            "recent_peak_ability": recent_peak,
            "consistency_score": consistency,
            "volatility_score": volatility,
            "bad_trip_robust_score": robust_component,
            "rising_form_indicator": rising_form,
            "layoff_adjusted_ability": layoff_adjusted,
            "surface_adjusted_ability": surface_adjusted,
            "going_adjusted_ability": going_adjusted,
        },
    )


def implied_role_probabilities(style_scores: dict[str, float]) -> dict[str, float]:
    return normalize_probabilities(style_scores)
