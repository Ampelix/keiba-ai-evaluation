from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from keiba_ai.config import AppConfig


def _normalize_by_race(frame: pd.DataFrame, values: pd.Series) -> pd.Series:
    clipped = pd.to_numeric(values, errors="coerce").fillna(0.0).clip(lower=1e-8)
    totals = clipped.groupby(frame["race_id"]).transform("sum").clip(lower=1e-8)
    return (clipped / totals).astype(float)


def _centered(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    fill_value = float(values.dropna().median()) if values.notna().any() else 0.0
    values = values.fillna(fill_value)
    return values - float(values.mean())


def _sigmoid(values: pd.Series) -> pd.Series:
    return pd.Series(1.0 / (1.0 + np.exp(-values.to_numpy(dtype=float))), index=values.index, dtype=float)


def ability_v3_signal(frame: pd.DataFrame, config: AppConfig) -> tuple[pd.Series, list[str]]:
    del config
    feature_names = [
        "ability_class_adjusted_finish_index",
        "ability_margin_adjusted_performance",
        "ability_time_decay_performance",
        "ability_distance_normalized_time",
        "ability_field_strength_adjusted_performance",
        "ability_recent_peak_ability",
        "ability_consistency_score",
        "ability_volatility_score",
        "ability_bad_trip_robust_score",
        "ability_rising_form_indicator",
        "ability_layoff_adjusted_ability",
        "ability_surface_adjusted_ability",
        "ability_going_adjusted_ability",
    ]
    active = [name for name in feature_names if name in frame.columns]
    if not active:
        return pd.to_numeric(frame["probability_no_market"], errors="coerce").fillna(0.0), []
    signal = pd.Series(0.0, index=frame.index, dtype=float)
    for feature_name in active:
        signal = signal + _centered(frame[feature_name])
    scaled = _sigmoid(signal / max(len(active), 1))
    base = pd.to_numeric(frame["probability_no_market"], errors="coerce").fillna(0.0)
    return _normalize_by_race(frame, base * (0.80 + 0.40 * scaled)), active


def pace_v3_signal(frame: pd.DataFrame, config: AppConfig) -> tuple[pd.Series, list[str]]:
    del config
    feature_names = [
        "pace_front_runner_count",
        "pace_pressure_index",
        "pace_leader_probability",
        "pace_pace_duel_risk",
        "pace_lone_leader_probability",
        "pace_closing_setup_probability",
        "pace_style_conflict_graph_score",
        "pace_gate_style_interaction",
        "pace_early_speed_competition",
        "pace_field_pace_entropy",
        "pace_expected_position",
        "pace_scenario_sensitivity",
    ]
    active = [name for name in feature_names if name in frame.columns]
    if not active:
        return pd.to_numeric(frame["probability_no_market"], errors="coerce").fillna(0.0), []
    signal = pd.Series(0.0, index=frame.index, dtype=float)
    for feature_name in active:
        weight = -1.0 if feature_name in {"pace_field_pace_entropy", "pace_pace_duel_risk"} else 1.0
        signal = signal + weight * _centered(frame[feature_name])
    scaled = _sigmoid(signal / max(len(active), 1))
    base = pd.to_numeric(frame["probability_no_market"], errors="coerce").fillna(0.0)
    return _normalize_by_race(frame, base * (0.82 + 0.36 * scaled)), active


def suitability_v3_signal(frame: pd.DataFrame, config: AppConfig) -> tuple[pd.Series, list[str]]:
    del config
    feature_names = [
        "suitability_distance_response_curve",
        "suitability_surface_response",
        "suitability_going_response",
        "suitability_course_family_response",
        "suitability_gate_bias_by_course_distance",
        "suitability_field_size_response",
        "suitability_carried_weight_response",
        "suitability_distance_stretch_cutback_indicator",
        "suitability_effective_sample_size",
    ]
    active = [name for name in feature_names if name in frame.columns]
    if not active:
        return pd.to_numeric(frame["probability_no_market"], errors="coerce").fillna(0.0), []
    signal = pd.Series(0.0, index=frame.index, dtype=float)
    for feature_name in active:
        signal = signal + _centered(frame[feature_name])
    scaled = _sigmoid(signal / max(len(active), 1))
    base = pd.to_numeric(frame["probability_no_market"], errors="coerce").fillna(0.0)
    return _normalize_by_race(frame, base * (0.84 + 0.32 * scaled)), active


def form_v3_signal(frame: pd.DataFrame, config: AppConfig) -> tuple[pd.Series, list[str]]:
    del config
    feature_names = [
        "form_recent_residual",
        "form_rest_effect",
        "form_race_interval_effect",
        "form_recent_stability",
        "form_recent_pace_load",
        "form_form_trend_slope",
        "form_last_trip_difficulty_proxy",
        "form_overuse_risk",
        "form_comeback_risk",
        "training_signal",
        "paddock_signal",
    ]
    active = [name for name in feature_names if name in frame.columns]
    if not active:
        return pd.to_numeric(frame["probability_no_market"], errors="coerce").fillna(0.0), []
    signal = pd.Series(0.0, index=frame.index, dtype=float)
    for feature_name in active:
        weight = -1.0 if feature_name in {"form_overuse_risk", "form_comeback_risk"} else 1.0
        signal = signal + weight * _centered(frame[feature_name])
    scaled = _sigmoid(signal / max(len(active), 1))
    base = pd.to_numeric(frame["probability_no_market"], errors="coerce").fillna(0.0)
    return _normalize_by_race(frame, base * (0.84 + 0.30 * scaled)), active


def ood_v3_signal(frame: pd.DataFrame, config: AppConfig) -> tuple[pd.Series, list[str], pd.Series, list[str]]:
    feature_names = [
        "race_ood_score",
        "race_similarity_data_scarcity",
    ]
    availability_columns = [
        column
        for column in frame.columns
        if column.endswith("_available") and "market" not in column.lower()
    ]
    uncertainty_columns = [
        column
        for column in frame.columns
        if column.endswith("_uncertainty") and "market" not in column.lower()
    ]
    active = [name for name in feature_names if name in frame.columns] + availability_columns[:8] + uncertainty_columns[:8]
    base = pd.to_numeric(frame["probability_no_market"], errors="coerce").fillna(0.0)
    ood = pd.to_numeric(frame.get("race_ood_score", pd.Series(0.0, index=frame.index)), errors="coerce").fillna(0.0).clip(lower=0.0, upper=1.0)
    scarcity = pd.to_numeric(frame.get("race_similarity_data_scarcity", pd.Series(0.0, index=frame.index)), errors="coerce").fillna(0.0).clip(lower=0.0, upper=1.0)
    availability = frame[availability_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0).mean(axis=1) if availability_columns else pd.Series(1.0, index=frame.index, dtype=float)
    uncertainty = frame[uncertainty_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0).mean(axis=1) if uncertainty_columns else pd.Series(0.0, index=frame.index, dtype=float)
    family_coverage = availability.clip(lower=0.0, upper=1.0)
    low_sample_gate = (1.0 - scarcity).clip(lower=0.25, upper=1.0)
    ood_penalty = (1.0 - config.experiments.ood_penalty_weight * ood).clip(lower=0.45, upper=1.0)
    missing_signal_penalty = (0.75 + 0.25 * family_coverage).clip(lower=0.5, upper=1.0)
    uncertainty_penalty = (1.0 - 0.15 * uncertainty.clip(lower=0.0, upper=1.0)).clip(lower=0.5, upper=1.0)
    confidence = (family_coverage * low_sample_gate * ood_penalty * uncertainty_penalty).clip(lower=0.0, upper=1.0)
    penalized = _normalize_by_race(frame, base * low_sample_gate * ood_penalty * missing_signal_penalty * uncertainty_penalty)
    race_counts = frame.groupby("race_id")["horse_id"].transform("count").clip(lower=1)
    uniform = (1.0 / race_counts).astype(float)
    flatten_weight = (1.0 - confidence).clip(lower=0.0, upper=0.75)
    adjusted = _normalize_by_race(frame, penalized * (1.0 - flatten_weight) + uniform * flatten_weight)
    reasons: list[str] = []
    if float(ood.mean()) > 0.20:
        reasons.append("ood_penalty")
    if float((1.0 - family_coverage).mean()) > 0.15:
        reasons.append("missing_signal_penalty")
    if float(scarcity.mean()) > 0.15:
        reasons.append("low_sample_gate")
    return adjusted, active, confidence, reasons


def all_nonmarket_v3_signal(frame: pd.DataFrame, config: AppConfig) -> tuple[pd.Series, list[str], dict[str, Any]]:
    base = pd.to_numeric(frame["probability_no_market"], errors="coerce").fillna(0.0)
    ability, ability_features = ability_v3_signal(frame, config)
    pace, pace_features = pace_v3_signal(frame, config)
    suitability, suitability_features = suitability_v3_signal(frame, config)
    form, form_features = form_v3_signal(frame, config)
    ood_adjusted, ood_features, confidence, reasons = ood_v3_signal(frame, config)
    blended = (
        0.18 * _normalize_by_race(frame, base)
        + 0.24 * ability
        + 0.20 * pace
        + 0.18 * suitability
        + 0.12 * form
        + 0.08 * ood_adjusted
    )
    blended = _normalize_by_race(frame, blended)
    metadata = {
        "confidence_mean": float(confidence.mean()),
        "do_not_overtrust_reasons": reasons,
    }
    return blended, ability_features + pace_features + suitability_features + form_features + ood_features, metadata
