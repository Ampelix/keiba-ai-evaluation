from __future__ import annotations

import json
import math
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd

from keiba_ai.agents.critic import CriticAgent
from keiba_ai.agents.explainer import ExplainerAgent
from keiba_ai.config import AppConfig
from keiba_ai.data.repository import DataRepository
from keiba_ai.data.snapshots import stable_hash
from keiba_ai.ensemble.integrator import (
    DEFAULT_ACTIVE_POLICY_NAME,
    Integrator,
    blend_active_probabilities,
    build_feature_manifest,
    derive_pure_market_probabilities,
    flatten_expert_outputs,
)
from keiba_ai.experts.base import Expert
from keiba_ai.orchestration.artifacts import save_bundle, save_run_log
from keiba_ai.orchestration.registry import build_experts
from keiba_ai.orchestration.validation import PredictionConsistencyValidator
from keiba_ai.schemas.expert import ExpertOutput, HorseExpertPrediction
from keiba_ai.schemas.feature import FeatureDomain, FeatureManifestEntry
from keiba_ai.schemas.prediction import (
    CalibrationAudit,
    DecisionSummary,
    FinalWinProbability,
    HorseDecisionCard,
    MarketActiveComparison,
    MarketComparisonSummary,
    MarketDisagreementRow,
    MarketFundamentalComparison,
    PredictionBundle,
    RankDistribution,
    ScenarioDecisionRow,
    ScenarioProbabilitySummary,
    UncertaintySummary,
    UpsetMetrics,
)
from keiba_ai.schemas.race import PaceScenario, SimilarRace
from keiba_ai.simulation.engine import SimulationEngine


def _safe_float(value: object) -> float | None:
    numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    return None if pd.isna(numeric) else float(numeric)


def _probability_map(scored: pd.DataFrame, horse_ids: list[str], column: str, fallback: dict[str, float] | None = None) -> dict[str, float]:
    mapping: dict[str, float] = {}
    for horse_id in horse_ids:
        if column in scored.columns:
            value = _safe_float(scored.loc[horse_id, column])
            if value is not None:
                mapping[horse_id] = value
                continue
        if fallback is not None:
            mapping[horse_id] = float(fallback.get(horse_id, 0.0))
    total = sum(mapping.values())
    if total > 0:
        mapping = {horse_id: float(value / total) for horse_id, value in mapping.items()}
    return mapping


def _normalize_probability_map(probabilities: dict[str, float], horse_ids: list[str]) -> dict[str, float]:
    values = {horse_id: max(0.0, float(probabilities.get(horse_id, 0.0))) for horse_id in horse_ids}
    total = sum(values.values())
    if total <= 0:
        uniform = 1.0 / max(len(horse_ids), 1)
        return {horse_id: uniform for horse_id in horse_ids}
    return {horse_id: float(value / total) for horse_id, value in values.items()}


def _entropy(probabilities: dict[str, float]) -> float | None:
    values = [float(value) for value in probabilities.values() if value is not None]
    if not values:
        return None
    if any(value < 0 for value in values):
        return None
    total = sum(values)
    if total <= 0:
        return None
    normalized = [value / total for value in values if value > 0]
    return float(-sum(value * math.log(value) for value in normalized))


def _normalized_entropy(probabilities: dict[str, float]) -> float | None:
    entropy = _entropy(probabilities)
    n = len(probabilities)
    if entropy is None or n <= 1:
        return None
    return float(entropy / math.log(n))


def _band_label(value: float | None, thresholds: list[float], labels: list[str]) -> str:
    numeric = _safe_float(value)
    if numeric is None:
        return "unknown"
    for threshold, label in zip(thresholds, labels, strict=True):
        if numeric <= threshold:
            return label
    return labels[-1] if labels else "unknown"


def _distance_band(distance_m: int | None) -> str:
    numeric = _safe_float(distance_m)
    if numeric is None:
        return "unknown"
    if numeric <= 1400:
        return "sprint"
    if numeric <= 1800:
        return "mile"
    if numeric <= 2200:
        return "intermediate"
    return "stayer"


def _field_size_band(field_size: int) -> str:
    if field_size <= 0:
        return "unknown"
    if field_size <= 8:
        return "small"
    if field_size <= 12:
        return "medium"
    if field_size <= 18:
        return "large"
    return "max"


def _favorite_strength_band(probabilities: dict[str, float]) -> str:
    top_probability = max((float(value) for value in probabilities.values()), default=0.0)
    return _band_label(top_probability, [0.20, 0.35, 0.50, 1.00], ["weak", "moderate", "strong", "dominant"])


def _market_entropy_band(probabilities: dict[str, float]) -> str:
    entropy = _entropy(probabilities)
    return _band_label(entropy, [1.2, 1.6, 2.0, 99.0], ["low", "mid", "high", "very_high"])


def _pace_pressure_band(value: float | None) -> str:
    return _band_label(value, [0.25, 0.45, 0.65, 1.0], ["low", "medium", "high", "extreme"])


def _family_mixture_context_map(
    race_surface: str | None,
    race_course: str | None,
    race_going: str | None,
    distance_m: int | None,
    field_size: int,
    pace_pressure: float | None,
    entropy_band: str,
    favorite_band: str,
    include_market_context: bool,
) -> dict[str, str]:
    context = {
        "surface": str(race_surface) if race_surface is not None else "unknown",
        "course": str(race_course) if race_course is not None else "unknown",
        "going": str(race_going) if race_going is not None else "unknown",
        "distance_band": _distance_band(distance_m),
        "field_size_band": _field_size_band(field_size),
        "pace_pressure_band": _pace_pressure_band(pace_pressure),
    }
    if include_market_context:
        context["market_entropy_band"] = entropy_band
        context["favorite_strength_band"] = favorite_band
    return context


def _rank_distribution_models(distribution: dict[str, dict[str, float]]) -> list[RankDistribution]:
    return [RankDistribution(horse_id=horse_id, rank_probabilities={rank: float(value) for rank, value in ranks.items()}) for horse_id, ranks in distribution.items()]


def _sinkhorn_submatrix(
    base: np.ndarray,
    row_targets: np.ndarray,
    col_targets: np.ndarray,
    iterations: int = 200,
) -> np.ndarray:
    matrix = np.where(np.isfinite(base) & (base > 0), base, 1.0)
    for _ in range(iterations):
        row_sums = matrix.sum(axis=1)
        row_scale = np.divide(row_targets, row_sums, out=np.ones_like(row_targets), where=row_sums > 0)
        matrix = (matrix.T * row_scale).T
        col_sums = matrix.sum(axis=0)
        col_scale = np.divide(col_targets, col_sums, out=np.ones_like(col_targets), where=col_sums > 0)
        matrix = matrix * col_scale
    return matrix


def _build_final_rank_distribution(
    horse_ids: list[str],
    final_probabilities: dict[str, float],
    base_distribution: dict[str, dict[str, float]],
) -> dict[str, dict[str, float]]:
    n_horses = len(horse_ids)
    if n_horses == 0:
        return {}
    if n_horses == 1:
        horse_id = horse_ids[0]
        return {horse_id: {"1": 1.0}}
    first_column = np.array([float(final_probabilities[horse_id]) for horse_id in horse_ids], dtype=float)
    row_targets = 1.0 - first_column
    col_targets = np.ones(n_horses - 1, dtype=float)
    base = np.array(
        [
            [float(base_distribution.get(horse_id, {}).get(str(rank), 0.0)) for rank in range(2, n_horses + 1)]
            for horse_id in horse_ids
        ],
        dtype=float,
    )
    submatrix = _sinkhorn_submatrix(base, row_targets, col_targets)
    distribution: dict[str, dict[str, float]] = {}
    for horse_index, horse_id in enumerate(horse_ids):
        ranks = {"1": float(first_column[horse_index])}
        for rank in range(2, n_horses + 1):
            ranks[str(rank)] = float(submatrix[horse_index, rank - 2])
        distribution[horse_id] = ranks
    return distribution


def _top_choice_margin(probabilities: dict[str, float]) -> float | None:
    if len(probabilities) < 2:
        return None
    ordered = sorted(probabilities.values(), reverse=True)
    return float(ordered[0] - ordered[1])


def _top_choice_instability(final_probabilities: dict[str, float], scenario_conditional: dict[str, dict[str, float]]) -> float | None:
    if not final_probabilities or not scenario_conditional:
        return None
    active_top = max(final_probabilities, key=lambda horse_id: final_probabilities[horse_id])
    winners = {
        max(probabilities, key=lambda horse_id: probabilities[horse_id])
        for probabilities in scenario_conditional.values()
        if probabilities
    }
    return 0.0 if winners == {active_top} else float(len(winners) / max(len(scenario_conditional), 1))


def _expert_disagreement(expert_outputs: list[ExpertOutput]) -> float | None:
    frame = pd.DataFrame(
        {
            output.expert_name: {prediction.horse_id: prediction.win_probability for prediction in output.predictions}
            for output in expert_outputs
            if output.predictions
        }
    )
    if frame.empty:
        return None
    return float(frame.std(axis=1, numeric_only=True).mean())


def _expert_probability_maps(horse_ids: list[str], expert_outputs: list[ExpertOutput]) -> dict[str, dict[str, float]]:
    output: dict[str, dict[str, float]] = {}
    for expert_output in expert_outputs:
        probabilities = {
            prediction.horse_id: float(prediction.win_probability)
            for prediction in expert_output.predictions
            if prediction.horse_id in horse_ids and prediction.win_probability is not None
        }
        if probabilities:
            output[expert_output.expert_name] = _normalize_probability_map(probabilities, horse_ids)
    return output


def _family_mixture_probability(
    horse_ids: list[str],
    base_probability_map: dict[str, float],
    expert_probability_maps: dict[str, dict[str, float]],
    include_market: bool,
    config: AppConfig,
    context: dict[str, float | None] | None = None,
    prior_weights: dict[str, float] | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    normalized_base = _normalize_probability_map(base_probability_map, horse_ids)
    if not config.experiments.family_mixture_enabled:
        return normalized_base, {"base_integrator": 1.0}
    eligible_experts = [
        expert_name
        for expert_name in sorted(expert_probability_maps)
        if include_market or expert_name != "market"
    ]
    if not eligible_experts:
        return normalized_base, {"base_integrator": 1.0}
    base_weight = float(config.experiments.family_mixture_base_weight)
    expert_total_weight = float(config.experiments.family_mixture_expert_weight_total)
    dynamic_enabled = bool(config.experiments.family_mixture_dynamic_enabled)
    raw_expert_weights = {expert_name: 1.0 for expert_name in eligible_experts}
    for expert_name in eligible_experts:
        if prior_weights and expert_name in prior_weights:
            raw_expert_weights[expert_name] *= max(0.25, float(prior_weights[expert_name]))
    if dynamic_enabled:
        pace_pressure = _safe_float((context or {}).get("pace_pressure"))
        market_concentration = _safe_float((context or {}).get("market_concentration"))
        entropy = _safe_float((context or {}).get("active_normalized_entropy"))
        for expert_name in eligible_experts:
            weight = 1.0
            if expert_name == "pace" and pace_pressure is not None:
                weight *= 1.0 + max(0.0, pace_pressure - 0.35) * 1.2
            if expert_name == "uncertainty" and entropy is not None:
                weight *= 1.0 + max(0.0, entropy - 0.55) * 1.4
            if expert_name == "market" and market_concentration is not None:
                weight *= max(0.45, 1.0 - max(0.0, market_concentration - 0.45) * 1.1)
            if expert_name in {"ability", "suitability"} and market_concentration is not None:
                weight *= 1.0 + max(0.0, market_concentration - 0.35) * 0.5
            if expert_name == "form" and entropy is not None:
                weight *= 1.0 + max(0.0, entropy - 0.50) * 0.6
            raw_expert_weights[expert_name] = weight
    raw_total = sum(raw_expert_weights.values())
    normalized_expert_weights = {
        expert_name: (expert_total_weight * raw_weight / raw_total if raw_total > 0 else expert_total_weight / max(len(eligible_experts), 1))
        for expert_name, raw_weight in raw_expert_weights.items()
    }
    combined = {horse_id: base_weight * normalized_base.get(horse_id, 0.0) for horse_id in horse_ids}
    weights = {"base_integrator": base_weight}
    for expert_name in eligible_experts:
        weights[expert_name] = normalized_expert_weights[expert_name]
        expert_map = _normalize_probability_map(expert_probability_maps[expert_name], horse_ids)
        for horse_id in horse_ids:
            combined[horse_id] += normalized_expert_weights[expert_name] * expert_map.get(horse_id, 0.0)
    return _normalize_probability_map(combined, horse_ids), weights


def _normalize_family_prior_name(expert_name: str) -> str:
    name_map = {
        "form_and_trip": "form",
    }
    return name_map.get(expert_name, expert_name)


def _load_family_mixture_prior_rows(config: AppConfig) -> dict[str, dict[str, object]]:
    if not config.experiments.family_mixture_use_oof_priors:
        return {}
    json_path = config.paths.artifact_dir / "backtests" / "latest" / "family_slice_prior.json"
    if json_path.exists():
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            payload = {}
        families = payload.get("families", {}) if isinstance(payload, dict) else {}
        if isinstance(families, dict) and families:
            output: dict[str, dict[str, object]] = {}
            for expert_name, values in families.items():
                if not isinstance(values, dict):
                    continue
                normalized_name = _normalize_family_prior_name(str(expert_name))
                output[normalized_name] = {
                    "base_score": float(pd.to_numeric(pd.Series([values.get("base_score")]), errors="coerce").fillna(0.05).iloc[0]),
                    "useful_slices": ",".join(str(item) for item in values.get("useful_slices", []) if item),
                    "harmful_slices": ",".join(str(item) for item in values.get("harmful_slices", []) if item),
                    "slice_adjustments": values.get("slice_adjustments", {}),
                }
            if output:
                return output
    path = config.paths.artifact_dir / "backtests" / "latest" / "expert_contribution.csv"
    if not path.exists():
        return {}
    try:
        frame = pd.read_csv(path)
    except Exception:  # noqa: BLE001
        return {}
    rows: dict[str, dict[str, object]] = {}
    for row in frame.to_dict(orient="records"):
        expert_name = str(row.get("expert_name", "")).strip()
        if not expert_name:
            continue
        mapped = _normalize_family_prior_name(expert_name)
        top1 = _safe_float(row.get("standalone_top1")) or 0.0
        top3 = _safe_float(row.get("standalone_top3")) or 0.0
        corr = _safe_float(row.get("correlation_with_final")) or 0.0
        avg_weight = _safe_float(row.get("average_feature_weight")) or 0.0
        missing_rate = _safe_float(row.get("missing_rate")) or 0.0
        score = 0.45 * top1 + 0.25 * top3 + 0.20 * max(0.0, corr) + 0.10 * max(0.0, avg_weight) - 0.20 * missing_rate
        rows[mapped] = {
            "base_score": max(0.05, float(score)),
            "useful_slices": str(row.get("useful_slices") or ""),
            "harmful_slices": str(row.get("harmful_slices") or ""),
            "slice_adjustments": {},
        }
    return rows


def _slice_match_score(slice_spec: str, race_context: dict[str, str]) -> float:
    score = 0.0
    tokens = [token.strip() for token in str(slice_spec).split(",") if token.strip()]
    for token in tokens:
        if "=" not in token:
            continue
        key, value = token.split("=", 1)
        key = key.strip()
        value = value.strip()
        if race_context.get(key) == value:
            score += 1.0
    return score


def _family_mixture_priors_for_race(
    config: AppConfig,
    race_context: dict[str, str],
) -> tuple[dict[str, float], dict[str, dict[str, object]]]:
    prior_rows = _load_family_mixture_prior_rows(config)
    if not prior_rows:
        return {}, {}
    adjusted: dict[str, float] = {}
    diagnostics: dict[str, dict[str, object]] = {}
    for expert_name, payload in prior_rows.items():
        base_score = _safe_float(payload.get("base_score", 0.05)) or 0.05
        useful = str(payload.get("useful_slices") or "")
        harmful = str(payload.get("harmful_slices") or "")
        useful_match = _slice_match_score(useful, race_context)
        harmful_match = _slice_match_score(harmful, race_context)
        slice_adjustments = payload.get("slice_adjustments", {})
        matched_slice_adjustments: dict[str, float] = {}
        if isinstance(slice_adjustments, dict):
            for token, factor in slice_adjustments.items():
                token_text = str(token).strip()
                if not token_text or "=" not in token_text:
                    continue
                key, value = token_text.split("=", 1)
                if race_context.get(key.strip()) != value.strip():
                    continue
                numeric_factor = _safe_float(factor)
                if numeric_factor is None:
                    continue
                matched_slice_adjustments[token_text] = float(np.clip(numeric_factor, 0.70, 1.30))
        slice_adjustment_factor = float(np.prod(list(matched_slice_adjustments.values()))) if matched_slice_adjustments else 1.0
        adjusted_score = base_score * (1.0 + 0.15 * useful_match) * max(0.70, 1.0 - 0.10 * harmful_match) * slice_adjustment_factor
        adjusted[expert_name] = adjusted_score
        diagnostics[expert_name] = {
            "base_score": base_score,
            "adjusted_score": adjusted_score,
            "useful_slices": useful,
            "harmful_slices": harmful,
            "useful_match_score": useful_match,
            "harmful_match_score": harmful_match,
            "race_context": race_context,
            "matched_slice_adjustments": matched_slice_adjustments,
            "slice_adjustment_factor": slice_adjustment_factor,
        }
    total = sum(adjusted.values())
    normalized = {expert_name: float(value / total) for expert_name, value in adjusted.items()} if total > 0 else {}
    return normalized, diagnostics


def _candidate_shortlist_size(field_size: int) -> int:
    if field_size <= 0:
        return 0
    if field_size <= 5:
        return min(field_size, 2)
    if field_size <= 9:
        return min(field_size, 3)
    return min(field_size, 4)


def _expert_shortlist_size(expert_name: str, field_size: int) -> int:
    base_size = _candidate_shortlist_size(field_size)
    if expert_name == "pace":
        return min(field_size, max(3, base_size))
    if expert_name in {"ability", "form", "suitability"}:
        return min(field_size, max(3, base_size))
    if expert_name in {"market", "uncertainty"}:
        return min(field_size, max(2, base_size - 1 if base_size > 2 else base_size))
    if expert_name == "track_bias":
        return min(field_size, max(2, base_size - 1))
    return min(field_size, base_size)


def _prediction_priority(prediction: HorseExpertPrediction) -> float | None:
    return _safe_float(prediction.win_probability if prediction.win_probability is not None else prediction.score)


def _prediction_feature(prediction: HorseExpertPrediction, key: str) -> float | None:
    return _safe_float(prediction.feature_contributions.get(key))


def _prediction_scenario(prediction: HorseExpertPrediction, key: str) -> float | None:
    return _safe_float(prediction.scenario_probabilities.get(key))


def _dedupe_horse_ids(horse_ids: list[str], limit: int) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for horse_id in horse_ids:
        if horse_id in seen:
            continue
        seen.add(horse_id)
        ordered.append(horse_id)
        if len(ordered) >= limit:
            break
    return ordered


def _top_horse_by(
    predictions: list[HorseExpertPrediction],
    scorer: Callable[[HorseExpertPrediction], float | None],
    excluded: set[str],
) -> str | None:
    ranked: list[tuple[str, float]] = []
    for prediction in predictions:
        if prediction.horse_id in excluded:
            continue
        value = scorer(prediction)
        numeric = _safe_float(value)
        if numeric is None:
            continue
        ranked.append((prediction.horse_id, numeric))
    if not ranked:
        return None
    ranked.sort(key=lambda item: (-item[1], item[0]))
    return ranked[0][0]


def _select_shortlist_for_expert(
    expert_name: str,
    predictions: list[HorseExpertPrediction],
    shortlist_size: int,
) -> tuple[list[str], str]:
    ranked: list[tuple[str, float]] = []
    for prediction in predictions:
        score = _prediction_priority(prediction)
        if score is None:
            continue
        ranked.append((prediction.horse_id, score))
    ranked.sort(key=lambda item: (-item[1], item[0]))
    if shortlist_size <= 0 or not ranked:
        return [], "empty"
    base_top = [horse_id for horse_id, _ in ranked[: max(1, min(shortlist_size, 2))]]
    excluded = set(base_top)
    if expert_name == "ability":
        rising = _top_horse_by(predictions, lambda p: _prediction_feature(p, "ability_rising_form_indicator"), excluded)
        peak = _top_horse_by(predictions, lambda p: _prediction_feature(p, "ability_recent_peak_ability"), excluded | ({rising} if rising else set()))
        return _dedupe_horse_ids([*base_top, *( [rising] if rising else [] ), *( [peak] if peak else [] )], shortlist_size), "top2_plus_rising_form_plus_peak_ability"
    if expert_name == "form":
        residual = _top_horse_by(predictions, lambda p: _prediction_feature(p, "recent_residual"), excluded)
        training = _top_horse_by(predictions, lambda p: _prediction_feature(p, "training_signal"), excluded | ({residual} if residual else set()))
        return _dedupe_horse_ids([*base_top, *( [residual] if residual else [] ), *( [training] if training else [] )], shortlist_size), "top2_plus_recent_residual_plus_training_signal"
    if expert_name == "suitability":
        gate_fit = _top_horse_by(predictions, lambda p: _prediction_feature(p, "gate_fit"), excluded)
        distance_fit = _top_horse_by(predictions, lambda p: _prediction_feature(p, "distance_fit"), excluded | ({gate_fit} if gate_fit else set()))
        return _dedupe_horse_ids([*base_top, *( [gate_fit] if gate_fit else [] ), *( [distance_fit] if distance_fit else [] )], shortlist_size), "top2_plus_gate_fit_plus_distance_fit"
    if expert_name == "pace":
        base_top = [ranked[0][0]]
        excluded = set(base_top)
        high_pace = _top_horse_by(predictions, lambda p: _prediction_scenario(p, "high_pace"), excluded)
        slow_pace = _top_horse_by(predictions, lambda p: _prediction_scenario(p, "slow_pace"), excluded | ({high_pace} if high_pace else set()))
        lone_leader = _top_horse_by(predictions, lambda p: _prediction_scenario(p, "lone_leader"), excluded | ({high_pace} if high_pace else set()) | ({slow_pace} if slow_pace else set()))
        return _dedupe_horse_ids([*base_top, *( [high_pace] if high_pace else [] ), *( [slow_pace] if slow_pace else [] ), *( [lone_leader] if lone_leader else [] )], shortlist_size), "top1_plus_high_pace_plus_slow_pace_plus_lone_leader"
    if expert_name == "track_bias":
        gate_bias = _top_horse_by(predictions, lambda p: _prediction_feature(p, "gate_bias"), excluded)
        style_bias = _top_horse_by(predictions, lambda p: _prediction_feature(p, "style_bias"), excluded | ({gate_bias} if gate_bias else set()))
        return _dedupe_horse_ids([*base_top, *( [gate_bias] if gate_bias else [] ), *( [style_bias] if style_bias else [] )], shortlist_size), "top2_plus_gate_bias_plus_style_bias"
    if expert_name == "uncertainty":
        ood = _top_horse_by(predictions, lambda p: _prediction_feature(p, "ood_score"), excluded)
        longshot = _top_horse_by(predictions, lambda p: _prediction_feature(p, "longshot_win_probability"), excluded | ({ood} if ood else set()))
        return _dedupe_horse_ids([*base_top, *( [ood] if ood else [] ), *( [longshot] if longshot else [] )], shortlist_size), "top2_plus_ood_plus_longshot_risk"
    if expert_name == "market":
        return [horse_id for horse_id, _ in ranked[:shortlist_size]], f"top_{shortlist_size}_by_market_probability"
    return [horse_id for horse_id, _ in ranked[:shortlist_size]], f"top_{shortlist_size}_by_win_probability_or_score"


def _expert_candidate_shortlists(
    horse_ids: list[str],
    expert_outputs: list[ExpertOutput],
) -> tuple[dict[str, list[str]], dict[str, dict[str, object]]]:
    shortlist_map: dict[str, list[str]] = {}
    detail_map: dict[str, dict[str, object]] = {}
    horse_id_set = set(horse_ids)
    for output in expert_outputs:
        shortlist_size = _expert_shortlist_size(output.expert_name, len(horse_ids))
        ranked_rows: list[tuple[str, float]] = []
        eligible_predictions: list[HorseExpertPrediction] = []
        for prediction in output.predictions:
            score = prediction.win_probability
            if score is None:
                score = prediction.score
            if prediction.horse_id not in horse_id_set:
                continue
            eligible_predictions.append(prediction)
            numeric = _safe_float(score)
            if numeric is None:
                continue
            ranked_rows.append((prediction.horse_id, numeric))
        ranked_rows.sort(key=lambda item: (-item[1], item[0]))
        shortlisted, selection_rule = _select_shortlist_for_expert(output.expert_name, eligible_predictions, shortlist_size)
        if not shortlisted:
            shortlisted = [horse_id for horse_id, _ in ranked_rows[:shortlist_size]]
            selection_rule = f"top_{shortlist_size}_by_win_probability_or_score"
        shortlist_map[output.expert_name] = shortlisted
        detail_map[output.expert_name] = {
            "candidate_horse_ids": shortlisted,
            "candidate_count": len(shortlisted),
            "field_size": len(horse_ids),
            "selection_rule": selection_rule,
        }
        output.metadata["candidate_shortlist_horse_ids"] = shortlisted
        output.metadata["candidate_shortlist_count"] = len(shortlisted)
        output.metadata["candidate_shortlist_rule"] = detail_map[output.expert_name]["selection_rule"]
    return shortlist_map, detail_map


def _candidate_vote_map(
    horse_ids: list[str],
    shortlist_map: dict[str, list[str]],
) -> dict[str, dict[str, object]]:
    vote_map: dict[str, dict[str, object]] = {horse_id: {"votes": 0, "experts": []} for horse_id in horse_ids}
    for expert_name, shortlisted in shortlist_map.items():
        for horse_id in shortlisted:
            if horse_id not in vote_map:
                continue
            votes = vote_map[horse_id].get("votes", 0)
            vote_map[horse_id]["votes"] = (_safe_float(votes) or 0.0) + 1.0
            cast = vote_map[horse_id]["experts"]
            if isinstance(cast, list):
                cast.append(expert_name)
    for _horse_id, payload in vote_map.items():
        cast = payload.get("experts", [])
        payload["experts"] = sorted(set(str(name) for name in cast)) if isinstance(cast, list) else []
    return vote_map


def _candidate_union_horse_ids(vote_map: dict[str, dict[str, object]]) -> list[str]:
    return sorted(horse_id for horse_id, payload in vote_map.items() if (_safe_float(payload.get("votes", 0)) or 0.0) > 0.0)


def _candidate_gate_factors(
    horse_ids: list[str],
    vote_map: dict[str, dict[str, object]],
    expert_count: int,
    outside_union_factor: float,
    single_vote_factor: float,
    multi_vote_boost: float,
) -> dict[str, float]:
    if expert_count <= 0:
        return {horse_id: 1.0 for horse_id in horse_ids}
    factors: dict[str, float] = {}
    for horse_id in horse_ids:
        votes = int(_safe_float(vote_map.get(horse_id, {}).get("votes", 0)) or 0.0)
        if votes <= 0:
            factors[horse_id] = outside_union_factor
            continue
        support = votes / expert_count
        factors[horse_id] = float(single_vote_factor + multi_vote_boost * support)
    return factors


def _apply_candidate_gate(frame: pd.DataFrame, probability_column: str, gate_map: dict[str, float]) -> pd.DataFrame:
    if probability_column not in frame.columns:
        return frame
    out = frame.copy()
    gated = pd.to_numeric(out[probability_column], errors="coerce").fillna(0.0) * out["horse_id"].map(gate_map).fillna(1.0)
    out[probability_column] = gated
    for _race_id, idxs in out.groupby("race_id").groups.items():
        total = float(pd.to_numeric(out.loc[idxs, probability_column], errors="coerce").fillna(0.0).sum())
        if total > 0:
            out.loc[idxs, probability_column] = pd.to_numeric(out.loc[idxs, probability_column], errors="coerce").fillna(0.0) / total
    return out


def _candidate_gate_policy_metadata(config: AppConfig) -> dict[str, object]:
    return {
        "enabled": bool(config.experiments.candidate_gate_enabled),
        "mode": str(config.experiments.candidate_gate_mode),
        "outside_union_factor": float(config.experiments.candidate_gate_outside_union_factor),
        "single_vote_factor": float(config.experiments.candidate_gate_single_vote_factor),
        "multi_vote_boost": float(config.experiments.candidate_gate_multi_vote_boost),
    }


def _family_mixture_policy_metadata(config: AppConfig) -> dict[str, object]:
    return {
        "enabled": bool(config.experiments.family_mixture_enabled),
        "base_weight": float(config.experiments.family_mixture_base_weight),
        "expert_weight_total": float(config.experiments.family_mixture_expert_weight_total),
        "dynamic_enabled": bool(config.experiments.family_mixture_dynamic_enabled),
        "use_oof_priors": bool(config.experiments.family_mixture_use_oof_priors),
    }


def _attach_candidate_provenance_columns(
    frame: pd.DataFrame,
    horse_ids: list[str],
    shortlist_map: dict[str, list[str]],
    vote_map: dict[str, dict[str, object]],
) -> pd.DataFrame:
    out = frame.copy()
    shortlist_sets = {expert_name: set(horses) for expert_name, horses in shortlist_map.items()}
    any_shortlisted = set().union(*shortlist_sets.values()) if shortlist_sets else set()
    out["candidate_any_shortlist"] = out["horse_id"].map(lambda horse_id: int(str(horse_id) in any_shortlisted))
    out["candidate_vote_count"] = out["horse_id"].map(
        lambda horse_id: int(_safe_float(vote_map.get(str(horse_id), {}).get("votes", 0)) or 0.0)
    )
    def _supporting_experts(horse_id: object) -> str:
        experts = vote_map.get(str(horse_id), {}).get("experts", [])
        return ",".join(str(name) for name in experts) if isinstance(experts, list) else ""

    out["candidate_supporting_experts"] = out["horse_id"].map(_supporting_experts)
    for expert_name, shortlisted in shortlist_sets.items():
        shortlisted_set = set(shortlisted)
        out[f"candidate_by_{expert_name}"] = out["horse_id"].map(lambda horse_id, s=shortlisted_set: int(str(horse_id) in s))
    return out


def _calibration_warning_messages(calibration_audit: dict[str, CalibrationAudit]) -> list[str]:
    warnings: list[str] = []
    for variant, audit in calibration_audit.items():
        if audit.warning_if_calibration_set_small:
            warnings.append(f"{variant}:{audit.warning_if_calibration_set_small}")
        if audit.warning_if_temperature_extreme:
            warnings.append(f"{variant}:{audit.warning_if_temperature_extreme}")
        if audit.warning_if_calibration_worsens_metrics:
            warnings.append(f"{variant}:{audit.warning_if_calibration_worsens_metrics}")
    return warnings


def _level_from_value(
    value: float | None,
    low_threshold: float,
    high_threshold: float,
    reverse: bool = False,
) -> str:
    if value is None:
        return "low" if reverse else "high"
    if reverse:
        if value >= high_threshold:
            return "low"
        if value >= low_threshold:
            return "medium"
        return "high"
    if value >= high_threshold:
        return "high"
    if value >= low_threshold:
        return "medium"
    return "low"


def _expert_prediction_lookup(expert_outputs: list[ExpertOutput], expert_name: str, horse_id: str) -> dict[str, object | None]:
    output = next((item for item in expert_outputs if item.expert_name == expert_name), None)
    if output is None:
        return {}
    prediction = next((item for item in output.predictions if item.horse_id == horse_id), None)
    return {} if prediction is None else dict(prediction.feature_contributions)


def _horse_evidence_ids(expert_outputs: list[ExpertOutput], horse_id: str) -> list[str]:
    evidence_ids: list[str] = []
    for output in expert_outputs:
        for evidence in output.evidence:
            if evidence.horse_id == horse_id or evidence.horse_id is None:
                evidence_ids.append(evidence.evidence_id)
    return sorted(set(evidence_ids))


def _format_summary(prefixes: list[str], contributions: dict[str, object | None]) -> str:
    parts: list[str] = []
    for prefix in prefixes:
        value = contributions.get(prefix)
        if value is None:
            continue
        numeric = _safe_float(value)
        if numeric is None:
            continue
        parts.append(f"{prefix}={numeric:.3f}")
    return ", ".join(parts) if parts else "insufficient_data"


def _factor_lists(expert_outputs: list[ExpertOutput], horse_id: str) -> tuple[list[str], list[str]]:
    scored_factors: list[tuple[str, float]] = []
    for output in expert_outputs:
        prediction = next((item for item in output.predictions if item.horse_id == horse_id), None)
        if prediction is None:
            continue
        for key, value in prediction.feature_contributions.items():
            numeric = _safe_float(value)
            if numeric is None:
                continue
            scored_factors.append((f"{output.expert_name}.{key}", numeric))
    positives = [f"{name}={value:.3f}" for name, value in sorted(scored_factors, key=lambda item: item[1], reverse=True)[:3] if value > 0]
    negatives = [f"{name}={value:.3f}" for name, value in sorted(scored_factors, key=lambda item: item[1])[:3] if value < 0]
    return positives, negatives


def _load_json_artifact(path: Path) -> Any | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


class KeibaAIPipeline:
    def __init__(
        self,
        config: AppConfig,
        repository: DataRepository,
        integrator: Integrator | None = None,
        experts: list[Expert] | None = None,
        bundle_id: str | None = None,
        model_manifest_hash: str | None = None,
        training_data_max_available_at: datetime | None = None,
        feature_manifest: list[FeatureManifestEntry] | None = None,
    ) -> None:
        self.config = config
        self.repository = repository
        self.integrator = integrator
        self.experts = experts or build_experts()
        self.bundle_id = bundle_id
        self.model_manifest_hash = model_manifest_hash
        self.training_data_max_available_at = training_data_max_available_at
        self.feature_manifest = feature_manifest or []
        self.critic = CriticAgent()
        self.explainer = ExplainerAgent()
        self.simulation = SimulationEngine(
            n_simulations=config.simulation.n_simulations,
            random_seed=config.simulation.random_seed,
        )
        self.validator = PredictionConsistencyValidator(strict=True)

    def fit_experts(self, training_tables: dict[str, pd.DataFrame]) -> None:
        for expert in self.experts:
            expert.fit(training_tables, context={"config": self.config})

    def _market_comparison(
        self,
        horse_ids: list[str],
        market_map: dict[str, float | None],
        final_probabilities: dict[str, float],
        no_market_raw: dict[str, float],
        no_market_calibrated: dict[str, float],
        active_variant: str,
    ) -> MarketComparisonSummary:
        market_vs_fundamental: list[MarketFundamentalComparison] = []
        market_vs_active: list[MarketActiveComparison] = []
        edge_candidates: list[str] = []
        for horse_id in horse_ids:
            market_probability = market_map.get(horse_id)
            fundamental_delta_raw = None if market_probability is None else no_market_raw[horse_id] - market_probability
            fundamental_delta_calibrated = None if market_probability is None else no_market_calibrated[horse_id] - market_probability
            fundamental_ratio = None
            if market_probability is not None and market_probability != 0.0:
                fundamental_ratio = float(no_market_calibrated[horse_id] / market_probability)
            overvalued = None if fundamental_delta_calibrated is None else fundamental_delta_calibrated < -0.03
            undervalued = None if fundamental_delta_calibrated is None else fundamental_delta_calibrated > 0.03
            confidence = float(max(0.0, 1.0 - abs(fundamental_delta_calibrated or 0.0) * 2.5))
            market_vs_fundamental.append(
                MarketFundamentalComparison(
                    horse_id=horse_id,
                    market_probability=market_probability,
                    fundamental_probability_no_market_raw=no_market_raw[horse_id],
                    fundamental_probability_no_market_calibrated=no_market_calibrated[horse_id],
                    fundamental_delta_raw=fundamental_delta_raw,
                    fundamental_delta_calibrated=fundamental_delta_calibrated,
                    fundamental_ratio=fundamental_ratio,
                    is_market_overvalued=overvalued,
                    is_market_undervalued=undervalued,
                    confidence=confidence,
                )
            )
            comparison_is_circular = active_variant.startswith("market")
            market_vs_active.append(
                MarketActiveComparison(
                    horse_id=horse_id,
                    market_probability=market_probability,
                    active_probability=final_probabilities[horse_id],
                    active_variant=active_variant,
                    active_delta=None if market_probability is None else final_probabilities[horse_id] - market_probability,
                    comparison_is_circular=comparison_is_circular,
                    warnings=["comparison_is_circular"] if comparison_is_circular else [],
                )
            )
            if undervalued:
                edge_candidates.append(horse_id)
        return MarketComparisonSummary(
            market_vs_fundamental=market_vs_fundamental,
            market_vs_active=market_vs_active,
            edge_candidate_horse_ids=edge_candidates,
        )

    def _uncertainty_summary(
        self,
        expert_outputs: list[ExpertOutput],
        final_probabilities: dict[str, float],
        no_market_probabilities: dict[str, float],
        market_probabilities: dict[str, float],
        scenario_summary: ScenarioProbabilitySummary,
        scenario_sensitivity: dict[str, float],
        similar_races: list[SimilarRace],
        market_comparison: MarketComparisonSummary,
    ) -> UncertaintySummary:
        active_entropy = _entropy(final_probabilities)
        no_market_entropy = _entropy(no_market_probabilities)
        market_entropy = _entropy(market_probabilities)
        scenario_entropy = _entropy(scenario_summary.expert_scenario_probabilities)
        favorite_loss_probability_market = None
        if market_probabilities:
            favorite_loss_probability_market = float(1.0 - max(market_probabilities.values()))
        favorite_loss_probability_no_market = None
        if no_market_probabilities:
            favorite_loss_probability_no_market = float(1.0 - max(no_market_probabilities.values()))
        longshot_threshold = 0.10
        longshot_win_probability_no_market = float(sum(prob for prob in no_market_probabilities.values() if prob <= longshot_threshold)) if no_market_probabilities else None
        longshot_win_probability_market = float(sum(prob for prob in market_probabilities.values() if prob <= longshot_threshold)) if market_probabilities else None
        deltas = [abs(item.fundamental_delta_calibrated or 0.0) for item in market_comparison.market_vs_fundamental if item.market_probability is not None]
        warnings: list[str] = []
        if active_entropy is None:
            warnings.append("active_entropy_unavailable")
        return UncertaintySummary(
            entropy=active_entropy,
            entropy_source="active_final_probability",
            active_entropy=active_entropy,
            active_normalized_entropy=_normalized_entropy(final_probabilities),
            no_market_entropy=no_market_entropy,
            no_market_normalized_entropy=_normalized_entropy(no_market_probabilities),
            market_entropy=market_entropy,
            market_normalized_entropy=_normalized_entropy(market_probabilities),
            scenario_entropy=scenario_entropy,
            scenario_variance=float(max((abs(value) for value in scenario_sensitivity.values()), default=0.0)) if scenario_sensitivity else None,
            top_choice_margin=_top_choice_margin(final_probabilities),
            top_choice_instability=_top_choice_instability(final_probabilities, scenario_summary.scenario_conditional_win_probabilities),
            expert_disagreement=_expert_disagreement(expert_outputs),
            ood_score=max((output.ood_score or 0.0 for output in expert_outputs), default=0.0),
            similarity_data_scarcity=float(max(0.0, 1.0 - min(len(similar_races), 5) / 5.0)),
            market_fundamental_divergence=float(np.mean(deltas)) if deltas else None,
            upset_metrics=UpsetMetrics(
                model_intrinsic_uncertainty=_normalized_entropy(final_probabilities),
                market_surprise_risk=_normalized_entropy(market_probabilities),
                longshot_win_probability_no_market=longshot_win_probability_no_market,
                longshot_win_probability_market=longshot_win_probability_market,
                favorite_loss_probability_market=favorite_loss_probability_market,
                favorite_loss_probability_no_market=favorite_loss_probability_no_market,
            ),
            warnings=sorted(set(warnings + [warning for output in expert_outputs for warning in output.warnings])),
        )

    def _scenario_decision_table(
        self,
        scenario_summary: ScenarioProbabilitySummary,
        pace_scenarios: list[PaceScenario],
    ) -> list[ScenarioDecisionRow]:
        scenario_by_name = {scenario.scenario_id: scenario for scenario in pace_scenarios}
        rows: list[ScenarioDecisionRow] = []
        for scenario_name, probabilities in scenario_summary.scenario_conditional_win_probabilities.items():
            ordered = sorted(probabilities.items(), key=lambda item: item[1], reverse=True)
            top_horse = ordered[0][0] if ordered else None
            scenario_probability = float(scenario_summary.expert_scenario_probabilities.get(scenario_name, 0.0))
            scenario_meta = scenario_by_name.get(scenario_name)
            rows.append(
                ScenarioDecisionRow(
                    scenario_name=scenario_name,
                    scenario_probability=scenario_probability,
                    top_horse=top_horse,
                    top3_horses=[horse_id for horse_id, _ in ordered[:3]],
                    horses_helped=[] if scenario_meta is None else scenario_meta.favored_horses,
                    horses_hurt=[] if scenario_meta is None else scenario_meta.disadvantaged_horses,
                    scenario_marginal_contribution=None if not ordered else float(scenario_probability * ordered[0][1]),
                    break_conditions=[] if scenario_meta is None else scenario_meta.break_conditions,
                )
            )
        return rows

    def _market_disagreement_table(
        self,
        market_comparison: MarketComparisonSummary,
        expert_outputs: list[ExpertOutput],
    ) -> list[MarketDisagreementRow]:
        rows: list[MarketDisagreementRow] = []
        for item in market_comparison.market_vs_fundamental:
            uncertainty = None
            winner = next((output for output in expert_outputs if output.expert_name == "uncertainty"), None)
            if winner is not None:
                prediction = next((prediction for prediction in winner.predictions if prediction.horse_id == item.horse_id), None)
                uncertainty = None if prediction is None else prediction.uncertainty
            warning = None
            if item.is_market_overvalued:
                warning = "market_overvalued"
            if item.is_market_undervalued:
                warning = "market_undervalued"
            rows.append(
                MarketDisagreementRow(
                    horse_id=item.horse_id,
                    market_probability=item.market_probability,
                    no_market_probability=item.fundamental_probability_no_market_calibrated,
                    delta=item.fundamental_delta_calibrated,
                    ratio=item.fundamental_ratio,
                    market_overvalued=item.is_market_overvalued,
                    market_undervalued=item.is_market_undervalued,
                    confidence=item.confidence,
                    uncertainty=uncertainty,
                    warning=warning,
                )
            )
        return rows

    def _horse_decision_cards(
        self,
        bundle: PredictionBundle,
        market_map: dict[str, float | None],
    ) -> list[HorseDecisionCard]:
        no_market_rank = {item.horse_id: rank for rank, item in enumerate(sorted(bundle.final_win_probabilities, key=lambda row: row.probability_no_market or 0.0, reverse=True), start=1)}
        market_rank = {horse_id: rank for rank, (horse_id, _value) in enumerate(sorted(market_map.items(), key=lambda item: item[1] or 0.0, reverse=True), start=1)}
        role_rows = {
            str(item.get("horse_id")): item
            for output in bundle.expert_outputs
            if output.expert_name == "race_archetype"
            for item in output.metadata.get("role_similarities", [])
            if isinstance(item, dict)
        }
        historical_rows = {
            str(item.get("horse_id")): item
            for output in bundle.expert_outputs
            if output.expert_name == "historical_trend"
            for item in output.metadata.get("horse_details", [])
            if isinstance(item, dict)
        }
        cards: list[HorseDecisionCard] = []
        no_market_summary = bundle.metadata.get("no_market_diagnosis_summary", {})
        for row in bundle.final_win_probabilities:
            scenario_values = [
                float(value)
                for probabilities in bundle.scenario_probability_summary.scenario_conditional_win_probabilities.values()
                for value in [probabilities.get(row.horse_id)]
                if value is not None
            ]
            best_case = None if not scenario_values else float(max(scenario_values))
            worst_case = None if not scenario_values else float(min(scenario_values))
            scenario_sensitivity = None if not scenario_values else float(max(scenario_values) - min(scenario_values))
            ability = _expert_prediction_lookup(bundle.expert_outputs, "ability", row.horse_id)
            form = _expert_prediction_lookup(bundle.expert_outputs, "form", row.horse_id)
            suitability = _expert_prediction_lookup(bundle.expert_outputs, "suitability", row.horse_id)
            pace = _expert_prediction_lookup(bundle.expert_outputs, "pace", row.horse_id)
            market = _expert_prediction_lookup(bundle.expert_outputs, "market", row.horse_id)
            positives, negatives = _factor_lists(bundle.expert_outputs, row.horse_id)
            market_delta = next(
                (
                    item.fundamental_delta_calibrated
                    for item in bundle.market_comparison.market_vs_fundamental
                    if item.horse_id == row.horse_id
                ),
                None,
            )
            race_archetype_row = role_rows.get(row.horse_id, {})
            historical_row = historical_rows.get(row.horse_id, {})
            warnings = sorted(
                {
                    *row.warnings,
                    *(warning for output in bundle.expert_outputs for prediction in output.predictions if prediction.horse_id == row.horse_id for warning in prediction.warnings),
                }
            )
            supporting_experts = sorted(
                output.expert_name
                for output in bundle.expert_outputs
                for prediction in output.predictions
                if prediction.horse_id == row.horse_id and prediction.score is not None
            )
            missing_signals = sorted(
                output.expert_name
                for output in bundle.expert_outputs
                if not any(prediction.horse_id == row.horse_id and prediction.score is not None for prediction in output.predictions)
            )
            no_market_failure_risk = "low"
            if scenario_sensitivity is not None and scenario_sensitivity > 0.10:
                no_market_failure_risk = "high"
            elif row.probability_no_market_calibrated is not None and row.probability_no_market_calibrated > 0.20 and row.market_calibration_delta is not None and row.market_calibration_delta > self.config.audit.calibration_delta_warning_threshold:
                no_market_failure_risk = "medium"
            market_only_gap_threshold = float(no_market_summary.get("no_market_vs_market_gap", 0.0))
            market_only_information_risk = "high" if market_delta is not None and abs(market_delta) > max(0.08, market_only_gap_threshold) else ("medium" if market_delta is not None and abs(market_delta) > 0.04 else "low")
            cards.append(
                HorseDecisionCard(
                    horse_id=row.horse_id,
                    active_probability=row.probability,
                    no_market_probability=row.probability_no_market_calibrated,
                    market_probability=market_map.get(row.horse_id),
                    market_vs_fundamental_delta=market_delta,
                    rank=row.rank,
                    no_market_rank=no_market_rank.get(row.horse_id),
                    market_rank=market_rank.get(row.horse_id),
                    scenario_best_case_probability=best_case,
                    scenario_worst_case_probability=worst_case,
                    scenario_sensitivity=scenario_sensitivity,
                    ability_summary=_format_summary(["overall_ability", "early_speed", "late_speed", "ability_uncertainty"], ability),
                    form_summary=_format_summary(["state_score", "recent_residual", "rest_effect", "state_uncertainty"], form),
                    suitability_summary=_format_summary(["expected_adjustment", "gate_fit", "field_size_fit", "carried_weight_effect"], suitability),
                    pace_fit_summary=_format_summary(["style_bias", "leader_probability", "expected_position", "pace_pressure"], pace),
                    race_archetype_summary="insufficient_data"
                    if not race_archetype_row
                    else f"role_win={_safe_float(race_archetype_row.get('weighted_win_rate'))}, ess={_safe_float(race_archetype_row.get('effective_sample_size'))}, uncertainty={_safe_float(race_archetype_row.get('uncertainty'))}",
                    historical_trend_summary="insufficient_data"
                    if not historical_row
                    else f"score={_safe_float(historical_row.get('score'))}, style_match={_safe_float(historical_row.get('style_match'))}, gate_fit={_safe_float(historical_row.get('gate_fit'))}",
                    market_summary=_format_summary(["normalized_market_probability", "odds_movement", "market_entropy", "favorite_strength"], market),
                    main_positive_factors=positives,
                    main_negative_factors=negatives,
                    uncertainty_reasons=[
                        reason
                        for reason in [
                            "scenario_sensitive" if scenario_sensitivity is not None and scenario_sensitivity > 0.10 else None,
                            "calibration_delta_large" if row.market_calibration_delta is not None and row.market_calibration_delta > self.config.audit.calibration_delta_warning_threshold else None,
                            *warnings,
                        ]
                        if reason is not None
                    ],
                    no_market_failure_risk=no_market_failure_risk,
                    market_only_information_risk=market_only_information_risk,
                    no_market_supporting_experts=supporting_experts,
                    no_market_missing_signals=missing_signals,
                    warnings=warnings,
                    evidence_ids=_horse_evidence_ids(bundle.expert_outputs, row.horse_id),
                )
            )
        return cards

    def _attach_external_analysis_metadata(self, bundle: PredictionBundle) -> None:
        backtest_root = self.config.paths.artifact_dir / "backtests" / "latest"
        experiment_root = self.config.paths.artifact_dir / "experiments" / "latest"
        no_market_v2_root = self.config.paths.artifact_dir / "no_market_v2" / "latest"
        no_market_v3_root = self.config.paths.artifact_dir / "no_market_v3" / "latest"
        candidate_root = self.config.paths.artifact_dir / "candidates" / "all_nonmarket_candidate"
        trace_root = self.config.paths.artifact_dir / "trace" / bundle.prediction_id
        no_market_summary = _load_json_artifact(backtest_root / "no_market_diagnosis.json") or {}
        market_gap_summary = _load_json_artifact(backtest_root / "market_only_gap_cases.json") or []
        market_gap_breakdown = _load_json_artifact(backtest_root / "market_only_gap_breakdown.json") or []
        feature_coverage_summary = _load_json_artifact(backtest_root / "no_market_feature_coverage.json") or []
        required_realdata_additions = _load_json_artifact(backtest_root / "required_realdata_additions.json") or []
        improvement_recommendations = _load_json_artifact(backtest_root / "improvement_recommendations.json") or []
        experiment_registry = _load_json_artifact(experiment_root / "experiment_registry.json") or []
        no_market_v2_registry = _load_json_artifact(no_market_v2_root / "no_market_v2_experiment_results.json") or []
        no_market_v3_registry = _load_json_artifact(no_market_v3_root / "no_market_v3_experiment_results.json") or []
        experiment_results = []
        experiment_csv = experiment_root / "experiment_results.csv"
        if experiment_csv.exists():
            try:
                experiment_results = pd.read_csv(experiment_csv).to_dict(orient="records")
            except Exception:  # noqa: BLE001
                experiment_results = []
        improvement_summary = [
            {
                "target": row.get("target"),
                "priority": row.get("priority"),
                "finding": row.get("finding"),
            }
            for row in improvement_recommendations[:5]
            if isinstance(row, dict)
        ]
        best_experiment = None
        if experiment_results:
            best_experiment = min(
                experiment_results,
                key=lambda row: float(pd.to_numeric(pd.Series([row.get("delta")]), errors="coerce").fillna(0.0).iloc[0]),
            )
        bundle.metadata["no_market_diagnosis_summary"] = no_market_summary
        bundle.metadata["active_vs_no_market_summary"] = {
            "active_variant": bundle.active_probability_variant,
            "top_horse": bundle.final_win_probabilities[0].horse_id if bundle.final_win_probabilities else None,
            "no_market_top_horse": max(bundle.final_win_probabilities, key=lambda item: item.probability_no_market_calibrated or 0.0).horse_id if bundle.final_win_probabilities else None,
            "mean_absolute_gap": float(
                np.mean(
                    [
                        abs((item.probability or 0.0) - (item.probability_no_market_calibrated or 0.0))
                        for item in bundle.final_win_probabilities
                    ]
                )
            ) if bundle.final_win_probabilities else 0.0,
        }
        bundle.metadata["market_only_information_risk"] = {
            "risk_level": "high" if float(no_market_summary.get("no_market_vs_market_gap", 0.0)) > 0.05 else "medium" if float(no_market_summary.get("no_market_vs_market_gap", 0.0)) > 0.02 else "low",
            "note": "market_only_information means the market may be reacting to signals absent from no-market features.",
            "gap_cases": market_gap_summary[:10] if isinstance(market_gap_summary, list) else [],
        }
        bundle.metadata["experiment_recommendation_summary"] = improvement_summary
        bundle.metadata["no_market_improvement_status"] = {
            "best_experiment": None if best_experiment is None else {
                "experiment_id": best_experiment.get("experiment_id"),
                "delta": best_experiment.get("delta"),
                "result": best_experiment.get("result"),
            },
            "registered_experiments": [row.get("experiment_id") for row in experiment_registry if isinstance(row, dict)],
        }
        bundle.metadata["no_market_signal_coverage"] = feature_coverage_summary
        bundle.metadata["market_only_gap_summary"] = market_gap_summary[:12] if isinstance(market_gap_summary, list) else []
        bundle.metadata["market_only_gap_breakdown_summary"] = market_gap_breakdown[:12] if isinstance(market_gap_breakdown, list) else []
        bundle.metadata["no_market_v2_status"] = {
            "registered_experiments": [row.get("experiment_id") for row in no_market_v2_registry if isinstance(row, dict)],
            "count": len(no_market_v2_registry) if isinstance(no_market_v2_registry, list) else 0,
        }
        if isinstance(no_market_v2_registry, list) and no_market_v2_registry:
            best_v2 = min(
                no_market_v2_registry,
                key=lambda row: float(pd.to_numeric(pd.Series([row.get("delta_log_loss")]), errors="coerce").fillna(0.0).iloc[0]),
            )
            bundle.metadata["no_market_v2_candidate"] = {
                "experiment_id": best_v2.get("experiment_id"),
                "delta_log_loss": best_v2.get("delta_log_loss"),
                "result": best_v2.get("result"),
            }
        else:
            bundle.metadata["no_market_v2_candidate"] = None
        bundle.metadata["no_market_v3_status"] = {
            "registered_experiments": [row.get("experiment_id") for row in no_market_v3_registry if isinstance(row, dict)],
            "count": len(no_market_v3_registry) if isinstance(no_market_v3_registry, list) else 0,
        }
        if isinstance(no_market_v3_registry, list) and no_market_v3_registry:
            best_v3 = min(
                no_market_v3_registry,
                key=lambda row: float(pd.to_numeric(pd.Series([row.get("delta_log_loss")]), errors="coerce").fillna(0.0).iloc[0]),
            )
            bundle.metadata["no_market_v3_candidate"] = {
                "experiment_id": best_v3.get("experiment_id"),
                "delta_log_loss": best_v3.get("delta_log_loss"),
                "result": best_v3.get("result"),
                "recommendation": best_v3.get("recommendation"),
            }
        else:
            bundle.metadata["no_market_v3_candidate"] = None
        bundle.metadata["no_market_v3_summary"] = {
            "status": bundle.metadata["no_market_v3_status"],
            "candidate": bundle.metadata["no_market_v3_candidate"],
        }
        bundle.metadata["required_data_additions_summary"] = required_realdata_additions[:12] if isinstance(required_realdata_additions, list) else []
        bundle.metadata["no_market_missing_signal_reasons"] = [
            row.get("likely_missing_signal")
            for row in (market_gap_summary if isinstance(market_gap_summary, list) else [])
            if isinstance(row, dict) and row.get("likely_missing_signal")
        ][:10]
        bundle.metadata["no_market_confidence"] = {
            "mean_probability_no_market": float(
                np.mean([item.probability_no_market_calibrated or 0.0 for item in bundle.final_win_probabilities])
            ) if bundle.final_win_probabilities else 0.0,
            "overtrust_risk": "high" if float(no_market_summary.get("no_market_vs_market_gap", 0.0)) > 0.05 else "medium" if float(no_market_summary.get("no_market_vs_market_gap", 0.0)) > 0.02 else "low",
        }
        bundle.metadata["all_nonmarket_candidate_bundle"] = _load_json_artifact(candidate_root / "manifest.json")
        bundle.metadata["all_nonmarket_candidate_adoption_status"] = _load_json_artifact(candidate_root / "adoption_status.json")
        bundle.metadata["candidate_adoption_check"] = _load_json_artifact(
            self.config.paths.artifact_dir / "candidate_retest" / "all_nonmarket_candidate" / "candidate_adoption_check.json"
        )
        bundle.metadata["prediction_trace_links"] = {
            "trace_root": str(trace_root),
            "prediction_trace_json": str(trace_root / "prediction_trace.json"),
            "contribution_trace_json": str(trace_root / "contribution_trace.json"),
            "counterfactual_json": str(trace_root / "counterfactual_ablation_by_horse.json"),
            "perturbation_json": str(trace_root / "perturbation_test_results.json"),
            "trace_dashboard_json": str(trace_root / "trace_dashboard.json"),
        }

    def _decision_summary(
        self,
        bundle: PredictionBundle,
        market_map: dict[str, float | None],
    ) -> DecisionSummary:
        top = bundle.final_win_probabilities[0] if bundle.final_win_probabilities else None
        no_market_top = max(bundle.final_win_probabilities, key=lambda item: item.probability_no_market_calibrated or 0.0).horse_id if bundle.final_win_probabilities else None
        market_top = max(market_map, key=lambda horse_id: market_map[horse_id] or 0.0) if market_map else None
        scenario_top_horses = {
            row.scenario_name: row.top_horse
            for row in bundle.scenario_decision_table
            if row.top_horse is not None
        }
        confidence_level = _level_from_value(bundle.uncertainty_summary.top_choice_margin, 0.04, 0.10, reverse=False)
        uncertainty_level = _level_from_value(bundle.uncertainty_summary.active_normalized_entropy, 0.55, 0.75)
        upset_level = _level_from_value(bundle.uncertainty_summary.upset_metrics.market_surprise_risk if bundle.uncertainty_summary.upset_metrics else None, 0.45, 0.70)
        disagreement_level = _level_from_value(bundle.uncertainty_summary.market_fundamental_divergence, 0.03, 0.08)
        interpretation = "本命寄り"
        if disagreement_level == "high":
            interpretation = "市場と独自評価が乖離"
        elif bundle.uncertainty_summary.top_choice_instability is not None and bundle.uncertainty_summary.top_choice_instability > 0.20:
            interpretation = "シナリオ依存"
        elif uncertainty_level != "low" or confidence_level == "low":
            interpretation = "混戦"
        do_not_overtrust = sorted(
            {
                *bundle.warnings,
                *(finding.finding_type for finding in bundle.critic_findings if finding.severity in {"medium", "high"}),
            }
        )[:8]
        break_conditions = sorted(
            {
                *(condition for scenario in bundle.pace_scenarios for condition in scenario.break_conditions),
                *(condition for output in bundle.expert_outputs for hypothesis in output.hypotheses for condition in hypothesis.break_conditions),
            }
        )[:8]
        return DecisionSummary(
            race_id=bundle.race_id,
            active_probability_variant=bundle.active_probability_variant,
            top_horse=None if top is None else top.horse_id,
            top_horse_probability=None if top is None else top.probability,
            no_market_top_horse=no_market_top,
            market_top_horse=market_top,
            scenario_top_horses=scenario_top_horses,
            top_choice_margin=bundle.uncertainty_summary.top_choice_margin,
            confidence_level=confidence_level,
            uncertainty_level=uncertainty_level,
            upset_risk_level=upset_level,
            market_disagreement_level=disagreement_level,
            recommended_interpretation=interpretation,
            do_not_overtrust_reasons=do_not_overtrust,
            key_break_conditions=break_conditions,
        )

    def predict(self, race_id: str, as_of: datetime, persist: bool = True, oof_mode: bool = False) -> PredictionBundle:
        run_id = f"run_{uuid4().hex}"
        prediction_id = f"{race_id}_{as_of.strftime('%Y%m%dT%H%M%SZ')}"
        logs: list[dict[str, object]] = []
        snapshot = self.repository.build_snapshot(race_id, as_of)
        expert_outputs = []
        for expert in self.experts:
            started_at = datetime.now(UTC)
            start = perf_counter()
            try:
                output = expert.predict(snapshot)
                expert_outputs.append(output)
                status = "ok"
                warnings = output.warnings
                output_hash = stable_hash(output.model_dump(mode="json"))
                error_type = None
                error_message = None
            except Exception as exc:
                if getattr(expert, "required", False):
                    raise
                status = "failed"
                warnings = [str(exc)]
                output_hash = None
                error_type = type(exc).__name__
                error_message = str(exc)
            finished_at = datetime.now(UTC)
            logs.append(
                {
                    "run_id": run_id,
                    "step_name": expert.name,
                    "started_at": started_at.isoformat(),
                    "finished_at": finished_at.isoformat(),
                    "duration_ms": int((perf_counter() - start) * 1000),
                    "input_hash": snapshot.data_snapshot_hash,
                    "output_hash": output_hash,
                    "model_name": expert.name,
                    "model_version": expert.version,
                    "bundle_id": self.bundle_id,
                    "status": status,
                    "warnings": warnings,
                    "error_type": error_type,
                    "error_message": error_message,
                }
            )
        horse_ids = sorted(entry.horse_id for entry in snapshot.entries)
        candidate_shortlists, candidate_shortlist_details = _expert_candidate_shortlists(
            horse_ids,
            expert_outputs,
        )
        expert_market_usage = {
            expert.name: bool(getattr(expert, "uses_market", False))
            for expert in self.experts
        }
        no_market_shortlists = {
            expert_name: shortlisted
            for expert_name, shortlisted in candidate_shortlists.items()
            if not expert_market_usage.get(expert_name, False)
        }
        candidate_vote_map = _candidate_vote_map(horse_ids, candidate_shortlists)
        candidate_vote_map_no_market = _candidate_vote_map(horse_ids, no_market_shortlists)
        candidate_union_horse_ids = _candidate_union_horse_ids(candidate_vote_map)
        candidate_union_horse_ids_no_market = _candidate_union_horse_ids(candidate_vote_map_no_market)
        candidate_gate_market = _candidate_gate_factors(
            horse_ids,
            candidate_vote_map,
            max(len(candidate_shortlists), 1),
            outside_union_factor=float(self.config.experiments.candidate_gate_outside_union_factor),
            single_vote_factor=float(self.config.experiments.candidate_gate_single_vote_factor),
            multi_vote_boost=float(self.config.experiments.candidate_gate_multi_vote_boost),
        )
        candidate_gate_no_market = _candidate_gate_factors(
            horse_ids,
            candidate_vote_map_no_market,
            max(len(no_market_shortlists), 1),
            outside_union_factor=float(self.config.experiments.candidate_gate_outside_union_factor),
            single_vote_factor=float(self.config.experiments.candidate_gate_single_vote_factor),
            multi_vote_boost=float(self.config.experiments.candidate_gate_multi_vote_boost),
        )
        simulation = self.simulation.run(horse_ids, expert_outputs)
        frame = flatten_expert_outputs(race_id, horse_ids, expert_outputs)
        if self.integrator is None:
            marginal = simulation.scenario_marginal_win_probabilities
            mapped = frame["horse_id"].map(marginal)
            frame = frame.assign(
                probability_market_raw=mapped,
                probability_market=mapped,
                probability_no_market_raw=mapped,
                probability_no_market=mapped,
            )
        else:
            frame = self.integrator.predict_frame(frame)
        market_output = next((output for output in expert_outputs if output.expert_name == "market"), None)
        pure_market_map = {
            prediction.horse_id: float(prediction.win_probability or 0.0)
            for prediction in (market_output.predictions if market_output else [])
        }
        if pure_market_map:
            frame["probability_pure_market"] = frame["horse_id"].map(pure_market_map).fillna(0.0)
        else:
            frame["probability_pure_market"] = derive_pure_market_probabilities(frame)
        pre_candidate_gate_probabilities = {
            "pure_market": dict(zip(frame["horse_id"], pd.to_numeric(frame["probability_pure_market"], errors="coerce").fillna(0.0), strict=False)),
            "with_market_raw": dict(zip(frame["horse_id"], pd.to_numeric(frame["probability_market_raw"], errors="coerce").fillna(0.0), strict=False)),
            "with_market": dict(zip(frame["horse_id"], pd.to_numeric(frame.get("probability_market_integrated", frame["probability_market"]), errors="coerce").fillna(0.0), strict=False)),
            "no_market_raw": dict(zip(frame["horse_id"], pd.to_numeric(frame["probability_no_market_raw"], errors="coerce").fillna(0.0), strict=False)),
            "no_market": dict(zip(frame["horse_id"], pd.to_numeric(frame["probability_no_market"], errors="coerce").fillna(0.0), strict=False)),
        }
        if self.config.experiments.candidate_gate_enabled:
            frame = _apply_candidate_gate(frame, "probability_market_raw", candidate_gate_market)
            frame = _apply_candidate_gate(frame, "probability_market", candidate_gate_market)
            frame = _apply_candidate_gate(frame, "probability_no_market_raw", candidate_gate_no_market)
            frame = _apply_candidate_gate(frame, "probability_no_market", candidate_gate_no_market)
        frame["probability_pure_market"] = derive_pure_market_probabilities(frame)
        market_integrated_raw_map = _normalize_probability_map(
            dict(zip(frame["horse_id"], pd.to_numeric(frame["probability_market_raw"], errors="coerce").fillna(0.0), strict=False)),
            horse_ids,
        )
        market_integrated_map = _normalize_probability_map(
            dict(zip(frame["horse_id"], pd.to_numeric(frame["probability_market"], errors="coerce").fillna(0.0), strict=False)),
            horse_ids,
        )
        frame["probability_market_integrated_raw"] = frame["horse_id"].map(market_integrated_raw_map).fillna(0.0)
        frame["probability_market_integrated"] = frame["horse_id"].map(market_integrated_map).fillna(0.0)
        blended_active, blend_weight = blend_active_probabilities(
            frame,
            market_integrated_column="probability_market_integrated",
            no_market_column="probability_no_market",
            pure_market_column="probability_pure_market",
            policy_name=DEFAULT_ACTIVE_POLICY_NAME,
        )
        frame["probability_active"] = blended_active
        frame["active_blend_no_market_weight"] = blend_weight
        frame["active_blend_market_weight"] = 1.0 - blend_weight
        frame["active_policy_name"] = DEFAULT_ACTIVE_POLICY_NAME
        frame = _attach_candidate_provenance_columns(
            frame,
            horse_ids,
            candidate_shortlists,
            candidate_vote_map,
        )
        scored = frame.set_index("horse_id").reindex(horse_ids)
        probability_pure_market = _probability_map(scored, horse_ids, "probability_pure_market", simulation.scenario_marginal_win_probabilities)
        probability_market = _probability_map(scored, horse_ids, "probability_market_integrated", simulation.scenario_marginal_win_probabilities)
        probability_no_market = _probability_map(scored, horse_ids, "probability_no_market", simulation.scenario_marginal_win_probabilities)
        probability_market_raw = _probability_map(scored, horse_ids, "probability_market_integrated_raw", simulation.scenario_marginal_win_probabilities)
        probability_no_market_raw = _probability_map(scored, horse_ids, "probability_no_market_raw", simulation.scenario_marginal_win_probabilities)
        pre_family_mixture_probabilities = {
            "pure_market": dict(probability_pure_market),
            "with_market": dict(probability_market),
            "no_market": dict(probability_no_market),
        }
        expert_probability_maps = _expert_probability_maps(horse_ids, expert_outputs)
        pace_output = next((output for output in expert_outputs if output.expert_name == "pace"), None)
        family_mixture_context = {
            "pace_pressure": None if pace_output is None else _safe_float(pace_output.metadata.get("pace_pressure")),
            "market_concentration": None if market_output is None else _safe_float(market_output.metadata.get("market_concentration")),
            "active_normalized_entropy": _normalized_entropy(probability_market),
            "no_market_normalized_entropy": _normalized_entropy(probability_no_market),
        }
        family_mixture_race_context_market = _family_mixture_context_map(
            race_surface=snapshot.race.surface,
            race_course=snapshot.race.course,
            race_going=snapshot.race.going,
            distance_m=snapshot.race.distance_m,
            field_size=len(horse_ids),
            pace_pressure=family_mixture_context["pace_pressure"],
            entropy_band=_market_entropy_band(probability_market),
            favorite_band=_favorite_strength_band(probability_market),
            include_market_context=True,
        )
        family_mixture_race_context_no_market = _family_mixture_context_map(
            race_surface=snapshot.race.surface,
            race_course=snapshot.race.course,
            race_going=snapshot.race.going,
            distance_m=snapshot.race.distance_m,
            field_size=len(horse_ids),
            pace_pressure=family_mixture_context["pace_pressure"],
            entropy_band=_market_entropy_band(probability_no_market),
            favorite_band=_favorite_strength_band(probability_no_market),
            include_market_context=False,
        )
        family_mixture_priors_market, family_mixture_prior_diagnostics_market = _family_mixture_priors_for_race(
            self.config,
            race_context=family_mixture_race_context_market,
        )
        family_mixture_priors_no_market, family_mixture_prior_diagnostics_no_market = _family_mixture_priors_for_race(
            self.config,
            race_context=family_mixture_race_context_no_market,
        )
        probability_market, family_mixture_weights_market = _family_mixture_probability(
            horse_ids,
            probability_market,
            expert_probability_maps,
            include_market=True,
            config=self.config,
            context=family_mixture_context,
            prior_weights=family_mixture_priors_market,
        )
        probability_no_market, family_mixture_weights_no_market = _family_mixture_probability(
            horse_ids,
            probability_no_market,
            expert_probability_maps,
            include_market=False,
            config=self.config,
            context={
                **family_mixture_context,
                "active_normalized_entropy": family_mixture_context["no_market_normalized_entropy"],
                "market_concentration": None,
            },
            prior_weights={expert_name: value for expert_name, value in family_mixture_priors_no_market.items() if expert_name != "market"},
        )
        post_family_frame = frame.copy()
        post_family_frame["probability_market_integrated"] = post_family_frame["horse_id"].map(probability_market).fillna(0.0)
        post_family_frame["probability_no_market"] = post_family_frame["horse_id"].map(probability_no_market).fillna(0.0)
        post_family_frame["probability_pure_market"] = post_family_frame["horse_id"].map(probability_pure_market).fillna(0.0)
        post_family_active, post_family_no_market_weight = blend_active_probabilities(
            post_family_frame,
            market_integrated_column="probability_market_integrated",
            no_market_column="probability_no_market",
            pure_market_column="probability_pure_market",
            policy_name=DEFAULT_ACTIVE_POLICY_NAME,
        )
        post_family_frame["probability_active"] = post_family_active
        post_family_frame["active_blend_no_market_weight"] = post_family_no_market_weight
        post_family_frame["active_blend_market_weight"] = 1.0 - post_family_no_market_weight
        post_family_frame["active_policy_name"] = DEFAULT_ACTIVE_POLICY_NAME
        frame = post_family_frame
        scored = frame.set_index("horse_id").reindex(horse_ids)
        integrator_inputs_by_horse = {
            horse_id: {
                column: None if pd.isna(value) else float(value) if isinstance(value, (int, float, np.integer, np.floating)) else value
                for column, value in scored_row.items()
                if column not in {"race_id", "horse_id", "is_winner"}
            }
            for horse_id, scored_row in frame.set_index("horse_id").to_dict(orient="index").items()
        }
        market_map = {prediction.horse_id: prediction.win_probability for prediction in (market_output.predictions if market_output else [])}
        probability_active = _probability_map(scored, horse_ids, "probability_active", probability_market)
        active_variant = "blended_active" if probability_active else "market_calibrated" if market_output and probability_market else "no_market_calibrated"
        final_probability_map = probability_active if active_variant == "blended_active" else probability_market if active_variant == "market_calibrated" else probability_no_market
        final_rank_distribution_map = _build_final_rank_distribution(horse_ids, final_probability_map, simulation.rank_distribution)
        final = []
        for rank, horse_id in enumerate(sorted(horse_ids, key=lambda item: final_probability_map[item], reverse=True), start=1):
            final.append(
                FinalWinProbability(
                    horse_id=horse_id,
                    probability=final_probability_map[horse_id],
                    probability_active=final_probability_map[horse_id],
                    probability_pure_market=probability_pure_market[horse_id],
                    probability_market_integrated=probability_market[horse_id],
                    probability_no_market=probability_no_market[horse_id],
                    probability_market_raw=probability_market_raw[horse_id],
                    probability_market_calibrated=probability_market[horse_id],
                    probability_no_market_raw=probability_no_market_raw[horse_id],
                    probability_no_market_calibrated=probability_no_market[horse_id],
                    active_probability_variant=active_variant,
                    rank=rank,
                )
            )
        similar_races: list[SimilarRace] = next((output.similar_races for output in expert_outputs if output.expert_name == "race_archetype"), [])
        pace_scenarios: list[PaceScenario] = next((output.scenarios for output in expert_outputs if output.expert_name == "pace"), [])
        market_comparison = self._market_comparison(
            horse_ids,
            market_map,
            final_probability_map,
            probability_no_market_raw,
            probability_no_market,
            active_variant,
        )
        scenario_summary = ScenarioProbabilitySummary(
            expert_scenario_probabilities=simulation.scenario_probabilities,
            scenario_conditional_win_probabilities=simulation.scenario_conditional_win_probabilities,
            scenario_marginal_win_probabilities=simulation.scenario_marginal_win_probabilities,
        )
        uncertainty = self._uncertainty_summary(
            expert_outputs,
            final_probability_map,
            probability_no_market,
            {horse_id: float(value) for horse_id, value in market_map.items() if value is not None},
            scenario_summary,
            simulation.scenario_sensitivity,
            similar_races,
            market_comparison,
        )
        feature_manifest = self.feature_manifest or build_feature_manifest(expert_outputs)
        calibration_audit = {}
        if self.integrator is not None:
            calibration_audit = {
                "market": CalibrationAudit.model_validate(self.integrator.market_scaler.metadata()),
                "no_market": CalibrationAudit.model_validate(self.integrator.no_market_scaler.metadata()),
            }
        feature_names_no_market = self.integrator.feature_names_no_market if self.integrator is not None else [
            item.feature_name for item in feature_manifest if item.domain != FeatureDomain.MARKET
        ]
        feature_names_with_market = self.integrator.feature_names_with_market if self.integrator is not None else [
            item.feature_name for item in feature_manifest
        ]
        derived_feature_domains = {
            "candidate_any_shortlist": FeatureDomain.METADATA.value,
            "candidate_vote_count": FeatureDomain.METADATA.value,
            "candidate_supporting_experts": FeatureDomain.METADATA.value,
            **{f"candidate_by_{expert_name}": FeatureDomain.METADATA.value for expert_name in candidate_shortlists},
        }
        integrator_coefficients: dict[str, object] = {}
        integrator_no_market_penalty: dict[str, float] = {}
        if self.integrator is not None and self.integrator.no_market_model is not None and self.integrator.market_model is not None:
            integrator_coefficients = {
                "no_market": {
                    "intercept": float(self.integrator.no_market_model.intercept),
                    "coefficients": {
                        feature: float(coef)
                        for feature, coef in zip(
                            self.integrator.no_market_model.feature_names,
                            self.integrator.no_market_model.coefficients,
                            strict=False,
                        )
                    },
                },
                "with_market": {
                    "intercept": float(self.integrator.market_model.intercept),
                    "coefficients": {
                        feature: float(coef)
                        for feature, coef in zip(
                            self.integrator.market_model.feature_names,
                            self.integrator.market_model.coefficients,
                            strict=False,
                        )
                    },
                },
            }
            integrator_no_market_penalty = {
                horse_id: float(value)
                for horse_id, value in zip(
                    frame["horse_id"],
                    self.integrator.compute_no_market_penalty(frame),
                    strict=False,
                )
            }
        calibration_delta_threshold = self.config.audit.calibration_delta_warning_threshold
        bundle = PredictionBundle(
            prediction_id=prediction_id,
            race_id=race_id,
            as_of=as_of,
            bundle_id=self.bundle_id,
            model_manifest_hash=self.model_manifest_hash,
            training_data_max_available_at=self.training_data_max_available_at,
            final_win_probabilities=final,
            final_rank_distribution=_rank_distribution_models(final_rank_distribution_map),
            scenario_rank_distribution={
                scenario_id: _rank_distribution_models(distribution)
                for scenario_id, distribution in simulation.scenario_rank_distributions.items()
            },
            simulation_rank_distribution=_rank_distribution_models(simulation.rank_distribution),
            expert_outputs=expert_outputs,
            pace_scenarios=pace_scenarios,
            similar_races=similar_races,
            market_comparison=market_comparison,
            scenario_probability_summary=ScenarioProbabilitySummary(
                expert_scenario_probabilities=scenario_summary.expert_scenario_probabilities,
                scenario_conditional_win_probabilities=scenario_summary.scenario_conditional_win_probabilities,
                scenario_conditional_rank_distributions=simulation.scenario_conditional_rank_distributions,
                scenario_marginal_win_probabilities=scenario_summary.scenario_marginal_win_probabilities,
                simulation_seed=simulation.simulation_seed,
                simulation_count=simulation.simulation_count,
            ),
            uncertainty_summary=uncertainty,
            critic_findings=[],
            explanation="",
            model_versions={output.expert_name: output.expert_version for output in expert_outputs},
            integrator_versions={"market": "race_softmax", "no_market": "race_softmax"} if self.integrator else {},
            calibrator_versions={"market": "temperature_scaling", "no_market": "temperature_scaling"} if self.integrator else {},
            calibration_audit=calibration_audit,
            data_snapshot_hash=snapshot.data_snapshot_hash,
            feature_manifest_hash=stable_hash({"feature_manifest": [item.model_dump(mode="json") for item in feature_manifest]}),
            feature_manifest=feature_manifest,
            active_probability_variant=active_variant,
            run_id=run_id,
            warnings=sorted({warning for output in expert_outputs for warning in output.warnings}),
            metadata={} if oof_mode else {
                "probability_lineage": {
                    "pure_market_probability": probability_pure_market,
                    "integrated_no_market_probability": probability_no_market,
                    "integrated_no_market_probability_raw": probability_no_market_raw,
                    "integrated_market_probability": probability_market,
                    "integrated_market_probability_raw": probability_market_raw,
                    "active_final_probability": final_probability_map,
                    "scenario_marginal_win_probabilities": simulation.scenario_marginal_win_probabilities,
                },
                "integrator_feature_sets": {
                    "no_market": feature_names_no_market,
                    "with_market": feature_names_with_market,
                },
                "integrator_feature_domains": {
                    "no_market": {
                        item.feature_name: item.domain.value
                        for item in feature_manifest
                        if item.feature_name in feature_names_no_market
                    },
                    "with_market": {
                        item.feature_name: item.domain.value
                        for item in feature_manifest
                        if item.feature_name in feature_names_with_market
                    },
                },
                "derived_feature_domains": derived_feature_domains,
                "integrator_inputs_by_horse": integrator_inputs_by_horse,
                "integrator_coefficients": integrator_coefficients,
                "integrator_no_market_penalty": integrator_no_market_penalty,
                "pre_candidate_gate_probabilities": pre_candidate_gate_probabilities,
                "pre_family_mixture_probabilities": pre_family_mixture_probabilities,
                "expert_probability_maps": expert_probability_maps,
                "expert_candidate_shortlists": candidate_shortlist_details,
                "expert_candidate_shortlists_no_market": {
                    expert_name: candidate_shortlist_details[expert_name]
                    for expert_name in no_market_shortlists
                    if expert_name in candidate_shortlist_details
                },
                "candidate_union_horse_ids": candidate_union_horse_ids,
                "candidate_union_horse_ids_no_market": candidate_union_horse_ids_no_market,
                "candidate_union_vote_map": candidate_vote_map,
                "candidate_union_vote_map_no_market": candidate_vote_map_no_market,
                "candidate_gate_factors": {
                    "with_market": candidate_gate_market,
                    "no_market": candidate_gate_no_market,
                },
                "candidate_gate_policy": _candidate_gate_policy_metadata(self.config),
                "family_mixture_policy": _family_mixture_policy_metadata(self.config),
                "family_mixture_weights": {
                    "with_market": family_mixture_weights_market,
                    "no_market": family_mixture_weights_no_market,
                },
                "family_mixture_context": family_mixture_context,
                "family_mixture_race_context": {
                    "with_market": family_mixture_race_context_market,
                    "no_market": family_mixture_race_context_no_market,
                },
                "family_mixture_priors": {
                    "with_market": family_mixture_priors_market,
                    "no_market": family_mixture_priors_no_market,
                },
                "family_mixture_prior_diagnostics": {
                    "with_market": family_mixture_prior_diagnostics_market,
                    "no_market": family_mixture_prior_diagnostics_no_market,
                },
                "fundamental_race_signature": next((output.metadata.get("fundamental_race_signature") for output in expert_outputs if output.expert_name == "race_archetype"), None),
                "market_aware_race_signature": next((output.metadata.get("market_aware_race_signature") for output in expert_outputs if output.expert_name == "race_archetype"), None),
                "historical_trend": next((output.metadata for output in expert_outputs if output.expert_name == "historical_trend"), {}),
                "track_bias": next((output.metadata for output in expert_outputs if output.expert_name == "track_bias"), {}),
                "evaluation_artifacts": {
                    "slice_metrics_csv": str(self.config.paths.artifact_dir / "backtests" / "latest" / "slice_metrics.csv"),
                    "slice_metrics_json": str(self.config.paths.artifact_dir / "backtests" / "latest" / "slice_metrics.json"),
                    "ablation_results_csv": str(self.config.paths.artifact_dir / "backtests" / "latest" / "ablation_results.csv"),
                    "ablation_results_json": str(self.config.paths.artifact_dir / "backtests" / "latest" / "ablation_results.json"),
                    "evaluation_report_md": str(self.config.paths.artifact_dir / "backtests" / "latest" / "evaluation_report.md"),
                    "evaluation_report_html": str(self.config.paths.artifact_dir / "backtests" / "latest" / "evaluation_report.html"),
                    "error_cases_csv": str(self.config.paths.artifact_dir / "backtests" / "latest" / "error_cases.csv"),
                    "expert_contribution_csv": str(self.config.paths.artifact_dir / "backtests" / "latest" / "expert_contribution.csv"),
                    "calibration_bins_csv": str(self.config.paths.artifact_dir / "backtests" / "latest" / "calibration_bins.csv"),
                    "ranking_metrics_csv": str(self.config.paths.artifact_dir / "backtests" / "latest" / "ranking_metrics.csv"),
                    "scenario_evaluation_csv": str(self.config.paths.artifact_dir / "backtests" / "latest" / "scenario_evaluation.csv"),
                    "improvement_recommendations_json": str(self.config.paths.artifact_dir / "backtests" / "latest" / "improvement_recommendations.json"),
                    "evaluation_dashboard_html": str(self.config.paths.artifact_dir / "backtests" / "latest" / "evaluation_dashboard.html"),
                    "no_market_diagnosis_json": str(self.config.paths.artifact_dir / "backtests" / "latest" / "no_market_diagnosis.json"),
                    "market_only_gap_cases_json": str(self.config.paths.artifact_dir / "backtests" / "latest" / "market_only_gap_cases.json"),
                    "market_only_gap_breakdown_json": str(self.config.paths.artifact_dir / "backtests" / "latest" / "market_only_gap_breakdown.json"),
                    "no_market_feature_coverage_json": str(self.config.paths.artifact_dir / "backtests" / "latest" / "no_market_feature_coverage.json"),
                    "required_realdata_additions_json": str(self.config.paths.artifact_dir / "backtests" / "latest" / "required_realdata_additions.json"),
                    "experiment_registry_json": str(self.config.paths.artifact_dir / "experiments" / "latest" / "experiment_registry.json"),
                    "experiment_results_csv": str(self.config.paths.artifact_dir / "experiments" / "latest" / "experiment_results.csv"),
                    "no_market_v2_results_json": str(self.config.paths.artifact_dir / "no_market_v2" / "latest" / "no_market_v2_experiment_results.json"),
                    "no_market_v3_results_json": str(self.config.paths.artifact_dir / "no_market_v3" / "latest" / "no_market_v3_experiment_results.json"),
                },
            },
        )
        if oof_mode:
            bundle.consistency_checks = {
                "final_win_probability_sum": sum(item.probability for item in bundle.final_win_probabilities),
                "scenario_probability_sum": sum(bundle.scenario_probability_summary.expert_scenario_probabilities.values()),
                "active_probability_variant": bundle.active_probability_variant,
            }
            bundle.run_log_path = None
            bundle.run_log = logs
            if persist:
                raise ValueError("oof_mode does not support persist=True")
            return bundle
        final_warning_rows: list[FinalWinProbability] = []
        for item in bundle.final_win_probabilities:
            market_delta = None
            no_market_delta = None
            row_warnings: list[str] = []
            if item.probability_market_raw is not None and item.probability_market_calibrated is not None:
                market_delta = abs(item.probability_market_calibrated - item.probability_market_raw)
                if market_delta > calibration_delta_threshold:
                    row_warnings.append("market_calibration_delta_large")
            if item.probability_no_market_raw is not None and item.probability_no_market_calibrated is not None:
                no_market_delta = abs(item.probability_no_market_calibrated - item.probability_no_market_raw)
                if no_market_delta > calibration_delta_threshold:
                    row_warnings.append("no_market_calibration_delta_large")
            final_warning_rows.append(
                item.model_copy(
                    update={
                        "market_calibration_delta": market_delta,
                        "no_market_calibration_delta": no_market_delta,
                        "warnings": row_warnings,
                    }
                )
            )
        bundle.final_win_probabilities = final_warning_rows
        self._attach_external_analysis_metadata(bundle)
        bundle.scenario_decision_table = self._scenario_decision_table(bundle.scenario_probability_summary, bundle.pace_scenarios)
        bundle.market_disagreement_table = self._market_disagreement_table(bundle.market_comparison, bundle.expert_outputs)
        bundle.horse_decision_cards = self._horse_decision_cards(bundle, market_map)
        probabilities_before = [item.probability for item in bundle.final_win_probabilities]
        bundle.critic_findings = self.critic.analyze(bundle)
        bundle.decision_summary = self._decision_summary(bundle, market_map)
        bundle.explanation = self.explainer.explain(bundle)
        probabilities_after = [item.probability for item in bundle.final_win_probabilities]
        if probabilities_before != probabilities_after:
            raise ValueError("critic or explainer mutated probabilities")
        issues = self.validator.validate(bundle)
        calibration_warnings = _calibration_warning_messages(calibration_audit)
        per_horse_delta_warnings = [
            f"{item.horse_id}:{warning}"
            for item in bundle.final_win_probabilities
            for warning in item.warnings
        ]
        bundle.consistency_checks = {
            "final_win_probability_sum": sum(item.probability for item in bundle.final_win_probabilities),
            "scenario_probability_sum": sum(bundle.scenario_probability_summary.expert_scenario_probabilities.values()),
            "active_probability_variant": bundle.active_probability_variant,
            "rank_first_matches_final": all(
                abs(item.rank_probabilities.get("1", 0.0) - final_probability_map[item.horse_id]) <= 1e-6
                for item in bundle.final_rank_distribution
            ),
            "validator_issues": [issue.code for issue in issues],
            "market_no_market_separation_check": all(item.fundamental_probability_no_market_calibrated == probability_no_market[item.horse_id] for item in bundle.market_comparison.market_vs_fundamental),
            "entropy_source": bundle.uncertainty_summary.entropy_source,
            "no_market_domain_check_passed": not any(issue.code == "no_market_feature_domain_violation" for issue in issues),
            "calibration_warning_messages": calibration_warnings,
        }
        bundle.run_log_path = str(self.config.paths.artifact_dir / "run_logs" / f"{prediction_id}.json")
        bundle.run_log = logs
        logs.append(
            {
                "run_id": run_id,
                "step_name": "final_bundle",
                "started_at": datetime.now(UTC).isoformat(),
                "finished_at": datetime.now(UTC).isoformat(),
                "duration_ms": 0,
                "input_hash": snapshot.data_snapshot_hash,
                "output_hash": stable_hash(bundle.model_dump(mode="json")),
                "model_name": "prediction_bundle",
                "model_version": self.config.version,
                "bundle_id": self.bundle_id,
                "status": "ok",
                "warnings": bundle.warnings,
                "error_type": None,
                "error_message": None,
            }
        )
        bundle.run_log = logs
        bundle.warnings = sorted(
            {
                *bundle.warnings,
                *calibration_warnings,
                *per_horse_delta_warnings,
            }
        )
        if persist:
            log_path = self.config.paths.artifact_dir / "run_logs" / f"{prediction_id}.json"
            save_run_log(logs, log_path)
            save_bundle(bundle, self.config.paths.report_dir)
        return bundle
