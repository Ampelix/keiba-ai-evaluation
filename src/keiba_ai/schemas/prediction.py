from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from .evidence import CriticFinding
from .expert import ExpertOutput
from .feature import FeatureManifestEntry
from .race import PaceScenario, SimilarRace


class FinalWinProbability(BaseModel):
    horse_id: str
    probability: float
    probability_active: float | None = None
    probability_pure_market: float | None = None
    probability_market_integrated: float | None = None
    probability_no_market: float | None = None
    probability_market_raw: float | None = None
    probability_market_calibrated: float | None = None
    probability_no_market_raw: float | None = None
    probability_no_market_calibrated: float | None = None
    market_calibration_delta: float | None = None
    no_market_calibration_delta: float | None = None
    active_probability_variant: str = "market_calibrated"
    rank: int
    warnings: list[str] = Field(default_factory=list)


class RankDistribution(BaseModel):
    horse_id: str
    rank_probabilities: dict[str, float]


class MarketFundamentalComparison(BaseModel):
    horse_id: str
    market_probability: float | None = None
    fundamental_probability_no_market_raw: float | None = None
    fundamental_probability_no_market_calibrated: float | None = None
    fundamental_delta_raw: float | None = None
    fundamental_delta_calibrated: float | None = None
    fundamental_ratio: float | None = None
    is_market_overvalued: bool | None = None
    is_market_undervalued: bool | None = None
    confidence: float | None = None
    warnings: list[str] = Field(default_factory=list)


class MarketActiveComparison(BaseModel):
    horse_id: str
    market_probability: float | None = None
    active_probability: float | None = None
    active_variant: str
    active_delta: float | None = None
    comparison_is_circular: bool = False
    warnings: list[str] = Field(default_factory=list)


class MarketComparisonSummary(BaseModel):
    market_vs_fundamental: list[MarketFundamentalComparison] = Field(default_factory=list)
    market_vs_active: list[MarketActiveComparison] = Field(default_factory=list)
    edge_candidate_horse_ids: list[str] = Field(default_factory=list)


class DecisionSummary(BaseModel):
    race_id: str
    active_probability_variant: str
    top_horse: str | None = None
    top_horse_probability: float | None = None
    no_market_top_horse: str | None = None
    market_top_horse: str | None = None
    scenario_top_horses: dict[str, str] = Field(default_factory=dict)
    top_choice_margin: float | None = None
    confidence_level: str = "low"
    uncertainty_level: str = "high"
    upset_risk_level: str = "high"
    market_disagreement_level: str = "low"
    recommended_interpretation: str = ""
    do_not_overtrust_reasons: list[str] = Field(default_factory=list)
    key_break_conditions: list[str] = Field(default_factory=list)


class HorseDecisionCard(BaseModel):
    horse_id: str
    active_probability: float
    no_market_probability: float | None = None
    market_probability: float | None = None
    market_vs_fundamental_delta: float | None = None
    rank: int
    no_market_rank: int | None = None
    market_rank: int | None = None
    scenario_best_case_probability: float | None = None
    scenario_worst_case_probability: float | None = None
    scenario_sensitivity: float | None = None
    ability_summary: str = ""
    form_summary: str = ""
    suitability_summary: str = ""
    pace_fit_summary: str = ""
    race_archetype_summary: str = ""
    historical_trend_summary: str = ""
    market_summary: str = ""
    main_positive_factors: list[str] = Field(default_factory=list)
    main_negative_factors: list[str] = Field(default_factory=list)
    uncertainty_reasons: list[str] = Field(default_factory=list)
    no_market_failure_risk: str | None = None
    market_only_information_risk: str | None = None
    no_market_supporting_experts: list[str] = Field(default_factory=list)
    no_market_missing_signals: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)


class ScenarioDecisionRow(BaseModel):
    scenario_name: str
    scenario_probability: float
    top_horse: str | None = None
    top3_horses: list[str] = Field(default_factory=list)
    horses_helped: list[str] = Field(default_factory=list)
    horses_hurt: list[str] = Field(default_factory=list)
    scenario_marginal_contribution: float | None = None
    break_conditions: list[str] = Field(default_factory=list)


class MarketDisagreementRow(BaseModel):
    horse_id: str
    market_probability: float | None = None
    no_market_probability: float | None = None
    delta: float | None = None
    ratio: float | None = None
    market_overvalued: bool | None = None
    market_undervalued: bool | None = None
    confidence: float | None = None
    uncertainty: float | None = None
    warning: str | None = None


class UpsetMetrics(BaseModel):
    model_intrinsic_uncertainty: float | None = None
    market_surprise_risk: float | None = None
    longshot_win_probability_no_market: float | None = None
    longshot_win_probability_market: float | None = None
    favorite_loss_probability_market: float | None = None
    favorite_loss_probability_no_market: float | None = None
    warnings: list[str] = Field(default_factory=list)


class UncertaintySummary(BaseModel):
    entropy_source: str | None = None
    active_entropy: float | None = None
    active_normalized_entropy: float | None = None
    no_market_entropy: float | None = None
    no_market_normalized_entropy: float | None = None
    market_entropy: float | None = None
    market_normalized_entropy: float | None = None
    scenario_entropy: float | None = None
    entropy: float | None = None
    scenario_variance: float | None = None
    top_choice_margin: float | None = None
    top_choice_instability: float | None = None
    expert_disagreement: float | None = None
    ood_score: float | None = None
    similarity_data_scarcity: float | None = None
    market_fundamental_divergence: float | None = None
    upset_metrics: UpsetMetrics | None = None
    warnings: list[str] = Field(default_factory=list)


class ScenarioProbabilitySummary(BaseModel):
    expert_scenario_probabilities: dict[str, float] = Field(default_factory=dict)
    scenario_conditional_win_probabilities: dict[str, dict[str, float]] = Field(default_factory=dict)
    scenario_conditional_rank_distributions: dict[str, dict[str, dict[str, float]]] = Field(default_factory=dict)
    scenario_marginal_win_probabilities: dict[str, float] = Field(default_factory=dict)
    simulation_seed: int | None = None
    simulation_count: int | None = None


class CalibrationAudit(BaseModel):
    calibrator_type: str
    temperature: float
    calibration_training_start: datetime | None = None
    calibration_training_end: datetime | None = None
    calibration_n_races: int = 0
    calibration_before_log_loss: float | None = None
    calibration_after_log_loss: float | None = None
    calibration_before_ece: float | None = None
    calibration_after_ece: float | None = None
    worsened_log_loss: bool = False
    worsened_ece: bool = False
    calibration_delta_summary: dict[str, float | None] = Field(default_factory=dict)
    warning_if_calibration_set_small: str | None = None
    warning_if_temperature_extreme: str | None = None
    warning_if_calibration_worsens_metrics: str | None = None


class PredictionBundle(BaseModel):
    prediction_id: str
    race_id: str
    as_of: datetime
    bundle_id: str | None = None
    model_manifest_hash: str | None = None
    training_data_max_available_at: datetime | None = None
    final_win_probabilities: list[FinalWinProbability]
    final_rank_distribution: list[RankDistribution]
    scenario_rank_distribution: dict[str, list[RankDistribution]] = Field(default_factory=dict)
    simulation_rank_distribution: list[RankDistribution] = Field(default_factory=list)
    expert_outputs: list[ExpertOutput]
    pace_scenarios: list[PaceScenario]
    similar_races: list[SimilarRace]
    market_comparison: MarketComparisonSummary
    scenario_probability_summary: ScenarioProbabilitySummary = Field(default_factory=ScenarioProbabilitySummary)
    uncertainty_summary: UncertaintySummary
    critic_findings: list[CriticFinding]
    explanation: str
    decision_summary: DecisionSummary | None = None
    horse_decision_cards: list[HorseDecisionCard] = Field(default_factory=list)
    scenario_decision_table: list[ScenarioDecisionRow] = Field(default_factory=list)
    market_disagreement_table: list[MarketDisagreementRow] = Field(default_factory=list)
    model_versions: dict[str, str]
    integrator_versions: dict[str, str] = Field(default_factory=dict)
    calibrator_versions: dict[str, str] = Field(default_factory=dict)
    calibration_audit: dict[str, CalibrationAudit] = Field(default_factory=dict)
    data_snapshot_hash: str
    feature_manifest_hash: str | None = None
    feature_manifest: list[FeatureManifestEntry] = Field(default_factory=list)
    active_probability_variant: str = "market_calibrated"
    run_id: str | None = None
    run_log_path: str | None = None
    run_log: list[dict[str, Any]] = Field(default_factory=list)
    consistency_checks: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
