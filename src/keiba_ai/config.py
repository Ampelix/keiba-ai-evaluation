from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class PathConfig(BaseModel):
    data_dir: Path = Path("data/sample/demo")
    artifact_dir: Path = Path("artifacts/keiba_ai")
    report_dir: Path = Path("artifacts/keiba_ai/reports")
    model_dir: Path = Path("artifacts/keiba_ai/models")
    bundle_dir: Path = Path("artifacts/keiba_ai/models/bundles")


class SimulationConfig(BaseModel):
    n_simulations: int = 512
    random_seed: int = 42


class AuditConfig(BaseModel):
    calibration_delta_warning_threshold: float = 0.10
    role_similarity_min_ess: float = 1.5


class RealDataConfig(BaseModel):
    source_timezone: str = "Asia/Tokyo"
    strict_available_at: bool = True
    allow_missing_optional_tables: bool = True
    target_races_per_year: int | None = 24
    target_race_selector: str = "head_per_year"
    column_mappings: dict[str, dict[str, str]] = Field(default_factory=dict)


class ExperimentConfig(BaseModel):
    enabled: list[str] = Field(
        default_factory=lambda: [
            "ability",
            "pace",
            "suitability",
            "race_archetype",
            "historical_trend",
            "ood",
            "calibration",
        ]
    )
    ood_penalty_weight: float = 0.20
    similarity_min_effective_sample_size: float = 2.0
    historical_shrinkage_weight: float = 0.50
    role_similarity_weight_cap: float = 1.50
    similarity_threshold: float = 0.40
    historical_min_sample_size: int = 4
    no_market_availability_gate_weight: float = 0.15
    no_market_uncertainty_penalty_weight: float = 0.20
    no_market_low_sample_penalty_weight: float = 0.15
    candidate_gate_enabled: bool = True
    candidate_gate_mode: str = "hard"
    candidate_gate_outside_union_factor: float = 0.05
    candidate_gate_single_vote_factor: float = 0.55
    candidate_gate_multi_vote_boost: float = 0.45
    family_mixture_enabled: bool = True
    family_mixture_base_weight: float = 0.60
    family_mixture_expert_weight_total: float = 0.40
    family_mixture_dynamic_enabled: bool = True
    family_mixture_use_oof_priors: bool = True
    no_market_v2_enabled: list[str] = Field(
        default_factory=lambda: [
            "ability",
            "pace",
            "suitability",
            "form",
            "track",
            "archetype",
            "historical",
            "ood",
            "all",
        ]
    )
    no_market_v3_enabled: list[str] = Field(
        default_factory=lambda: [
            "ability",
            "pace",
            "suitability",
            "form",
            "ood",
            "all",
        ]
    )
    ablation_parallelism: int = 6


class WalkForwardFold(BaseModel):
    train_start_year: int
    train_end_year: int
    test_year: int


class EvaluationConfig(BaseModel):
    folds: list[WalkForwardFold] = Field(default_factory=list)


class AppConfig(BaseModel):
    project_name: str = "keiba-ai"
    version: str = "0.1.0"
    timezone: str = "UTC"
    paths: PathConfig = Field(default_factory=PathConfig)
    simulation: SimulationConfig = Field(default_factory=SimulationConfig)
    audit: AuditConfig = Field(default_factory=AuditConfig)
    real_data: RealDataConfig = Field(default_factory=RealDataConfig)
    experiments: ExperimentConfig = Field(default_factory=ExperimentConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    use_market_in_integrator: bool = True
    active_bundle_id: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AppConfig:
        return cls.model_validate(data)


def load_config(path: str | Path) -> AppConfig:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    return AppConfig.from_dict(data)
