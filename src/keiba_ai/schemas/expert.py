from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from .evidence import EvidenceRef
from .feature import FeatureManifestEntry
from .race import PaceScenario, SimilarRace


class HorseExpertPrediction(BaseModel):
    horse_id: str
    score: float | None = None
    win_probability: float | None = None
    top3_probability: float | None = None
    uncertainty: float | None = None
    feature_contributions: dict[str, float | None] = Field(default_factory=dict)
    scenario_probabilities: dict[str, float] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class Hypothesis(BaseModel):
    hypothesis_id: str
    statement: str
    probability: float | None = None
    affected_horses: list[str] = Field(default_factory=list)
    supporting_evidence_ids: list[str] = Field(default_factory=list)
    counter_evidence_ids: list[str] = Field(default_factory=list)
    break_conditions: list[str] = Field(default_factory=list)


class ExpertOutput(BaseModel):
    expert_name: str
    expert_version: str
    race_id: str
    as_of: datetime
    status: str
    trained: bool = False
    predictions: list[HorseExpertPrediction] = Field(default_factory=list)
    scenarios: list[PaceScenario] = Field(default_factory=list)
    similar_races: list[SimilarRace] = Field(default_factory=list)
    hypotheses: list[Hypothesis] = Field(default_factory=list)
    evidence: list[EvidenceRef] = Field(default_factory=list)
    counter_evidence: list[EvidenceRef] = Field(default_factory=list)
    applicable_conditions: list[str] = Field(default_factory=list)
    effective_sample_size: float | None = None
    uncertainty: float | None = None
    ood_score: float | None = None
    warnings: list[str] = Field(default_factory=list)
    feature_manifest: list[FeatureManifestEntry] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
