from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import joblib

from keiba_ai.schemas.evidence import EvidenceRef
from keiba_ai.schemas.expert import ExpertOutput, HorseExpertPrediction
from keiba_ai.schemas.feature import FeatureManifestEntry
from keiba_ai.schemas.race import RaceSnapshot


class Expert(ABC):
    name: str = "expert"
    version: str = "0.1.0"
    uses_market: bool = False
    required: bool = False
    trained: bool = False

    def fit(self, training_data: Any, context: dict[str, Any] | None = None) -> Expert:
        self.trained = True
        return self

    @abstractmethod
    def predict(self, race_snapshot: RaceSnapshot) -> ExpertOutput:
        raise NotImplementedError

    def feature_manifest(self) -> list[FeatureManifestEntry]:
        return []

    def save(self, path: str | Path) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> Expert:
        return joblib.load(path)

    def healthcheck(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "healthy": True,
            "trained": self.trained,
        }


def build_prediction(
    horse_id: str,
    score: float | None,
    uncertainty: float | None,
    contributions: dict[str, float | None] | None = None,
    scenario_probabilities: dict[str, float] | None = None,
    warnings: list[str] | None = None,
) -> HorseExpertPrediction:
    return HorseExpertPrediction(
        horse_id=horse_id,
        score=score,
        uncertainty=uncertainty,
        feature_contributions=contributions or {},
        scenario_probabilities=scenario_probabilities or {},
        warnings=warnings or [],
    )


def make_evidence(evidence_id: str, evidence_type: str, source_id: str, summary: str, race_id: str | None = None, horse_id: str | None = None) -> EvidenceRef:
    return EvidenceRef(
        evidence_id=evidence_id,
        evidence_type=evidence_type,
        source_id=source_id,
        race_id=race_id,
        horse_id=horse_id,
        observed_at=None,
        summary=summary,
    )
