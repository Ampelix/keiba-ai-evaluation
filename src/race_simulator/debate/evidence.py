from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Evidence:
    evidence_id: str
    target_type: Literal["horse", "race"]
    target_id: str
    claim_type: str
    direction: Literal["support", "oppose"]
    weight: float
    confidence: float
    source_feature: str
    description: str
    scenario: str | None = None

