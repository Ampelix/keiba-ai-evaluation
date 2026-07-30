from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


@dataclass
class RaceScenario:
    scenario_id: str
    label: str
    probability: float | None
    confidence: float
    description: str
    favorable_factors: list[str] = field(default_factory=list)
    unfavorable_factors: list[str] = field(default_factory=list)
    evidence: list[str] = field(default_factory=list)


@dataclass
class HorseThesis:
    horse_id: str | int
    horse_name: str
    base_score: float | None
    base_rank: int | None
    win_probability: float | None
    win_paths: list[str]
    lose_paths: list[str]
    favorable_scenarios: list[str]
    unfavorable_scenarios: list[str]
    evidence_for: list[str]
    evidence_against: list[str]
    overlay_score: float
    fragility_score: float
    scenario_fit_score: float
    reasoning_score: float
    final_decision: str
    decision_reason: str


class RaceDecisionType(str, Enum):
    STRONG_SINGLE = "strong_single"
    NARROW_CORE = "narrow_core"
    BALANCED_MULTI = "balanced_multi"
    CHAOTIC_WIDE = "chaotic_wide"
    UPSET_TARGET = "upset_target"
    PASS_OR_LOW_CONFIDENCE = "pass_or_low_confidence"

