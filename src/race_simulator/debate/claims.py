from __future__ import annotations

from dataclasses import dataclass

TARGET_HORSE = "horse"
TARGET_RACE = "race"

CLAIM_TYPES_HORSE = (
    "win_candidate",
    "top3_candidate",
    "top5_candidate",
    "top10_candidate",
    "underpriced_longshot",
    "overbet_favorite",
    "not_reachable_normally",
    "reachable_only_with_scenario",
    "data_insufficient",
)

CLAIM_TYPES_RACE = (
    "race_is_predictable",
    "race_is_chaotic",
    "race_is_front_survival",
    "race_is_front_collapse",
    "race_has_value",
    "race_should_skip",
)


@dataclass(frozen=True)
class ClaimDefinition:
    claim_type: str
    target_type: str
    description: str = ""

