from __future__ import annotations

from keiba_ai.features.base import normalize_probabilities


def normalize_implied_probabilities(raw: dict[str, float]) -> dict[str, float]:
    return normalize_probabilities(raw)
