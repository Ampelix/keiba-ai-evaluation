from __future__ import annotations

import math

import numpy as np
import pandas as pd

from keiba_ai.features.base import normalize_probabilities

PACE_SCENARIOS = ("high_pace", "normal_pace", "slow_pace")
PACE_SUBSCENARIOS = ("lone_leader", "pace_duel", "front_collapse", "slow_sprint")

STYLE_BASE = {
    "front": 1.00,
    "stalk": 0.70,
    "mid": 0.48,
    "closer": 0.24,
}


def parse_positions(value: object) -> list[int]:
    tokens = pd.to_numeric(pd.Series(str(value or "").split("-")), errors="coerce").dropna()
    return [int(item) for item in tokens.tolist()]


def historical_early_speed(past_positions: list[str]) -> float | None:
    early_positions: list[float] = []
    for value in past_positions:
        parsed = parse_positions(value)
        if parsed:
            early_positions.append(float(parsed[0]))
    if not early_positions:
        return None
    mean_position = float(np.mean(early_positions))
    return float(max(0.0, 1.0 - min(mean_position - 1.0, 14.0) / 14.0))


def passing_position_prior(past_positions: list[str]) -> tuple[float | None, float | None]:
    early = historical_early_speed(past_positions)
    if early is None:
        return None, None
    deltas: list[float] = []
    for value in past_positions:
        parsed = parse_positions(value)
        if len(parsed) >= 2:
            deltas.append(float((parsed[0] - parsed[-1]) / max(len(parsed), 1)))
    closing = None if not deltas else float(np.mean(deltas))
    return early, closing


def gate_style_boost(gate: int | None, field_size: int, style: str) -> float:
    if gate is None or field_size <= 1:
        return 0.0
    relative = gate / field_size
    if style == "front":
        return float(0.12 * (0.5 - relative))
    if style == "closer":
        return float(0.08 * (relative - 0.5))
    return float(0.04 * (0.5 - abs(relative - 0.5)))


def pace_entropy(style_scores: dict[str, float]) -> float:
    probabilities = normalize_probabilities(style_scores)
    values = [value for value in probabilities.values() if value > 0]
    if not values:
        return 0.0
    return float(-sum(value * math.log(value) for value in values))


def scenario_distribution(front_runner_count: int, pressure: float, early_competition: float, field_entropy: float) -> dict[str, float]:
    raw = {
        "high_pace": max(0.05, 0.15 + 0.30 * pressure + 0.20 * early_competition),
        "normal_pace": max(0.05, 0.50 - abs(pressure - 0.55) * 0.35),
        "slow_pace": max(0.05, 0.30 + 0.18 * max(0.0, 0.6 - pressure)),
        "lone_leader": max(0.03, 0.45 - 0.18 * max(front_runner_count - 1, 0)),
        "pace_duel": max(0.03, 0.12 + 0.20 * max(front_runner_count - 1, 0)),
        "front_collapse": max(0.03, 0.08 + 0.25 * pressure * max(0.0, 1.0 - field_entropy / max(math.log(max(front_runner_count, 2)), 1e-8))),
        "slow_sprint": max(0.03, 0.10 + 0.18 * max(0.0, 0.5 - pressure)),
    }
    return normalize_probabilities(raw)
