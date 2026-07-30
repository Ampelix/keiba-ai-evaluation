from __future__ import annotations

import math

import numpy as np


def sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-float(value)))


def softmax(values: list[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return arr
    shifted = arr - np.max(arr)
    exp = np.exp(shifted)
    denom = exp.sum()
    if denom <= 0 or not np.isfinite(denom):
        return np.full(arr.shape, 1.0 / len(arr))
    return exp / denom


def normalize_probabilities(values: dict[str, float]) -> dict[str, float]:
    total = sum(max(0.0, value) for value in values.values())
    if total <= 0:
        if not values:
            return {}
        uniform = 1.0 / len(values)
        return {key: uniform for key in values}
    return {key: max(0.0, value) / total for key, value in values.items()}
