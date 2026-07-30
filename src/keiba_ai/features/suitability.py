from __future__ import annotations

import pandas as pd


def distance_similarity(distance_a: int | None, distance_b: int | None) -> float:
    if distance_a is None or distance_b is None or pd.isna(distance_a) or pd.isna(distance_b):
        return 0.0
    return max(0.0, 1.0 - abs(distance_a - distance_b) / 1200.0)


def weighted_condition_mean(frame: pd.DataFrame, value_col: str, weight_col: str) -> float | None:
    if frame.empty or value_col not in frame.columns:
        return None
    values = pd.to_numeric(frame[value_col], errors="coerce")
    weights = pd.to_numeric(frame.get(weight_col, 1.0), errors="coerce").fillna(1.0)
    valid = values.notna() & weights.notna()
    if not valid.any():
        return None
    denom = float(weights.loc[valid].sum())
    if denom <= 0:
        return None
    return float((values.loc[valid] * weights.loc[valid]).sum() / denom)


def shrink_toward_prior(prior: float, observed: float | None, sample_size: int, strength: float = 4.0) -> float:
    if observed is None:
        return prior
    shrink = min(0.90, sample_size / max(sample_size + strength, 1.0))
    return float((1.0 - shrink) * prior + shrink * observed)
