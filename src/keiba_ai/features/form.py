from __future__ import annotations

import numpy as np
import pandas as pd


def recent_trend(values: pd.Series) -> float | None:
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    if len(numeric) < 2:
        return None
    x = np.arange(len(numeric), dtype=float)
    slope, _ = np.polyfit(x, numeric.to_numpy(dtype=float), 1)
    return float(slope)


def interval_effect(days: float | None, ideal_days: float = 28.0) -> float | None:
    if days is None:
        return None
    return float(max(-0.4, min(0.4, 1.0 - abs(days - ideal_days) / 70.0)))


def pace_load_proxy(passing_positions: str | None, margin: float | None) -> float | None:
    tokens = pd.to_numeric(pd.Series(str(passing_positions or "").split("-")), errors="coerce").dropna()
    if tokens.empty and margin is None:
        return None
    position_stress = 0.0 if len(tokens) < 2 else float(abs(tokens.iloc[0] - tokens.iloc[-1]) / max(len(tokens), 1))
    margin_stress = 0.0 if margin is None else float(abs(margin))
    return float(position_stress * 0.5 + margin_stress * 0.2)
