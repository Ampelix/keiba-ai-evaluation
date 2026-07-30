from __future__ import annotations

import pandas as pd

from .base_features import numeric


def distance_block(df: pd.DataFrame) -> pd.DataFrame:
    risk = numeric(df, "distance_risk_score").fillna(0.0).clip(0, 1)
    cut = df.get("distance_cut_flag", pd.Series(False, index=df.index)).fillna(False).astype(str).str.lower().isin(["true", "1", "yes", "y"])
    return pd.DataFrame({"distance_risk_component": risk, "distance_cut_component": cut.astype(float)}, index=df.index)
