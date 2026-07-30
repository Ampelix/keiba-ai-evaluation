from __future__ import annotations

import pandas as pd

from .base_features import numeric


def uncertainty_block(df: pd.DataFrame) -> pd.DataFrame:
    uncertainty = numeric(df, "uncertainty_penalty").fillna(1.0 - numeric(df, "data_reliability").fillna(0.5))
    return pd.DataFrame({"uncertainty_component": uncertainty.clip(0, 1)}, index=df.index)
