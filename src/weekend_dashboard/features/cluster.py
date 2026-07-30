from __future__ import annotations

import pandas as pd

from .base_features import minmax, numeric


def cluster_block(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "cluster_top3_component": minmax(numeric(df, "cluster_top3_rate")),
            "cluster_confidence_component": numeric(df, "cluster_probability").fillna(0.5).clip(0, 1),
            "data_reliability_component": numeric(df, "data_reliability").fillna(0.5).clip(0, 1),
        },
        index=df.index,
    )
