from __future__ import annotations

import pandas as pd

from ..features.base_features import minmax, numeric


def probability_block_score(df: pd.DataFrame) -> pd.Series:
    win = numeric(df, "model_win_prob")
    top3 = numeric(df, "model_top3_prob")
    cluster = numeric(df, "cluster_top3_rate")
    win_s = minmax(win)
    top3_s = top3.fillna(minmax(cluster)).clip(0, 1)
    cluster_s = minmax(cluster)
    return (top3_s * 0.55 + win_s * 0.20 + cluster_s * 0.25).clip(0, 1)
