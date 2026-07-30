from __future__ import annotations

import numpy as np
import pandas as pd

from .base_features import numeric, percentile_from_rank


def market_block(df: pd.DataFrame) -> pd.DataFrame:
    field_size = numeric(df, "field_size").fillna(df.groupby("target_race_id")["horse_id"].transform("count"))
    popularity = numeric(df, "popularity")
    odds = numeric(df, "odds")
    market_rank_score = percentile_from_rank(popularity, field_size)
    odds_value = np.log1p(odds.clip(lower=0)).replace([np.inf, -np.inf], np.nan)
    odds_value = odds_value.groupby(df["target_race_id"]).transform(lambda s: ((s - s.min()) / (s.max() - s.min())) if s.max() != s.min() else 0.5)
    return pd.DataFrame(
        {
            "market_rank_score": market_rank_score,
            "odds_value_score": odds_value.clip(0, 1).fillna(0.5),
        },
        index=df.index,
    )
