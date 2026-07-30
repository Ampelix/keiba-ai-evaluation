from __future__ import annotations

import pandas as pd

from ..features.market import market_block


def market_gap_score(df: pd.DataFrame, pure_score: pd.Series) -> pd.Series:
    market = market_block(df)
    model_rank = pure_score.groupby(df["target_race_id"]).rank(method="min", ascending=False)
    field_size = df.groupby("target_race_id")["horse_id"].transform("count")
    model_rank_score = 1.0 - ((model_rank - 1.0) / (field_size - 1).replace(0, pd.NA))
    model_rank_score = model_rank_score.fillna(0.5).clip(0, 1)
    gap = model_rank_score - market["market_rank_score"]
    value = (gap.clip(lower=0) * 0.72 + market["odds_value_score"] * 0.28).clip(0, 1)
    return value.fillna(0.0)


def market_adjusted_score(pure_score: pd.Series, probability_score: pd.Series, market_gap: pd.Series, risk_score: pd.Series) -> pd.Series:
    return (pure_score * 0.58 + probability_score * 0.22 + market_gap * 0.14 - risk_score * 0.18).clip(0, 1)
