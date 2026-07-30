from __future__ import annotations

import pandas as pd

from .base_features import minmax, numeric, percentile_from_rank


def strength_block(df: pd.DataFrame) -> pd.DataFrame:
    field_size = numeric(df, "field_size").fillna(df.groupby("target_race_id")["horse_id"].transform("count"))
    return pd.DataFrame(
        {
            "combined_rank_component": percentile_from_rank(numeric(df, "combined_rank_in_race"), field_size),
            "general_rank_component": percentile_from_rank(numeric(df, "general_rank_in_race"), field_size),
            "strength_component": minmax(numeric(df, "strength_deviation")),
            "recent_component": minmax(numeric(df, "recent_field_adjusted_score")),
        },
        index=df.index,
    )
