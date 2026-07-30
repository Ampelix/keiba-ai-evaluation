from __future__ import annotations

import pandas as pd

from .base_features import minmax, numeric, percentile_from_rank


def time_field_block(df: pd.DataFrame) -> pd.DataFrame:
    field_size = numeric(df, "field_size").fillna(df.groupby("target_race_id")["horse_id"].transform("count"))
    return pd.DataFrame(
        {
            "time_rank_component": percentile_from_rank(numeric(df, "time_field_rank_in_race"), field_size),
            "absolute_time_component": minmax(numeric(df, "race_absolute_time_field_deviation")),
        },
        index=df.index,
    )
