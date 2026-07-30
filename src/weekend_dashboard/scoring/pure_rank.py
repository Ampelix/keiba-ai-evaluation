from __future__ import annotations

import pandas as pd

from ..features.strength import strength_block
from ..features.time_field import time_field_block


def pure_rank_score(df: pd.DataFrame) -> pd.Series:
    strength = strength_block(df)
    time_field = time_field_block(df)
    return (
        strength["combined_rank_component"] * 0.30
        + strength["general_rank_component"] * 0.18
        + time_field["time_rank_component"] * 0.20
        + strength["strength_component"] * 0.14
        + time_field["absolute_time_component"] * 0.10
        + strength["recent_component"] * 0.08
    ).clip(0, 1)
