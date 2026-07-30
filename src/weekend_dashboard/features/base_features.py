from __future__ import annotations

import numpy as np
import pandas as pd


def numeric(df: pd.DataFrame, column: str, default: float = np.nan) -> pd.Series:
    if column not in df.columns:
        return pd.Series(default, index=df.index, dtype=float)
    return pd.to_numeric(df[column], errors="coerce")


def minmax(series: pd.Series, default: float = 0.5, inverse: bool = False) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    mn = s.min(skipna=True)
    mx = s.max(skipna=True)
    if pd.isna(mn) or pd.isna(mx) or mx == mn:
        out = pd.Series(default, index=series.index, dtype=float)
    else:
        out = (s - mn) / (mx - mn)
    if inverse:
        out = 1.0 - out
    return out.clip(0, 1).fillna(default)


def percentile_from_rank(rank: pd.Series, field_size: pd.Series) -> pd.Series:
    rank = pd.to_numeric(rank, errors="coerce")
    field_size = pd.to_numeric(field_size, errors="coerce")
    denom = (field_size - 1).replace(0, np.nan)
    return (1.0 - ((rank - 1.0) / denom)).clip(0, 1).fillna(0.5)
