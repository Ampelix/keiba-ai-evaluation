from __future__ import annotations

import pandas as pd


def drop_feature_family(frame: pd.DataFrame, family: str) -> pd.DataFrame:
    columns = [column for column in frame.columns if not column.startswith(f"expert_{family}")]
    return frame[columns].copy()
