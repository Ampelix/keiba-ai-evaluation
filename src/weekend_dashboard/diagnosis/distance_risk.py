from __future__ import annotations

import pandas as pd


def ensure_distance_risk(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "distance_risk_score" not in out.columns:
        out["distance_risk_score"] = 0.0
    if "distance_cut_flag" not in out.columns:
        out["distance_cut_flag"] = False
    return out
