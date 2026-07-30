from __future__ import annotations

import numpy as np
import pandas as pd


def numeric(df: pd.DataFrame, column: str, default: float = 0.0) -> pd.Series:
    if column not in df.columns:
        return pd.Series(default, index=df.index, dtype=float)
    return pd.to_numeric(df[column], errors="coerce").fillna(default)


def bool_flag(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series(False, index=df.index)
    return df[column].fillna(False).astype(str).str.lower().isin(["true", "1", "yes", "y"])


def add_action_scores(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    field_size = out.groupby("race_id")["horse_id"].transform("count").replace(0, np.nan)
    pure_rank = numeric(out, "pure_rank_in_race", 99)
    adj_rank = numeric(out, "market_adjusted_rank_in_race", 99)
    pure_rank_score = numeric(out, "pure_rank_score", 0.0)
    probability = numeric(out, "probability_block_score", 0.0)
    market_gap = numeric(out, "market_gap_score", 0.0)
    market_adjusted = numeric(out, "market_adjusted_score", 0.0)
    risk = numeric(out, "risk_score", 0.0)
    distance_risk = numeric(out, "distance_risk_score", 0.0)
    cut_flag = bool_flag(out, "distance_cut_flag")
    popularity = numeric(out, "popularity", np.nan)
    odds = numeric(out, "odds", np.nan)

    out["_rank_strength"] = (1.0 - ((pure_rank - 1.0) / (field_size - 1.0))).clip(0, 1).fillna(0.5)
    out["_adjusted_rank_strength"] = (1.0 - ((adj_rank - 1.0) / (field_size - 1.0))).clip(0, 1).fillna(0.5)
    out["_model_vs_market_gap"] = ((popularity - pure_rank) / field_size).clip(-1, 1).fillna(0.0)
    out["_market_data_missing"] = popularity.isna() | odds.isna()
    out["_race_market_missing_rate"] = out.groupby("race_id")["_market_data_missing"].transform("mean").fillna(1.0)

    top_gap_by_race: dict[object, float] = {}
    second_score_by_race: dict[object, float] = {}
    for race_id, sub in out.groupby("race_id", sort=False):
        scores = pd.to_numeric(sub["pure_rank_score"], errors="coerce").dropna().sort_values(ascending=False)
        if len(scores) >= 2:
            top_gap_by_race[race_id] = float(scores.iloc[0] - scores.iloc[1])
            second_score_by_race[race_id] = float(scores.iloc[1])
        else:
            top_gap_by_race[race_id] = 0.0
            second_score_by_race[race_id] = 0.0
    out["_top_score_gap"] = out["race_id"].map(top_gap_by_race).fillna(0.0)
    out["_second_pure_rank_score"] = out["race_id"].map(second_score_by_race).fillna(0.0)
    out["_score_gap_to_second"] = (pure_rank_score - out["_second_pure_rank_score"]).where(pure_rank.eq(1), 0.0)
    out["_risk_race_percentile"] = out.groupby("race_id")["risk_score"].rank(pct=True, method="average").fillna(0.0)
    out["_market_gap_race_percentile"] = out.groupby("race_id")["market_gap_score"].rank(pct=True, method="average").fillna(0.0)
    out["_core_score"] = (
        pure_rank_score * 0.34
        + probability * 0.26
        + out["_rank_strength"] * 0.18
        + out["_adjusted_rank_strength"] * 0.12
        - risk * 0.22
        - cut_flag.astype(float) * 0.18
    ).clip(0, 1)
    out["_value_score"] = (
        market_gap * 0.48
        + out["_model_vs_market_gap"].clip(lower=0) * 0.22
        + probability * 0.16
        + pure_rank_score * 0.14
        - risk * 0.18
    ).clip(0, 1)
    out["_risk_action_score"] = (
        risk * 0.56
        + distance_risk * 0.24
        + cut_flag.astype(float) * 0.20
    ).clip(0, 1)
    out["_action_base_score"] = (
        market_adjusted * 0.34
        + pure_rank_score * 0.24
        + probability * 0.22
        + market_gap * 0.10
        - risk * 0.18
    ).clip(0, 1)
    return out
