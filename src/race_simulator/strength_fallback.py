from __future__ import annotations

import numpy as np
import pandas as pd


def _to_numeric(series: pd.Series | None, default: float = 0.0) -> pd.Series:
    if series is None:
        return pd.Series(dtype=float)
    return pd.to_numeric(series, errors="coerce").fillna(default)


def _percentile_within_group(series: pd.Series, ascending: bool = False) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    valid = s.notna()
    out = pd.Series(np.nan, index=s.index, dtype=float)
    if valid.sum() == 0:
        return out
    ranks = s[valid].rank(method="average", ascending=ascending)
    n = int(valid.sum())
    if n <= 1:
        out.loc[valid] = 50.0
        return out
    if ascending:
        pct = 100.0 * (ranks - 1.0) / (n - 1.0)
    else:
        pct = 100.0 * (1.0 - (ranks - 1.0) / (n - 1.0))
    out.loc[valid] = pct.clip(0.0, 100.0)
    return out


def _z_deviation(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    mean = s.mean(skipna=True)
    std = s.std(skipna=True)
    if pd.isna(std) or std == 0:
        return pd.Series(50.0, index=s.index, dtype=float)
    return 50.0 + 10.0 * (s - mean) / std


def fill_strength_fallback(detail: pd.DataFrame) -> pd.DataFrame:
    out = detail.copy()
    if out.empty or "race_id" not in out.columns:
        return out

    out["race_id"] = out["race_id"].astype(str)

    if "model_score" in out.columns:
        out["_fallback_model_raw"] = pd.to_numeric(out["model_score"], errors="coerce")
    elif "confidence_score" in out.columns:
        out["_fallback_model_raw"] = pd.to_numeric(out["confidence_score"], errors="coerce")
    else:
        out["_fallback_model_raw"] = np.nan

    win_rate = _to_numeric(out["win_rate"], 0.0) if "win_rate" in out.columns else pd.Series(0.0, index=out.index)
    top3_rate = _to_numeric(out["top3_rate"], 0.0) if "top3_rate" in out.columns else pd.Series(0.0, index=out.index)
    top5_rate = _to_numeric(out["top5_rate"], 0.0) if "top5_rate" in out.columns else pd.Series(0.0, index=out.index)
    expected_rank = pd.to_numeric(out["expected_rank"], errors="coerce") if "expected_rank" in out.columns else pd.Series(np.nan, index=out.index)
    rank_std = pd.to_numeric(out["rank_std"], errors="coerce") if "rank_std" in out.columns else pd.Series(np.nan, index=out.index)

    time_proxy = (
        0.42 * top3_rate
        + 0.28 * top5_rate
        + 0.18 * win_rate
        + 0.12 * (1.0 / expected_rank.replace(0, np.nan))
    ).fillna(0.0)
    if "confidence_score" in out.columns:
        time_proxy = 0.88 * time_proxy + 0.12 * _to_numeric(out["confidence_score"], 0.0)

    out["_fallback_time_raw"] = time_proxy
    out["_fallback_strength_score"] = out.groupby("race_id", sort=False)["_fallback_model_raw"].transform(lambda s: _percentile_within_group(s, ascending=False))
    out["_fallback_time_score"] = out.groupby("race_id", sort=False)["_fallback_time_raw"].transform(lambda s: _percentile_within_group(s, ascending=False))

    if "strength_score" in out.columns:
        out["strength_score"] = pd.to_numeric(out["strength_score"], errors="coerce").fillna(out["_fallback_strength_score"])
    else:
        out["strength_score"] = out["_fallback_strength_score"]

    if "absolute_time_field_score" in out.columns:
        out["absolute_time_field_score"] = pd.to_numeric(out["absolute_time_field_score"], errors="coerce").fillna(out["_fallback_time_score"])
    else:
        out["absolute_time_field_score"] = out["_fallback_time_score"]

    if "combined_score" in out.columns:
        out["combined_score"] = pd.to_numeric(out["combined_score"], errors="coerce").fillna(
            0.65 * out["strength_score"] + 0.35 * out["absolute_time_field_score"]
        )
    else:
        out["combined_score"] = 0.65 * out["strength_score"] + 0.35 * out["absolute_time_field_score"]

    if "strength_deviation" in out.columns:
        out["strength_deviation"] = pd.to_numeric(out["strength_deviation"], errors="coerce").fillna(_z_deviation(out["strength_score"]))
    else:
        out["strength_deviation"] = _z_deviation(out["strength_score"])

    if "race_absolute_time_field_deviation" in out.columns:
        out["race_absolute_time_field_deviation"] = pd.to_numeric(out["race_absolute_time_field_deviation"], errors="coerce").fillna(_z_deviation(out["absolute_time_field_score"]))
    else:
        out["race_absolute_time_field_deviation"] = _z_deviation(out["absolute_time_field_score"])

    if "combined_rank_in_race" in out.columns:
        out["combined_rank_in_race"] = pd.to_numeric(out["combined_rank_in_race"], errors="coerce").fillna(
            out.groupby("race_id")["combined_score"].rank(method="first", ascending=False)
        )
    else:
        out["combined_rank_in_race"] = out.groupby("race_id")["combined_score"].rank(method="first", ascending=False)

    if "general_rank_in_race" in out.columns:
        out["general_rank_in_race"] = pd.to_numeric(out["general_rank_in_race"], errors="coerce").fillna(
            out.groupby("race_id")["strength_score"].rank(method="first", ascending=False)
        )
    else:
        out["general_rank_in_race"] = out.groupby("race_id")["strength_score"].rank(method="first", ascending=False)

    if "time_field_rank_in_race" in out.columns:
        out["time_field_rank_in_race"] = pd.to_numeric(out["time_field_rank_in_race"], errors="coerce").fillna(
            out.groupby("race_id")["absolute_time_field_score"].rank(method="first", ascending=False)
        )
    else:
        out["time_field_rank_in_race"] = out.groupby("race_id")["absolute_time_field_score"].rank(method="first", ascending=False)

    if "horse_name_strength" not in out.columns and "horse_name" in out.columns:
        out["horse_name_strength"] = out["horse_name"]

    out = out.drop(columns=[c for c in ["_fallback_strength_score", "_fallback_time_score", "_fallback_model_raw", "_fallback_time_raw"] if c in out.columns], errors="ignore")
    return out
