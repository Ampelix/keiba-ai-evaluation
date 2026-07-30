from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from .whatif import frame_fit_score


BASE_PROB_COLUMNS = ("win5_first_pick_prob", "predicted_win_prob", "model_win_prob", "win_rate", "base_win_rate")


def _num(value: object, default: float = np.nan) -> float:
    try:
        if value is None or pd.isna(value):
            return float(default)
        if isinstance(value, str) and not value.strip():
            return float(default)
        return float(value)
    except Exception:
        return float(default)


def _series(df: pd.DataFrame, col: str, default: float = np.nan) -> pd.Series:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce")
    return pd.Series(np.full(len(df), default), index=df.index, dtype=float)


def _first_existing(df: pd.DataFrame, cols: Iterable[str]) -> str | None:
    for col in cols:
        if col in df.columns:
            return col
    return None


def _minmax(series: pd.Series, inverse: bool = False, neutral: float = 0.5) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    mn = s.min(skipna=True)
    mx = s.max(skipna=True)
    if pd.isna(mn) or pd.isna(mx) or mx == mn:
        out = pd.Series(np.full(len(s), neutral), index=series.index, dtype=float)
    else:
        out = ((s - mn) / (mx - mn)).clip(0.0, 1.0).fillna(neutral)
    return 1.0 - out if inverse else out


def _rank_score(series: pd.Series, field_size: int, ascending: bool = True) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    if s.notna().any():
        rank = s.rank(method="min", ascending=ascending)
    else:
        rank = pd.Series(np.nan, index=series.index, dtype=float)
    n = max(field_size, 1)
    return (1.0 - ((rank.fillna(n) - 1.0) / max(n - 1.0, 1.0))).clip(0.0, 1.0)


def _softmax(values: pd.Series) -> pd.Series:
    raw = pd.to_numeric(values, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    if len(raw) == 0:
        return pd.Series(dtype=float)
    raw = raw - np.nanmax(raw)
    ex = np.exp(np.clip(raw, -50.0, 50.0))
    denom = float(np.nansum(ex))
    if denom <= 0:
        return pd.Series(np.full(len(raw), 1.0 / max(len(raw), 1)), index=values.index)
    return pd.Series(ex / denom, index=values.index)


def _pick_base_prob(df: pd.DataFrame) -> pd.Series:
    for col in BASE_PROB_COLUMNS:
        if col in df.columns and col != "win5_first_pick_prob":
            prob = pd.to_numeric(df[col], errors="coerce")
            if prob.notna().any():
                return prob.fillna(0.0).clip(0.0, 1.0)
    score_col = _first_existing(df, ["model_score", "combined_score", "strength_score"])
    if score_col is None:
        return pd.Series(np.full(len(df), 1.0 / max(len(df), 1)), index=df.index, dtype=float)
    return _softmax(df[score_col]).clip(0.0, 1.0)


def _race_volatility(sub: pd.DataFrame) -> float:
    race_type = " ".join(str(v) for v in sub.get("race_type", pd.Series(dtype=str)).dropna().unique())
    recommendation = " ".join(str(v) for v in sub.get("recommendation", pd.Series(dtype=str)).dropna().unique())
    if any(word in race_type + recommendation for word in ["穴期待", "穴狙い"]):
        return 0.25
    if any(word in race_type + recommendation for word in ["高信頼", "軸", "single"]):
        return 0.75
    if any(word in race_type + recommendation for word in ["混戦", "skip", "見送り"]):
        return 1.20
    return 1.0


@dataclass(frozen=True)
class Win5FirstPickConfig:
    frame_weight: float = 0.18
    time_weight: float = 0.34
    condition_weight: float = 0.20
    distance_weight: float = 0.16
    market_weight: float = 0.12
    logit_scale: float = 0.58


def apply_win5_first_pick_scoring(df: pd.DataFrame, config: Win5FirstPickConfig | None = None) -> pd.DataFrame:
    """
    Add the WIN5-only first-pick score for selecting one winner from each target race.

    This is intentionally separate from normal finish-order ranking. The base probability remains
    the anchor, and race-day fit factors are used only to move close first-pick candidates.
    """

    cfg = config or Win5FirstPickConfig()
    out = df.copy()
    if out.empty:
        return out
    if "race_id" not in out.columns:
        out["race_id"] = "unknown"

    out["base_win5_first_pick_prob"] = _pick_base_prob(out)
    pieces: list[pd.DataFrame] = []
    for _, sub in out.groupby("race_id", sort=False):
        sub = sub.copy()
        field_size = max(len(sub), 1)
        base_prob = pd.to_numeric(sub["base_win5_first_pick_prob"], errors="coerce").fillna(0.0).clip(0.0, 1.0)

        frame_no = _series(sub, "frame_no", np.nan)
        sub["win5_first_pick_frame_fit_score"] = [
            frame_fit_score(frame, field_size)[0] for frame in frame_no
        ]
        sub["win5_first_pick_frame_reason"] = [
            frame_fit_score(frame, field_size)[1] for frame in frame_no
        ]
        sub["win5_first_pick_frame_fit_score"] = pd.to_numeric(sub["win5_first_pick_frame_fit_score"], errors="coerce").fillna(0.5)

        time_parts = []
        if "time_field_rank_in_race" in sub.columns:
            time_parts.append(_rank_score(sub["time_field_rank_in_race"], field_size, ascending=True))
        if "absolute_time_field_score" in sub.columns:
            time_parts.append(_minmax(sub["absolute_time_field_score"]))
        if "race_absolute_time_field_deviation" in sub.columns:
            time_parts.append(_minmax(sub["race_absolute_time_field_deviation"]))
        if "avg_gap_to_winner_sec" in sub.columns:
            time_parts.append(_minmax(sub["avg_gap_to_winner_sec"], inverse=True))
        sub["win5_first_pick_time_fit_score"] = (
            pd.concat(time_parts, axis=1).mean(axis=1).fillna(0.5) if time_parts else pd.Series(0.5, index=sub.index)
        )

        condition_parts = []
        if "recent_field_adjusted_score" in sub.columns:
            condition_parts.append(_minmax(sub["recent_field_adjusted_score"]))
        if "recent_time_deviation" in sub.columns:
            condition_parts.append(_minmax(sub["recent_time_deviation"]))
        if "rank_std" in sub.columns:
            condition_parts.append(_minmax(sub["rank_std"], inverse=True))
        if "confidence_score" in sub.columns:
            condition_parts.append(_series(sub, "confidence_score", 0.5).clip(0.0, 1.0))
        sub["win5_first_pick_condition_score"] = (
            pd.concat(condition_parts, axis=1).mean(axis=1).fillna(0.5) if condition_parts else pd.Series(0.5, index=sub.index)
        )

        distance_parts = []
        if "distance_endurance_score" in sub.columns:
            distance_parts.append(_series(sub, "distance_endurance_score", np.nan).clip(0.0, 1.0))
        if "distance_risk_score" in sub.columns:
            risk = _series(sub, "distance_risk_score", np.nan)
            distance_parts.append((1.0 - (risk / 100.0 if risk.max(skipna=True) > 1.0 else risk)).clip(0.0, 1.0))
        if "projected_distance_rating" in sub.columns:
            distance_parts.append(_minmax(sub["projected_distance_rating"]))
        if "stamina_score" in sub.columns:
            stamina = _series(sub, "stamina_score", np.nan)
            distance_parts.append((stamina / 100.0 if stamina.max(skipna=True) > 1.0 else stamina).clip(0.0, 1.0))
        sub["win5_first_pick_distance_score"] = (
            pd.concat(distance_parts, axis=1).mean(axis=1).fillna(0.5) if distance_parts else pd.Series(0.5, index=sub.index)
        )
        sub["win5_first_pick_distance_note"] = "距離/持久力列あり" if distance_parts else "距離/持久力列なしのため中立"

        pop = _series(sub, "popularity", np.nan)
        model_rank_col = _first_existing(sub, ["model_rank", "combined_rank_in_race", "general_rank_in_race"])
        model_rank = _series(sub, model_rank_col, np.nan) if model_rank_col else base_prob.rank(method="min", ascending=False)
        overlay = ((pop - model_rank) / model_rank.clip(lower=1.0)).replace([np.inf, -np.inf], np.nan)
        sub["win5_first_pick_market_overlay_score"] = overlay.clip(-1.0, 3.0).fillna(0.0).clip(lower=0.0) / 3.0

        sub["win5_first_pick_suitability_score"] = (
            cfg.frame_weight * sub["win5_first_pick_frame_fit_score"]
            + cfg.time_weight * sub["win5_first_pick_time_fit_score"]
            + cfg.condition_weight * sub["win5_first_pick_condition_score"]
            + cfg.distance_weight * sub["win5_first_pick_distance_score"]
            + cfg.market_weight * sub["win5_first_pick_market_overlay_score"]
        )
        volatility = _race_volatility(sub)
        base_logit = np.log(base_prob.clip(1e-6, 1 - 1e-6) / (1.0 - base_prob.clip(1e-6, 1 - 1e-6)))
        sub["_win5_first_pick_logit"] = base_logit + cfg.logit_scale * volatility * (sub["win5_first_pick_suitability_score"] - 0.5)
        sub["win5_first_pick_prob"] = _softmax(sub["_win5_first_pick_logit"]).clip(0.0, 1.0)
        sub["win5_first_pick_rank"] = sub["win5_first_pick_prob"].rank(method="min", ascending=False).astype(int)
        sub["win5_first_pick_rank_shift"] = model_rank.fillna(field_size).astype(float) - sub["win5_first_pick_rank"].astype(float)

        reason_rows = []
        for _, row in sub.iterrows():
            reason_bits = [
                f"枠={row['win5_first_pick_frame_reason']}",
                f"タイム適性={row['win5_first_pick_time_fit_score']:.2f}",
                f"近走状態={row['win5_first_pick_condition_score']:.2f}",
                f"距離={row['win5_first_pick_distance_note']}",
            ]
            if float(row.get("win5_first_pick_market_overlay_score", 0.0)) >= 0.15:
                reason_bits.append("人気よりモデル評価が上")
            if float(row.get("win5_first_pick_rank_shift", 0.0)) > 0:
                reason_bits.append(f"補正で{row['win5_first_pick_rank_shift']:.0f}位浮上")
            reason_rows.append(" / ".join(reason_bits))
        sub["win5_first_pick_reason"] = reason_rows
        pieces.append(sub.drop(columns=["_win5_first_pick_logit"], errors="ignore"))

    return pd.concat(pieces, ignore_index=False).sort_index()
