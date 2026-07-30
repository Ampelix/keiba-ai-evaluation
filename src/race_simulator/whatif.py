from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def _num(value: object, default: float = np.nan) -> float:
    try:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return default
        if isinstance(value, str) and not value.strip():
            return default
        return float(value)
    except Exception:
        return default


def _clip01(value: float) -> float:
    if np.isnan(value):
        return np.nan
    return float(np.clip(value, 0.0, 1.0))


def _series_or_zero(df: pd.DataFrame, col: str) -> pd.Series:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    return pd.Series(0.0, index=df.index, dtype=float)


def _safe_rank_desc(series: pd.Series) -> pd.Series:
    if series.empty:
        return pd.Series(dtype=float)
    return series.rank(method="first", ascending=False)


def frame_fit_score(frame_no: object, field_size: object) -> tuple[float, str]:
    f = _num(frame_no, np.nan)
    n = max(int(_num(field_size, 0) or 0), 1)
    if np.isnan(f):
        return np.nan, "枠番不明"
    inside = 1.0 - ((f - 1.0) / max(n - 1.0, 1.0))
    if f <= 3:
        return float(np.clip(0.75 + 0.25 * inside, 0.0, 1.0)), "内寄りでロスが少ない"
    if f >= max(n - 2, 1):
        return float(np.clip(0.60 + 0.30 * (1.0 - inside), 0.0, 1.0)), "外寄りでも展開次第"
    return float(np.clip(0.45 + 0.35 * (1.0 - abs(inside - 0.5) * 2.0), 0.0, 1.0)), "中枠で平均的"


def distance_fit_score(row: pd.Series) -> tuple[float, str]:
    stamina = _num(row.get("stamina_score"), np.nan)
    distance_extension = _num(row.get("distance_extension_score"), np.nan)
    last_run_distance = _num(row.get("last_run_distance"), np.nan)
    avg_last_3f = _num(row.get("avg_last_3f"), np.nan)
    best_last_3f = _num(row.get("best_last_3f"), np.nan)
    has_high_pace_stamina_fit = bool(row.get("has_high_pace_stamina_fit", False))
    has_slow_pace_sprint_fit = bool(row.get("has_slow_pace_sprint_fit", False))

    score = 0.0
    reasons: list[str] = []
    if not np.isnan(stamina):
        score += np.clip(stamina / 10.0, 0.0, 0.35)
        if stamina >= 4:
            reasons.append("距離実績あり")
    if not np.isnan(distance_extension):
        score += np.clip(distance_extension / 8.0, 0.0, 0.30)
        if distance_extension >= 3:
            reasons.append("延長余地あり")
    if has_high_pace_stamina_fit:
        score += 0.12
        reasons.append("ハイペース耐性")
    if has_slow_pace_sprint_fit:
        score += 0.08
        reasons.append("スロー向き")
    if not np.isnan(last_run_distance):
        if last_run_distance <= 1600:
            score += 0.10
            reasons.append("前走短め")
        elif last_run_distance >= 2000:
            score += 0.08
            reasons.append("前走長め")
    if not np.isnan(avg_last_3f):
        score += np.clip((35.0 - avg_last_3f) / 50.0, 0.0, 0.12)
    if not np.isnan(best_last_3f):
        score += np.clip((36.0 - best_last_3f) / 60.0, 0.0, 0.10)
    if not reasons:
        reasons.append("距離実績は薄い")
    return float(np.clip(score, 0.0, 1.0)), " / ".join(reasons)


def pattern_fit_score(row: pd.Series) -> tuple[float, str]:
    hidden_good_run_rate = _num(row.get("hidden_good_run_rate"), np.nan)
    high_index_failure_rate = _num(row.get("high_index_failure_rate"), np.nan)
    expected_top3_rate = _num(row.get("expected_top3_rate"), np.nan)
    low_index_top3_rate = _num(row.get("low_index_top3_rate"), np.nan)
    competitiveness_type = str(row.get("competitiveness_type") or "")

    score = 0.0
    reasons: list[str] = []
    if not np.isnan(hidden_good_run_rate):
        score += np.clip(hidden_good_run_rate * 0.65, 0.0, 0.35)
        if hidden_good_run_rate >= 0.18:
            reasons.append("隠れ好走パターンあり")
    if not np.isnan(expected_top3_rate):
        score += np.clip(expected_top3_rate * 0.55, 0.0, 0.25)
        if expected_top3_rate >= 0.25:
            reasons.append("期待上位パターン")
    if not np.isnan(low_index_top3_rate):
        score += np.clip(low_index_top3_rate * 0.55, 0.0, 0.20)
        if low_index_top3_rate >= 0.18:
            reasons.append("低指数からの浮上歴")
    if not np.isnan(high_index_failure_rate):
        score -= np.clip(high_index_failure_rate * 0.40, 0.0, 0.25)
        if high_index_failure_rate >= 0.20:
            reasons.append("高指数失速歴")
    if competitiveness_type == "low_index_but_live":
        score += 0.10
        reasons.append("条件次第で生きる型")
    elif competitiveness_type == "not_competitive":
        score -= 0.08
        reasons.append("過去パターンは弱め")
    elif competitiveness_type == "competitive":
        score += 0.08
        reasons.append("安定パターン")
    if not reasons:
        reasons.append("歴史的パターンは中立")
    return float(np.clip(score, 0.0, 1.0)), " / ".join(reasons)


def compute_what_if_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "race_id" in out.columns:
        out["race_id"] = out["race_id"].astype(str)
    if "horse_id" in out.columns:
        out["horse_id"] = out["horse_id"].astype(str)

    if "combined_score" not in out.columns:
        raise ValueError("combined_score column is required for what-if analysis")

    if "frame_no" in out.columns:
        out["_frame_no_num"] = pd.to_numeric(out["frame_no"], errors="coerce")
    else:
        out["_frame_no_num"] = np.nan

    if "actual_finish_position" in out.columns:
        out["actual_finish_position"] = pd.to_numeric(out["actual_finish_position"], errors="coerce")

    if "race_id" not in out.columns:
        out["race_id"] = "unknown"

    group = out.groupby("race_id", sort=False)
    out["_field_size"] = group["horse_id"].transform("count") if "horse_id" in out.columns else group.size().reindex(out.index, method=None)
    out["_frame_fit_score"] = [
        frame_fit_score(frame_no, field_size)[0]
        for frame_no, field_size in zip(out["_frame_no_num"], out["_field_size"], strict=False)
    ]
    out["_frame_fit_reason"] = [
        frame_fit_score(frame_no, field_size)[1]
        for frame_no, field_size in zip(out["_frame_no_num"], out["_field_size"], strict=False)
    ]

    for col in [
        "stamina_score",
        "distance_extension_score",
        "last_run_distance",
        "avg_last_3f",
        "best_last_3f",
        "has_high_pace_stamina_fit",
        "has_slow_pace_sprint_fit",
        "hidden_good_run_rate",
        "high_index_failure_rate",
        "expected_top3_rate",
        "low_index_top3_rate",
        "competitiveness_type",
    ]:
        if col not in out.columns:
            out[col] = np.nan

    dist_pairs = [distance_fit_score(row) for _, row in out.iterrows()]
    patt_pairs = [pattern_fit_score(row) for _, row in out.iterrows()]
    out["_distance_fit_score"] = [score for score, _ in dist_pairs]
    out["_distance_fit_reason"] = [reason for _, reason in dist_pairs]
    out["_pattern_fit_score"] = [score for score, _ in patt_pairs]
    out["_pattern_fit_reason"] = [reason for _, reason in patt_pairs]

    out["_what_if_delta"] = (
        0.55 * pd.to_numeric(out["_frame_fit_score"], errors="coerce").fillna(0.0)
        + 0.85 * pd.to_numeric(out["_distance_fit_score"], errors="coerce").fillna(0.0)
        + 0.75 * pd.to_numeric(out["_pattern_fit_score"], errors="coerce").fillna(0.0)
        - 0.30 * _series_or_zero(out, "data_insufficient_claim_strength")
    )
    out["_what_if_score"] = pd.to_numeric(out["combined_score"], errors="coerce").fillna(0.0) + out["_what_if_delta"]
    out["_what_if_rank"] = group["_what_if_score"].rank(method="first", ascending=False)
    out["_base_rank"] = group["combined_score"].rank(method="first", ascending=False)
    out["_rank_shift"] = out["_base_rank"] - out["_what_if_rank"]
    return out


def summarize_what_if_race(race_df: pd.DataFrame) -> dict[str, object]:
    race_df = race_df.copy()
    if race_df.empty:
        return {
            "what_if_label": "unknown",
            "what_if_comment": "データ不足で判定不能",
            "frame_focus": "",
            "distance_focus": "",
            "pattern_focus": "",
        }

    top = race_df.nsmallest(5, "_what_if_rank") if "_what_if_rank" in race_df.columns else race_df.head(5)
    delta_mean = float(pd.to_numeric(race_df.get("_what_if_delta", 0.0), errors="coerce").fillna(0.0).mean())
    shift_mean = float(pd.to_numeric(race_df.get("_rank_shift", 0.0), errors="coerce").fillna(0.0).abs().mean())
    frame_mean = float(_series_or_zero(top, "_frame_fit_score").mean())
    distance_mean = float(_series_or_zero(top, "_distance_fit_score").mean())
    pattern_mean = float(_series_or_zero(top, "_pattern_fit_score").mean())

    if pattern_mean >= 0.58 and distance_mean >= 0.55:
        label = "距離・歴史適性型"
        comment = "上位候補が距離適性と過去パターンの両面で素直に乗る。"
    elif frame_mean >= 0.60 and distance_mean < 0.50:
        label = "枠主導型"
        comment = "枠補正で順位が動くが、距離適性は別扱いで見る必要がある。"
    elif delta_mean >= 0.55 and shift_mean >= 1.5:
        label = "条件変動型"
        comment = "条件が変わると着順が動きやすい。シナリオ依存で拾う余地がある。"
    elif pattern_mean < 0.40:
        label = "パターン薄型"
        comment = "過去決着の型に乗る材料が薄く、見送り寄り。"
    else:
        label = "中立型"
        comment = "極端な補正は効きにくいが、いくつかの候補は条件次第で動く。"

    return {
        "what_if_label": label,
        "what_if_comment": comment,
        "frame_focus": "枠補正の平均 {:.3f}".format(frame_mean),
        "distance_focus": "距離補正の平均 {:.3f}".format(distance_mean),
        "pattern_focus": "歴史パターン補正の平均 {:.3f}".format(pattern_mean),
    }
