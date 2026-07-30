from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from .claims import CLAIM_TYPES_HORSE, CLAIM_TYPES_RACE, TARGET_HORSE, TARGET_RACE
from .evidence import Evidence
from .scenarios import Scenario


def _clean_name(text: object) -> str:
    return str(text or "").strip()


def _slug(parts: Iterable[object]) -> str:
    raw = "|".join("" if p is None else str(p) for p in parts)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _num(value: object, default: float = np.nan) -> float:
    try:
        if value is None:
            return default
        if isinstance(value, str) and not value.strip():
            return default
        return float(value)
    except Exception:
        return default


def _first_existing(df: pd.DataFrame, candidates: Iterable[str]) -> str | None:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def _text_contains(series: pd.Series | None, pattern: str) -> pd.Series:
    if series is None:
        return pd.Series(dtype=bool)
    return series.fillna("").astype(str).str.contains(pattern, regex=True)


def _role_from_row(row: pd.Series) -> str:
    role_cols = ["running_style", "pace_style", "style", "running_type", "position_style"]
    for col in role_cols:
        if col in row.index and pd.notna(row[col]):
            text = str(row[col])
            if re.search(r"(逃|先|前)", text):
                return "front"
            if re.search(r"(差|追|後)", text):
                return "closer"
    return "neutral"


def _derive_numeric_series(df: pd.DataFrame, cols: list[str], default: float = np.nan) -> pd.Series:
    for col in cols:
        if col in df.columns:
            return pd.to_numeric(df[col], errors="coerce")
    return pd.Series(default, index=df.index, dtype=float)


def enrich_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "race_id" in out.columns:
        out["race_id"] = out["race_id"].astype(str)
    if "horse_id" in out.columns:
        out["horse_id"] = out["horse_id"].astype(str)

    score_col = _first_existing(out, ["combined_score", "model_score", "strength_score", "recent_field_adjusted_score"])
    time_col = _first_existing(out, ["absolute_time_field_score", "race_absolute_time_field_score", "time_field_score"])
    strength_col = _first_existing(out, ["strength_score", "model_score", "combined_score"])
    pop_col = _first_existing(out, ["popularity_rank", "popularity", "popular_rank", "odds_rank"])
    odds_col = _first_existing(out, ["odds_numeric", "odds", "win_odds"])
    rank_col = _first_existing(out, ["combined_rank_in_race", "model_rank", "general_rank_in_race", "time_field_rank_in_race"])

    out["_combined_score"] = _derive_numeric_series(out, [score_col] if score_col else [])
    if out["_combined_score"].isna().all():
        out["_combined_score"] = _derive_numeric_series(out, ["strength_score", "model_score"], default=0.0).fillna(0.0)
    out["_strength_score"] = _derive_numeric_series(out, [strength_col] if strength_col else [], default=0.0).fillna(0.0)
    out["_time_score"] = _derive_numeric_series(out, [time_col] if time_col else [], default=np.nan)
    out["_popularity_rank"] = _derive_numeric_series(out, [pop_col] if pop_col else [], default=np.nan)
    out["_odds"] = _derive_numeric_series(out, [odds_col] if odds_col else [], default=np.nan)
    out["_rank"] = _derive_numeric_series(out, [rank_col] if rank_col else [], default=np.nan)

    if out["_rank"].isna().all() and "race_id" in out.columns:
        out["_rank"] = out.groupby("race_id")["_combined_score"].rank(method="first", ascending=False)

    if out["_popularity_rank"].isna().all():
        out["_popularity_rank"] = out["_odds"].where(out["_odds"] > 0).rank(method="min", ascending=True)

    if "past_race_count" in out.columns:
        out["_past_race_count"] = pd.to_numeric(out["past_race_count"], errors="coerce").fillna(0.0)
    else:
        out["_past_race_count"] = 0.0

    if "data_quality_score" in out.columns:
        out["_data_quality_score"] = pd.to_numeric(out["data_quality_score"], errors="coerce").fillna(0.0).clip(0, 1)
    else:
        core_cols = [c for c in ["horse_name", "popularity", "odds", "model_rank", "strength_score", "absolute_time_field_score"] if c in out.columns]
        if core_cols:
            completeness = out[core_cols].notna().mean(axis=1)
        else:
            completeness = pd.Series(0.6, index=out.index, dtype=float)
        out["_data_quality_score"] = (
            0.45 * completeness
            + 0.35 * np.clip(out["_past_race_count"] / 8.0, 0.0, 1.0)
            + 0.20 * np.clip(out["_combined_score"].rank(pct=True).fillna(0.5), 0.0, 1.0)
        ).clip(0, 1)

    return out


def add_derived_horse_features(df: pd.DataFrame) -> pd.DataFrame:
    out = enrich_frame(df)
    if "race_id" not in out.columns:
        return out
    group = out.groupby("race_id", sort=False)
    out["_field_size"] = group["horse_id"].transform("count") if "horse_id" in out.columns else group.size().reindex(out.index, method=None)
    out["_combined_rank_in_race"] = group["_combined_score"].rank(method="first", ascending=False)
    out["_strength_rank_in_race"] = group["_strength_score"].rank(method="first", ascending=False)
    if "_time_score" in out.columns:
        out["_time_rank_in_race"] = group["_time_score"].rank(method="first", ascending=False)
    else:
        out["_time_rank_in_race"] = np.nan

    if "frame_no" in out.columns:
        frame_no = pd.to_numeric(out["frame_no"], errors="coerce")
    else:
        frame_no = pd.Series(np.nan, index=out.index, dtype=float)

    out["_frame_no_num"] = frame_no
    front_style = out.apply(_role_from_row, axis=1).eq("front")
    out["_front_style"] = front_style

    front_count = group["_front_style"].transform("sum").fillna(0.0)
    field_size = out["_field_size"].replace(0, np.nan)
    out["_pace_pressure_score"] = np.clip((front_count - 1) / (field_size - 1), 0.0, 1.0).fillna(0.0)

    free_run = 1.0 - out["_pace_pressure_score"]
    if frame_no.notna().any():
        inside_bias = np.clip(1.0 - ((frame_no - 1.0) / np.maximum(field_size.fillna(1.0) - 1.0, 1.0)), 0.0, 1.0)
    else:
        inside_bias = pd.Series(0.5, index=out.index, dtype=float)
    out["_free_run_probability"] = np.clip(0.6 * free_run + 0.4 * inside_bias, 0.0, 1.0)

    out["_required_top3_score"] = group["_combined_score"].transform(lambda s: s.sort_values(ascending=False).iloc[min(2, max(len(s) - 1, 0))] if len(s) else np.nan)
    out["_required_top5_score"] = group["_combined_score"].transform(lambda s: s.sort_values(ascending=False).iloc[min(4, max(len(s) - 1, 0))] if len(s) else np.nan)
    strength_std = float(out["_strength_score"].std(ddof=0))
    if not np.isfinite(strength_std) or strength_std <= 0:
        strength_std = 1.0
    strength_center = float(out["_strength_score"].median())
    out["_best_case_today_score"] = (
        out["_combined_score"].fillna(0.0)
        + 0.18 * out["_free_run_probability"].fillna(0.0)
        + 0.08 * (1.0 - out["_pace_pressure_score"].fillna(0.0))
        + 0.06 * np.clip((out["_strength_score"] - strength_center) / strength_std, -1.0, 1.0)
    )
    return out


def horse_evidence_rows(row: pd.Series, race_df: pd.DataFrame, scenarios: list[Scenario]) -> list[Evidence]:
    evidences: list[Evidence] = []
    horse_id = str(row.get("horse_id", ""))
    race_id = str(row.get("race_id", ""))
    score = _num(row.get("_combined_score"), 0.0)
    strength = _num(row.get("_strength_score"), 0.0)
    time_score = _num(row.get("_time_score"), np.nan)
    rank = _num(row.get("_combined_rank_in_race"), np.nan)
    field_size = max(int(_num(row.get("_field_size"), len(race_df)) or len(race_df) or 1), 1)
    pop = _num(row.get("_popularity_rank"), np.nan)
    odds = _num(row.get("_odds"), np.nan)
    data_q = _num(row.get("_data_quality_score"), 0.5)
    past_count = _num(row.get("_past_race_count"), 0.0)
    best_case = _num(row.get("_best_case_today_score"), score)
    required_top3 = _num(row.get("_required_top3_score"), score)
    required_top5 = _num(row.get("_required_top5_score"), score)
    pace_pressure = _num(row.get("_pace_pressure_score"), 0.0)
    free_run = _num(row.get("_free_run_probability"), 0.5)
    style = _role_from_row(row)
    frame_no = _num(row.get("_frame_no_num"), np.nan)

    def add(claim_type: str, direction: str, weight: float, confidence: float, feature: str, desc: str, scenario: str | None = None) -> None:
        evidences.append(
            Evidence(
                evidence_id=_slug([horse_id, race_id, claim_type, direction, feature, scenario or ""]),
                target_type=TARGET_HORSE,
                target_id=horse_id,
                claim_type=claim_type,
                direction=direction,  # type: ignore[arg-type]
                weight=float(abs(weight)),
                confidence=float(np.clip(confidence, 0.0, 1.0)),
                source_feature=feature,
                description=desc,
                scenario=scenario,
            )
        )

    top3_rank_threshold = 3 if field_size >= 5 else max(1, field_size // 2)
    top5_rank_threshold = min(5, field_size)
    top10_rank_threshold = min(10, field_size)

    if not np.isnan(rank) and rank <= 1.5:
        add("win_candidate", "support", 0.9, 0.95, "combined_score_rank_in_race", "総合順位が1番手級", None)
    elif not np.isnan(rank) and rank <= 3:
        add("win_candidate", "support", 0.7, 0.82, "combined_score_rank_in_race", "総合順位が勝ち負け圏", None)
    else:
        add("win_candidate", "oppose", 0.8, 0.72, "combined_score_rank_in_race", "総合順位が勝ち切り圏から遠い", None)

    if not np.isnan(rank) and rank <= top3_rank_threshold:
        add("top3_candidate", "support", 0.9, 0.95, "combined_score_rank_in_race", "総合順位が3着内圏", None)
    else:
        add("top3_candidate", "oppose", 0.8, 0.75, "combined_score_rank_in_race", "総合順位が3着内基準を満たしにくい", None)
    if not np.isnan(time_score) and time_score >= required_top3:
        add("top3_candidate", "support", 0.55, 0.72, "absolute_time_field_score", "絶対値スコアが3着内必要指数を満たす", None)
    elif not np.isnan(time_score):
        add("top3_candidate", "oppose", 0.65, 0.76, "absolute_time_field_score", "絶対値スコアが3着内必要指数に届かない", None)

    if not np.isnan(rank) and rank <= top5_rank_threshold:
        add("top5_candidate", "support", 0.8, 0.88, "combined_score_rank_in_race", "総合順位が5着内圏", None)
    else:
        add("top5_candidate", "oppose", 0.6, 0.68, "combined_score_rank_in_race", "総合順位が5着内圏から外れる", None)
    if best_case >= required_top5 and score < required_top5:
        add("reachable_only_with_scenario", "support", 0.8, 0.76, "horse_best_case_today_score", "通常では届かないが上振れ余地がある", "scenario")
    if best_case < required_top5:
        add("not_reachable_normally", "support", 0.9, 0.78, "horse_best_case_today_score", "通常シナリオでも5着内に届きにくい", "normal")

    if not np.isnan(rank) and rank <= top10_rank_threshold:
        add("top10_candidate", "support", 0.7, 0.86, "combined_score_rank_in_race", "総合順位が10着内圏", None)
    else:
        add("top10_candidate", "oppose", 0.55, 0.62, "combined_score_rank_in_race", "総合順位が10着内圏から外れる", None)

    if (not np.isnan(pop) and pop >= 6 and not np.isnan(rank) and rank <= 5) or (not np.isnan(odds) and odds >= 20 and not np.isnan(rank) and rank <= 5):
        add("underpriced_longshot", "support", 0.9, 0.82, "popularity/odds", "人気薄だが総合順位は高い", None)
    elif not np.isnan(pop) and pop <= 3 and not np.isnan(rank) and rank > 5:
        add("underpriced_longshot", "oppose", 0.7, 0.7, "popularity", "人気薄ではなく、妙味候補ではない", None)

    if not np.isnan(pop) and pop <= 3 and not np.isnan(rank) and rank > 5:
        add("overbet_favorite", "support", 0.9, 0.84, "popularity", "人気先行で総合順位が伴わない", None)
    elif not np.isnan(pop) and pop <= 3 and not np.isnan(rank) and rank <= 3:
        add("overbet_favorite", "oppose", 0.8, 0.86, "popularity", "人気が実力と整合している", None)

    if data_q < 0.55 or past_count < 3:
        add("data_insufficient", "support", 0.95, 0.9, "data_quality_score", "データ品質か過去走数が不足", "unknown_due_to_missing_data")
    else:
        add("data_insufficient", "oppose", 0.8, 0.9, "data_quality_score", "データ品質は最低限確保されている", None)

    if style == "front" and pace_pressure <= 0.35 and free_run >= 0.65:
        add("top3_candidate", "support", 0.55, 0.68, "free_run_probability", "逃げ先行で楽に運べる余地がある", "slow_front_survival")
    if style == "front" and pace_pressure >= 0.60:
        add("top3_candidate", "oppose", 0.6, 0.76, "pace_pressure_score", "先行争いが激しく前崩れリスクがある", "high_pace_front_collapse")
    if style == "closer" and pace_pressure >= 0.60:
        add("top3_candidate", "support", 0.45, 0.62, "pace_pressure_score", "ハイペースで差し脚が届く余地がある", "high_pace_front_collapse")

    if not np.isnan(frame_no):
        if frame_no <= 3:
            add("top3_candidate", "support", 0.25, 0.55, "frame_no", "内枠でロスが少ない", "inside_bias")
        elif frame_no >= max(field_size - 2, 1):
            add("top3_candidate", "support", 0.22, 0.50, "frame_no", "外枠でも展開がはまれば浮上可能", "outside_bias")

    if score < required_top5 and best_case >= required_top3:
        add("reachable_only_with_scenario", "support", 0.5, 0.72, "horse_best_case_today_score", "条件が噛み合えば5着内へ届く", "scenario")

    return evidences


def race_evidence_rows(df: pd.DataFrame, race_id: str, scenarios: list[Scenario]) -> list[Evidence]:
    evidences: list[Evidence] = []
    race_df = df[df["race_id"].astype(str).eq(str(race_id))].copy()
    if race_df.empty:
        return evidences
    race_df = add_derived_horse_features(race_df)
    race_name = str(race_df.get("race_name", pd.Series([""])).iloc[0] if "race_name" in race_df.columns else "")
    field_size = len(race_df)
    combined = race_df["_combined_score"].fillna(0.0)
    combined_sorted = combined.sort_values(ascending=False)
    top1 = float(combined_sorted.iloc[0]) if len(combined_sorted) else 0.0
    top2 = float(combined_sorted.iloc[1]) if len(combined_sorted) > 1 else top1
    top3 = float(combined_sorted.iloc[2]) if len(combined_sorted) > 2 else top2
    score_std = float(combined.std(ddof=0) or 0.0)
    entropy = float(-np.sum(np.clip((combined / combined.sum()) if combined.sum() else np.ones(len(combined)) / max(len(combined), 1), 1e-12, 1.0) * np.log(np.clip((combined / combined.sum()) if combined.sum() else np.ones(len(combined)) / max(len(combined), 1), 1e-12, 1.0))) / np.log(max(len(combined), 2)))
    front_count = int(race_df["_front_style"].sum())
    pace_pressure = float(race_df["_pace_pressure_score"].mean())
    quality = float(race_df["_data_quality_score"].mean())
    longshot_support = int((race_df["_popularity_rank"].fillna(99) >= 6).sum())
    value_score = float((race_df["_odds"].fillna(0) >= 10).mean())

    def add(claim_type: str, direction: str, weight: float, confidence: float, feature: str, desc: str, scenario: str | None = None) -> None:
        evidences.append(
            Evidence(
                evidence_id=_slug([race_id, claim_type, direction, feature, scenario or ""]),
                target_type=TARGET_RACE,
                target_id=str(race_id),
                claim_type=claim_type,
                direction=direction,  # type: ignore[arg-type]
                weight=float(abs(weight)),
                confidence=float(np.clip(confidence, 0.0, 1.0)),
                source_feature=feature,
                description=desc,
                scenario=scenario,
            )
        )

    if top1 - top2 >= 1.0 and score_std >= 0.5:
        add("race_is_predictable", "support", 0.9, 0.9, "combined_score_gap", "上位馬の差が明確", None)
    else:
        add("race_is_predictable", "oppose", 0.6, 0.72, "combined_score_gap", "上位差が小さい", None)
    if entropy >= 0.85 or score_std <= 0.15:
        add("race_is_chaotic", "support", 0.85, 0.88, "entropy", "総合指数の散らばりが小さく混戦", "turbulence")
    else:
        add("race_is_chaotic", "oppose", 0.55, 0.70, "entropy", "上位と下位の差がある", None)
    if front_count >= max(3, field_size // 3) and pace_pressure <= 0.45:
        add("race_is_front_survival", "support", 0.8, 0.78, "front_count/free_run", "先行勢が多くても楽に運べる余地がある", "slow_front_survival")
    elif pace_pressure >= 0.60:
        add("race_is_front_survival", "oppose", 0.7, 0.78, "pace_pressure_score", "先行勢に楽な展開ではない", "high_pace_front_collapse")
    if pace_pressure >= 0.60 and front_count >= max(3, field_size // 3):
        add("race_is_front_collapse", "support", 0.9, 0.82, "pace_pressure_score", "先行争いが激しい", "high_pace_front_collapse")
    else:
        add("race_is_front_collapse", "oppose", 0.7, 0.76, "pace_pressure_score", "前崩れを強く示す材料が弱い", None)
    if value_score >= 0.25 or longshot_support >= max(2, field_size // 4):
        add("race_has_value", "support", 0.65, 0.72, "odds", "人気薄の妙味候補がある", None)
    else:
        add("race_has_value", "oppose", 0.55, 0.68, "odds", "妙味の薄いレース構造", None)
    if quality < 0.55 or entropy >= 0.90:
        add("race_should_skip", "support", 0.95, 0.88, "data_quality_score", "データ不足または不確実性が高い", "unknown_due_to_missing_data")
    elif top1 < 0.35 and score_std < 0.2:
        add("race_should_skip", "support", 0.7, 0.76, "combined_score", "決定打がなく見送り寄り", None)
    else:
        add("race_should_skip", "oppose", 0.65, 0.76, "combined_score", "上位評価の根拠がある", None)

    return evidences
