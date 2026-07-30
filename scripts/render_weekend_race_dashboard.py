#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.race_simulator.bets import build_bet_plan, ticket_horse_numbers
from src.race_simulator.bet_tuning import BetTuningRecipe
from src.race_simulator.whatif import compute_what_if_frame, summarize_what_if_race
from src.models.distance_risk_model import DistanceRiskModel
from src.rules.distance_cut_rules import apply_distance_cut_rules
from src.race_diagnosis_ai import classify_race, race_level_metrics
from scripts.evaluate_recent_races import evaluate_race_from_frame, load_race_frame, select_feature_columns

DEFAULT_PSQL_URL = os.getenv("PSQL_URL", "")
DEFAULT_CSV = "reports/weekend/weekend_multidim_rank_2026-05-30_2026-05-31.csv"
DEFAULT_SHUTUBA_CSV = "reports/weekend/weekend_shutuba_2026-05-30_2026-05-31.csv"
DEFAULT_OUTPUT = "reports/weekend/weekend_race_dashboard_2026-05-30_2026-05-31.html"
DEFAULT_TITLE = "今週末レースビュー"
DEFAULT_CANDIDATE_CSV = "reports/betting/recipes/top_candidate_operation_compare.csv"
TARGET_TRIALS = [82, 63, 41, 11, 89]
WEEKEND_TARGET_PREFIXES = {"20260530", "20260531"}
WEEKEND_TARGET_DATES = {"2026-05-30", "2026-05-31"}
WEEKEND_DAY_CODE_TO_DATE = {"11": "2026-05-30", "12": "2026-05-31"}
VENUE_MAP = {
    "01": "札幌",
    "02": "函館",
    "03": "福島",
    "04": "新潟",
    "05": "東京",
    "06": "中山",
    "07": "中京",
    "08": "京都",
    "09": "阪神",
    "10": "小倉",
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Render a weekend race dashboard from imported future target races.")
    ap.add_argument("--psql-url", default=DEFAULT_PSQL_URL)
    ap.add_argument("--start-date", default=None, help="Target weekend start date in YYYY-MM-DD.")
    ap.add_argument("--end-date", default=None, help="Target weekend end date in YYYY-MM-DD.")
    ap.add_argument("--csv", default=DEFAULT_CSV)
    ap.add_argument("--shutuba-csv", default=DEFAULT_SHUTUBA_CSV, help="Optional shutuba CSV with frame_no and horse_no.")
    ap.add_argument("--output", default=DEFAULT_OUTPUT)
    ap.add_argument("--title", default=DEFAULT_TITLE)
    ap.add_argument("--candidate-csv", default=DEFAULT_CANDIDATE_CSV)
    ap.add_argument("--diagnosis-simulations", type=int, default=3000)
    ap.add_argument("--skip-diagnosis-pipeline", action="store_true")
    ap.add_argument("--longshot-normalization", choices=["current_sum", "clipped_sum"], default="clipped_sum")
    ap.add_argument(
        "--allow-old-diagnosis-fallback",
        action="store_true",
        help="Debug only: allow renderer-time old diagnosis bet/summary regeneration when CSV artifacts are missing.",
    )
    return ap.parse_args()


def _target_dates(start_date: str | None, end_date: str | None) -> set[str]:
    if not start_date and not end_date:
        return set(WEEKEND_TARGET_DATES)
    start = pd.to_datetime(start_date or end_date, errors="coerce")
    end = pd.to_datetime(end_date or start_date, errors="coerce")
    if pd.isna(start) or pd.isna(end):
        raise ValueError("--start-date/--end-date must be YYYY-MM-DD")
    dates = pd.date_range(start.normalize(), end.normalize(), freq="D")
    return {d.strftime("%Y-%m-%d") for d in dates}


def _fmt(value: object, digits: int = 3) -> str:
    if value is None or pd.isna(value):
        return ""
    try:
        n = float(value)
        if digits == 0:
            return str(int(round(n)))
        return f"{n:.{digits}f}".rstrip("0").rstrip(".")
    except Exception:
        return str(value)


def _clean(value: object, default: str = "") -> str:
    if value is None:
        return default
    try:
        if pd.isna(value):
            return default
    except Exception:
        pass
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return default
    return text


def _badge(text_value: str, kind: str = "neutral") -> str:
    return f"<span class='badge badge-{kind}'>{html.escape(text_value)}</span>"


def _date_text(value: object) -> str:
    ts = pd.to_datetime(value, errors="coerce")
    if pd.isna(ts):
        return _clean(value, "")
    return ts.strftime("%Y-%m-%d")


def race_label(race_id: str, race_date: object = "", race_name: object = "") -> str:
    race_id = str(race_id or "")
    venue_code = race_id[4:6] if len(race_id) >= 6 else ""
    race_no = race_id[-2:] if len(race_id) >= 2 else ""
    venue = VENUE_MAP.get(venue_code, f"場{venue_code}" if venue_code else "場?")
    date_part = _date_text(race_date)
    name_part = _clean(race_name, "")
    bits = [part for part in [date_part, f"{venue}{race_no}R", name_part] if part]
    return " ".join(bits)


def infer_race_class(race_name: object) -> str:
    name = _clean(race_name, "")
    if not name:
        return ""
    if "GIII" in name or "G3" in name:
        return "G3"
    if "GII" in name or "G2" in name:
        return "G2"
    if "GI" in name or "G1" in name or "日本ダービー" in name:
        return "G1"
    if "L" in name or "リステッド" in name:
        return "L"
    if "S" in name:
        return "OP/S"
    for token in ["3勝クラス", "2勝クラス", "1勝クラス", "未勝利", "新馬"]:
        if token in name:
            return token
    return "特別"


def infer_weekend_race_date(race_id: object) -> pd.Timestamp:
    race_id_text = str(race_id or "")
    if len(race_id_text) >= 10:
        date_text = WEEKEND_DAY_CODE_TO_DATE.get(race_id_text[8:10], "")
        if date_text:
            return pd.to_datetime(date_text, errors="coerce")
    return pd.NaT


def fill_probability_proxies(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    out["multidim_score"] = pd.to_numeric(out.get("multidim_score"), errors="coerce")
    out["model_win_prob"] = pd.to_numeric(out.get("model_win_prob"), errors="coerce")
    out["model_top3_prob"] = pd.to_numeric(out.get("model_top3_prob"), errors="coerce")
    out["cluster_top3_rate"] = pd.to_numeric(out.get("cluster_top3_rate"), errors="coerce")

    for _, idx in out.groupby("target_race_id").groups.items():
        sub = out.loc[idx].copy()
        if sub.empty:
            continue
        score = pd.to_numeric(sub["multidim_score"], errors="coerce").fillna(0.0)
        centered = score - score.max()
        weights = np.exp(centered * 18.0)
        denom = float(weights.sum())
        win_proxy = weights / denom if denom > 0 else np.repeat(1.0 / max(len(sub), 1), len(sub))
        top3_proxy = np.clip(win_proxy * min(max(len(sub), 3), 6) * 1.85, 0.03, 0.95)
        out.loc[idx, "model_win_prob"] = out.loc[idx, "model_win_prob"].where(out.loc[idx, "model_win_prob"].notna(), win_proxy)
        out.loc[idx, "model_top3_prob"] = out.loc[idx, "model_top3_prob"].where(out.loc[idx, "model_top3_prob"].notna(), top3_proxy)
        out.loc[idx, "cluster_top3_rate"] = out.loc[idx, "cluster_top3_rate"].where(out.loc[idx, "cluster_top3_rate"].notna(), top3_proxy)
    return out


def load_weekend_data(engine, csv_path: Path, target_dates: set[str] | None = None) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"CSVが見つかりません: {csv_path}")
    df = pd.read_csv(csv_path, encoding="utf-8-sig", dtype={"target_race_id": str, "horse_id": str})
    if df.empty:
        return df

    if "race_name" not in df.columns and "race" in df.columns:
        df["race_name"] = df["race"]
    if "race_date" not in df.columns:
        df["race_date"] = pd.NaT
    df["race_date"] = pd.to_datetime(df["race_date"], errors="coerce")
    missing_date = df["race_date"].isna()
    if missing_date.any():
        df.loc[missing_date, "race_date"] = df.loc[missing_date, "target_race_id"].map(infer_weekend_race_date)

    df["target_race_id"] = df["target_race_id"].astype(str)
    race_ids = sorted(df["target_race_id"].astype(str).unique().tolist())
    placeholders = ", ".join(f":race_{i}" for i in range(len(race_ids)))
    params = {f"race_{i}": rid for i, rid in enumerate(race_ids)}

    meta = pd.DataFrame()
    horses = pd.DataFrame()
    meta_sql = text(
        f"""
        select
            target_race_id,
            race_date,
            race_name
        from target_race_metadata
        where target_race_id in ({placeholders})
        """
    )
    horse_sql = text(
        f"""
        select
            target_race_id,
            horse_id,
            horse_name,
            horse_no,
            frame_no,
            popularity,
            odds,
            win_rate as db_win_rate,
            top3_rate as db_top3_rate,
            strength_score as db_strength_score,
            strength_deviation as db_strength_deviation,
            race_absolute_time_field_deviation as db_race_absolute_time_field_deviation,
            combined_score as db_combined_score,
            combined_rank_in_race as db_combined_rank_in_race,
            general_rank_in_race as db_general_rank_in_race,
            time_field_rank_in_race as db_time_field_rank_in_race
        from v_target_horse_combined_strength
        where target_race_id in ({placeholders})
        """
    )
    try:
        meta = pd.read_sql(meta_sql, engine, params=params)
    except Exception:
        meta = pd.DataFrame()
    try:
        horses = pd.read_sql(horse_sql, engine, params=params)
    except Exception:
        horses = pd.DataFrame()

    if not meta.empty:
        meta["target_race_id"] = meta["target_race_id"].astype(str)
        df = df.merge(meta, on="target_race_id", how="left", suffixes=("", "_db"))
        for col in ["race_date", "race_name"]:
            alt = f"{col}_db"
            if alt in df.columns:
                base = df[col] if col in df.columns else pd.Series([np.nan] * len(df), index=df.index)
                df[col] = base.where(base.notna() & (base.astype(str).str.strip() != ""), df[alt])
                df = df.drop(columns=[alt], errors="ignore")

    if not horses.empty:
        horses["target_race_id"] = horses["target_race_id"].astype(str)
        horses["horse_id"] = horses["horse_id"].astype(str)
        df = df.merge(horses, on=["target_race_id", "horse_id"], how="left", suffixes=("", "_db"))
        for col in ["horse_no", "frame_no", "popularity", "odds"]:
            alt = f"{col}_db"
            if alt in df.columns:
                base = df[col] if col in df.columns else pd.Series([np.nan] * len(df), index=df.index)
                df[col] = base.where(base.notna() & (base.astype(str).str.strip() != ""), df[alt])
                df = df.drop(columns=[alt], errors="ignore")
        db_to_model = {
            "db_win_rate": "model_win_prob",
            "db_top3_rate": "model_top3_prob",
            "db_strength_score": "strength_deviation",
            "db_race_absolute_time_field_deviation": "race_absolute_time_field_deviation",
            "db_combined_score": "combined_score",
            "db_combined_rank_in_race": "combined_rank_in_race",
            "db_general_rank_in_race": "general_rank_in_race",
            "db_time_field_rank_in_race": "time_field_rank_in_race",
        }
        for src, dst in db_to_model.items():
            if src not in df.columns:
                continue
            base = df[dst] if dst in df.columns else pd.Series([np.nan] * len(df), index=df.index)
            base_text = base.astype(str).str.strip()
            needs = base.isna() | base_text.isin(["", "nan", "None"])
            src_text = df[src].astype(str).str.strip()
            has_src = df[src].notna() & ~src_text.isin(["", "nan", "None"])
            df[dst] = base.where(~(needs & has_src), df[src])
            df = df.drop(columns=[src], errors="ignore")
        if "horse_name_db" in df.columns:
            df = df.drop(columns=["horse_name_db"], errors="ignore")

        horses["horse_name_key"] = horses["horse_name"].astype(str).str.strip()
        fallback = horses[["target_race_id", "horse_name_key", "horse_no", "frame_no", "popularity", "odds"]].drop_duplicates(
            subset=["target_race_id", "horse_name_key"],
            keep="first",
        )
        df["horse_name_key"] = df["horse_name"].astype(str).str.strip()
        df = df.merge(fallback, on=["target_race_id", "horse_name_key"], how="left", suffixes=("", "_name_db"))
        for col in ["horse_no", "frame_no", "popularity", "odds"]:
            alt = f"{col}_name_db"
            if alt in df.columns:
                base_text = df[col].astype(str).str.strip() if col in df.columns else pd.Series("", index=df.index)
                needs = df[col].isna() | base_text.isin(["", "0", "00", "0.0", "nan", "None"])
                alt_text = df[alt].astype(str).str.strip()
                has_alt = df[alt].notna() & ~alt_text.isin(["", "0", "00", "0.0", "nan", "None"])
                df[col] = df[col].where(~(needs & has_alt), df[alt])
                df = df.drop(columns=[alt], errors="ignore")
        df = df.drop(columns=["horse_name_key"], errors="ignore")

    if not meta.empty or not horses.empty:
        df["race_date"] = pd.to_datetime(df["race_date"], errors="coerce")
        if target_dates:
            df = df[df["race_date"].dt.strftime("%Y-%m-%d").isin(target_dates)].copy()
        if df.empty:
            return df
    else:
        df = df.copy()
        df["race_date"] = pd.to_datetime(df["race_date"], errors="coerce")
    for col in ["horse_no", "frame_no", "popularity", "odds"]:
        if col not in df.columns:
            df[col] = np.nan
    for col in ["horse_no", "frame_no"]:
        col_text = df[col].astype(str).str.strip()
        df[col] = df[col].where(~col_text.isin(["0", "00", "0.0", "nan", "None", ""]), np.nan)
    df["race_no"] = pd.to_numeric(df["target_race_id"].astype(str).str[-2:], errors="coerce")
    df["race_class"] = df.get("race_class", "")
    df["race_class"] = df["race_class"].where(df["race_class"].astype(str).str.strip() != "", df["race_name"].map(infer_race_class))
    df["race_label"] = df.apply(lambda row: race_label(row["target_race_id"], row.get("race_date"), row.get("race_name", row.get("race", ""))), axis=1)
    df["multidim_rank"] = pd.to_numeric(df["multidim_rank"], errors="coerce")
    df["multidim_score"] = pd.to_numeric(df["multidim_score"], errors="coerce")
    df["combined_rank_in_race"] = pd.to_numeric(df["combined_rank_in_race"], errors="coerce")
    df["general_rank_in_race"] = pd.to_numeric(df["general_rank_in_race"], errors="coerce")
    df["time_field_rank_in_race"] = pd.to_numeric(df["time_field_rank_in_race"], errors="coerce")
    df["combined_score"] = pd.to_numeric(df.get("combined_score"), errors="coerce")
    df["strength_score"] = pd.to_numeric(df.get("strength_deviation"), errors="coerce")
    df["absolute_time_field_score"] = pd.to_numeric(df.get("race_absolute_time_field_deviation"), errors="coerce")
    df["model_win_prob"] = pd.to_numeric(df.get("model_win_prob"), errors="coerce")
    df["model_top3_prob"] = pd.to_numeric(df.get("model_top3_prob"), errors="coerce")
    df["cluster_top3_rate"] = pd.to_numeric(df.get("cluster_top3_rate"), errors="coerce")
    df["horse_no"] = pd.to_numeric(df["horse_no"], errors="coerce")
    df["popularity"] = pd.to_numeric(df["popularity"], errors="coerce")
    df["odds"] = pd.to_numeric(df["odds"], errors="coerce")
    return fill_probability_proxies(df)


def merge_shutuba_data(df: pd.DataFrame, shutuba_csv: Path | None) -> pd.DataFrame:
    if shutuba_csv is None or not shutuba_csv.exists() or df.empty:
        return df

    shutuba = pd.read_csv(shutuba_csv, encoding="utf-8-sig", dtype={"horse_id": str, "horse_name": str})
    if shutuba.empty:
        return df

    for col in ["horse_id", "horse_name", "frame_no", "horse_no", "sex_age", "jockey", "odds", "popularity"]:
        if col not in shutuba.columns:
            shutuba[col] = ""
    if "target_race_id" not in shutuba.columns:
        shutuba["target_race_id"] = ""

    df = df.copy()
    df["horse_id"] = df["horse_id"].astype(str)
    df["target_race_id"] = df["target_race_id"].astype(str)
    df["horse_name_key"] = df["horse_name"].astype(str).str.strip()
    shutuba["horse_id"] = shutuba["horse_id"].astype(str)
    shutuba["target_race_id"] = shutuba["target_race_id"].astype(str)
    shutuba["horse_name_key"] = shutuba["horse_name"].astype(str).str.strip()

    covered_race_ids = set(shutuba.loc[shutuba["target_race_id"].astype(str).str.strip() != "", "target_race_id"])
    current_entries = set(zip(shutuba["target_race_id"], shutuba["horse_id"]))
    if covered_race_ids and current_entries:
        in_covered_race = df["target_race_id"].isin(covered_race_ids)
        in_current_shutuba = pd.Series(
            list(zip(df["target_race_id"], df["horse_id"])),
            index=df.index,
        ).isin(current_entries)
        df = df.loc[~in_covered_race | in_current_shutuba].copy()

    merged = df.merge(
        shutuba[
            [
                "target_race_id",
                "horse_id",
                "horse_name_key",
                "frame_no",
                "horse_no",
                "sex_age",
                "jockey",
                "odds",
                "popularity",
            ]
        ],
        on=["target_race_id", "horse_id", "horse_name_key"],
        how="left",
        suffixes=("", "_shutuba"),
    )

    def _needs_replacement(series: pd.Series) -> pd.Series:
        text = series.astype(str).str.strip()
        return series.isna() | text.isin(["", "0", "00", "0.0"]) | (text.str.lower() == "nan")

    def _has_value(series: pd.Series) -> pd.Series:
        text = series.astype(str).str.strip()
        return ~(series.isna() | text.isin(["", "0", "00", "0.0"]) | (text.str.lower() == "nan"))

    for col in ["frame_no", "horse_no", "sex_age", "jockey", "odds", "popularity"]:
        alt = f"{col}_shutuba"
        if alt in merged.columns:
            if col in {"frame_no", "horse_no"}:
                replace = _has_value(merged[alt])
            else:
                replace = _needs_replacement(merged[col]) & _has_value(merged[alt])
            merged[col] = merged[col].where(~replace, merged[alt])
            merged = merged.drop(columns=[alt], errors="ignore")

    fallback = shutuba[["target_race_id", "horse_name_key", "frame_no", "horse_no", "sex_age", "jockey", "odds", "popularity"]].drop_duplicates(
        subset=["target_race_id", "horse_name_key"],
        keep="first",
    )
    merged = merged.merge(
        fallback,
        on=["target_race_id", "horse_name_key"],
        how="left",
        suffixes=("", "_name_fallback"),
    )
    for col in ["frame_no", "horse_no", "sex_age", "jockey", "odds", "popularity"]:
        alt = f"{col}_name_fallback"
        if alt in merged.columns:
            if col in {"frame_no", "horse_no"}:
                replace = _has_value(merged[alt])
            else:
                replace = _needs_replacement(merged[col]) & _has_value(merged[alt])
            merged[col] = merged[col].where(~replace, merged[alt])
            merged = merged.drop(columns=[alt], errors="ignore")
    return merged.drop(columns=["horse_name_key"], errors="ignore")


def build_summary_cards(df: pd.DataFrame) -> str:
    if df.empty:
        return "<p class='muted'>データがありません。</p>"
    race_count = df["target_race_id"].nunique()
    horse_count = len(df)
    date_count = df["race_date"].dt.date.nunique()
    top1_count = int((df["multidim_rank"] == 1).sum())
    avg_field = float(df.groupby("target_race_id")["horse_id"].count().mean())
    class_counts = df.groupby("race_class")["target_race_id"].nunique().to_dict()
    class_text = " / ".join(f"{k}:{v}" for k, v in class_counts.items() if k)
    return (
        "<div class='summary-bar'>"
        f"<div class='card'><div class='label'>対象日数</div><div class='value'>{date_count}</div></div>"
        f"<div class='card'><div class='label'>対象レース</div><div class='value'>{race_count}</div></div>"
        f"<div class='card'><div class='label'>対象馬数</div><div class='value'>{horse_count}</div></div>"
        f"<div class='card'><div class='label'>平均頭数</div><div class='value'>{_fmt(avg_field, 1)}</div></div>"
        f"<div class='card'><div class='label'>各レース1位候補</div><div class='value'>{top1_count}</div></div>"
        f"<div class='card'><div class='label'>クラス分布</div><div class='value'>{html.escape(class_text or '-')}</div></div>"
        "</div>"
    )


def _distribution_table_html(title: str, counts: dict[str, int]) -> str:
    rows = "".join(
        f"<tr><td>{html.escape(str(key))}</td><td>{int(value)}</td></tr>"
        for key, value in counts.items()
    )
    if not rows:
        rows = "<tr><td class='muted'>なし</td><td>0</td></tr>"
    return (
        "<div class='distribution-card'>"
        f"<h3>{html.escape(title)}</h3>"
        "<table class='table dashboard-table distribution-table'>"
        "<thead><tr><th>分類</th><th>レース数</th></tr></thead>"
        f"<tbody>{rows}</tbody>"
        "</table>"
        "</div>"
    )


def _value_counts_for_display(frame: pd.DataFrame, column: str) -> dict[str, int]:
    if frame.empty or column not in frame.columns:
        return {}
    values = frame[column].fillna("").astype(str).str.strip()
    values = values.where(values.ne(""), "未設定")
    return {str(k): int(v) for k, v in values.value_counts(dropna=False).sort_index().items()}


def _race_distribution_panel(summary_view: pd.DataFrame) -> str:
    panels = [
        ("old_diagnosis_type_distribution", "old_diagnosis_type"),
        ("action_race_type_distribution", "action_race_type"),
        ("display_race_type_distribution", "display_race_type"),
        ("final_display_status_distribution", "final_display_status"),
        ("buy_decision_distribution", "buy_decision"),
    ]
    return (
        "<section class='panel distribution-panel'>"
        "<div class='race-card-header'><div><div class='eyebrow'>表示分布</div><h2>レース型と表示ステータス</h2></div></div>"
        "<p class='muted'>旧診断型、action layer型、画面の主表示型、最終表示ステータスを分けて集計しています。旧race_typeだけで主表示を判断しない再発防止用の確認欄です。</p>"
        "<div class='distribution-grid'>"
        + "".join(_distribution_table_html(title, _value_counts_for_display(summary_view, column)) for title, column in panels)
        + "</div></section>"
    )


def _has_positive_value(value: object) -> bool:
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except Exception:
        pass
    try:
        return float(value) > 0
    except Exception:
        return str(value).strip() not in {"", "0", "0.0", "nan", "None"}


def _clean_action_type(value: object) -> str:
    text = _clean(value, "")
    return text if text and text.lower() not in {"nan", "none"} else ""


def _display_race_type(old_diagnosis_type: str, action_race_type: str) -> str:
    if action_race_type:
        return action_race_type
    if old_diagnosis_type and old_diagnosis_type not in {"判断不能型", "diagnosis_unavailable"}:
        return old_diagnosis_type
    return old_diagnosis_type or "display_type_unavailable"


def _final_display_status(row: pd.Series, cached: dict[str, object] | None, model_data: list[dict[str, object]]) -> str:
    buy_decision = _clean(row.get("buy_decision"), "")
    if buy_decision == "買い":
        return "本線"
    if _has_positive_value(row.get("reduce_if_weak_v2_reduced_bet_count")) or _has_positive_value(row.get("reduce_if_weak_v2_stake")):
        return "減額候補"
    if _has_positive_value(row.get("skip_if_v2_cut_removed_bet_count")):
        return "除外候補"
    if _has_positive_value(row.get("old_model_baseline_bet_count")):
        return "旧モデル+V2候補あり"
    action_race_type = _clean_action_type(row.get("action_race_type"))
    if action_race_type and action_race_type != "watch_only":
        return "action候補あり"
    race_id = str(row.get("race_id", ""))
    for model in model_data:
        for race in model.get("races", []):
            if str(race.get("race_id", "")) != race_id:
                continue
            bets = list(race.get("bets", []))
            if bets:
                return "参考あり"
    if cached:
        plan = cached.get("plan")
        if plan is not None:
            if getattr(plan, "ticket_sets", None) or getattr(plan, "scenario_sets", None) or getattr(plan, "hedge_sets", None) or getattr(plan, "score_suppress_sets", None):
                return "参考あり"
    old_diagnosis_type = _clean(row.get("old_diagnosis_type"), "")
    if old_diagnosis_type == "diagnosis_unavailable":
        return "DB診断不可"
    return "完全見送り"


def recommendation_color(kind: str) -> str:
    if kind == "軸候補":
        return "axis"
    if kind == "相手候補":
        return "partner"
    if kind == "指数以上に拾う候補":
        return "bonus"
    if kind == "高指数だが不安":
        return "warning"
    if kind == "消し寄り":
        return "reject"
    return "neutral"


def candidate_table(sub: pd.DataFrame) -> str:
    if sub.empty:
        return "<p class='muted'>候補がありません。</p>"
    view_cols = [
        "multidim_rank",
        "horse_no",
        "horse_name",
        "actual_finish_position",
        "recommendation_type",
        "multidim_score",
        "combined_score",
        "strength_score",
        "absolute_time_field_score",
        "combined_rank_in_race",
        "general_rank_in_race",
        "time_field_rank_in_race",
        "popularity",
        "odds",
        "model_top3_prob",
        "cluster_top3_rate",
        "_what_if_rank",
        "_rank_shift",
        "_what_if_score",
        "_frame_fit_score",
        "_distance_fit_score",
        "_pattern_fit_score",
        "distance_profile_label",
        "distance_retention_rate",
        "projected_distance_rating",
        "distance_risk_score",
        "distance_cut_flag",
        "multidim_reason",
    ]
    view = sub[[c for c in view_cols if c in sub.columns]].copy()
    view["horse_no"] = view["horse_no"].fillna("").map(lambda v: "" if v == "" else str(int(v)) if str(v).replace(".", "", 1).isdigit() else str(v))
    view["recommendation_type"] = view["recommendation_type"].fillna("")
    view["recommendation_type"] = view["recommendation_type"].map(lambda x: f"<span class='rec rec-{recommendation_color(x)}'>{html.escape(str(x))}</span>")
    view["horse_name"] = view["horse_name"].map(html.escape)
    view["multidim_reason"] = view["multidim_reason"].map(html.escape)
    for col in ["actual_finish_position", "multidim_score", "combined_rank_in_race", "general_rank_in_race", "time_field_rank_in_race", "popularity", "odds", "model_top3_prob", "cluster_top3_rate"]:
        if col in view.columns:
            view[col] = pd.to_numeric(view[col], errors="coerce")
    return view.to_html(index=False, escape=False, classes="table dashboard-table", border=0, float_format=lambda x: _fmt(x, 3))


def race_card(race_sub: pd.DataFrame) -> str:
    race_sub = race_sub.sort_values(["multidim_rank", "multidim_score"], ascending=[True, False]).copy()
    top = race_sub.head(5)
    race_row = race_sub.iloc[0]
    race_title = f"{_clean(race_row.get('race_name'), _clean(race_row.get('race_label'), race_row['target_race_id']))}"
    race_header = f"{_clean(race_row.get('race_label'), race_row['target_race_id'])}"
    race_class = _clean(race_row.get("race_class"))
    race_date = pd.to_datetime(race_row.get("race_date"), errors="coerce")
    race_date_text = race_date.strftime("%Y-%m-%d") if pd.notna(race_date) else ""
    top_candidates = " / ".join(
        f"{_clean(row['horse_no']) or '-'}:{row['horse_name']}"
        for _, row in top.head(3).iterrows()
    )
    return f"""
    <article class='race-card'>
      <div class='race-card-header'>
        <div>
          <div class='race-card-title'>{html.escape(race_header)} {html.escape(race_title)}</div>
          <div class='race-card-sub'>{html.escape(race_date_text)} / {html.escape(race_class or '')}</div>
        </div>
        <div class='badge badge-race'>{html.escape(race_class or '未分類')}</div>
      </div>
      <div class='summary-bar compact'>
        <div class='card'><div class='label'>頭数</div><div class='value'>{int(race_sub['horse_id'].nunique())}</div></div>
        <div class='card'><div class='label'>1位候補</div><div class='value'>{html.escape(_clean(race_sub.iloc[0].get('horse_name'), '-'))}</div></div>
        <div class='card'><div class='label'>1位スコア</div><div class='value'>{_fmt(race_sub.iloc[0].get('multidim_score'), 3)}</div></div>
        <div class='card'><div class='label'>上位3頭</div><div class='value'>{html.escape(top_candidates or '-')}</div></div>
      </div>
      <div class='candidate-table-wrap'>
        {candidate_table(top)}
      </div>
      <details>
        <summary class='muted'>全候補を開く</summary>
        <div class='candidate-table-wrap'>
          {candidate_table(race_sub)}
        </div>
      </details>
    </article>
    """


def race_overview_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "<p class='muted'>データがありません。</p>"
    rows = []
    for race_id, race_sub in df.groupby("target_race_id", sort=False):
        race_sub = race_sub.sort_values(["multidim_rank", "multidim_score"], ascending=[True, False]).copy()
        top = race_sub.head(3)
        top_row = race_sub.iloc[0]
        counts = race_sub["recommendation_type"].fillna("").value_counts().to_dict()
        rows.append(
            {
                "date": pd.to_datetime(top_row.get("race_date"), errors="coerce").strftime("%Y-%m-%d") if pd.notna(pd.to_datetime(top_row.get("race_date"), errors="coerce")) else "",
                "race": _clean(top_row.get("race_label"), race_id),
                "class": _clean(top_row.get("race_class")),
                "field_size": int(race_sub["horse_id"].nunique()),
                "top1": _clean(top_row.get("horse_name"), "-"),
                "top1_score": _fmt(top_row.get("multidim_score"), 3),
                "top1_type": _clean(top_row.get("recommendation_type"), ""),
                "top3": " / ".join(
                    f"{_clean(row['horse_no']) or '-'}:{_clean(row['horse_name'], '-')}"
                    for _, row in top.iterrows()
                ),
                "axis": int(counts.get("軸候補", 0)),
                "partner": int(counts.get("相手候補", 0)),
                "bonus": int(counts.get("指数以上に拾う候補", 0)),
                "warning": int(counts.get("高指数だが不安", 0)),
                "reject": int(counts.get("消し寄り", 0)),
            }
        )
    view = pd.DataFrame(rows).sort_values(["date", "race"])
    return view.to_html(index=False, escape=True, classes="table dashboard-table", border=0, float_format=lambda x: _fmt(x, 3))


def _clean_text(value: object, default: str = "") -> str:
    return _clean(value, default)


def _label_value(text: str, key: str) -> str:
    match = re.search(rf"{re.escape(key)}=([^\s]+)", str(text))
    return match.group(1) if match else ""


def _parse_recipe_row(row: pd.Series) -> BetTuningRecipe:
    recipe_name = _clean_text(row.get("recipe_name", row.get("recipe_label", row.get("trial", "recipe"))), "recipe")
    main_text = _clean_text(row.get("main_bet_types", ""))
    if not main_text:
        main_text = _label_value(recipe_name, "main")
    main_bet_types = tuple(bt for bt in main_text.split(",") if bt) or ("ワイド",)

    supp_text = _label_value(recipe_name, "supp").lower()
    include_scenario = "scenario" in supp_text
    include_hedge = "hedge" in supp_text
    include_score = "score" in supp_text
    if supp_text == "main":
        include_scenario = include_hedge = include_score = False

    return BetTuningRecipe(
        name=recipe_name,
        main_bet_types=main_bet_types,
        main_ticket_limit=int(float(row.get("main_ticket_limit", _label_value(recipe_name, "main_limit") or 1))),
        main_conf_floor=float(row.get("main_conf_floor", _label_value(recipe_name, "main_floor") or 0.0)),
        include_scenario=include_scenario,
        include_hedge=include_hedge,
        include_score=include_score,
        supp_ticket_limit=int(float(row.get("supp_ticket_limit", _label_value(recipe_name, "supp_limit") or 1))),
        supp_conf_floor=float(row.get("supp_conf_floor", _label_value(recipe_name, "supp_floor") or 0.0)),
        stake_mode=_clean_text(row.get("stake_mode", _label_value(recipe_name, "stake")), _label_value(recipe_name, "stake") or "flat"),
        skip_floor=float(row.get("skip_floor", _label_value(recipe_name, "skip") or 0.0)),
        objective_mode=_clean_text(row.get("objective_mode", _label_value(recipe_name, "mode")), _label_value(recipe_name, "mode") or "hit_first"),
    )


def _trial_label(trial_id: int) -> str:
    return f"trial_{trial_id:03d}"


def _trial_classification(trial_id: int) -> str:
    mapping = {
        63: "main_operational_candidate",
        82: "selective_high_roi_candidate",
        41: "high_profit_candidate",
        11: "stake_dependent_candidate",
        89: "broad_stability_candidate",
    }
    return mapping.get(int(trial_id), "watch_only")


def _stake_amount(confidence_score: float, stake_mode: str) -> float:
    confidence_score = float(np.clip(confidence_score, 0.0, 1.0))
    if stake_mode == "cautious":
        return 300.0 if confidence_score >= 0.82 else 200.0 if confidence_score >= 0.68 else 100.0
    if stake_mode == "confidence_weighted":
        return 700.0 if confidence_score >= 0.88 else 500.0 if confidence_score >= 0.76 else 300.0 if confidence_score >= 0.62 else 100.0
    if stake_mode == "aggressive":
        return 1000.0 if confidence_score >= 0.90 else 700.0 if confidence_score >= 0.80 else 400.0 if confidence_score >= 0.68 else 100.0
    return 100.0


def _load_jv_race_fields(engine, race_ids: list[str]) -> pd.DataFrame:
    if not race_ids:
        return pd.DataFrame()
    placeholders = ", ".join(f":race_{i}" for i in range(len(race_ids)))
    params = {f"race_{i}": str(race_id) for i, race_id in enumerate(race_ids)}
    sql = text(
        f"""
        select
            m.race_id,
            m.race_date,
            coalesce(nullif(m.race_name_main, ''), nullif(t.race_name, ''), '') as race_name,
            m.surface,
            m.distance,
            m.direction,
            m.weather,
            m.track_condition
        from jv_race_metadata m
        left join target_race_metadata t on t.target_race_id = m.race_id
        where m.race_id in ({placeholders})
        """
    )
    out = pd.read_sql(sql, engine, params=params)
    if not out.empty:
        out["race_id"] = out["race_id"].astype(str)
        out["race_date"] = pd.to_datetime(out["race_date"], errors="coerce")
    return out


def _weekend_target_frame_for_diagnosis(engine, df: pd.DataFrame) -> pd.DataFrame:
    target = df.copy()
    target["race_id"] = target["target_race_id"].astype(str)
    target["race_date"] = pd.to_datetime(target["race_date"], errors="coerce")
    jv_meta = _load_jv_race_fields(engine, target["race_id"].drop_duplicates().astype(str).tolist())
    if not jv_meta.empty:
        target = target.merge(jv_meta, on="race_id", how="left", suffixes=("", "_jv"))
        for col in ["race_date", "race_name"]:
            alt = f"{col}_jv"
            if alt in target.columns:
                base = target[col] if col in target.columns else pd.Series([np.nan] * len(target), index=target.index)
                target[col] = base.where(base.notna() & (base.astype(str).str.strip() != ""), target[alt])
                target = target.drop(columns=[alt], errors="ignore")

    out = pd.DataFrame(index=target.index)
    for col in [
        "race_id",
        "race_date",
        "horse_id",
        "horse_name",
        "race_name",
        "surface",
        "distance",
        "direction",
        "weather",
        "track_condition",
        "frame_no",
        "horse_no",
        "sex_age",
        "carried_weight",
        "jockey",
        "jockey_id",
        "trainer",
        "trainer_id",
        "body_weight",
        "odds",
        "popularity",
        "strength_score",
        "absolute_time_field_score",
        "combined_score",
        "multidim_rank",
        "multidim_score",
        "model_win_prob",
        "model_top3_prob",
        "cluster_top3_rate",
        "data_reliability",
        "combined_rank_in_race",
        "general_rank_in_race",
        "time_field_rank_in_race",
    ]:
        out[col] = target[col] if col in target.columns else np.nan
    out["finish"] = np.nan
    out["finish_num"] = np.nan
    out["actual_finish_position"] = np.nan
    return out


def _softmax(values: pd.Series, scale: float = 8.0) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce").fillna(0.0)
    centered = numeric - numeric.max()
    weights = np.exp(np.clip(centered * scale, -40.0, 40.0))
    denom = float(weights.sum())
    if denom <= 0:
        return pd.Series(np.repeat(1.0 / max(len(numeric), 1), len(numeric)), index=values.index)
    return pd.Series(weights / denom, index=values.index)


def _evaluate_weekend_race_from_existing_scores(
    race_sub: pd.DataFrame,
    n_simulations: int,
    random_state: int,
    longshot_normalization: str = "clipped_sum",
) -> tuple[dict[str, object], pd.DataFrame]:
    target = race_sub.copy().reset_index(drop=True)
    race_id = str(target["race_id"].iloc[0])
    race_date = pd.to_datetime(target["race_date"], errors="coerce").dropna().max()
    field_size = max(len(target), 1)

    score = pd.to_numeric(target.get("multidim_score"), errors="coerce")
    if score.notna().sum() == 0:
        score = pd.to_numeric(target.get("combined_score"), errors="coerce")
    score = score.fillna(score.median() if score.notna().any() else 0.0)

    win_rate = pd.to_numeric(target.get("model_win_prob"), errors="coerce")
    if win_rate.notna().sum() == 0 or float(win_rate.fillna(0.0).sum()) <= 0:
        win_rate = _softmax(score, scale=10.0)
    else:
        win_rate = win_rate.fillna(0.0).clip(lower=0.0)
        total = float(win_rate.sum())
        win_rate = win_rate / total if total > 0 else _softmax(score, scale=10.0)

    top3_source = target["model_top3_prob"] if "model_top3_prob" in target.columns else pd.Series(np.nan, index=target.index)
    top3_rate = pd.to_numeric(top3_source, errors="coerce")
    if top3_rate.notna().sum() == 0:
        cluster_source = target["cluster_top3_rate"] if "cluster_top3_rate" in target.columns else pd.Series(np.nan, index=target.index)
        top3_rate = pd.to_numeric(cluster_source, errors="coerce")
    top3_rate = top3_rate.fillna((win_rate * min(field_size, 6) * 1.85)).clip(lower=0.0, upper=0.95)
    top5_rate = np.maximum(top3_rate, (top3_rate + (1.0 - top3_rate) * 0.35).clip(upper=0.98))
    rank_std = (1.0 - top3_rate) * max(field_size / 3.0, 1.0)
    std_max = max(float(np.nanmax(rank_std.to_numpy(dtype=float))) if len(rank_std) else 1.0, 1.0)

    detail = target.copy()
    detail["model_score"] = score
    detail["model_rank"] = score.rank(method="first", ascending=False).astype(int)
    detail["win_rate"] = win_rate
    detail["top3_rate"] = top3_rate
    detail["top5_rate"] = top5_rate
    detail["expected_rank"] = detail["model_rank"]
    detail["rank_std"] = rank_std
    detail["confidence_score"] = (
        0.58 * detail["win_rate"]
        + 0.27 * detail["top3_rate"]
        + 0.10 * detail["top5_rate"]
        + 0.05 * np.clip(1.0 - detail["rank_std"] / std_max, 0.0, 1.0)
    ).clip(0.0, 1.0)

    metrics = race_level_metrics(detail, longshot_normalization=longshot_normalization)
    diagnosis = classify_race(metrics)
    pred_top = detail.nsmallest(1, "model_rank").iloc[0]
    summary = {
        "race_date": race_date.date().isoformat() if pd.notna(race_date) else "",
        "race_id": race_id,
        "race_name": target["race_name"].iloc[0] if "race_name" in target.columns else "",
        "field_size": int(field_size),
        "race_type": diagnosis.race_type,
        "recommendation": diagnosis.recommendation,
        "certainty": diagnosis.certainty,
        "chaos": diagnosis.chaos,
        "value": diagnosis.value,
        "skip": diagnosis.skip,
        "top1_win_dominance": metrics["top1_win_dominance"],
        "top2_win_dominance": metrics["top2_win_dominance"],
        "top3_place_dominance": metrics["top3_place_dominance"],
        "race_confidence_score": metrics["race_confidence_score"],
        "longshot_top3_sum": metrics["longshot_top3_sum"],
        "longshot_intrusion_rate": metrics["longshot_intrusion_rate"],
        "longshot_intrusion_norm_method": metrics["longshot_intrusion_norm_method"],
        "model_popularity_gap": metrics["model_popularity_gap"],
        "best_win_expected_value": metrics["best_win_expected_value"],
        "base_race_type": diagnosis.race_type,
        "base_recommendation": diagnosis.recommendation,
        "base_certainty": diagnosis.certainty,
        "base_chaos": diagnosis.chaos,
        "base_value": diagnosis.value,
        "base_skip": diagnosis.skip,
        "base_race_confidence_score": metrics["race_confidence_score"],
        "model_top1_horse": pred_top.get("horse_name", ""),
        "model_top1_actual_finish": None,
        "top1_hit": False,
        "top3_overlap_count": 0,
        "top3_overlap_rate": 0.0,
        "spearman_rank_corr": None,
        "mae_rank": None,
        "confidence_score": round(float(detail["confidence_score"].mean()), 6),
        "diagnosis_source": "weekend_existing_scores",
        "n_simulations": int(n_simulations),
        "random_state": int(random_state),
    }
    return summary, detail


def apply_weekend_diagnosis_pipeline(
    engine,
    df: pd.DataFrame,
    n_simulations: int,
    longshot_normalization: str = "clipped_sum",
) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    race_dates = pd.to_datetime(out["race_date"], errors="coerce").dropna()
    if race_dates.empty:
        return out
    first_target_date = race_dates.min().date()
    historical_end_date = (pd.Timestamp(first_target_date) - pd.Timedelta(days=1)).date()
    historical = load_race_frame(engine, historical_end_date)
    target = _weekend_target_frame_for_diagnosis(engine, out)
    all_rows = pd.concat([historical, target], ignore_index=True, sort=False)
    all_rows["race_id"] = all_rows["race_id"].astype(str)
    all_rows["horse_id"] = all_rows["horse_id"].astype(str)
    all_rows["race_date"] = pd.to_datetime(all_rows["race_date"], errors="coerce")
    feature_cols = select_feature_columns(historical, None)

    summaries: list[dict[str, object]] = []
    details: list[pd.DataFrame] = []
    race_ids = out["target_race_id"].drop_duplicates().astype(str).tolist()
    for idx, race_id in enumerate(race_ids, start=1):
        target_race = target[target["race_id"].astype(str).eq(str(race_id))].copy()
        if {"multidim_score", "model_win_prob", "model_top3_prob"} & set(target_race.columns):
            summary, detail = _evaluate_weekend_race_from_existing_scores(
                target_race,
                n_simulations=n_simulations,
                random_state=42,
                longshot_normalization=longshot_normalization,
            )
        else:
            summary, detail = evaluate_race_from_frame(
                df=all_rows,
                race_id=race_id,
                feature_cols=feature_cols,
                n_simulations=n_simulations,
                random_state=42,
                debate_weight=0.0,
                strength_df=None,
            )
        summaries.append(summary)
        detail = detail.copy()
        detail["target_race_id"] = detail["race_id"].astype(str)
        details.append(detail)
        print(f"[diagnosis {idx}/{len(race_ids)}] {race_id} {summary['race_type']} / {summary['recommendation']}", flush=True)

    summary_df = pd.DataFrame(summaries)
    if summary_df.empty:
        return out
    summary_cols = [
        "race_id",
        "race_type",
        "recommendation",
        "certainty",
        "chaos",
        "value",
        "skip",
        "race_confidence_score",
        "longshot_top3_sum",
        "top1_win_dominance",
        "top2_win_dominance",
        "top3_place_dominance",
        "longshot_intrusion_rate",
        "longshot_intrusion_norm_method",
        "model_popularity_gap",
        "best_win_expected_value",
    ]
    summary_df = summary_df[[c for c in summary_cols if c in summary_df.columns]].rename(columns={"race_id": "target_race_id"})
    summary_df["target_race_id"] = summary_df["target_race_id"].astype(str)
    out = out.merge(summary_df, on="target_race_id", how="left", suffixes=("", "_diagnosis"))

    detail_df = pd.concat(details, ignore_index=True) if details else pd.DataFrame()
    if detail_df.empty:
        return out
    keep = [
        "target_race_id",
        "horse_id",
        "model_rank",
        "win_rate",
        "top3_rate",
        "top5_rate",
        "expected_rank",
        "rank_std",
        "confidence_score",
        "model_score",
    ]
    detail_df = detail_df[[c for c in keep if c in detail_df.columns]].copy()
    detail_df["target_race_id"] = detail_df["target_race_id"].astype(str)
    detail_df["horse_id"] = detail_df["horse_id"].astype(str)
    detail_df = detail_df.rename(
        columns={
            "model_rank": "diagnosis_model_rank",
            "win_rate": "diagnosis_win_rate",
            "top3_rate": "diagnosis_top3_rate",
            "top5_rate": "diagnosis_top5_rate",
            "expected_rank": "diagnosis_expected_rank",
            "rank_std": "diagnosis_rank_std",
            "confidence_score": "diagnosis_confidence_score",
            "model_score": "diagnosis_model_score",
        }
    )
    out["target_race_id"] = out["target_race_id"].astype(str)
    out["horse_id"] = out["horse_id"].astype(str)
    return out.merge(detail_df, on=["target_race_id", "horse_id"], how="left")


def _load_weekend_horse_pace_fit(engine, race_ids: list[str]) -> pd.DataFrame:
    if not race_ids:
        return pd.DataFrame()
    placeholders = ", ".join(f":race_{i}" for i in range(len(race_ids)))
    params = {f"race_{i}": str(race_id) for i, race_id in enumerate(race_ids)}
    sql = text(
        f"""
        select
            target_race_id as race_id,
            horse_id,
            competitiveness_type,
            avg_last_3f,
            best_last_3f,
            has_high_pace_stamina_fit,
            has_slow_pace_sprint_fit
        from v_analysis_target_horse_pace_fit
        where target_race_id in ({placeholders})
        """
    )
    out = pd.read_sql(sql, engine, params=params)
    if not out.empty:
        out["race_id"] = out["race_id"].astype(str)
        out["horse_id"] = out["horse_id"].astype(str)
    return out


def _load_weekend_horse_pattern_stats(engine, horse_ids: list[str]) -> pd.DataFrame:
    if not horse_ids:
        return pd.DataFrame()
    placeholders = ", ".join(f":horse_{i}" for i in range(len(horse_ids)))
    params = {f"horse_{i}": str(horse_id) for i, horse_id in enumerate(horse_ids)}
    sql = text(
        f"""
        with base as (
            select horse_id, pattern_type
            from v_target_horse_result_pattern
            where horse_id in ({placeholders})
        )
        select
            horse_id,
            count(*) as past_pattern_rows,
            avg((pattern_type = 'hidden_good_run')::integer::numeric) as hidden_good_run_rate,
            avg((pattern_type = 'high_index_failure')::integer::numeric) as high_index_failure_rate,
            avg((pattern_type = 'expected_top3')::integer::numeric) as expected_top3_rate,
            avg((pattern_type = 'general_index_pick')::integer::numeric) as low_index_top3_rate
        from base
        group by horse_id
        """
    )
    out = pd.read_sql(sql, engine, params=params)
    if not out.empty:
        out["horse_id"] = out["horse_id"].astype(str)
    return out


def apply_weekend_reference_algorithms(engine, df: pd.DataFrame) -> pd.DataFrame:
    """Add non-destructive reference columns that the weekend view can inspect."""
    if df.empty:
        df.attrs["algorithm_recipes"] = []
        return df
    out = df.copy()
    recipes: list[dict[str, object]] = [
        {
            "algorithm": "pseudo_fluid",
            "status": "excluded",
            "recipe": "今日試した疑似流体モデルは週末ビュー統合対象外",
            "reason": "ユーザー指定により除外",
        },
        {
            "algorithm": "fluid_candidate_compression",
            "status": "excluded",
            "recipe": "今日試した候補圧縮レイヤーは週末ビュー統合対象外",
            "reason": "ユーザー指定により除外",
        },
    ]

    race_ids = out["target_race_id"].dropna().astype(str).drop_duplicates().tolist()
    horse_ids = out["horse_id"].dropna().astype(str).drop_duplicates().tolist()

    try:
        base = out.copy()
        base["race_id"] = base["target_race_id"].astype(str)
        base["horse_id"] = base["horse_id"].astype(str)
        pace = _load_weekend_horse_pace_fit(engine, race_ids)
        patterns = _load_weekend_horse_pattern_stats(engine, horse_ids)
        if not pace.empty:
            base = base.merge(pace, on=["race_id", "horse_id"], how="left", suffixes=("", "_pace"))
        if not patterns.empty:
            base = base.merge(patterns, on="horse_id", how="left", suffixes=("", "_pattern"))
        whatif = compute_what_if_frame(base)
        whatif_cols = [
            "race_id",
            "horse_id",
            "_what_if_rank",
            "_rank_shift",
            "_what_if_score",
            "_what_if_delta",
            "_frame_fit_score",
            "_distance_fit_score",
            "_pattern_fit_score",
            "_frame_fit_reason",
            "_distance_fit_reason",
            "_pattern_fit_reason",
        ]
        out = out.merge(
            whatif[[c for c in whatif_cols if c in whatif.columns]].rename(columns={"race_id": "target_race_id"}),
            on=["target_race_id", "horse_id"],
            how="left",
        )
        summary_rows = []
        for race_id, sub in whatif.groupby("race_id", sort=False):
            row = summarize_what_if_race(sub)
            row["target_race_id"] = str(race_id)
            summary_rows.append(row)
        if summary_rows:
            summary_df = pd.DataFrame(summary_rows)
            out = out.merge(summary_df, on="target_race_id", how="left")
        recipes.append(
            {
                "algorithm": "what_if",
                "status": "applied_reference",
                "recipe": "combined_score + 枠補正0.55 + 距離補正0.85 + 過去パターン補正0.75",
                "reason": "買い目本体は変えず、候補表の参考順位/理由として追加",
            }
        )
    except Exception as exc:
        recipes.append(
            {
                "algorithm": "what_if",
                "status": "skipped",
                "recipe": "枠補正・距離補正・過去パターン補正",
                "reason": f"{type(exc).__name__}: {exc}",
            }
        )

    try:
        dist = out.copy()
        dist["race_id"] = dist["target_race_id"].astype(str)
        dist["horse_id"] = dist["horse_id"].astype(str)
        dist = dist.drop(columns=["target_race_id"], errors="ignore")
        jv_meta = _load_jv_race_fields(engine, race_ids)
        if not jv_meta.empty:
            dist = dist.merge(jv_meta[["race_id", "distance", "surface"]], on="race_id", how="left")
        for src, dst in [
            ("popularity", "popularity_rank"),
            ("combined_score", "base_ability_rating"),
            ("race_date", "race_date"),
        ]:
            if src in dist.columns and dst not in dist.columns:
                dist[dst] = dist[src]
        model = DistanceRiskModel(min_train_rows=10)
        dist_pred = model.predict(dist)
        dist_pred = apply_distance_cut_rules(dist_pred)
        distance_cols = [
            "race_id",
            "horse_id",
            "distance",
            "surface",
            "distance_profile_label",
            "stamina_score",
            "distance_retention_rate",
            "projected_distance_rating",
            "distance_risk_score",
            "distance_cut_flag",
            "distance_cut_reason",
            "distance_warning",
            "final_buy_decision_after_distance_filter",
        ]
        out = out.merge(
            dist_pred[[c for c in distance_cols if c in dist_pred.columns]].rename(columns={"race_id": "target_race_id"}),
            on=["target_race_id", "horse_id"],
            how="left",
            suffixes=("", "_distance_ref"),
        )
        recipes.append(
            {
                "algorithm": "distance_filter",
                "status": "applied_reference",
                "recipe": "DistanceRiskModel(rule fallback) + apply_distance_cut_rules",
                "reason": "週末は結果未確定のため回収率評価ではなく距離リスク参考列として追加。買い判断は未変更",
            }
        )
    except Exception as exc:
        recipes.append(
            {
                "algorithm": "distance_filter",
                "status": "skipped",
                "recipe": "DistanceRiskModel + distance cut rules",
                "reason": f"{type(exc).__name__}: {exc}",
            }
        )

    recipes.extend(
        [
            {
                "algorithm": "win5",
                "status": "csv_display_only",
                "recipe": "scripts/generate_win5_predictions.py の outputs を reports/win5/current から表示",
                "reason": "週末ビュー生成時にWIN5対象ID更新と組み合わせ再計算はまだ実行していない",
            },
            {
                "algorithm": "consensus_backtest",
                "status": "csv_display_only",
                "recipe": "reports/consensus_betting の過去評価CSVを表示し、今週末の支持集計は model_data から別途計算",
                "reason": "過去評価は固定成果物。今週末の複数モデル支持はビュー内で再集計済み",
            },
        ]
    )
    out.attrs["algorithm_recipes"] = recipes
    return out


def _first_clean_value(df: pd.DataFrame, col: str) -> str:
    if col not in df.columns:
        return ""
    values = df[col].dropna().astype(str).str.strip()
    values = values[~values.isin(["", "nan", "None"])]
    return str(values.iloc[0]) if not values.empty else ""


def _infer_race_plan_fields(
    race_sub: pd.DataFrame,
    detail: pd.DataFrame,
    longshot_normalization: str = "clipped_sum",
) -> dict[str, object]:
    race_type = _first_clean_value(race_sub, "race_type")
    recommendation = _first_clean_value(race_sub, "recommendation")

    if race_type and recommendation and "race_confidence_score" in race_sub.columns:
        metrics: dict[str, float] = {}
        for col in [
            "race_confidence_score",
            "chaos",
            "skip",
            "value",
            "certainty",
            "longshot_top3_sum",
            "longshot_intrusion_rate",
        ]:
            if col in race_sub.columns:
                values = pd.to_numeric(race_sub[col], errors="coerce").dropna()
                metrics[col] = float(values.iloc[0]) if not values.empty else float("nan")
            else:
                metrics[col] = float("nan")
        if "longshot_intrusion_norm_method" in race_sub.columns:
            methods = race_sub["longshot_intrusion_norm_method"].dropna().astype(str)
            metrics["longshot_intrusion_norm_method"] = str(methods.iloc[0]) if not methods.empty else ""
        else:
            metrics["longshot_intrusion_norm_method"] = ""
    else:
        metrics = race_level_metrics(detail, longshot_normalization=longshot_normalization)
        diagnosis = classify_race(metrics)
        if not race_type:
            race_type = diagnosis.race_type
        if not recommendation:
            recommendation = diagnosis.recommendation

    return {
        "race_type": race_type,
        "recommendation": recommendation,
        "race_confidence_score": float(metrics.get("race_confidence_score", np.nan)),
        "confidence_score": float(metrics.get("race_confidence_score", np.nan)),
        "chaos": float(metrics.get("chaos", np.nan)),
        "skip": float(metrics.get("skip", np.nan)),
        "value": float(metrics.get("value", np.nan)),
        "certainty": float(metrics.get("certainty", np.nan)),
        "longshot_top3_sum": float(metrics.get("longshot_top3_sum", np.nan)),
        "longshot_intrusion_rate": float(metrics.get("longshot_intrusion_rate", np.nan)),
        "longshot_intrusion_norm_method": str(metrics.get("longshot_intrusion_norm_method", "") or ""),
        "race_predictable_claim_strength": float(metrics.get("certainty", 0.0)),
        "race_chaotic_claim_strength": float(metrics.get("chaos", 0.0)),
        "race_should_skip_claim_strength": float(metrics.get("skip", 0.0)),
    }


def _plan_input_for_race(
    race_id: str,
    race_sub: pd.DataFrame,
    longshot_normalization: str = "clipped_sum",
) -> tuple[pd.Series, pd.DataFrame]:
    race_sub = race_sub.sort_values(["multidim_rank", "multidim_score"], ascending=[True, False]).copy()
    race_row = race_sub.iloc[0]
    detail = race_sub.copy()
    detail["race_id"] = detail["target_race_id"].astype(str)
    for no_col in ["horse_no", "frame_no"]:
        if no_col in detail.columns:
            detail[no_col] = pd.to_numeric(detail[no_col], errors="coerce").apply(lambda v: "" if pd.isna(v) else str(int(v)))
    empty_numeric = pd.Series(np.nan, index=detail.index)
    detail["model_rank"] = pd.to_numeric(detail.get("diagnosis_model_rank", empty_numeric), errors="coerce").fillna(pd.to_numeric(detail["multidim_rank"], errors="coerce"))
    detail["confidence_score"] = pd.to_numeric(detail.get("diagnosis_confidence_score", empty_numeric), errors="coerce").fillna(pd.to_numeric(detail["multidim_score"], errors="coerce"))
    detail["win_rate"] = pd.to_numeric(detail.get("diagnosis_win_rate", empty_numeric), errors="coerce").fillna(pd.to_numeric(detail.get("model_win_prob", empty_numeric), errors="coerce")).fillna(0.0)
    detail["top3_rate"] = pd.to_numeric(detail.get("diagnosis_top3_rate", empty_numeric), errors="coerce").fillna(pd.to_numeric(detail.get("model_top3_prob", empty_numeric), errors="coerce"))
    detail["top3_rate"] = detail["top3_rate"].fillna(detail["confidence_score"].clip(lower=0.0, upper=1.0) * 0.65)
    detail["top5_rate"] = pd.to_numeric(detail.get("diagnosis_top5_rate", empty_numeric), errors="coerce").fillna(detail["top3_rate"]).clip(lower=0.0, upper=1.0)
    detail["expected_rank"] = pd.to_numeric(detail.get("diagnosis_expected_rank", empty_numeric), errors="coerce").fillna(detail["model_rank"])
    detail["strength_score"] = pd.to_numeric(detail.get("strength_score", empty_numeric), errors="coerce")
    detail["absolute_time_field_score"] = pd.to_numeric(detail.get("absolute_time_field_score", empty_numeric), errors="coerce")
    detail["combined_score"] = pd.to_numeric(detail.get("combined_score", empty_numeric), errors="coerce")
    if "popularity_rank" not in detail.columns and "popularity" in detail.columns:
        detail["popularity_rank"] = pd.to_numeric(detail["popularity"], errors="coerce")
    if "odds_numeric" not in detail.columns and "odds" in detail.columns:
        detail["odds_numeric"] = pd.to_numeric(detail["odds"], errors="coerce")

    race_plan_fields = _infer_race_plan_fields(
        race_sub,
        detail,
        longshot_normalization=longshot_normalization,
    )

    summary = pd.Series(
        {
            "race_id": str(race_id),
            "race_date": pd.to_datetime(race_row.get("race_date"), errors="coerce").strftime("%Y-%m-%d")
            if pd.notna(pd.to_datetime(race_row.get("race_date"), errors="coerce"))
            else "",
            "race_name": _clean(race_row.get("race_name"), ""),
            **race_plan_fields,
        }
    )
    return summary, detail


def _select_prerace_model_bets(plan, recipe: BetTuningRecipe) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []

    def add_record(
        group: str,
        group_label: str,
        bet_type: str,
        title: str,
        ticket: str,
        confidence_score: float,
        rationale: str,
        *,
        enforce_skip_floor: bool = True,
    ) -> None:
        if enforce_skip_floor and confidence_score < recipe.skip_floor:
            return
        horse_numbers = ticket_horse_numbers(ticket)
        if not re.search(r"\d", horse_numbers):
            return
        records.append(
            {
                "group": group,
                "group_label": group_label,
                "bet_type": bet_type,
                "title": title,
                "ticket": ticket,
                "horse_numbers": horse_numbers,
                "stake": _stake_amount(confidence_score, recipe.stake_mode),
                "confidence_score": float(confidence_score),
                "rationale": rationale,
                "is_reference": not enforce_skip_floor,
            }
        )

    for ticket_set in plan.ticket_sets:
        if ticket_set.bet_type not in recipe.main_bet_types:
            continue
        if ticket_set.confidence_score < recipe.main_conf_floor:
            continue
        for ticket in ticket_set.tickets[: recipe.main_ticket_limit]:
            add_record("main", "本線", ticket_set.bet_type, ticket_set.title, ticket, ticket_set.confidence_score, ticket_set.rationale)

    support_groups = [
        (recipe.include_scenario, "scenario_layer", "シナリオ押さえ", plan.scenario_sets),
        (recipe.include_hedge, "hedge_layer", "広めの抑え", plan.hedge_sets),
        (recipe.include_score, "score_layer", "スコア抑え", plan.score_suppress_sets),
    ]
    for enabled, group_name, group_label, sets in support_groups:
        if not enabled:
            continue
        for ticket_set in sets:
            if ticket_set.confidence_score < recipe.supp_conf_floor:
                continue
            for ticket in ticket_set.tickets[: recipe.supp_ticket_limit]:
                add_record(
                    group_name,
                    group_label,
                    "単勝",
                    ticket_set.title,
                    ticket,
                    ticket_set.confidence_score,
                    ticket_set.rationale,
                )
    if records:
        return records

    # Weekend pre-race diagnosis can compress confidence scores enough that
    # historical recipe floors reject every ticket. Keep model-specific tabs
    # readable by showing the best recipe-compatible ticket as reference only.
    for ticket_set in plan.ticket_sets:
        if ticket_set.bet_type not in recipe.main_bet_types:
            continue
        for ticket in ticket_set.tickets[: max(1, recipe.main_ticket_limit)]:
            add_record(
                "reference_main",
                "参考本線",
                ticket_set.bet_type,
                ticket_set.title,
                ticket,
                ticket_set.confidence_score,
                f"{ticket_set.rationale} / 診断スコアがレシピ閾値未満のため参考表示",
                enforce_skip_floor=False,
            )
        break
    return records


def build_weekend_plan_cache(
    df: pd.DataFrame,
    longshot_normalization: str = "clipped_sum",
) -> dict[str, dict[str, object]]:
    cache: dict[str, dict[str, object]] = {}
    for race_id, race_sub in df.groupby("target_race_id", sort=False):
        summary, detail = _plan_input_for_race(
            str(race_id),
            race_sub,
            longshot_normalization=longshot_normalization,
        )
        plan = build_bet_plan(summary, detail)
        cache[str(race_id)] = {"summary": summary, "detail": detail, "plan": plan, "race_sub": race_sub}
    return cache


def build_weekend_model_data(
    df: pd.DataFrame,
    candidate_csv: Path,
    plan_cache: dict[str, dict[str, object]] | None = None,
    longshot_normalization: str = "clipped_sum",
) -> list[dict[str, object]]:
    if df.empty or not candidate_csv.exists():
        return []
    candidates = pd.read_csv(candidate_csv, encoding="utf-8-sig")
    if "trial_id" not in candidates.columns:
        return []
    candidates = candidates[candidates["trial_id"].isin(TARGET_TRIALS)].copy()
    if candidates.empty:
        return []

    cand_map = {int(row["trial_id"]): row for _, row in candidates.iterrows()}
    recipe_map = {tid: _parse_recipe_row(row) for tid, row in cand_map.items()}
    if plan_cache is None:
        plan_cache = build_weekend_plan_cache(df, longshot_normalization=longshot_normalization)
    model_data: list[dict[str, object]] = []
    for trial_id in TARGET_TRIALS:
        if trial_id not in cand_map:
            continue
        trial_row = cand_map[trial_id]
        recipe = recipe_map[trial_id]
        race_items: list[dict[str, object]] = []
        for race_id, cached in plan_cache.items():
            race_sub = cached["race_sub"]
            plan = cached["plan"]
            bets = _select_prerace_model_bets(plan, recipe)
            horse_no_available = False
            if "horse_no" in race_sub.columns:
                horse_no_num = pd.to_numeric(race_sub["horse_no"], errors="coerce")
                horse_no_available = bool(horse_no_num.gt(0).any())
            empty_reason = ""
            if not bets:
                empty_reason = "馬番未確定のため買い目を作成できません" if not horse_no_available else "このモデルのレシピ条件に合う買い目がありません"
            race_items.append(
                {
                    "race_id": str(race_id),
                    "race_label": plan.race_label,
                    "race_type": plan.race_type,
                    "recommendation": plan.recommendation,
                    "buy_decision": plan.buy_decision,
                    "buy_reason": plan.buy_reason,
                    "focus_horses": plan.focus_horses,
                    "hole_horses": plan.hole_horses,
                    "bets": bets,
                    "buy_count": len(bets),
                    "stake": float(sum(float(b.get("stake", 0.0)) for b in bets)),
                    "horse_no_available": horse_no_available,
                    "empty_reason": empty_reason,
                }
            )
        model_data.append(
            {
                "trial_id": trial_id,
                "trial_label": _trial_label(trial_id),
                "class": _trial_classification(trial_id),
                "purchase_rate": float(trial_row.get("purchase_rate", np.nan)) if pd.notna(trial_row.get("purchase_rate", np.nan)) else np.nan,
                "train_roi_2025": float(trial_row.get("train_roi_2025", np.nan)) if pd.notna(trial_row.get("train_roi_2025", np.nan)) else np.nan,
                "forward_roi_2026": float(trial_row.get("forward_roi_2026", np.nan)) if pd.notna(trial_row.get("forward_roi_2026", np.nan)) else np.nan,
                "combined_roi_2025_2026": float(trial_row.get("combined_roi_2025_2026", np.nan)) if pd.notna(trial_row.get("combined_roi_2025_2026", np.nan)) else np.nan,
                "stake_dependency_label": str(trial_row.get("stake_dependency_label", "")),
                "operational_class": str(trial_row.get("operational_class", "")),
                "recommendation": str(trial_row.get("recommendation", "")),
                "recipe_name": recipe.name,
                "races": race_items,
            }
        )
    return model_data


def _fast_weekend_stem_from_df(df: pd.DataFrame) -> str:
    start_date = str(df.attrs.get("start_date", "") or "").strip()
    end_date = str(df.attrs.get("end_date", "") or "").strip()
    if start_date and end_date:
        return f"{start_date}_{end_date}"
    dates = pd.to_datetime(df.get("race_date"), errors="coerce").dropna()
    if dates.empty:
        return "unknown_unknown"
    return f"{dates.min().strftime('%Y-%m-%d')}_{dates.max().strftime('%Y-%m-%d')}"


def _normalize_horse_no(value: object) -> str:
    text = _clean(value, "")
    if not text:
        return ""
    try:
        return str(int(float(text)))
    except Exception:
        digits = re.sub(r"\D", "", text)
        return str(int(digits)) if digits else text


def _normalize_ticket_key(value: object) -> str:
    text = _clean(value, "")
    if not text:
        return ""
    parts = [_normalize_horse_no(part) for part in re.split(r"[-,\s]+", text) if _clean(part, "")]
    parts = [part for part in parts if part]
    return "-".join(parts) if parts else text


def _horse_label(row: pd.Series) -> str:
    horse_no = _normalize_horse_no(row.get("horse_no"))
    horse_name = _clean(row.get("horse_name"), "")
    return f"{horse_no}:{horse_name}" if horse_no else horse_name


def _fast_race_meta(df: pd.DataFrame) -> dict[str, dict[str, object]]:
    meta: dict[str, dict[str, object]] = {}
    for race_id, sub in df.groupby("target_race_id", sort=False):
        race = sub.sort_values(["multidim_rank", "multidim_score"], ascending=[True, False]).iloc[0]
        top_names = [
            _horse_label(row)
            for _, row in sub.sort_values(["multidim_rank", "multidim_score"], ascending=[True, False]).head(3).iterrows()
        ]
        action_labels = sub.get("horse_action_label", pd.Series("", index=sub.index)).fillna("").astype(str)
        hole_names = [
            _horse_label(row)
            for _, row in sub[action_labels.isin(["thin_pick", "partner"])].head(5).iterrows()
        ]
        meta[str(race_id)] = {
            "race_id": str(race_id),
            "race_label": _clean(race.get("race_label"), str(race_id)),
            "race_date": pd.to_datetime(race.get("race_date"), errors="coerce").strftime("%Y-%m-%d")
            if pd.notna(pd.to_datetime(race.get("race_date"), errors="coerce"))
            else "",
            "race_type": _clean_action_type(race.get("race_action_type")) or "DB診断不可",
            "recommendation": "fast CSV表示",
            "buy_decision": "DB診断不可",
            "buy_reason": "fastでは旧診断買い目を再計算せず、既存CSVのモデル出力を表示",
            "focus_horses": top_names,
            "hole_horses": hole_names,
        }
    return meta


def build_fast_weekend_plans(df: pd.DataFrame) -> list[dict[str, object]]:
    plans: list[dict[str, object]] = []
    stem = _fast_weekend_stem_from_df(df)
    old_plan_csv = ROOT / "outputs" / "weekend" / f"weekend_old_diagnosis_bet_plan_{stem}.csv"
    old_plan_rows = _read_csv_or_empty(old_plan_csv)
    old_plan_by_race: dict[str, list[dict[str, object]]] = {}
    if not old_plan_rows.empty and "race_id" in old_plan_rows.columns:
        for _, row in old_plan_rows.iterrows():
            race_id = _clean(row.get("race_id"), "")
            if not race_id:
                continue
            old_plan_by_race.setdefault(race_id, []).append(
                {
                    "bet_type": _clean(row.get("bet_type"), "買い候補"),
                    "title": _clean(row.get("title"), _clean(row.get("group_label"), "事前CSV買い目")),
                    "tickets": [_normalize_ticket_key(row.get("ticket") or row.get("horse_numbers"))],
                    "horse_numbers": [_normalize_ticket_key(row.get("horse_numbers") or row.get("ticket"))],
                    "ticket_count": 1,
                    "confidence_score": pd.to_numeric(pd.Series([row.get("confidence_score", np.nan)]), errors="coerce").iloc[0],
                    "rationale": _clean(row.get("reason"), "weekend_old_diagnosis_bet_plan CSV由来"),
                }
            )
    for race in _fast_race_meta(df).values():
        old_ticket_sets = old_plan_by_race.get(str(race["race_id"]), [])
        plans.append(
            {
                **race,
                "scenario_sets": [],
                "hedge_sets": [],
                "score_suppress_sets": [],
                "ticket_sets": old_ticket_sets,
            }
        )
    return plans


def _fast_bet_records(frame: pd.DataFrame, *, source: str) -> dict[str, list[dict[str, object]]]:
    records: dict[str, list[dict[str, object]]] = {}
    if frame.empty or "race_id" not in frame.columns:
        return records
    for _, row in frame.iterrows():
        race_id = _clean(row.get("race_id"), "")
        if not race_id:
            continue
        if source == "old_model_v2":
            group_label = _clean(row.get("action_status"), "") or _clean(row.get("filter_status"), "") or _clean(row.get("filter_name"), "")
            stake = row.get("adjusted_stake", row.get("final_recommended_stake", row.get("reduce_if_weak_v2_stake", row.get("original_stake", 0))))
            rationale = " / ".join(
                part
                for part in [
                    _clean(row.get("reduce_reason"), ""),
                    _clean(row.get("horse_action_labels"), ""),
                    _clean(row.get("race_action_type"), ""),
                ]
                if part
            )
        else:
            group_label = _clean(row.get("recipe_name"), "") or _clean(row.get("trial"), "") or "fluid"
            stake = row.get("original_stake", row.get("stake", 0))
            rationale = _clean(row.get("reason"), "") or _clean(row.get("pure_rank_values"), "")
        ticket = _normalize_ticket_key(row.get("ticket") or row.get("horse_numbers"))
        horse_numbers = _normalize_ticket_key(row.get("horse_numbers") or row.get("ticket"))
        records.setdefault(race_id, []).append(
            {
                "group": source,
                "group_label": group_label,
                "bet_type": _clean(row.get("bet_type"), "3連複"),
                "title": group_label,
                "ticket": ticket,
                "horse_numbers": horse_numbers,
                "stake": float(pd.to_numeric(pd.Series([stake]), errors="coerce").fillna(0).iloc[0]),
                "confidence_score": float(pd.to_numeric(pd.Series([row.get("confidence_score", np.nan)]), errors="coerce").fillna(np.nan).iloc[0])
                if _clean(row.get("confidence_score"), "")
                else np.nan,
                "rationale": rationale,
                "is_reference": True,
            }
        )
    return records


def build_fast_weekend_model_data(df: pd.DataFrame) -> list[dict[str, object]]:
    stem = _fast_weekend_stem_from_df(df)
    base = ROOT / "outputs" / "weekend"
    fluid = _read_csv_or_empty(base / f"weekend_fluid_trio_bet_details_{stem}.csv")
    old_v2 = _read_csv_or_empty(base / f"weekend_old_model_v2_bet_level_{stem}.csv")
    race_meta = _fast_race_meta(df)
    model_defs = [
        {
            "trial_id": "fluid_trio",
            "trial_label": "fluid trio",
            "class": "週末CSV",
            "recipe_name": "weekend_fluid_trio_bet_details",
            "bets_by_race": _fast_bet_records(fluid, source="fluid"),
        },
        {
            "trial_id": "old_model_v2",
            "trial_label": "旧モデル+V2減額",
            "class": "週末CSV",
            "recipe_name": "weekend_old_model_v2_bet_level",
            "bets_by_race": _fast_bet_records(old_v2, source="old_model_v2"),
        },
    ]
    model_data: list[dict[str, object]] = []
    for model in model_defs:
        races = []
        bets_by_race = model.pop("bets_by_race")
        for race_id, meta in race_meta.items():
            bets = bets_by_race.get(race_id, [])
            races.append(
                {
                    **meta,
                    "bets": bets,
                    "buy_count": len(bets),
                    "stake": float(sum(float(b.get("stake", 0.0) or 0.0) for b in bets)),
                    "horse_no_available": True,
                    "empty_reason": "この週末CSVには該当レースの買い目がありません" if not bets else "",
                }
            )
        model_data.append(
            {
                **model,
                "purchase_rate": np.nan,
                "train_roi_2025": np.nan,
                "forward_roi_2026": np.nan,
                "combined_roi_2025_2026": np.nan,
                "stake_dependency_label": "fastでは過去検証表示を省略",
                "operational_class": "csv_display_only",
                "recommendation": "既存週末CSV表示",
                "races": races,
            }
        )
    return model_data


def _distribution_text(records: list[dict[str, object]], key: str) -> str:
    counts: dict[str, int] = {}
    for record in records:
        value = _clean(record.get(key), "未設定")
        counts[value] = counts.get(value, 0) + 1
    if not counts:
        return "-"
    return " / ".join(f"{label}:{count}" for label, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])))


def _build_model_distribution_rows(model_data: list[dict[str, object]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for model in model_data:
        races = list(model.get("races", []))
        rows.append(
            {
                "trial": model.get("trial_label", ""),
                "class": model.get("class", ""),
                "race_count": len(races),
                "old_diagnosis_type_distribution": _distribution_text(races, "race_type"),
                "recommendation_distribution": _distribution_text(races, "recommendation"),
                "buy_decision_distribution": _distribution_text(races, "buy_decision"),
                "no_ticket_races": int(sum(1 for race in races if int(race.get("buy_count", 0) or 0) == 0)),
            }
        )
    return rows


def _browser_bet_limit(model: dict[str, object]) -> int | None:
    label = str(model.get("trial_label", "") or model.get("trial_id", "")).lower()
    if "fluid" in label or "旧モデル+v2" in label or "old_model_v2" in label:
        return 40
    return None


def _compact_model_data_for_browser(model_data: list[dict[str, object]]) -> list[dict[str, object]]:
    compact: list[dict[str, object]] = []
    for model in model_data:
        limit = _browser_bet_limit(model)
        model_out = dict(model)
        races = []
        for race in model.get("races", []) or []:
            race_out = dict(race)
            bets = list(race_out.get("bets", []) or [])
            hidden_count = 0
            if limit is not None and len(bets) > limit:
                hidden_count = len(bets) - limit
                bets = bets[:limit]
            compact_bets = []
            for bet in bets:
                compact_bets.append(
                    {
                        "group": bet.get("group", ""),
                        "group_label": bet.get("group_label", ""),
                        "bet_type": bet.get("bet_type", ""),
                        "ticket": bet.get("ticket", ""),
                        "horse_numbers": bet.get("horse_numbers", ""),
                        "stake": bet.get("stake", ""),
                        "confidence_score": bet.get("confidence_score", ""),
                        "rationale": _clean(bet.get("rationale"), "")[:160],
                        "is_reference": bet.get("is_reference", False),
                        "reduced_by_rule": bet.get("reduced_by_rule", False),
                        "removed_by_rule": bet.get("removed_by_rule", False),
                    }
                )
            race_out["bets"] = compact_bets
            if hidden_count:
                race_out["hidden_bet_count"] = hidden_count
            races.append(race_out)
        model_out["races"] = races
        compact.append(model_out)
    return compact


def _compact_old_model_v2_details_for_browser(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    keep = [
        "race_id",
        "race_label",
        "filter_name",
        "bet_type",
        "ticket",
        "horse_numbers",
        "original_stake",
        "adjusted_stake",
        "action_status",
        "reduce_reason",
        "horse_action_labels",
        "pure_rank_max",
        "race_action_type",
    ]
    compact = []
    for row in rows or []:
        out = {key: row.get(key, "") for key in keep}
        out["reduce_reason"] = _clean(out.get("reduce_reason"), "")[:180]
        out["horse_action_labels"] = _clean(out.get("horse_action_labels"), "")[:120]
        compact.append(out)
    return compact


def build_weekend_plans(df: pd.DataFrame, plan_cache: dict[str, dict[str, object]] | None = None) -> list[dict[str, object]]:
    if plan_cache is None:
        plan_cache = build_weekend_plan_cache(df)
    plans: list[dict[str, object]] = []
    for race_id, cached in plan_cache.items():
        plan = cached["plan"]
        if cached["race_sub"].empty:
            continue
        plans.append(
            {
                "race_id": plan.race_id,
                "race_label": plan.race_label,
                "race_date": plan.race_date,
                "race_type": plan.race_type,
                "recommendation": plan.recommendation,
                "buy_decision": plan.buy_decision,
                "buy_reason": plan.buy_reason,
                "focus_horses": plan.focus_horses,
                "hole_horses": plan.hole_horses,
                "scenario_sets": [
                    {
                        "bet_type": ts.bet_type,
                        "title": ts.title,
                        "tickets": ts.tickets,
                        "horse_numbers": [ticket_horse_numbers(ticket) for ticket in ts.tickets],
                        "ticket_count": ts.ticket_count,
                        "confidence_score": ts.confidence_score,
                        "rationale": ts.rationale,
                    }
                    for ts in plan.scenario_sets
                ],
                "hedge_sets": [
                    {
                        "bet_type": ts.bet_type,
                        "title": ts.title,
                        "tickets": ts.tickets,
                        "horse_numbers": [ticket_horse_numbers(ticket) for ticket in ts.tickets],
                        "ticket_count": ts.ticket_count,
                        "confidence_score": ts.confidence_score,
                        "rationale": ts.rationale,
                    }
                    for ts in plan.hedge_sets
                ],
                "score_suppress_sets": [
                    {
                        "bet_type": ts.bet_type,
                        "title": ts.title,
                        "tickets": ts.tickets,
                        "horse_numbers": [ticket_horse_numbers(ticket) for ticket in ts.tickets],
                        "ticket_count": ts.ticket_count,
                        "confidence_score": ts.confidence_score,
                        "rationale": ts.rationale,
                    }
                    for ts in plan.score_suppress_sets
                ],
                "ticket_sets": [
                    {
                        "bet_type": ts.bet_type,
                        "title": ts.title,
                        "tickets": ts.tickets,
                        "horse_numbers": [ticket_horse_numbers(ticket) for ticket in ts.tickets],
                        "ticket_count": ts.ticket_count,
                        "confidence_score": ts.confidence_score,
                        "rationale": ts.rationale,
                    }
                    for ts in plan.ticket_sets
                ],
            }
        )
    return plans


def _read_csv_or_empty(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _old_diagnosis_artifact_paths(df: pd.DataFrame) -> dict[str, Path]:
    stem = _fast_weekend_stem_from_df(df)
    return {
        "race_decision": ROOT / "outputs" / "weekend" / f"old_diagnosis_race_decision_{stem}.csv",
        "bet_plan": ROOT / "outputs" / "weekend" / f"weekend_old_diagnosis_bet_plan_{stem}.csv",
        "trial_class_summary": ROOT / "outputs" / "backtest" / f"old_diagnosis_trial_class_summary_{stem}.csv",
    }


def _read_old_diagnosis_artifacts(df: pd.DataFrame, *, allow_fallback: bool = False) -> dict[str, pd.DataFrame]:
    paths = _old_diagnosis_artifact_paths(df)
    frames = {key: _read_csv_or_empty(path) for key, path in paths.items()}
    missing = [f"{key}:{path}" for key, path in paths.items() if frames[key].empty]
    if missing and not allow_fallback:
        raise FileNotFoundError(
            "old diagnosis artifacts are required for dashboard rendering; run "
            "scripts/build_old_diagnosis_artifacts.py first. missing=" + ", ".join(missing)
        )
    return frames


def _build_plans_from_old_diagnosis_artifacts(df: pd.DataFrame, frames: dict[str, pd.DataFrame]) -> list[dict[str, object]]:
    race_meta = _fast_race_meta(df)
    race_decision = frames.get("race_decision", pd.DataFrame())
    bet_plan = frames.get("bet_plan", pd.DataFrame())

    decision_by_race: dict[str, dict[str, object]] = {}
    if not race_decision.empty and "race_id" in race_decision.columns:
        for _, row in race_decision.iterrows():
            race_id = _clean(row.get("race_id"), "")
            if not race_id:
                continue
            decision_by_race[race_id] = {
                "race_type": _clean(row.get("old_diagnosis_type"), _clean(row.get("race_type"), "")),
                "recommendation": _clean(row.get("recommendation"), ""),
                "buy_decision": _clean(row.get("old_buy_decision"), _clean(row.get("buy_decision"), "")),
                "buy_reason": _clean(row.get("buy_reason"), ""),
                "focus_horses": [part.strip() for part in _clean(row.get("focus_horses"), "").split("/") if part.strip()],
                "hole_horses": [part.strip() for part in _clean(row.get("hole_horses"), "").split("/") if part.strip()],
            }

    ticket_sets_by_race: dict[str, list[dict[str, object]]] = {}
    if not bet_plan.empty and "race_id" in bet_plan.columns:
        if "source_model" in bet_plan.columns:
            bet_plan = bet_plan[bet_plan["source_model"].astype(str).eq("old_diagnosis_plan")].copy()
        for _, row in bet_plan.iterrows():
            race_id = _clean(row.get("race_id"), "")
            if not race_id:
                continue
            group = _clean(row.get("group"), "ticket")
            target_key = {
                "scenario_layer": "scenario_sets",
                "hedge_layer": "hedge_sets",
                "score_layer": "score_suppress_sets",
            }.get(group, "ticket_sets")
            ticket_sets_by_race.setdefault(race_id, []).append(
                {
                    "_target_key": target_key,
                    "bet_type": _clean(row.get("bet_type"), "買い候補"),
                    "title": _clean(row.get("title"), _clean(row.get("group_label"), "旧診断CSV買い目")),
                    "tickets": [_normalize_ticket_key(row.get("ticket") or row.get("horse_numbers"))],
                    "horse_numbers": [_normalize_ticket_key(row.get("horse_numbers") or row.get("ticket"))],
                    "ticket_count": 1,
                    "confidence_score": pd.to_numeric(pd.Series([row.get("confidence_score", np.nan)]), errors="coerce").iloc[0],
                    "rationale": _clean(row.get("rationale"), "weekend_old_diagnosis_bet_plan CSV由来"),
                }
            )

    plans: list[dict[str, object]] = []
    for race_id, meta in race_meta.items():
        decision = decision_by_race.get(race_id, {})
        ticket_sets = ticket_sets_by_race.get(race_id, [])
        plans.append(
            {
                **meta,
                **decision,
                "scenario_sets": [{k: v for k, v in row.items() if k != "_target_key"} for row in ticket_sets if row.get("_target_key") == "scenario_sets"],
                "hedge_sets": [{k: v for k, v in row.items() if k != "_target_key"} for row in ticket_sets if row.get("_target_key") == "hedge_sets"],
                "score_suppress_sets": [{k: v for k, v in row.items() if k != "_target_key"} for row in ticket_sets if row.get("_target_key") == "score_suppress_sets"],
                "ticket_sets": [{k: v for k, v in row.items() if k != "_target_key"} for row in ticket_sets if row.get("_target_key") == "ticket_sets"],
            }
        )
    return plans


def _build_old_diagnosis_model_data_from_artifacts(
    df: pd.DataFrame,
    frames: dict[str, pd.DataFrame],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    race_meta = _fast_race_meta(df)
    race_decision = frames.get("race_decision", pd.DataFrame())
    bet_plan = frames.get("bet_plan", pd.DataFrame())
    summary = frames.get("trial_class_summary", pd.DataFrame())

    decision_by_race: dict[str, dict[str, object]] = {}
    if not race_decision.empty and "race_id" in race_decision.columns:
        for _, row in race_decision.iterrows():
            race_id = _clean(row.get("race_id"), "")
            if not race_id:
                continue
            decision_by_race[race_id] = {
                "race_type": _clean(row.get("old_diagnosis_type"), _clean(row.get("race_type"), "")),
                "recommendation": _clean(row.get("recommendation"), ""),
                "buy_decision": _clean(row.get("old_buy_decision"), _clean(row.get("buy_decision"), "")),
                "buy_reason": _clean(row.get("buy_reason"), ""),
            }

    bets_by_model_race: dict[tuple[str, str], list[dict[str, object]]] = {}
    if not bet_plan.empty and {"trial", "race_id"}.issubset(bet_plan.columns):
        if "source_model" in bet_plan.columns:
            bet_plan = bet_plan[bet_plan["source_model"].astype(str).eq("old_diagnosis_trial")].copy()
        for _, row in bet_plan.iterrows():
            trial = _clean(row.get("trial"), "")
            race_id = _clean(row.get("race_id"), "")
            if not trial or not race_id:
                continue
            stake = row.get("stake", row.get("original_stake", 0))
            bets_by_model_race.setdefault((trial, race_id), []).append(
                {
                    "group": _clean(row.get("group"), ""),
                    "group_label": _clean(row.get("group_label"), ""),
                    "bet_type": _clean(row.get("bet_type"), ""),
                    "title": _clean(row.get("title"), ""),
                    "ticket": _normalize_ticket_key(row.get("ticket") or row.get("horse_numbers")),
                    "horse_numbers": _normalize_ticket_key(row.get("horse_numbers") or row.get("ticket")),
                    "stake": float(pd.to_numeric(pd.Series([stake]), errors="coerce").fillna(0).iloc[0]),
                    "confidence_score": float(pd.to_numeric(pd.Series([row.get("confidence_score", np.nan)]), errors="coerce").fillna(np.nan).iloc[0])
                    if _clean(row.get("confidence_score"), "")
                    else np.nan,
                    "rationale": _clean(row.get("rationale"), ""),
                    "is_reference": bool(row.get("is_reference", False)),
                }
            )

    model_data: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    for _, row in summary.iterrows():
        trial = _clean(row.get("trial"), "")
        if not trial:
            continue
        races: list[dict[str, object]] = []
        for race_id, meta in race_meta.items():
            bets = bets_by_model_race.get((trial, race_id), [])
            decision = decision_by_race.get(race_id, {})
            races.append(
                {
                    **meta,
                    **decision,
                    "bets": bets,
                    "buy_count": len(bets),
                    "stake": float(sum(float(bet.get("stake", 0.0) or 0.0) for bet in bets)),
                    "horse_no_available": True,
                    "empty_reason": "old diagnosis CSVには該当レースの買い目がありません" if not bets else "",
                }
            )
        model_data.append(
            {
                "trial_id": row.get("trial_id", trial),
                "trial_label": trial,
                "class": _clean(row.get("class"), ""),
                "purchase_rate": row.get("purchase_rate", np.nan),
                "train_roi_2025": np.nan,
                "forward_roi_2026": row.get("forward_roi_2026", np.nan),
                "combined_roi_2025_2026": np.nan,
                "stake_dependency_label": _clean(row.get("stake_dependency_label"), ""),
                "operational_class": _clean(row.get("operational_class"), ""),
                "recommendation": "",
                "recipe_name": _clean(row.get("recipe_name"), ""),
                "races": races,
            }
        )
        summary_rows.append({col: row.get(col, "") for col in summary.columns})
    return model_data, summary_rows


def _old_diagnosis_ticket_payload(plans: list[dict[str, object]]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for plan in plans:
        for set_key, group_label in [
            ("ticket_sets", "本線"),
            ("scenario_sets", "シナリオ押さえ"),
            ("hedge_sets", "広めの抑え"),
            ("score_suppress_sets", "スコア抑え"),
        ]:
            for ticket_set in plan.get(set_key, []) or []:
                tickets = ticket_set.get("tickets", []) or []
                horse_numbers = ticket_set.get("horse_numbers", []) or []
                for idx, ticket in enumerate(tickets):
                    rows.append(
                        {
                            "race_id": plan.get("race_id", ""),
                            "race_label": plan.get("race_label", ""),
                            "set_key": set_key,
                            "group_label": group_label,
                            "bet_type": ticket_set.get("bet_type", ""),
                            "title": ticket_set.get("title", ""),
                            "ticket": ticket,
                            "horse_numbers": horse_numbers[idx] if idx < len(horse_numbers) else ticket,
                            "confidence_score": ticket_set.get("confidence_score", ""),
                            "rationale": ticket_set.get("rationale", ""),
                        }
                    )
    return pd.DataFrame(rows)


def _write_payload_debug_artifacts(
    *,
    summary_view: pd.DataFrame,
    plans: list[dict[str, object]],
    model_data: list[dict[str, object]],
    old_model_v2: dict[str, object],
    consensus_tables: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    debug_dir = ROOT / "outputs" / "weekend" / "view_debug"
    debug_dir.mkdir(parents=True, exist_ok=True)
    old_diag_tickets = _old_diagnosis_ticket_payload(plans)
    old_model_details = pd.DataFrame(old_model_v2.get("bet_details", []))
    race_df, horse_df, ticket_df = consensus_tables

    summary_view.to_csv(debug_dir / "payload_summary_rows.csv", index=False, encoding="utf-8-sig")
    old_diag_tickets.to_csv(debug_dir / "payload_old_diagnosis_tickets.csv", index=False, encoding="utf-8-sig")
    old_model_details.to_csv(debug_dir / "payload_old_model_v2_bet_details.csv", index=False, encoding="utf-8-sig")
    (debug_dir / "payload_bet_plans.json").write_text(json.dumps(plans, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")

    group_counts = old_diag_tickets.get("group_label", pd.Series(dtype=object)).value_counts(dropna=False).to_dict()
    stem = ""
    if "race_date" in summary_view.columns and not summary_view.empty:
        dates = pd.to_datetime(summary_view["race_date"], errors="coerce").dropna()
        if not dates.empty:
            stem = f"{dates.min().strftime('%Y-%m-%d')}_{dates.max().strftime('%Y-%m-%d')}"
    classic_race_count = classic_horse_count = classic_ticket_count = 0
    longshot_normalization = "clipped_sum"
    if stem:
        meta_path = ROOT / "outputs" / "weekend" / f"classic_payload_metadata_{stem}.json"
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                longshot_normalization = str(meta.get("longshot_normalization") or longshot_normalization)
            except Exception:
                longshot_normalization = "clipped_sum"
        for path, key in [
            (ROOT / "outputs" / "weekend" / f"classic_consensus_race_{stem}.csv", "race"),
            (ROOT / "outputs" / "weekend" / f"classic_consensus_horse_support_{stem}.csv", "horse"),
            (ROOT / "outputs" / "weekend" / f"classic_consensus_ticket_overlap_{stem}.csv", "ticket"),
        ]:
            if not path.exists():
                continue
            try:
                row_count = int(len(pd.read_csv(path, dtype=str, encoding="utf-8-sig")))
            except Exception:
                row_count = 0
            if key == "race":
                classic_race_count = row_count
            elif key == "horse":
                classic_horse_count = row_count
            else:
                classic_ticket_count = row_count
    fluid_bet_count = 0
    for model in model_data:
        label = str(model.get("trial_label", "") or model.get("trial_id", "")).lower()
        if "fluid" not in label:
            continue
        fluid_bet_count += sum(len(race.get("bets", []) or []) for race in model.get("races", []) or [])
    shapes = {
        "summaryRows": int(len(summary_view)),
        "plans": int(len(plans)),
        "old_diagnosis_tickets": int(len(old_diag_tickets)),
        "oldModelV2BetDetails": int(len(old_model_details)),
        "modelData": int(len(model_data)),
        "consensus_race": int(len(race_df)),
        "consensus_horse": int(len(horse_df)),
        "consensus_ticket": int(len(ticket_df)),
        "classic_consensus_race_count": int(classic_race_count),
        "classic_consensus_horse_count": int(classic_horse_count),
        "classic_consensus_ticket_count": int(classic_ticket_count),
        "longshot_normalization": longshot_normalization,
        "v2_diagnostic_consensus_race_count": int(len(race_df)),
        "old_model_v2_bet_detail_count": int(len(old_model_details)),
        "fluid_bet_detail_count": int(fluid_bet_count),
        "シナリオ押さえ": int(group_counts.get("シナリオ押さえ", 0)),
        "広めの抑え": int(group_counts.get("広めの抑え", 0)),
        "スコア抑え": int(group_counts.get("スコア抑え", 0)),
    }
    (debug_dir / "payload_shapes.json").write_text(json.dumps(shapes, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _table_html(df: pd.DataFrame, *, title: str, subtitle: str = "", digits: int = 3) -> str:
    if df.empty:
        subtitle_html = f"<p class='muted'>{html.escape(subtitle or 'データがありません。')}</p>" if subtitle else "<p class='muted'>データがありません。</p>"
        return f"<div class='panel'><h2>{html.escape(title)}</h2>{subtitle_html}</div>"
    subtitle_html = f"<p class='muted'>{html.escape(subtitle)}</p>" if subtitle else ""
    display = df.replace({np.nan: ""})
    return (
        f"<div class='panel'><h2>{html.escape(title)}</h2>"
        f"{subtitle_html}"
        f"<div class='table-wrap'>{display.to_html(index=False, escape=True, classes='table dashboard-table', border=0, float_format=lambda x: _fmt(x, digits))}</div>"
        f"</div>"
    )


def _fast_manifest_details_html(manifest: dict[str, object]) -> str:
    if not manifest:
        return ""
    csv_rows: list[dict[str, object]] = []
    for item in manifest.get("used_csvs", []):
        if not isinstance(item, dict):
            continue
        warnings = item.get("warnings", [])
        csv_rows.append(
            {
                "path": item.get("path", ""),
                "modified_time": item.get("modified_time", ""),
                "row_count": item.get("row_count", ""),
                "race_id_range": f"{item.get('race_id_min', '')}..{item.get('race_id_max', '')}",
                "date_range": f"{item.get('date_min', '')}..{item.get('date_max', '')}",
                "warnings": " / ".join(warnings) if isinstance(warnings, list) else warnings,
            }
        )
    meta = pd.DataFrame(
        [
            {"item": "run_at", "value": manifest.get("run_at", "")},
            {"item": "rebuild", "value": manifest.get("rebuild", "")},
            {"item": "target_race_count", "value": manifest.get("target_race_count", "")},
            {"item": "target_horse_count", "value": manifest.get("target_horse_count", "")},
            {"item": "sanity_check_result", "value": manifest.get("sanity_check_result", "")},
        ]
    )
    csv_table = pd.DataFrame(csv_rows)
    csv_html = (
        csv_table.to_html(index=False, escape=True, classes="table dashboard-table", border=0)
        if not csv_table.empty
        else '<p class="muted">CSV manifest がありません。</p>'
    )
    return f"""
    <details class="notice-panel execution-info">
      <summary>fast実行情報 / 使用CSV</summary>
      <p class="muted">この情報は古いCSV混入防止用です。予想確認の導線を邪魔しないよう下部に折りたたんでいます。</p>
      <div class="table-wrap">{meta.to_html(index=False, escape=True, classes='table dashboard-table', border=0)}</div>
      <div class="table-wrap">{csv_html}</div>
    </details>
    """


def _quality_context_from_attrs(attrs: dict[str, object]) -> dict[str, object]:
    manifest = attrs.get("fast_manifest", {})
    if not isinstance(manifest, dict):
        manifest = {}
    quality_level = str(manifest.get("quality_level", "") or "").strip()
    summary = manifest.get("quality_summary", {})
    warnings = manifest.get("quality_warnings", [])
    return {
        "quality_level": quality_level,
        "quality_summary": summary if isinstance(summary, dict) else {},
        "quality_warnings": warnings if isinstance(warnings, list) else [],
    }


def _quality_display_title(title: str, quality: dict[str, object]) -> str:
    level = str(quality.get("quality_level", "") or "").strip()
    if not level or level == "full":
        return title
    suffix = f"[{level}]"
    return title if title.endswith(suffix) else f"{title} {suffix}"


def _coverage_text(value: object) -> str:
    if not isinstance(value, dict):
        return "-"
    return f"{value.get('available', 0)}/{value.get('total', 0)}"


def _quality_warning_html(quality: dict[str, object]) -> str:
    level = str(quality.get("quality_level", "") or "").strip()
    if not level or level == "full":
        return ""
    summary = quality.get("quality_summary", {})
    if not isinstance(summary, dict):
        summary = {}
    warnings = [str(w) for w in quality.get("quality_warnings", []) if str(w).strip()]
    rows = [
        ("source", summary.get("source", "")),
        ("market_source", summary.get("market_source", "")),
        ("odds coverage", _coverage_text(summary.get("odds_coverage"))),
        ("popularity coverage", _coverage_text(summary.get("popularity_coverage"))),
        ("historical market", summary.get("historical_market", "")),
        ("estimated market", summary.get("estimated_market", "")),
        ("combined_score missing", summary.get("combined_score_missing", "")),
        ("strength_score missing", summary.get("strength_score_missing", "")),
    ]
    rows_html = "".join(
        f"<li><strong>{html.escape(str(key))}:</strong> {html.escape(str(value))}</li>"
        for key, value in rows
        if str(value) != ""
    )
    reference_note = ""
    if level == "reconstructed":
        reference_note = """
        <p>
          reconstructed quality のため、穴期待型、market_gap_score、odds/popularity由来のvalue判断、
          longshot_intrusion、buy_decision は参考扱いです。正規weekend入力とJV-Link O1市場データが揃うまでは full quality として扱わないでください。
        </p>
        """
    elif level == "full_historical":
        reference_note = """
        <p>
          historical_results の odds/popularity は結果確定後にDBへ保存された最終人気・最終オッズです。
          未来週末の事前予想で使うJV-Link RTODDS/O1とは時点が異なるため、過去日検証ビューとして扱ってください。
        </p>
        """
    warnings_html = ""
    if warnings:
        warnings_html = "<ul>" + "".join(f"<li>{html.escape(w)}</li>" for w in warnings) + "</ul>"
    return f"""
    <div id="quality-warning" class="notice-panel warning-panel">
      <strong>Quality warning: {html.escape(level)}</strong>
      <ul>{rows_html}</ul>
      {reference_note}
      {warnings_html}
    </div>
    """


def _consensus_table_html(
    df: pd.DataFrame,
    *,
    title: str,
    subtitle: str = "",
    digits: int = 3,
    limit: int | None = 40,
    open_detail: bool = False,
) -> str:
    if df.empty:
        subtitle_html = f"<p class='muted'>{html.escape(subtitle or 'データがありません。')}</p>"
        return f"<details class='consensus-detail'{' open' if open_detail else ''}><summary>{html.escape(title)}</summary>{subtitle_html}</details>"

    display = df.copy()
    row_count = len(display)
    if limit is not None and row_count > limit:
        display = display.head(limit).copy()
        note = f"{row_count}行中、上位{limit}行を表示"
    else:
        note = f"{row_count}行"
    subtitle_bits = [bit for bit in [subtitle, note] if bit]
    subtitle_html = f"<p class='muted'>{html.escape(' / '.join(subtitle_bits))}</p>" if subtitle_bits else ""
    display = display.replace({np.nan: ""})
    table_html = display.to_html(index=False, escape=True, classes="table dashboard-table consensus-table", border=0, float_format=lambda x: _fmt(x, digits))
    return (
        f"<details class='consensus-detail'{' open' if open_detail else ''}>"
        f"<summary>{html.escape(title)}</summary>"
        f"{subtitle_html}"
        f"<div class='table-wrap'>{table_html}</div>"
        f"</details>"
    )


def _split_horse_label(value: object) -> tuple[str, str]:
    text = _clean(value, "")
    if ":" in text:
        no, name = text.split(":", 1)
        return _normalize_horse_no(no), name.strip()
    return _normalize_horse_no(text), ""


def _build_current_consensus_tables(df: pd.DataFrame, model_data: list[dict[str, object]]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if df.empty or not model_data:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    race_meta: dict[str, dict[str, str]] = {}
    horse_meta: dict[tuple[str, str], dict[str, object]] = {}
    for race_id, race_sub in df.groupby("target_race_id", sort=False):
        race_row = race_sub.iloc[0]
        race_meta[str(race_id)] = {
            "race_date": pd.to_datetime(race_row.get("race_date"), errors="coerce").strftime("%Y-%m-%d")
            if pd.notna(pd.to_datetime(race_row.get("race_date"), errors="coerce"))
            else "",
            "race": _clean(race_row.get("race_label"), str(race_id)),
            "race_name": _clean(race_row.get("race_name"), _clean(race_row.get("race"), "")),
        }
        for _, horse_row in race_sub.iterrows():
            horse_no = _normalize_horse_no(horse_row.get("horse_no"))
            horse_meta[(str(race_id), horse_no)] = {
                "horse_name": _clean(horse_row.get("horse_name"), ""),
                "multidim_rank": horse_row.get("multidim_rank"),
                "combined_rank": horse_row.get("combined_rank_in_race"),
                "combined_score": horse_row.get("combined_score"),
                "top3_prob": horse_row.get("model_top3_prob"),
                "recommendation": _clean(horse_row.get("recommendation_type"), ""),
            }

    race_rows: dict[str, dict[str, object]] = {}
    horse_rows: dict[tuple[str, str], dict[str, object]] = {}
    ticket_rows: dict[tuple[str, str, str], dict[str, object]] = {}

    for model in model_data:
        trial_label = _clean(model.get("trial_label"), "")
        forward_roi = model.get("forward_roi_2026")
        is_csv_display_model = _clean(model.get("operational_class"), "") == "csv_display_only"
        for race in model.get("races", []):
            race_id = str(race.get("race_id", ""))
            if not race_id:
                continue
            bets = list(race.get("bets", []))
            if not is_csv_display_model and _clean(race.get("buy_decision"), "") != "買い":
                bets = []
            race_row = race_rows.setdefault(
                race_id,
                {
                    "race_date": race_meta.get(race_id, {}).get("race_date", ""),
                    "race": race_meta.get(race_id, {}).get("race", _clean(race.get("race_label"), race_id)),
                    "buy_models": 0,
                    "model_bet_count": 0,
                    "stake": 0.0,
                    "supported_trials": [],
                    "forward_roi_sum": 0.0,
                    "forward_roi_count": 0,
                },
            )
            if bets:
                race_row["buy_models"] = int(race_row["buy_models"]) + 1
                race_row["model_bet_count"] = int(race_row["model_bet_count"]) + len(bets)
                race_row["stake"] = float(race_row["stake"]) + float(sum(float(b.get("stake", 0.0)) for b in bets))
                race_row["supported_trials"].append(trial_label)
                try:
                    if pd.notna(forward_roi):
                        race_row["forward_roi_sum"] = float(race_row["forward_roi_sum"]) + float(forward_roi)
                        race_row["forward_roi_count"] = int(race_row["forward_roi_count"]) + 1
                except Exception:
                    pass
            else:
                continue

            for role, horses in [("軸", race.get("focus_horses", [])), ("穴", race.get("hole_horses", []))]:
                for horse in horses:
                    horse_no, horse_name = _split_horse_label(horse)
                    key = (race_id, horse_no or horse_name)
                    meta = horse_meta.get((race_id, horse_no), {})
                    row = horse_rows.setdefault(
                        key,
                        {
                            "race_date": race_meta.get(race_id, {}).get("race_date", ""),
                            "race": race_meta.get(race_id, {}).get("race", race_id),
                            "horse_no": horse_no,
                            "horse_name": horse_name or meta.get("horse_name", ""),
                            "support_models": 0,
                            "axis_support": 0,
                            "hole_support": 0,
                            "supported_trials": [],
                            "multidim_rank": meta.get("multidim_rank"),
                            "combined_rank": meta.get("combined_rank"),
                            "combined_score": meta.get("combined_score"),
                            "top3_prob": meta.get("top3_prob"),
                            "recommendation": meta.get("recommendation", ""),
                        },
                    )
                    if trial_label not in row["supported_trials"]:
                        row["support_models"] = int(row["support_models"]) + 1
                        row["supported_trials"].append(trial_label)
                    if role == "軸":
                        row["axis_support"] = int(row["axis_support"]) + 1
                    else:
                        row["hole_support"] = int(row["hole_support"]) + 1

            for bet in bets:
                bet_type = _clean(bet.get("bet_type"), "")
                ticket_key = _normalize_ticket_key(bet.get("horse_numbers") or bet.get("ticket"))
                if not bet_type or not ticket_key:
                    continue
                if not re.search(r"\d", ticket_key):
                    continue
                key = (race_id, bet_type, ticket_key)
                row = ticket_rows.setdefault(
                    key,
                    {
                        "race_date": race_meta.get(race_id, {}).get("race_date", ""),
                        "race": race_meta.get(race_id, {}).get("race", race_id),
                        "bet_type": bet_type,
                        "ticket": _normalize_ticket_key(bet.get("ticket")) or ticket_key,
                        "horse_numbers": ticket_key,
                        "consensus_models": 0,
                        "stake": 0.0,
                        "avg_confidence": 0.0,
                        "supported_trials": [],
                    },
                )
                if trial_label not in row["supported_trials"]:
                    row["consensus_models"] = int(row["consensus_models"]) + 1
                    row["stake"] = float(row["stake"]) + float(bet.get("stake", 0.0))
                    confidence = pd.to_numeric(pd.Series([bet.get("confidence_score", 0.0)]), errors="coerce").fillna(0.0).iloc[0]
                    row["avg_confidence"] = float(row["avg_confidence"]) + float(confidence)
                    row["supported_trials"].append(trial_label)

    race_out = []
    for race_id, row in race_rows.items():
        buy_models = int(row["buy_models"])
        avg_roi = float(row["forward_roi_sum"]) / int(row["forward_roi_count"]) if int(row["forward_roi_count"]) else np.nan
        race_horses = [
            h
            for key, h in horse_rows.items()
            if key[0] == race_id
        ]
        race_tickets = [
            t
            for key, t in ticket_rows.items()
            if key[0] == race_id and int(t["consensus_models"]) >= 2
        ]
        max_horse_support = max((int(h["support_models"]) for h in race_horses), default=0)
        max_ticket_support = max((int(t["consensus_models"]) for t in race_tickets), default=0)
        overlap_ticket_count = len(race_tickets)
        if max_ticket_support >= 3 and max_horse_support >= 4:
            decision = "本線候補"
        elif max_ticket_support >= 2 and max_horse_support >= 4:
            decision = "買い優先"
        elif max_ticket_support >= 2 or max_horse_support >= 3:
            decision = "条件付き買い"
        elif buy_models >= 2:
            decision = "薄く拾う"
        else:
            decision = "見送り寄り"
        top_horses = sorted(race_horses, key=lambda h: (int(h["support_models"]), int(h["axis_support"])), reverse=True)[:3]
        race_out.append(
            {
                "日付": row["race_date"],
                "レース": row["race"],
                "判断": decision,
                "買うモデル数": buy_models,
                "最大馬支持": max_horse_support,
                "重複買い目数": overlap_ticket_count,
                "最大買い目支持": max_ticket_support,
                "モデル買い目数": row["model_bet_count"],
                "想定stake": row["stake"],
                "支持trial": ", ".join(row["supported_trials"]),
                "支持馬上位": " / ".join(f"{h['horse_no']}:{h['horse_name']}({h['support_models']})" for h in top_horses),
                "対応モデルROI平均": avg_roi,
            }
        )

    horse_out = []
    for row in horse_rows.values():
        if int(row["support_models"]) < 2:
            continue
        horse_out.append(
            {
                "日付": row["race_date"],
                "レース": row["race"],
                "馬番": row["horse_no"],
                "馬名": row["horse_name"],
                "支持モデル数": row["support_models"],
                "軸支持": row["axis_support"],
                "穴支持": row["hole_support"],
                "総合順位": row["multidim_rank"],
                "合成順位": row["combined_rank"],
                "合成スコア": row["combined_score"],
                "3着内率": row["top3_prob"],
                "評価": row["recommendation"],
                "支持trial": ", ".join(row["supported_trials"]),
            }
        )

    ticket_out = []
    for row in ticket_rows.values():
        if int(row["consensus_models"]) < 2:
            continue
        count = int(row["consensus_models"])
        ticket_out.append(
            {
                "日付": row["race_date"],
                "レース": row["race"],
                "券種": row["bet_type"],
                "買い目": row["ticket"],
                "馬番": row["horse_numbers"],
                "支持モデル数": count,
                "合計stake": row["stake"],
                "平均自信度": float(row["avg_confidence"]) / count if count else np.nan,
                "支持trial": ", ".join(row["supported_trials"]),
            }
        )

    race_df = pd.DataFrame(race_out)
    horse_df = pd.DataFrame(horse_out)
    ticket_df = pd.DataFrame(ticket_out)
    if not race_df.empty:
        race_df = race_df.sort_values(["買うモデル数", "日付", "レース"], ascending=[False, True, True]).reset_index(drop=True)
    if not horse_df.empty:
        horse_df = horse_df.sort_values(["支持モデル数", "軸支持", "日付", "レース"], ascending=[False, False, True, True]).reset_index(drop=True)
    if not ticket_df.empty:
        ticket_df = ticket_df.sort_values(["支持モデル数", "平均自信度", "日付", "レース"], ascending=[False, False, True, True]).reset_index(drop=True)
    return race_df, horse_df, ticket_df


def _current_consensus_html(df: pd.DataFrame, model_data: list[dict[str, object]]) -> str:
    race_df, horse_df, ticket_df = _build_current_consensus_tables(df, model_data)
    if race_df.empty:
        return """
	  <div class='panel'>
	    <h2>今月末の複合モデル予測</h2>
	    <p class='muted'>総合買い支持は0件です。</p>
	    <div class='notice-panel'>
	    過去評価では consensus_core_only が高ROIでしたが、今週末の現行診断では本線買い条件未達のため総合買い支持には数えていません。
	    モデル別タブの参考本線は構造確認用です。今週末の実運用判断では「旧モデル+V2減額」タブを優先確認してください。
	  </div>
	</div>
	"""

    main_count = int((race_df["判断"] == "本線候補").sum())
    strong_count = int((race_df["判断"] == "買い優先").sum())
    conditional_count = int((race_df["判断"] == "条件付き買い").sum())
    ticket_count = len(ticket_df)
    horse_count = len(horse_df)
    return f"""
  <div class="panel current-consensus">
	    <h2>今月末の複合モデル予測</h2>
	    <div class="notice-panel">
	      過去評価では consensus_core_only が高ROIでしたが、今週末の現行診断では本線買い条件未達のレースを総合買い支持には数えていません。
	      モデル別タブの参考本線は構造確認用で、旧モデル+V2減額評価は別タブに分けています。今週末の実運用判断では「旧モデル+V2減額」タブを優先確認してください。
	    </div>
    <div class="summary-bar consensus-summary">
      <div class="card"><div class="label">本線候補</div><div class="value">{main_count}</div></div>
      <div class="card"><div class="label">買い優先</div><div class="value">{strong_count}</div></div>
      <div class="card"><div class="label">条件付き買い</div><div class="value">{conditional_count}</div></div>
      <div class="card"><div class="label">複数モデル支持馬</div><div class="value">{horse_count}</div></div>
      <div class="card"><div class="label">重複買い目</div><div class="value">{ticket_count}</div></div>
    </div>
    <div class="consensus-details-grid">
      {_consensus_table_html(race_df, title="レース別判断", subtitle="5モデルの買い支持をレース単位で集計", open_detail=True, limit=None)}
      {_consensus_table_html(horse_df, title="複数モデル支持馬", subtitle="2モデル以上が軸または穴で拾った馬", open_detail=True, limit=80)}
      {_consensus_table_html(ticket_df, title="重複買い目", subtitle="2モデル以上が同じ馬番構成を買う候補", open_detail=True, limit=80)}
    </div>
  </div>
"""


def _consensus_view_html(df: pd.DataFrame, model_data: list[dict[str, object]]) -> str:
    consensus_dir = ROOT / "reports" / "consensus_betting"
    race_csv = consensus_dir / "consensus_race_level_2025_2026.csv"
    horse_csv = consensus_dir / "consensus_horse_level_2025_2026.csv"
    bet_csv = consensus_dir / "consensus_bet_level_2025_2026.csv"
    sim_csv = consensus_dir / "consensus_stake_simulation_2025_2026.csv"
    overlap_csv = consensus_dir / "trial_overlap_matrix_2025_2026.csv"
    if not all(path.exists() for path in [race_csv, horse_csv, bet_csv, sim_csv, overlap_csv]):
        return """
    <div id="consensusView" class="view">
      <div class="notice-panel">
        複合判断のバックテスト成果物が見つかりません。`reports/consensus_betting` を再生成してください。
      </div>
    </div>
    """

    race_df = _read_csv_or_empty(race_csv)
    horse_df = _read_csv_or_empty(horse_csv)
    bet_df = _read_csv_or_empty(bet_csv)
    sim_df = _read_csv_or_empty(sim_csv)
    overlap_df = _read_csv_or_empty(overlap_csv)

    if race_df.empty or horse_df.empty or bet_df.empty or sim_df.empty or overlap_df.empty:
        return """
    <div id="consensusView" class="view">
      <div class="notice-panel">
        複合判断の成果物はあるものの、必要な CSV の一部が空です。`reports/consensus_betting` を再生成してください。
      </div>
    </div>
    """

    flat_train = sim_df[(sim_df["period"] == "train") & (sim_df["strategy_name"] == "flat")]
    flat_test = sim_df[(sim_df["period"] == "test") & (sim_df["strategy_name"] == "flat")]
    core_train = sim_df[(sim_df["period"] == "train") & (sim_df["strategy_name"] == "consensus_core_only")]
    core_test = sim_df[(sim_df["period"] == "test") & (sim_df["strategy_name"] == "consensus_core_only")]
    if flat_train.empty or flat_test.empty or core_train.empty or core_test.empty:
        return """
    <div id="consensusView" class="view">
      <div class="notice-panel">
        stake simulation の必要行が不足しています。`reports/consensus_betting/consensus_stake_simulation_2025_2026.csv` を確認してください。
      </div>
    </div>
    """

    train_race = race_df[race_df["period"] == "train"].copy()
    test_race = race_df[race_df["period"] == "test"].copy()
    train_horse = horse_df[horse_df["period"] == "train"].copy()
    test_horse = horse_df[horse_df["period"] == "test"].copy()
    train_bet = bet_df[bet_df["period"] == "train"].copy()
    test_bet = bet_df[bet_df["period"] == "test"].copy()

    race_cols = ["period", "race_label", "race_type", "consensus_count", "buy_count", "bet_count", "consensus_rate", "hit_rate", "total_stake", "total_return", "total_profit", "field_size", "race_confidence_score", "race_skip"]
    horse_cols = ["period", "race_label", "race_type", "horse_consensus_count", "consensus_rate", "horse_no", "horse_name", "horse_role", "horse_show_hit", "show_hit", "place_proxy_hit", "avg_popularity", "is_longshot", "is_low_pop_but_consensus", "proxy_place_roi"]
    bet_cols = ["period", "race_label", "race_type", "bet_type", "combination", "bet_consensus_count", "bet_consensus_rate", "supported_trials", "supported_trial_types", "stake_base", "payout", "profit", "hit", "proxy_odds"]
    sim_cols = ["period", "strategy_name", "total_bets", "total_stake", "total_return", "total_profit", "total_roi", "hit_rate", "monthly_win_rate", "worst_month_profit", "worst_month_roi", "std_month_roi", "max_drawdown_like"]
    overlap_cols = ["trial_a", "trial_b", "trial_a_type", "trial_b_type", "same_stake_mode", "same_main_bet_types", "race_buy_overlap_count", "race_buy_jaccard", "horse_support_overlap_count", "horse_support_jaccard", "bet_combination_overlap_count", "bet_combination_jaccard"]

    conclusion_items = [
        f"train の ROI は flat { _fmt(flat_train.iloc[0]['total_roi'], 3) } から consensus_core_only { _fmt(core_train.iloc[0]['total_roi'], 3) } に上がっています。",
        f"test の ROI も flat { _fmt(flat_test.iloc[0]['total_roi'], 3) } から consensus_core_only { _fmt(core_test.iloc[0]['total_roi'], 3) } に上がっています。",
        "ただし worst month は悪化するので、主戦略は consensus_core_only、 stake は 100円 起点が妥当です。",
        "5つの trial はかなり重複しているため、完全な独立戦略ではなく consensus の再配分として扱うのが安全です。",
    ]

    trial_rows = [
        {"trial": "trial_082", "trial_type": "selective_high_roi_flat_candidate", "stake_mode": "flat", "main_bet_types": "3連複", "recommendation": "strong_candidate_selective_flat"},
        {"trial": "trial_063", "trial_type": "broad_stable_flat_candidate", "stake_mode": "flat", "main_bet_types": "ワイド,3連複", "recommendation": "strong_candidate_broad_flat"},
        {"trial": "trial_041", "trial_type": "high_profit_candidate", "stake_mode": "cautious", "main_bet_types": "ワイド,3連複", "recommendation": "high_profit_candidate_check_flat"},
        {"trial": "trial_011", "trial_type": "high_stability_stake_dependent_candidate", "stake_mode": "confidence_weighted", "main_bet_types": "馬連,ワイド", "recommendation": "high_stability_candidate_check_stake_dependency"},
        {"trial": "trial_089", "trial_type": "broad_high_profit_candidate", "stake_mode": "cautious", "main_bet_types": "単勝,3連複", "recommendation": "broad_high_profit_candidate"},
    ]
    trial_table = pd.DataFrame(trial_rows)

    race_train_table = train_race[[c for c in race_cols if c in train_race.columns]].sort_values(["consensus_count", "hit_rate"], ascending=[False, False]).reset_index(drop=True)
    race_test_table = test_race[[c for c in race_cols if c in test_race.columns]].sort_values(["consensus_count", "hit_rate"], ascending=[False, False]).reset_index(drop=True)
    horse_train_table = train_horse[[c for c in horse_cols if c in train_horse.columns]].sort_values(["horse_consensus_count", "consensus_rate"], ascending=[False, False]).reset_index(drop=True)
    horse_test_table = test_horse[[c for c in horse_cols if c in test_horse.columns]].sort_values(["horse_consensus_count", "consensus_rate"], ascending=[False, False]).reset_index(drop=True)
    bet_train_table = train_bet[[c for c in bet_cols if c in train_bet.columns]].sort_values(["bet_consensus_count", "bet_consensus_rate"], ascending=[False, False]).reset_index(drop=True)
    bet_test_table = test_bet[[c for c in bet_cols if c in test_bet.columns]].sort_values(["bet_consensus_count", "bet_consensus_rate"], ascending=[False, False]).reset_index(drop=True)
    sim_table = sim_df[[c for c in sim_cols if c in sim_df.columns]].copy()
    overlap_table = overlap_df[overlap_cols].copy()
    roi_rows = []
    for period, period_label in [("train", "2025 train"), ("test", "2026 forward")]:
        flat = sim_df[(sim_df["period"] == period) & (sim_df["strategy_name"] == "flat")]
        core = sim_df[(sim_df["period"] == period) & (sim_df["strategy_name"] == "consensus_core_only")]
        if flat.empty or core.empty:
            continue
        flat_row = flat.iloc[0]
        core_row = core.iloc[0]
        roi_rows.append(
            {
                "period": period_label,
                "flat_roi": flat_row.get("total_roi"),
                "core_roi": core_row.get("total_roi"),
                "roi_delta": float(core_row.get("total_roi", 0)) - float(flat_row.get("total_roi", 0)),
                "core_bets": core_row.get("total_bets"),
                "core_profit": core_row.get("total_profit"),
                "core_hit_rate": core_row.get("hit_rate"),
                "core_worst_month_roi": core_row.get("worst_month_roi"),
            }
        )
    roi_table = pd.DataFrame(roi_rows)

    return f"""
<div id="consensusView" class="view">
  <div class="consensus-hero">
    <div>
      <div class="eyebrow">複合判断</div>
      <h2>運用判断</h2>
      <div class="consensus-decision">consensus_core_only / 100円起点</div>
    </div>
    <div class="summary-bar consensus-summary">
      <div class="card"><div class="label">対象 trial</div><div class="value">5</div></div>
      <div class="card"><div class="label">train ROI</div><div class="value">{_fmt(core_train.iloc[0]['total_roi'], 3)}</div></div>
      <div class="card"><div class="label">test ROI</div><div class="value">{_fmt(core_test.iloc[0]['total_roi'], 3)}</div></div>
      <div class="card"><div class="label">worst month</div><div class="value">{_fmt(core_test.iloc[0]['worst_month_roi'], 3)}</div></div>
    </div>
  </div>
  {_current_consensus_html(df, model_data)}
  <div class="consensus-layout">
    <div class="panel consensus-primary">
      <h2>要点</h2>
      <div class="decision-list">
        {"".join(f"<div class='decision-row'><span>{i}</span><p>{html.escape(item)}</p></div>" for i, item in enumerate(conclusion_items, start=1))}
      </div>
    </div>
    <div class="panel">
      <h2>ROI比較</h2>
      <div class="table-wrap">{roi_table.to_html(index=False, escape=True, classes='table dashboard-table consensus-table', border=0, float_format=lambda x: _fmt(x, 3))}</div>
    </div>
  </div>
  <div class="panel">
    <h2>対象 trial</h2>
    <div class="table-wrap">{trial_table.to_html(index=False, escape=True, classes='table dashboard-table consensus-table', border=0)}</div>
  </div>
  <div class="panel">
    <h2>検証詳細</h2>
    <div class="consensus-details-grid">
      {_consensus_table_html(sim_table, title="Stake simulation", subtitle="flat と consensus-weighted を比較", open_detail=True, limit=None)}
      {_consensus_table_html(race_test_table, title="Race consensus - test", subtitle="consensus_count 別の race 成績", open_detail=True, limit=30)}
      {_consensus_table_html(bet_test_table, title="Bet consensus - test", subtitle="bet_consensus_count 別の bet 成績", limit=30)}
      {_consensus_table_html(horse_test_table, title="Horse consensus - test", subtitle="horse_consensus_count 別の horse 成績", limit=30)}
      {_consensus_table_html(race_train_table, title="Race consensus - train", subtitle="consensus_count 別の race 成績", limit=30)}
      {_consensus_table_html(bet_train_table, title="Bet consensus - train", subtitle="bet_consensus_count 別の bet 成績", limit=30)}
      {_consensus_table_html(horse_train_table, title="Horse consensus - train", subtitle="horse_consensus_count 別の horse 成績", limit=30)}
      {_consensus_table_html(overlap_table, title="Trial overlap matrix", subtitle="trial 間の重複", limit=None)}
    </div>
  </div>
</div>
"""


def _win5_view_html() -> str:
    win5_dir = ROOT / "reports" / "win5" / "current"
    candidates = sorted(win5_dir.glob("weekend_win5_multidim_rank_*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    rank_csv = candidates[0] if candidates else win5_dir / "weekend_win5_multidim_rank.csv"
    combo_csv = ROOT / "reports" / "win5" / "current" / "win5_combinations.csv"
    if not rank_csv.exists() or not combo_csv.exists():
        return """
    <div id="win5View" class="view">
      <div class="notice-panel">
        WIN5 の成果物が見つかりません。`reports/win5/current` を再生成してください。
      </div>
    </div>
    """

    rank_df = _read_csv_or_empty(rank_csv)
    combo_df = _read_csv_or_empty(combo_csv)
    if rank_df.empty or combo_df.empty:
        return """
    <div id="win5View" class="view">
      <div class="notice-panel">
        WIN5 の成果物は存在しますが、必要な CSV の一部が空です。
      </div>
    </div>
    """

    rank_df["target_race_id"] = rank_df["target_race_id"].astype(str)
    rank_df["multidim_rank"] = pd.to_numeric(rank_df["multidim_rank"], errors="coerce")
    rank_df["multidim_score"] = pd.to_numeric(rank_df["multidim_score"], errors="coerce")
    rank_df["combined_rank_in_race"] = pd.to_numeric(rank_df["combined_rank_in_race"], errors="coerce")
    rank_df["general_rank_in_race"] = pd.to_numeric(rank_df["general_rank_in_race"], errors="coerce")
    rank_df["time_field_rank_in_race"] = pd.to_numeric(rank_df["time_field_rank_in_race"], errors="coerce")
    rank_df["model_top3_prob"] = pd.to_numeric(rank_df["model_top3_prob"], errors="coerce")
    rank_df["model_win_prob"] = pd.to_numeric(rank_df["model_win_prob"], errors="coerce")
    rank_df["data_reliability"] = pd.to_numeric(rank_df["data_reliability"], errors="coerce")
    rank_df["combined_score"] = pd.to_numeric(rank_df["combined_score"], errors="coerce")

    combo_df["combo_score"] = pd.to_numeric(combo_df["combo_score"], errors="coerce")
    combo_df["estimated_win_prob"] = pd.to_numeric(combo_df["estimated_win_prob"], errors="coerce")
    combo_df["estimated_cost_yen"] = pd.to_numeric(combo_df["estimated_cost_yen"], errors="coerce")
    combo_df["combo_rank"] = pd.to_numeric(combo_df["combo_rank"], errors="coerce")
    combo_df["budget_points"] = pd.to_numeric(combo_df["budget_points"], errors="coerce")

    race_sections: list[str] = []
    for race_id, sub in rank_df.groupby("target_race_id", sort=False):
        sub = sub.sort_values(["multidim_rank", "multidim_score"], ascending=[True, False]).copy()
        top = sub.iloc[0]
        counts = sub["recommendation_type"].fillna("").value_counts().to_dict()
        counts_text = " / ".join(
            f"{label}:{int(counts.get(label, 0))}"
            for label in ["軸候補", "相手候補", "指数以上に拾う候補", "高指数だが不安", "消し寄り"]
        )
        top_rows = sub.head(5)[[
            "multidim_rank",
            "horse_name",
            "recommendation_type",
            "combined_rank_in_race",
            "general_rank_in_race",
            "time_field_rank_in_race",
            "model_top3_prob",
            "model_win_prob",
            "data_reliability",
            "combined_score",
        ]].copy()
        detail_rows = sub[[
            "multidim_rank",
            "horse_name",
            "recommendation_type",
            "combined_rank_in_race",
            "general_rank_in_race",
            "time_field_rank_in_race",
            "model_top3_prob",
            "model_win_prob",
            "data_reliability",
            "combined_score",
            "multidim_reason",
        ]].copy()
        race_sections.append(
            f"""
            <article class='race-card'>
              <div class='race-card-header'>
                <div>
                  <div class='race-card-title'>{html.escape(str(top.get('race', race_id)))} / {html.escape(str(top.get('horse_name', '-')))}</div>
                  <div class='race-card-sub'>{html.escape(str(race_id))} / 頭数 {int(sub['horse_id'].nunique())}</div>
                </div>
                <div class='badge badge-mid'>{html.escape(str(top.get('recommendation_type', '')))}</div>
              </div>
              <div class='summary-bar compact'>
                <div class='card'><div class='label'>1位候補</div><div class='value'>{html.escape(str(top.get('horse_name', '-')))}</div></div>
                <div class='card'><div class='label'>1位スコア</div><div class='value'>{_fmt(top.get('multidim_score'), 3)}</div></div>
                <div class='card'><div class='label'>分類</div><div class='value'>{html.escape(str(top.get('recommendation_type', '')))}</div></div>
                <div class='card'><div class='label'>候補分布</div><div class='value'>{html.escape(counts_text or '-')}</div></div>
              </div>
              <div class='table-wrap'>
                {top_rows.to_html(index=False, escape=True, classes='table dashboard-table', border=0, float_format=lambda x: _fmt(x, 3))}
              </div>
              <details>
                <summary class='muted'>全候補を開く</summary>
                <div class='table-wrap'>
                  {detail_rows.to_html(index=False, escape=True, classes='table dashboard-table', border=0, float_format=lambda x: _fmt(x, 3))}
                </div>
              </details>
            </article>
            """
        )

    pattern_cards: list[str] = []
    pattern_summary_rows: list[dict[str, object]] = []
    for pattern_name in ["main", "medium", "broad"]:
        sub = combo_df[combo_df["pattern_name"].eq(pattern_name)].copy()
        if sub.empty:
            continue
        sub = sub.sort_values(["combo_score", "estimated_win_prob"], ascending=[False, False]).copy()
        top = sub.iloc[0]
        budget_raw = pd.to_numeric(top.get("budget_points"), errors="coerce")
        budget_points = int(0 if pd.isna(budget_raw) else budget_raw)
        pattern_summary_rows.append(
            {
                "pattern": pattern_name,
                "pattern_label": top.get("pattern_label", pattern_name),
                "budget_points": budget_points,
                "combo_count": int(len(sub)),
                "hit_count": int(sub["combo_hit"].sum()),
                "best_score": top.get("combo_score", np.nan),
                "best_win_prob": top.get("estimated_win_prob", np.nan),
            }
        )
        race_blocks = []
        for i in range(1, 6):
            race_blocks.append(
                f"""
                <div class='race-card' style='margin: 0;'>
                  <div class='race-card-header'>
                    <div>
                      <div class='race-card-title'>{html.escape(str(top.get(f'race{i}_label', f'Race{i}')))}</div>
                      <div class='race-card-sub'>{html.escape(str(top.get(f'race{i}_class', '')))}</div>
                    </div>
                    <div class='badge badge-low'>{html.escape(str(top.get(f'race{i}_horse_no', '-')))}</div>
                  </div>
                  <div class='muted'>{html.escape(str(top.get(f'race{i}_horse_name', '-')))}</div>
                  <div class='muted'>prob {_fmt(top.get(f'race{i}_prob'), 3)} / score rank {html.escape(str(top.get(f'race{i}_selection_rank', '')))}</div>
                </div>
                """
            )
        top_table = sub.head(15)[[
            "combo_rank",
            "pattern_label",
            "combo_ticket",
            "combo_classes",
            "actual_finish_positions",
            "combo_hit",
            "combo_score",
            "estimated_win_prob",
            "estimated_cost_yen",
        ]].copy()
        pattern_cards.append(
            f"""
            <article class='race-card'>
              <div class='race-card-header'>
                <div>
                  <div class='race-card-title'>{html.escape(str(top.get('pattern_label', pattern_name)))}</div>
                  <div class='race-card-sub'>予算 {budget_points}点 / 組数 {len(sub)}</div>
                </div>
                <div class='badge {'badge-high' if bool(sub['combo_hit'].any()) else 'badge-low'}'>{'的中' if bool(sub['combo_hit'].any()) else '未的中'}</div>
              </div>
              <div class='summary-bar compact'>
                <div class='card'><div class='label'>セット数</div><div class='value'>{len(sub)}</div></div>
                <div class='card'><div class='label'>的中票数</div><div class='value'>{int(sub['combo_hit'].sum())}</div></div>
                <div class='card'><div class='label'>代表 score</div><div class='value'>{_fmt(top.get('combo_score'), 3)}</div></div>
                <div class='card'><div class='label'>代表 win prob</div><div class='value'>{_fmt(top.get('estimated_win_prob'), 3)}</div></div>
              </div>
              <div class='summary-bar compact'>
                {''.join(f"<div class='card'><div class='label'>R{i}</div><div class='value'>{html.escape(str(top.get(f'race{i}_horse_no', '-')))}</div></div>" for i in range(1, 6))}
              </div>
              <div class='table-wrap'>
                {top_table.to_html(index=False, escape=True, classes='table dashboard-table', border=0, float_format=lambda x: _fmt(x, 3))}
              </div>
              <details>
                <summary class='muted'>このパターンの各レース候補を開く</summary>
                <div class='race-grid'>
                  {''.join(race_blocks)}
                </div>
              </details>
            </article>
            """
        )

    pattern_summary = pd.DataFrame(pattern_summary_rows)
    combo_table = combo_df.sort_values(["pattern_name", "combo_score", "estimated_win_prob"], ascending=[True, False, False]).head(30)[[
        "pattern_name",
        "pattern_label",
        "combo_rank",
        "budget_points",
        "combo_ticket",
        "combo_classes",
        "actual_finish_positions",
        "combo_hit",
        "combo_score",
        "estimated_win_prob",
        "estimated_cost_yen",
    ]].copy()

    return f"""
<div id="win5View" class="view">
  <div class="summary-bar">
    <div class="card"><div class="label">対象レース</div><div class="value">{rank_df['target_race_id'].nunique()}</div></div>
    <div class="card"><div class="label">候補馬</div><div class="value">{len(rank_df)}</div></div>
    <div class="card"><div class="label">組み合わせ</div><div class="value">{len(combo_df)}</div></div>
    <div class="card"><div class="label">main</div><div class="value">{int((combo_df['pattern_name'] == 'main').sum())}</div></div>
    <div class="card"><div class="label">medium</div><div class="value">{int((combo_df['pattern_name'] == 'medium').sum())}</div></div>
    <div class="card"><div class="label">broad</div><div class="value">{int((combo_df['pattern_name'] == 'broad').sum())}</div></div>
  </div>
  <div class="panel">
    <h2>週末 WIN5 の対象5レース</h2>
    <p class="muted">`{html.escape(rank_csv.name)}` を基に、各レースの候補群と支持分布をそのまま表示しています。</p>
    <div class="race-grid">
      {''.join(race_sections)}
    </div>
  </div>
  <div class="panel">
    <h2>パターン別の構成</h2>
    <p class="muted">各パターンの代表組み合わせと、5レースの馬番を一覧できます。</p>
    <div class="race-grid">
      {''.join(pattern_cards)}
    </div>
  </div>
  <div class="panel">
    <h2>WIN5 組み合わせ上位</h2>
    <p class="muted">組み合わせスコアの上位を 30 件まで表示しています。</p>
    <div class="table-wrap">
      {combo_table.to_html(index=False, escape=True, classes='table dashboard-table', border=0, float_format=lambda x: _fmt(x, 3))}
    </div>
  </div>
</div>
"""


def _old_model_v2_view_html(old_model_v2: dict[str, object]) -> str:
    if not old_model_v2 or not old_model_v2.get("available"):
        return """
<div id="oldModelV2View" class="view">
  <div class="notice-panel">旧モデル+V2減額の成果物が見つかりません。`outputs/backtest/old_model_v2_*` を確認してください。</div>
</div>
"""

    filter_rows = pd.DataFrame(old_model_v2.get("filter_results", []))
    split_rows = pd.DataFrame(old_model_v2.get("split_stats", []))
    hit_rows = pd.DataFrame(old_model_v2.get("hit_cases", []))
    bet_detail_rows = pd.DataFrame(old_model_v2.get("bet_details", []))
    weekend_filter_summary = pd.DataFrame(old_model_v2.get("weekend_filter_summary", []))
    bet_detail_source = html.escape(str(old_model_v2.get("bet_detail_source", "未設定")))

    display_filters = [
        "old_model_all",
        "old_model_reduce_if_weak_v2",
        "old_model_skip_if_v2_cut",
        "old_model_boost_if_v2_core",
        "old_model_only_if_v2_core_or_partner",
        "old_model_skip_chaos",
        "old_model_pure_rank_top5",
    ]
    label_map = {
        "old_model_all": "baseline",
        "old_model_reduce_if_weak_v2": "reduce_if_weak_v2",
        "old_model_skip_if_v2_cut": "skip_if_v2_cut",
        "old_model_boost_if_v2_core": "boost_if_v2_core",
        "old_model_only_if_v2_core_or_partner": "only_if_core_or_partner",
        "old_model_skip_chaos": "skip_chaos",
        "old_model_pure_rank_top5": "pure_rank_top5",
    }
    summary_table = pd.DataFrame()
    if not weekend_filter_summary.empty:
        summary_cols = [
            "filter",
            "bet_count",
            "race_count",
            "original_stake",
            "adjusted_stake",
            "reduced_count",
            "removed_count",
            "remain_count",
        ]
        summary_table = weekend_filter_summary[[c for c in summary_cols if c in weekend_filter_summary.columns]].copy()
    if not filter_rows.empty and "split" in filter_rows.columns and "year" in filter_rows.columns:
        overall = filter_rows[filter_rows["split"].isna() & filter_rows["year"].isna()].copy()
        overall = overall[overall["filter_rule"].isin(display_filters)].copy()
        if not overall.empty:
            overall["filter"] = overall["filter_rule"].map(label_map).fillna(overall["filter_rule"])
            summary_cols = [
                "filter",
                "bet_count",
                "hit_count",
                "hit_retention_rate",
                "total_stake",
                "stake_reduction_rate",
                "required_average_payout_to_break_even",
                "proxy_roi_avg_payout_15000",
                "proxy_roi_avg_payout_20000",
            ]
            summary_table = overall[[c for c in summary_cols if c in overall.columns]].copy()
            summary_table = summary_table.rename(columns={"total_stake": "stake"})
    if summary_table.empty and not bet_detail_rows.empty:
        detail = bet_detail_rows.copy()
        if "filter_name" not in detail.columns:
            detail["filter_name"] = "reduce_if_weak_v2"
        if "action_status" not in detail.columns:
            detail["action_status"] = detail.get("filter_status", "通常")
        detail["original_stake_num"] = pd.to_numeric(detail.get("original_stake", 0), errors="coerce").fillna(0.0)
        if "adjusted_stake" in detail.columns:
            adjusted_source = detail["adjusted_stake"]
        elif "final_recommended_stake" in detail.columns:
            adjusted_source = detail["final_recommended_stake"]
        elif "reduce_if_weak_v2_stake" in detail.columns:
            adjusted_source = detail["reduce_if_weak_v2_stake"]
        else:
            adjusted_source = detail["original_stake_num"]
        detail["adjusted_stake_num"] = pd.to_numeric(adjusted_source, errors="coerce").fillna(detail["original_stake_num"])
        status = detail["action_status"].fillna("").astype(str)
        detail["_is_reduced"] = status.eq("減額") | detail["adjusted_stake_num"].lt(detail["original_stake_num"])
        detail["_is_removed"] = status.isin(["除外", "除外候補"]) | detail["adjusted_stake_num"].eq(0)
        summary_table = (
            detail.groupby("filter_name", dropna=False)
            .agg(
                filter=("filter_name", "first"),
                bet_count=("filter_name", "size"),
                race_count=("race_id", "nunique"),
                original_stake=("original_stake_num", "sum"),
                adjusted_stake=("adjusted_stake_num", "sum"),
                reduced_count=("_is_reduced", "sum"),
                removed_count=("_is_removed", "sum"),
                remain_count=("_is_removed", lambda s: int((~s).sum())),
            )
            .reset_index(drop=True)
        )

    split_table = pd.DataFrame()
    if not split_rows.empty:
        split_table = split_rows.copy()
        if "filter" in split_table.columns:
            split_table = split_table[split_table["filter"].isin(label_map.values())].copy()
        split_cols = [
            "filter",
            "split",
            "race_count",
            "bet_count",
            "hit_count",
            "hit_rate",
            "total_stake",
            "stake_reduction_rate",
            "hit_retention_rate",
            "required_average_payout_to_break_even",
            "proxy_roi_avg_payout_15000",
            "proxy_roi_avg_payout_20000",
        ]
        split_table = split_table[[c for c in split_cols if c in split_table.columns]].copy()

    hit_summary = pd.DataFrame()
    if not hit_rows.empty:
        hit_summary = pd.DataFrame(
            [
                {"metric": "hit cases", "value": len(hit_rows)},
                {"metric": "label sets", "value": " / ".join(f"{k}:{v}" for k, v in hit_rows.get("hit_v2_label_set", pd.Series(dtype=str)).value_counts().to_dict().items())},
                {"metric": "race_action_type", "value": " / ".join(f"{k}:{v}" for k, v in hit_rows.get("race_action_type", pd.Series(dtype=str)).value_counts().to_dict().items())},
                {"metric": "reduced stake hits", "value": int((pd.to_numeric(hit_rows.get("adjusted_stake_reduce"), errors="coerce") == 50).sum()) if "adjusted_stake_reduce" in hit_rows.columns else 0},
                {"metric": "hits with V2 cut leg", "value": int(hit_rows.get("hit_has_cut", pd.Series(dtype=bool)).fillna(False).astype(bool).sum()) if "hit_has_cut" in hit_rows.columns else 0},
            ]
        )

    return f"""
<div id="oldModelV2View" class="view">
  <div class="panel old-model-v2-panel">
    <div class="race-card-header">
      <div>
        <div class="eyebrow">旧モデル+V2減額</div>
        <h2>reduce_if_weak_v2 を第一候補として表示</h2>
      </div>
      <span class="badge badge-high">暫定第一候補: reduce_if_weak_v2</span>
    </div>
    <p class="muted">
      これは実ROIではなくproxy評価です。モデル式、action layer 閾値、買いルールは変更していません。
      正式採用には H1/H6/HR 由来の三連複実払戻正規化が必要です。
    </p>
    <div class="table-wrap">{summary_table.to_html(index=False, escape=True, classes='table dashboard-table', border=0, float_format=lambda x: _fmt(x, 3)) if not summary_table.empty else '<p class="muted">今週末CSVのfilter summary がありません。</p>'}</div>
  </div>
  <div class="panel old-model-v2-detail-panel">
    <h2>個別レースの買い目明細</h2>
    <p class="muted">
      race別買い目明細です。old_model_v2 の bet-level 成果物を race / ticket 単位で表示します。まずレースを選び、下の明細で減額・除外・残しを確認します。これは表示用の受け渡しであり、モデル式・action layer 閾値・買いルールは変更していません。
      明細データソース: `{bet_detail_source}`。週末ビューには対象期間の race_id だけを埋め込みます。
    </p>
    <div class="summary-bar compact">
      <div class="card"><div class="label">明細行</div><div class="value" id="oldModelBetDetailCount">{len(bet_detail_rows)}</div></div>
      <div class="card"><div class="label">対象race</div><div class="value" id="oldModelRaceDetailCount">-</div></div>
      <div class="card"><div class="label">選択filter</div><div class="value" id="oldModelFilterValue">-</div></div>
      <div class="card"><div class="label">選択race</div><div class="value" id="oldModelRaceValue">-</div></div>
    </div>
    <div class="summary-bar compact">
      <div class="card"><div class="label">選択race 明細</div><div class="value" id="oldModelSelectedBetCount">-</div></div>
      <div class="card"><div class="label">original stake</div><div class="value" id="oldModelSelectedOriginalStake">-</div></div>
      <div class="card"><div class="label">adjusted stake</div><div class="value" id="oldModelSelectedAdjustedStake">-</div></div>
      <div class="card"><div class="label">減額 / 除外 / 残し</div><div class="value" id="oldModelSelectedStatusCounts">-</div></div>
    </div>
    <div class="controls">
      <label class="control"><span>filter</span><select id="oldModelFilterSelect"></select></label>
      <label class="control"><span>race</span><select id="oldModelRaceSelect"></select></label>
      <label class="control"><span>状態</span><select id="oldModelActionStatusSelect"><option value="ALL">全部</option><option value="通常">通常</option><option value="減額">減額</option><option value="除外">除外</option></select></label>
    </div>
    <h3>レース一覧</h3>
    <div class="table-wrap">
      <table class="table dashboard-table">
        <thead><tr><th>race</th><th>race_label</th><th>明細</th><th>original stake</th><th>adjusted stake</th><th>減額</th><th>除外</th><th>残し</th><th>race_action_type</th></tr></thead>
        <tbody id="oldModelRaceSummaryBody"></tbody>
      </table>
    </div>
    <h3>選択レースの買い目明細</h3>
    <div class="table-wrap">
      <table class="table dashboard-table old-model-v2-bet-detail">
        <thead><tr><th>race_id</th><th>race_label</th><th>filter_name</th><th>bet_type</th><th>ticket</th><th>horse_numbers</th><th>original_stake</th><th>adjusted_stake</th><th>action_status</th><th>reduce_reason</th><th>horse_action_labels</th><th>pure_rank_max</th><th>race_action_type</th></tr></thead>
        <tbody id="oldModelBetDetailBody"></tbody>
      </table>
    </div>
    <h3>レース一覧</h3>
    <p class="muted">買い目明細を確認した後でも、ここから次のレースへ移動できます。</p>
    <div class="table-wrap">
      <table class="table dashboard-table">
        <thead><tr><th>race</th><th>race_label</th><th>明細</th><th>original stake</th><th>adjusted stake</th><th>減額</th><th>除外</th><th>残し</th><th>race_action_type</th></tr></thead>
        <tbody id="oldModelRaceSummaryBottomBody"></tbody>
      </table>
    </div>
    <details class="notice-panel">
      <summary>filter別サマリ / 過去検証メモ</summary>
      <h3>filter別サマリ</h3>
      <div class="table-wrap">
        <table class="table dashboard-table">
          <thead><tr><th>filter</th><th>明細</th><th>race</th><th>original stake</th><th>adjusted stake</th><th>減額</th><th>除外</th></tr></thead>
          <tbody id="oldModelFilterSummaryBody"></tbody>
        </table>
      </div>
      <h3>split別安定性</h3>
      <p class="muted">train / validation / final_holdout の過去検証表示です。fastではfull onlyとして扱い、今週末の軽量サマリは上部とrace別明細で確認します。</p>
      <div class="table-wrap">{split_table.to_html(index=False, escape=True, classes='table dashboard-table', border=0, float_format=lambda x: _fmt(x, 3)) if not split_table.empty else '<p class="muted">full only: split stats はfastでは読み込みません。</p>'}</div>
      <h3>旧モデルhit 23件のV2上の見え方</h3>
      <p class="muted">高配当proxy候補が残っているか、cutを含むhitがあるかを確認する過去検証要約です。</p>
      <div class="table-wrap">{hit_summary.to_html(index=False, escape=True, classes='table dashboard-table', border=0) if not hit_summary.empty else '<p class="muted">full only: hit case summary はfastでは読み込みません。</p>'}</div>
    </details>
  </div>
</div>
"""


def render_html(df: pd.DataFrame, title: str, candidate_csv: Path) -> str:
    date_range_text = "対象期間"
    if df.empty:
        return f"""
<!doctype html>
<html lang="ja">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(title)}</title>
  <style>
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Hiragino Sans", "Noto Sans JP", sans-serif;
      color: #111827;
      background: linear-gradient(180deg, #f8fafc 0%, #ffffff 32%, #ffffff 100%);
    }}
    .page {{
      max-width: 960px;
      margin: 0 auto;
      padding: 28px 20px 40px;
    }}
    h1 {{ margin: 0 0 10px; font-size: 28px; }}
    p.meta {{ margin: 0 0 10px; color: #475569; line-height: 1.6; }}
    .card {{
      border: 1px solid #e2e8f0;
      border-radius: 16px;
      background: #fff;
      padding: 16px 18px;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
      margin-top: 18px;
    }}
    .muted {{ color: #64748b; line-height: 1.6; }}
  </style>
</head>
<body>
  <div class="page">
    <h1>{html.escape(title)}</h1>
    <p class="meta">{html.escape(date_range_text)} の中央競馬は、現時点では race ID が取得できていません。公開前のため、古い履歴を混ぜずに空表示にしています。</p>
    <div class="card">
      <div class="muted">データが公開されたら、`scripts/collect_central_race_ids.py` で race ID を取り込み、出馬表を再同期したうえでこのビューを再生成してください。</div>
    </div>
  </div>
</body>
</html>
"""
    df = df.copy()
    df["race_date"] = pd.to_datetime(df["race_date"], errors="coerce")
    dates = sorted(df["race_date"].dropna().dt.strftime("%Y-%m-%d").unique().tolist())
    if dates:
        date_range_text = " / ".join(dates)
    df["race_no"] = pd.to_numeric(df["race_no"], errors="coerce")
    df["horse_no"] = pd.to_numeric(df["horse_no"], errors="coerce")
    df["popularity"] = pd.to_numeric(df["popularity"], errors="coerce")
    df["odds"] = pd.to_numeric(df["odds"], errors="coerce")

    db_diagnosis_status = str(df.attrs.get("db_diagnosis_status", "unknown"))
    db_diagnosis_error = str(df.attrs.get("db_diagnosis_error", ""))
    diagnosis_unavailable = db_diagnosis_status.startswith("error") or db_diagnosis_status == "fast_skipped"
    fast_render = bool(df.attrs.get("fast_render", False))
    fast_t0 = time.perf_counter()

    def fast_mark(label: str) -> None:
        if fast_render:
            print(f"[fast-render] {label}: {time.perf_counter() - fast_t0:.2f}s", flush=True)

    summary_rows = []
    for race_id, sub in df.groupby("target_race_id", sort=False):
        sub = sub.sort_values(["multidim_rank", "multidim_score"], ascending=[True, False]).copy()
        top = sub.iloc[0]
        old_diagnosis_type = _clean(top.get("old_diagnosis_type"), "")
        if not old_diagnosis_type:
            old_diagnosis_type = "diagnosis_unavailable" if diagnosis_unavailable else _clean(top.get("race_type"), "")
        action_race_type = _clean_action_type(top.get("race_action_type"))
        canonical_display_type = _clean(top.get("display_race_type"), "")
        canonical_final_status = _clean(top.get("final_display_status"), "")
        summary_rows.append(
            {
                "race_date": pd.to_datetime(top.get("race_date"), errors="coerce").strftime("%Y-%m-%d") if pd.notna(pd.to_datetime(top.get("race_date"), errors="coerce")) else "",
                "race_id": race_id,
                "race_name": _clean(top.get("race_name"), ""),
                "race_class": _clean(top.get("race_class"), ""),
                "race_label": _clean(top.get("race_label"), race_id),
                "field_size": int(sub["horse_id"].nunique()),
                "top1_type": _clean(top.get("recommendation_type"), ""),
                "top1_horse": _clean(top.get("horse_name"), "-"),
                "top1_score": float(top.get("multidim_score", np.nan)),
                "top1_popularity": top.get("popularity"),
                "top1_odds": top.get("odds"),
                "axis_count": int((sub["recommendation_type"] == "軸候補").sum()),
                "partner_count": int((sub["recommendation_type"] == "相手候補").sum()),
                "bonus_count": int((sub["recommendation_type"] == "指数以上に拾う候補").sum()),
                "warning_count": int((sub["recommendation_type"] == "高指数だが不安").sum()),
                "reject_count": int((sub["recommendation_type"] == "消し寄り").sum()),
                "old_diagnosis_type": old_diagnosis_type,
                "action_race_type": action_race_type,
                "display_race_type": canonical_display_type or _display_race_type(old_diagnosis_type, action_race_type),
                "final_display_status": canonical_final_status,
                "race_type": old_diagnosis_type,
                "recommendation": _clean(top.get("recommendation"), ""),
                "old_buy_decision": _clean(top.get("old_buy_decision"), _clean(top.get("buy_decision"), "")),
                "buy_decision": _clean(top.get("buy_decision"), _clean(top.get("old_buy_decision"), "")),
                "buy_reason": _clean(top.get("buy_reason"), ""),
                "race_action_type": action_race_type,
                "race_confidence": top.get("race_confidence"),
                "race_chaos_level": _clean(top.get("race_chaos_level"), ""),
                "race_value_level": _clean(top.get("race_value_level"), ""),
                "race_risk_level": _clean(top.get("race_risk_level"), ""),
                "core_candidate_count": top.get("core_candidate_count", top.get("core_count", int(sub.get("is_core_candidate", pd.Series(False, index=sub.index)).fillna(False).astype(bool).sum()))),
                "partner_candidate_count": top.get("partner_candidate_count", top.get("partner_count", int(sub.get("is_partner_candidate", pd.Series(False, index=sub.index)).fillna(False).astype(bool).sum()))),
                "thin_pick_count": top.get("thin_pick_count", top.get("thin_count", int((sub.get("horse_action_label", pd.Series("", index=sub.index)).astype(str) == "thin_pick").sum()))),
                "cut_candidate_count": top.get("cut_candidate_count", top.get("cut_count", int(sub.get("is_cut_candidate", pd.Series(False, index=sub.index)).fillna(False).astype(bool).sum()))),
                "old_model_baseline_bet_count": top.get("old_model_baseline_bet_count"),
                "reduce_if_weak_v2_stake": top.get("reduce_if_weak_v2_stake"),
                "reduce_if_weak_v2_reduced_bet_count": top.get("reduce_if_weak_v2_reduced_bet_count"),
                "skip_if_v2_cut_removed_bet_count": top.get("skip_if_v2_cut_removed_bet_count"),
                "reduce_if_weak_v2_reduced_hit_count": top.get("reduce_if_weak_v2_reduced_hit_count"),
                "skip_if_v2_cut_removed_hit_count": top.get("skip_if_v2_cut_removed_hit_count"),
                "reduce_reason_v2_cut": top.get("reduce_reason_v2_cut"),
                "reduce_reason_pure_rank_9plus": top.get("reduce_reason_pure_rank_9plus"),
                "reduce_reason_risk_high": top.get("reduce_reason_risk_high"),
                "reduce_reason_other": top.get("reduce_reason_other"),
            }
        )
    summary_view = pd.DataFrame(summary_rows)
    fast_mark("summary rows")
    if "field_size" in summary_view.columns:
        summary_view["field_size"] = pd.to_numeric(summary_view["field_size"], errors="coerce").fillna(0).astype(int)
    race_options = (
        summary_view[["race_date", "race_id", "race_name", "field_size", "race_label"]]
        .drop_duplicates()
        .sort_values(["race_date", "race_id"])
        .assign(
            label=lambda x: x.apply(
                lambda row: (
                    _clean(row["race_label"], row["race_id"])
                    + " / "
                    + f"{int(row['field_size'])}頭"
                    + " / "
                    + _clean(row["race_name"], "")
                ),
                axis=1,
            )
        )[["race_id", "label"]]
        .merge(summary_view[["race_id", "race_date", "race_label"]].drop_duplicates("race_id"), on="race_id", how="left")
        .to_dict(orient="records")
    )

    detail_view = df[[
        c for c in [
            "race_date",
            "target_race_id",
            "race_label",
            "race_name",
            "race_class",
            "frame_no",
            "horse_no",
            "horse_name",
            "sex_age",
            "jockey",
            "actual_finish_position",
            "recommendation_type",
            "multidim_rank",
            "multidim_score",
            "combined_score",
            "strength_score",
            "absolute_time_field_score",
            "combined_rank_in_race",
            "general_rank_in_race",
            "time_field_rank_in_race",
            "popularity",
            "odds",
            "model_win_prob",
            "model_top3_prob",
            "cluster_top3_rate",
            "_what_if_rank",
            "_rank_shift",
            "_what_if_score",
            "_what_if_delta",
            "_frame_fit_score",
            "_distance_fit_score",
            "_pattern_fit_score",
            "_frame_fit_reason",
            "_distance_fit_reason",
            "_pattern_fit_reason",
            "what_if_label",
            "what_if_comment",
            "distance",
            "surface",
            "distance_profile_label",
            "stamina_score",
            "distance_retention_rate",
            "projected_distance_rating",
            "distance_risk_score",
            "distance_cut_flag",
            "distance_cut_reason",
            "horse_action_label",
            "action_confidence",
            "action_value_level",
            "action_risk_level",
            "action_reason_1",
            "action_rule_trace",
            "is_core_candidate",
            "is_partner_candidate",
            "is_cut_candidate",
            "multidim_reason",
        ]
        if c in df.columns
    ]].copy()
    if "frame_no" in detail_view.columns:
        detail_view["frame_no"] = pd.to_numeric(detail_view["frame_no"], errors="coerce").apply(lambda v: "" if pd.isna(v) else str(int(v)))
    if "horse_no" in detail_view.columns:
        detail_view["horse_no"] = pd.to_numeric(detail_view["horse_no"], errors="coerce").apply(lambda v: "" if pd.isna(v) else str(int(v)))
    if "actual_finish_position" in detail_view.columns:
        detail_view["actual_finish_position"] = pd.to_numeric(detail_view["actual_finish_position"], errors="coerce").apply(lambda v: "" if pd.isna(v) or int(v) == 0 else str(int(v)))
    if "race_date" in detail_view.columns:
        detail_view["race_date"] = pd.to_datetime(detail_view["race_date"], errors="coerce").dt.strftime("%Y-%m-%d").fillna("")
    if "race_date" in summary_view.columns:
        summary_view["race_date"] = pd.to_datetime(summary_view["race_date"], errors="coerce").dt.strftime("%Y-%m-%d").fillna("")

    detail_order = [
        "frame_no",
        "horse_no",
        "horse_name",
        "sex_age",
        "jockey",
        "actual_finish_position",
        "recommendation_type",
        "multidim_rank",
        "multidim_score",
        "combined_score",
        "strength_score",
        "absolute_time_field_score",
        "combined_rank_in_race",
        "general_rank_in_race",
        "time_field_rank_in_race",
        "popularity",
        "odds",
        "model_win_prob",
        "model_top3_prob",
        "cluster_top3_rate",
        "_what_if_rank",
        "_rank_shift",
        "_what_if_score",
        "_what_if_delta",
        "_frame_fit_score",
        "_distance_fit_score",
        "_pattern_fit_score",
        "_frame_fit_reason",
        "_distance_fit_reason",
        "_pattern_fit_reason",
        "what_if_label",
        "what_if_comment",
        "distance",
        "surface",
        "distance_profile_label",
        "stamina_score",
        "distance_retention_rate",
        "projected_distance_rating",
        "distance_risk_score",
        "distance_cut_flag",
        "distance_cut_reason",
        "horse_action_label",
        "action_confidence",
        "action_value_level",
        "action_risk_level",
        "action_reason_1",
        "action_rule_trace",
        "is_core_candidate",
        "is_partner_candidate",
        "is_cut_candidate",
        "multidim_reason",
        "race_date",
        "target_race_id",
        "race_label",
        "race_name",
        "race_class",
    ]
    detail_view = detail_view[[c for c in detail_order if c in detail_view.columns]]
    fast_mark("detail view")

    visible_cols = [c for c in [
        "frame_no",
        "horse_no",
        "horse_name",
        "sex_age",
        "jockey",
        "actual_finish_position",
        "recommendation_type",
        "multidim_rank",
        "multidim_score",
        "combined_score",
        "strength_score",
        "absolute_time_field_score",
        "combined_rank_in_race",
        "general_rank_in_race",
        "time_field_rank_in_race",
        "popularity",
        "odds",
        "model_win_prob",
        "model_top3_prob",
        "cluster_top3_rate",
        "_what_if_rank",
        "_rank_shift",
        "_what_if_score",
        "distance_profile_label",
        "distance_retention_rate",
        "distance_risk_score",
        "distance_cut_flag",
        "horse_action_label",
        "action_confidence",
        "action_value_level",
        "action_risk_level",
        "is_core_candidate",
        "is_partner_candidate",
        "is_cut_candidate",
        "multidim_reason",
    ] if c in detail_view.columns]
    compact_cols = [c for c in [
        "frame_no",
        "horse_no",
        "horse_name",
        "sex_age",
        "jockey",
        "actual_finish_position",
        "recommendation_type",
        "multidim_rank",
        "multidim_score",
        "combined_score",
        "strength_score",
        "absolute_time_field_score",
        "combined_rank_in_race",
        "time_field_rank_in_race",
        "popularity",
        "odds",
        "model_win_prob",
        "_what_if_rank",
        "_rank_shift",
        "distance_risk_score",
        "distance_cut_flag",
        "multidim_reason",
    ] if c in detail_view.columns]
    score_cols = [c for c in [
        "frame_no",
        "horse_no",
        "horse_name",
        "recommendation_type",
        "multidim_rank",
        "multidim_score",
        "combined_score",
        "strength_score",
        "absolute_time_field_score",
        "combined_rank_in_race",
        "general_rank_in_race",
        "time_field_rank_in_race",
        "popularity",
        "odds",
        "model_win_prob",
        "model_top3_prob",
        "cluster_top3_rate",
        "_what_if_rank",
        "_rank_shift",
        "_what_if_score",
        "_frame_fit_score",
        "_distance_fit_score",
        "_pattern_fit_score",
        "distance_retention_rate",
        "projected_distance_rating",
        "distance_risk_score",
        "horse_action_label",
        "action_confidence",
        "action_value_level",
        "action_risk_level",
    ] if c in detail_view.columns]
    column_labels = {
        "race_date": "日付",
        "target_race_id": "race ID",
        "race_label": "レース",
        "race_name": "レース名",
        "race_class": "クラス",
        "old_diagnosis_type": "旧診断型",
        "action_race_type": "actionレース型",
        "display_race_type": "主表示型",
        "final_display_status": "最終表示",
        "frame_no": "枠",
        "horse_no": "馬番",
        "horse_name": "馬名",
        "sex_age": "性齢",
        "jockey": "騎手",
        "actual_finish_position": "着順",
        "recommendation_type": "評価",
        "multidim_rank": "総合順位",
        "multidim_score": "総合スコア",
        "combined_score": "合成スコア",
        "strength_score": "強さスコア",
        "absolute_time_field_score": "絶対値スコア",
        "combined_rank_in_race": "合成順位",
        "general_rank_in_race": "地力順位",
        "time_field_rank_in_race": "時計順位",
        "popularity": "人気",
        "odds": "オッズ",
        "model_win_prob": "勝率proxy",
        "model_top3_prob": "3着内率",
        "cluster_top3_rate": "クラスタ3着内",
        "_what_if_rank": "What-if順位",
        "_rank_shift": "What-if変動",
        "_what_if_score": "What-ifスコア",
        "_what_if_delta": "What-if加点",
        "_frame_fit_score": "枠補正",
        "_distance_fit_score": "距離補正",
        "_pattern_fit_score": "過去パターン補正",
        "_frame_fit_reason": "枠理由",
        "_distance_fit_reason": "距離理由",
        "_pattern_fit_reason": "過去パターン理由",
        "what_if_label": "What-if型",
        "what_if_comment": "What-ifコメント",
        "distance": "距離",
        "surface": "馬場",
        "distance_profile_label": "距離型",
        "stamina_score": "スタミナ",
        "distance_retention_rate": "距離維持率",
        "projected_distance_rating": "距離投影",
        "distance_risk_score": "距離リスク",
        "distance_cut_flag": "距離判定",
        "distance_cut_reason": "距離判定理由",
        "horse_action_label": "action評価",
        "action_confidence": "action自信度",
        "action_value_level": "value水準",
        "action_risk_level": "risk水準",
        "action_reason_1": "action理由",
        "action_rule_trace": "action trace",
        "is_core_candidate": "core候補",
        "is_partner_candidate": "partner候補",
        "is_cut_candidate": "cut候補",
        "multidim_reason": "評価理由",
    }

    allow_old_diagnosis_fallback = bool(df.attrs.get("allow_old_diagnosis_fallback", False))
    plan_cache: dict[str, dict[str, object]] = {}
    try:
        old_diagnosis_artifacts = _read_old_diagnosis_artifacts(df, allow_fallback=allow_old_diagnosis_fallback)
        plans = _build_plans_from_old_diagnosis_artifacts(df, old_diagnosis_artifacts)
        old_diagnosis_model_data, old_diagnosis_summary_rows = _build_old_diagnosis_model_data_from_artifacts(df, old_diagnosis_artifacts)
    except FileNotFoundError:
        if not allow_old_diagnosis_fallback:
            raise
        plan_cache = build_weekend_plan_cache(df)
        plans = build_weekend_plans(df, plan_cache)
        old_diagnosis_model_data = build_weekend_model_data(df, candidate_csv, plan_cache)
        old_diagnosis_summary_rows = []
    fast_mark("plans")
    if not summary_view.empty:
        for idx, row in summary_view.iterrows():
            cached = plan_cache.get(str(row.get("race_id", "")))
            if not cached:
                continue
            plan = cached["plan"]
            if not _clean(summary_view.at[idx, "old_diagnosis_type"], ""):
                summary_view.at[idx, "old_diagnosis_type"] = plan.race_type
            if not _clean(summary_view.at[idx, "race_type"], ""):
                summary_view.at[idx, "race_type"] = summary_view.at[idx, "old_diagnosis_type"]
            if not _clean(summary_view.at[idx, "recommendation"], ""):
                summary_view.at[idx, "recommendation"] = plan.recommendation
            if not _clean(summary_view.at[idx, "buy_decision"], ""):
                summary_view.at[idx, "buy_decision"] = plan.buy_decision
            if not _clean(summary_view.at[idx, "buy_reason"], ""):
                summary_view.at[idx, "buy_reason"] = plan.buy_reason
    model_data = [*old_diagnosis_model_data, *build_fast_weekend_model_data(df)]
    fast_mark("model data")
    if not summary_view.empty:
        for idx, row in summary_view.iterrows():
            old_diagnosis_type = _clean(summary_view.at[idx, "old_diagnosis_type"], "")
            action_race_type = _clean_action_type(summary_view.at[idx, "action_race_type"])
            if not _clean(summary_view.at[idx, "display_race_type"], ""):
                summary_view.at[idx, "display_race_type"] = _display_race_type(old_diagnosis_type, action_race_type)
            if not _clean(summary_view.at[idx, "final_display_status"], ""):
                summary_view.at[idx, "final_display_status"] = _final_display_status(
                    summary_view.loc[idx],
                    plan_cache.get(str(row.get("race_id", ""))),
                    model_data,
                )
        if not detail_view.empty:
            display_cols = summary_view[[
                c
                for c in [
                    "race_id",
                    "old_diagnosis_type",
                    "action_race_type",
                    "display_race_type",
                    "final_display_status",
                ]
                if c in summary_view.columns
            ]].rename(columns={"race_id": "target_race_id"})
            detail_view = detail_view.merge(display_cols, on="target_race_id", how="left")
            for extra_col in ["display_race_type", "final_display_status", "action_race_type", "old_diagnosis_type"]:
                if extra_col in detail_view.columns and extra_col not in visible_cols:
                    visible_cols.append(extra_col)
    csv_display_model_data = [
        m
        for m in model_data
        if str(m.get("trial_label", "")).strip() not in {str(row.get("trial", "")).strip() for row in old_diagnosis_summary_rows}
    ]
    model_summary_rows = list(old_diagnosis_summary_rows) + [
        {
            "trial": m["trial_label"],
            "class": m["class"],
            "race_count": len(m["races"]),
            "buy_count": int(sum(r["buy_count"] for r in m["races"])),
            "stake": float(sum(r["stake"] for r in m["races"])),
            "old_diagnosis_type_distribution": "CSV表示モデル",
            "recommendation_distribution": "CSV表示モデル",
            "buy_decision_distribution": "CSV表示モデル",
            "purchase_rate": m["purchase_rate"],
            "forward_roi_2026": m["forward_roi_2026"],
            "stake_dependency_label": m["stake_dependency_label"],
        }
        for m in csv_display_model_data
    ]
    model_distribution_rows = [
        {
            "trial": row.get("trial", ""),
            "class": row.get("class", ""),
            "race_count": row.get("race_count", ""),
            "old_diagnosis_type_distribution": row.get("old_diagnosis_type_distribution", ""),
            "recommendation_distribution": row.get("recommendation_distribution", ""),
            "buy_decision_distribution": row.get("buy_decision_distribution", ""),
            "no_ticket_races": "",
        }
        for row in old_diagnosis_summary_rows
    ] + _build_model_distribution_rows(csv_display_model_data)
    model_summary_table = (
        pd.DataFrame(model_summary_rows).to_html(index=False, escape=True, classes="table", border=0, float_format=lambda x: _fmt(x, 3))
        if model_summary_rows
        else "<p class='muted'>モデル別買い目の candidate report が見つかりません。</p>"
    )
    model_distribution_table = (
        pd.DataFrame(model_distribution_rows).to_html(index=False, escape=True, classes="table", border=0)
        if model_distribution_rows
        else "<p class='muted'>モデル別のレース型/推奨判定分布がありません。</p>"
    )
    model_options = "".join(
        f"<option value='{m['trial_id']}'>{html.escape(str(m['trial_label']))} / {html.escape(str(m['class']))}</option>"
        for m in model_data
    )
    consensus_tables = _build_current_consensus_tables(df, model_data)
    if fast_render:
        consensus_html = f"""
    <div id="consensusView" class="view">
      {_current_consensus_html(df, model_data)}
      <div class="notice-panel">
        fastでは過去検証CSV / stake simulation / trial overlap の大量表示は省略し、今週末CSVの横持ちJOINによる複合判断だけを表示しています。
      </div>
    </div>
    """
    else:
        consensus_html = _consensus_view_html(df, model_data)
    win5_html = _win5_view_html()
    old_model_v2 = df.attrs.get("old_model_v2", {})
    old_model_v2_html = _old_model_v2_view_html(old_model_v2)
    browser_model_data = _compact_model_data_for_browser(model_data)
    browser_old_model_v2_bet_details = _compact_old_model_v2_details_for_browser(old_model_v2.get("bet_details", []))
    _write_payload_debug_artifacts(
        summary_view=summary_view,
        plans=plans,
        model_data=model_data,
        old_model_v2=old_model_v2,
        consensus_tables=consensus_tables,
    )
    fast_mark("old model v2 html")
    distribution_html = _race_distribution_panel(summary_view)
    fast_mark("distribution html")
    algorithm_rows = pd.DataFrame(df.attrs.get("algorithm_recipes", []))
    algorithm_html = (
        f"<details class='notice-panel'><summary>ビュー内アルゴリズム / レシピ状況</summary>{algorithm_rows.to_html(index=False, escape=True, classes='table dashboard-table', border=0)}</details>"
        if not algorithm_rows.empty
        else ""
    )
    fast_execution_html = _fast_manifest_details_html(df.attrs.get("fast_manifest", {})) if fast_render else ""
    quality_context = _quality_context_from_attrs(df.attrs)
    display_title = _quality_display_title(title, quality_context)
    quality_warning_html = _quality_warning_html(quality_context)
    runtime_notice_html = ""
    if diagnosis_unavailable:
        runtime_notice_html = f"""
    <div class="notice-panel warning-panel">
      DB-backed診断は{html.escape(db_diagnosis_error or db_diagnosis_status)}のため利用不可。旧診断型は参考不可です。主表示は action layer型を優先して表示しています。
    </div>
    """
    model_bet_count = int(sum(row["buy_count"] for row in model_summary_rows)) if model_summary_rows else 0
    overview_html = f"""
    <section class="logic-overview">
      <div class="overview-main">
        <div class="eyebrow">最初に読む設計メモ</div>
        <h2>この週末ビューの目的と現在地</h2>
        <p>
          このビューは、週末の全対象レースを同じ画面で確認し、既存の multidim 評価、診断パイプライン、買い目生成、モデル別レシピ、参考補正を壊さず並べて読むための運用画面です。
          単に順位を見るだけでなく、なぜ見送りなのか、どのモデルがどの買い目を出すのか、補正軸で候補がどう動くのかを同時に確認する目的で実装しています。
        </p>
        <p>
          現在の完成度は、週末ビューとしては実運用確認段階です。対象レース表示、診断、旧診断買い目、モデル別レシピ、What-if参考補正、距離リスク参考列は入っています。
          WIN5と複合判断の過去評価は既存CSVを表示する段階で、ビュー生成時の再計算まではまだ統合していません。
        </p>
        <p>
          historical backtest 時点では pure_rank を主評価軸として扱います。market_adjusted_rank は、時点管理された事前 odds / popularity が安定して入るまでは参考列であり、主判断には使いません。
          action layer の core は単勝軸ではなく複勝・ワイド軸候補、cut は完全な消しではなくリスク表示として読んでください。
        </p>
      </div>
      <div class="overview-grid">
        <div class="overview-card"><div class="label">対象レース</div><div class="value">{int(df['target_race_id'].nunique()) if 'target_race_id' in df.columns else 0}</div><p>{html.escape(date_range_text)} の週末中央競馬。</p></div>
        <div class="overview-card"><div class="label">モデル別買い目</div><div class="value">{model_bet_count}</div><p>診断が見送りでも、モデル別タブには参考本線を残します。</p></div>
        <div class="overview-card"><div class="label">完成度</div><div class="value">運用確認</div><p>買い判断本体は保守し、参考補正を横に追加しています。</p></div>
      </div>
      <div class="overview-columns">
        <div>
          <h3>ロジック構造</h3>
          <ol>
            <li>週末CSVとDB出馬表を結合し、馬番・枠・人気・オッズを補完する。</li>
            <li>診断パイプラインで race_type / recommendation / confidence / skip を算出する。</li>
            <li>build_bet_plan で旧診断買い目と押さえ候補を作る。</li>
            <li>上位5 trial のレシピでモデル別買い目を再構成する。</li>
            <li>What-if と距離フィルタは買い目を変えず、参考列として候補表に追加する。</li>
          </ol>
        </div>
        <div>
          <h3>メニュー</h3>
          <ul>
            <li>比較: 全馬の順位、スコア、What-if、距離リスクを確認する。</li>
            <li>複合判断: 過去評価CSVと今週末の複数モデル支持を確認する。</li>
            <li>WIN5: 生成済みWIN5 CSVを表示する。</li>
            <li>旧診断買い目: 旧診断パイプライン準拠の買い目を見る。</li>
            <li>モデル別: trial_082 / 063 / 041 / 011 / 089 のレシピ別買い目を見る。</li>
          </ul>
        </div>
        <div>
          <h3>重要な運用ルール</h3>
          <ul>
            <li>診断が見送りのレースは、総合の買い支持には数えない。</li>
            <li>モデル別タブは、閾値未達でも参考本線を表示してロジックを見失わない。</li>
            <li>What-if と距離フィルタは参考情報であり、買い目レシピ自体は変更しない。</li>
            <li>market_adjusted は事前オッズ接続が安定するまで参考扱いにし、主順位は pure_rank で読む。</li>
            <li>core は複勝圏の軸候補、thin_pick は広め買いの相手候補、cut は完全な消しではなくリスク表示候補として扱う。</li>
            <li>疑似流体と候補圧縮は今日の実験枠なので、この週末ビュー統合からは除外する。</li>
          </ul>
        </div>
      </div>
    </section>
    """
    storage_key = "race_dashboard_visible_columns_" + re.sub(r"[^a-zA-Z0-9_]+", "_", title).strip("_")[:80]

    summary = build_summary_cards(df)
    return f"""
<!doctype html>
<html lang="ja">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(display_title)}</title>
  <style>
    :root {{
      --bg: #f6f8fb;
      --panel: #fff;
      --line: #e2e8f0;
      --text: #101828;
      --muted: #667085;
      --accent: #111827;
    }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Hiragino Sans", "Noto Sans JP", sans-serif;
      color: var(--text);
      background: var(--bg);
    }}
    .page {{
      max-width: 1600px;
      margin: 0 auto;
      padding: 16px;
    }}
    .header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 12px;
      align-items: center;
      margin-bottom: 12px;
    }}
    h1 {{ margin: 0; font-size: 24px; letter-spacing: 0.01em; }}
    h2 {{ margin: 24px 0 10px; font-size: 20px; }}
    .subtitle {{
      margin-top: 4px;
      color: var(--muted);
      font-size: 13px;
      line-height: 1.5;
    }}
    .toolbar {{
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
    }}
    .toolbar button {{
      border: 1px solid var(--line);
      background: #fff;
      border-radius: 10px;
      padding: 8px 12px;
      font: inherit;
      cursor: pointer;
    }}
    .tabs {{ display:flex; gap:8px; flex-wrap:wrap; margin: 10px 0 14px; }}
    .tab {{
      border: 1px solid var(--line);
      background: #fff;
      border-radius: 999px;
      padding: 8px 14px;
      cursor: pointer;
      font-weight: 700;
      color: #334155;
    }}
    .tab.active {{ background: var(--accent); color: #fff; border-color: var(--accent); }}
    .view {{ display:none; }}
    .view.active {{ display:block; }}
    p.meta {{ margin: 0 0 10px; color: #475569; line-height: 1.5; }}
    p.muted {{ color: var(--muted); }}
    .summary-bar {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
      gap: 10px;
      margin: 0 0 12px;
    }}
    .summary-bar.compact {{ margin-top: 12px; }}
    .card {{
      border: 1px solid var(--line);
      border-radius: 14px;
      background: var(--panel);
      padding: 12px 14px;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }}
    .label {{ font-size: 12px; color: var(--muted); margin-bottom: 5px; }}
    .value {{ font-size: 16px; font-weight: 800; line-height: 1.35; }}
    .panel {{
      border: 1px solid var(--line);
      border-radius: 14px;
      background: var(--panel);
      padding: 16px;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }}
    .controls {{
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      align-items: end;
      margin: 10px 0 12px;
    }}
    .control {{
      display: flex;
      flex-direction: column;
      gap: 4px;
      font-size: 13px;
      color: #344054;
    }}
    .control input,
    .control select {{
      min-width: 190px;
      border: 1px solid var(--line);
      border-radius: 10px;
      background: #fff;
      padding: 8px 10px;
      font: inherit;
    }}
    .column-tools {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-top: 10px;
    }}
    .column-tools button {{
      border: 1px solid var(--line);
      border-radius: 999px;
      background: #fff;
      color: #344054;
      cursor: pointer;
      font: inherit;
      font-size: 12px;
      padding: 6px 10px;
    }}
    .column-picker {{
      border: 1px solid var(--line);
      border-radius: 12px;
      padding: 10px 12px;
      background: #fff;
      margin: 10px 0 12px;
    }}
    .column-picker summary {{
      cursor: pointer;
      font-weight: 700;
    }}
    .column-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
      gap: 6px 12px;
      margin-top: 10px;
    }}
    .column-grid label {{
      display: flex;
      gap: 6px;
      align-items: center;
      font-size: 13px;
      color: #344054;
    }}
    .scroll-wrap,
    .table-wrap {{
      overflow-x: auto;
      border: 1px solid var(--line);
      border-radius: 12px;
      margin-top: 10px;
      background: #fff;
    }}
    .scroll-wrap table,
    table.dashboard-table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
      table-layout: auto;
    }}
    .scroll-wrap th,
    .scroll-wrap td,
    .dashboard-table th,
    .dashboard-table td {{
      border-bottom: 1px solid #e2e8f0;
      padding: 8px 10px;
      vertical-align: middle;
      white-space: nowrap;
      line-height: 1.45;
    }}
    .scroll-wrap th,
    .dashboard-table th {{
      position: sticky;
      top: 0;
      background: #f9fafb;
      text-align: left;
      z-index: 1;
      font-size: 12px;
      color: #475467;
      cursor: pointer;
    }}
    .scroll-wrap tbody tr:nth-child(even) {{ background: #fcfcfd; }}
    .scroll-wrap tbody tr:hover {{ background: #f8fafc; }}
    .dashboard-table tr.selectable-row {{ cursor: pointer; }}
    .dashboard-table tr.selected-row {{ background: #e0f2fe !important; }}
    .inline-action {{
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #fff;
      color: #0f172a;
      cursor: pointer;
      font: inherit;
      font-size: 12px;
      padding: 4px 8px;
      margin-right: 6px;
    }}
    .inline-action:hover {{ background: #f1f5f9; }}
    .col-hidden {{ display: none; }}
    .col-frame_no,
    .col-horse_no,
    .col-multidim_rank,
    .col-combined_rank_in_race,
    .col-general_rank_in_race,
    .col-time_field_rank_in_race,
    .col-popularity {{
      text-align: right;
      width: 58px;
    }}
    .col-multidim_score,
    .col-combined_score,
    .col-strength_score,
    .col-absolute_time_field_score,
    .col-odds,
    .col-model_top3_prob,
    .col-cluster_top3_rate {{
      text-align: right;
      width: 84px;
      font-variant-numeric: tabular-nums;
    }}
    .col-horse_name {{
      min-width: 150px;
      font-weight: 700;
      color: #101828;
    }}
    .col-jockey {{ min-width: 96px; }}
    .col-recommendation_type {{ min-width: 104px; }}
    .col-multidim_reason {{
      min-width: 360px;
      max-width: 560px;
      white-space: normal;
      word-break: keep-all;
    }}
    .rec {{ display:inline-flex; align-items:center; padding:3px 8px; border-radius:999px; font-size:12px; font-weight:800; border:1px solid transparent; }}
    .rec-axis {{ background:#ecfdf5; color:#047857; border-color:#a7f3d0; }}
    .rec-partner {{ background:#f0fdf4; color:#15803d; border-color:#bbf7d0; }}
    .rec-bonus {{ background:#fffbeb; color:#b45309; border-color:#fde68a; }}
    .rec-warning {{ background:#fff7ed; color:#c2410c; border-color:#fed7aa; }}
    .rec-reject {{ background:#f8fafc; color:#64748b; border-color:#e2e8f0; }}
    .rec-neutral {{ background:#f8fafc; color:#334155; border-color:#e2e8f0; }}
    .race-card {{
      border: 1px solid var(--line);
      border-radius: 14px;
      background: #fff;
      padding: 12px;
      margin-bottom: 12px;
    }}
    .race-card-header {{ display:flex; justify-content:space-between; gap:8px; flex-wrap:wrap; align-items:center; margin-bottom:10px; }}
    .race-card-title {{ font-weight:700; }}
    .muted {{ color: var(--muted); }}
    .ticket-block {{ border-top:1px solid #eaecf0; padding-top:10px; margin-top:10px; }}
    .ticket-title {{ font-weight:700; margin-bottom:4px; }}
    .ticket-list {{ white-space: pre-wrap; line-height: 1.55; }}
    .buy-yes {{ color:#067647; }}
    .buy-no {{ color:#b42318; }}
    .badge {{ display:inline-flex; align-items:center; padding:2px 8px; border-radius:999px; font-size:12px; font-weight:700; vertical-align:middle; margin-left:6px; }}
    .badge-high {{ background:#ecfdf3; color:#067647; }}
    .badge-mid {{ background:#eff8ff; color:#175cd3; }}
    .badge-low {{ background:#f2f4f7; color:#344054; }}
    .status-line {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
      margin: 4px 0 12px;
      color: var(--muted);
      font-size: 13px;
      line-height: 1.5;
    }}
    .logic-overview {{
      border: 1px solid var(--line);
      border-radius: 16px;
      background: #fff;
      padding: 16px;
      margin: 12px 0;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }}
    .logic-overview h2 {{
      margin: 4px 0 8px;
      font-size: 22px;
    }}
    .logic-overview h3 {{
      margin: 0 0 8px;
      font-size: 15px;
    }}
    .logic-overview p,
    .logic-overview li {{
      color: #344054;
      line-height: 1.65;
      font-size: 13px;
    }}
    .overview-grid {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 10px;
      margin: 12px 0;
    }}
    .overview-card {{
      border: 1px solid var(--line);
      border-radius: 12px;
      padding: 12px;
      background: #f9fafb;
    }}
    .overview-card .label {{
      color: var(--muted);
      font-size: 12px;
      font-weight: 800;
    }}
    .overview-card .value {{
      font-size: 20px;
      font-weight: 900;
      margin: 3px 0;
    }}
    .overview-card p {{ margin: 0; }}
    .overview-columns {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 12px;
    }}
    .overview-columns ol,
    .overview-columns ul {{
      padding-left: 18px;
      margin: 0;
    }}
    .race-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
      gap: 12px;
      margin-top: 10px;
    }}
    .segmented-tabs {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin: 0 0 12px;
    }}
    .segmented-tab {{
      border: 1px solid var(--line);
      background: #fff;
      color: #344054;
      border-radius: 999px;
      padding: 7px 12px;
      cursor: pointer;
      font: inherit;
      font-size: 12px;
      font-weight: 700;
    }}
    .segmented-tab.active {{
      background: #111827;
      color: #fff;
      border-color: #111827;
    }}
    .toggle-list {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin: 10px 0 14px;
    }}
    .toggle-chip {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      border: 1px solid var(--line);
      border-radius: 999px;
      background: #fff;
      padding: 7px 10px;
      font-size: 12px;
      font-weight: 700;
      color: #344054;
    }}
    .toggle-chip input {{ margin: 0; }}
    .compare-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
      gap: 12px;
      margin-top: 12px;
    }}
    .model-compare-card {{
      border: 1px solid var(--line);
      border-radius: 14px;
      background: #fff;
      padding: 14px;
    }}
    .notice-panel {{
      border: 1px dashed var(--line);
      border-radius: 14px;
      background: #fff;
      padding: 16px;
      color: var(--muted);
      line-height: 1.6;
    }}
    .warning-panel {{
      border-color: #f59e0b;
      background: #fffbeb;
      color: #92400e;
    }}
    .distribution-panel {{
      margin-top: 18px;
    }}
    .distribution-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 12px;
      margin-top: 12px;
    }}
    .distribution-card {{
      border: 1px solid var(--line);
      background: #fff;
      border-radius: 8px;
      padding: 12px;
    }}
    .distribution-card h3 {{
      margin: 0 0 8px;
      font-size: 13px;
      color: #334155;
    }}
    .distribution-table th,
    .distribution-table td {{
      font-size: 12px;
      padding: 6px 8px;
    }}
    .consensus-hero {{
      display: grid;
      grid-template-columns: minmax(260px, 0.8fr) minmax(320px, 1.2fr);
      gap: 14px;
      align-items: start;
      border: 1px solid var(--line);
      border-radius: 14px;
      background: #fff;
      padding: 16px;
      margin-bottom: 12px;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }}
    .consensus-hero h2 {{
      margin: 4px 0 8px;
      font-size: 20px;
    }}
    .eyebrow {{
      color: var(--muted);
      font-size: 12px;
      font-weight: 800;
    }}
    .consensus-decision {{
      font-size: 22px;
      font-weight: 900;
      line-height: 1.35;
      color: #101828;
    }}
    .consensus-summary {{
      margin: 0;
      grid-template-columns: repeat(4, minmax(120px, 1fr));
    }}
    .consensus-layout {{
      display: grid;
      grid-template-columns: minmax(320px, 1fr) minmax(320px, 1fr);
      gap: 12px;
      margin-bottom: 12px;
    }}
    .decision-list {{
      display: grid;
      gap: 8px;
    }}
    .decision-row {{
      display: grid;
      grid-template-columns: 28px 1fr;
      gap: 10px;
      align-items: start;
      line-height: 1.55;
    }}
    .decision-row span {{
      display: inline-flex;
      align-items: center;
      justify-content: center;
      width: 28px;
      height: 28px;
      border-radius: 999px;
      background: #eef2ff;
      color: #3730a3;
      font-weight: 900;
      font-size: 12px;
    }}
    .decision-row p {{ margin: 2px 0 0; }}
    .consensus-details-grid {{
      display: grid;
      gap: 10px;
    }}
    .consensus-detail {{
      border: 1px solid var(--line);
      border-radius: 12px;
      background: #fff;
      padding: 0;
      overflow: hidden;
    }}
    .consensus-detail summary {{
      cursor: pointer;
      padding: 12px 14px;
      font-weight: 800;
      color: #101828;
      background: #f9fafb;
    }}
    .consensus-detail p.muted {{
      margin: 10px 14px 0;
    }}
    .consensus-detail .table-wrap {{
      border-left: 0;
      border-right: 0;
      border-bottom: 0;
      border-radius: 0;
      margin-top: 10px;
    }}
    table.consensus-table {{
      table-layout: fixed;
      min-width: 980px;
    }}
    .consensus-table th,
    .consensus-table td {{
      white-space: normal;
      overflow-wrap: anywhere;
      word-break: break-word;
      vertical-align: top;
    }}
    .consensus-table th {{
      line-height: 1.3;
    }}
    @media (max-width: 760px) {{
      .page {{ padding: 12px; }}
      .control input, .control select {{ min-width: 100%; }}
      .toolbar button {{ flex: 1 1 auto; }}
      .card .value {{ font-size: 16px; }}
      .consensus-hero,
      .consensus-layout {{
        grid-template-columns: 1fr;
      }}
      .consensus-summary {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }}
      .consensus-decision {{
        font-size: 18px;
      }}
      .overview-grid,
      .overview-columns {{
        grid-template-columns: 1fr;
      }}
    }}
  </style>
</head>
<body>
  <div class="page">
    <div class="header">
      <div class="title-wrap">
        <h1>{html.escape(display_title)}</h1>
        <div class="subtitle">ダービー単体も含む週末の対象レースを、診断ダッシュボードと同じ操作感で確認できます。</div>
      </div>
      <div class="toolbar">
        <button id="copyUrlBtn" type="button">URLをコピー</button>
      </div>
    </div>
    <div class="status-line">
      <span>今週末に向けて、出馬表を DB に補完し、既存の `multidim` 評価でスコアを付けたビューです。</span>
      <span>対象は {html.escape(date_range_text)} の中央競馬で、下級条件戦を含む全レースを表示しています。</span>
    </div>
    {quality_warning_html}
    {overview_html}
    {runtime_notice_html}
    {algorithm_html}
    {summary}
    {distribution_html}
    <div class="tabs">
      <button class="tab" data-tab="compare" type="button">比較</button>
      <button class="tab" data-tab="oldModelV2" type="button">旧モデル+V2減額</button>
      <button class="tab" data-tab="bets" type="button">旧診断買い目</button>
      <button class="tab active" data-tab="models" type="button">モデル別買い目</button>
      <button class="tab" data-tab="consensus" type="button">複合判断</button>
      <button class="tab" data-tab="win5" type="button">WIN5</button>
      <button class="tab" data-tab="improved" type="button">改善適用</button>
    </div>

    <div id="compareView" class="view">
      <div class="summary-bar">
        <div class="card"><div class="label">主表示型</div><div class="value" id="raceType">-</div></div>
        <div class="card"><div class="label">最終表示</div><div class="value" id="finalDisplayStatus">-</div></div>
        <div class="card"><div class="label">action layer型</div><div class="value" id="actionRaceType">-</div></div>
        <div class="card"><div class="label">action水準</div><div class="value" id="actionRaceLevels">-</div></div>
        <div class="card"><div class="label">旧診断型</div><div class="value" id="oldDiagnosisType">-</div></div>
        <div class="card"><div class="label">旧推奨 / 判断</div><div class="value" id="recommendation">-</div></div>
        <div class="card"><div class="label">Top1 Type</div><div class="value" id="top1Hit">-</div></div>
        <div class="card"><div class="label">Top1 Score</div><div class="value" id="maeRank">-</div></div>
        <div class="card"><div class="label">Top1 人気</div><div class="value" id="top1Popularity">-</div></div>
        <div class="card"><div class="label">Top1 オッズ</div><div class="value" id="top1Odds">-</div></div>
        <div class="card"><div class="label">core / partner</div><div class="value" id="confidenceScore">-</div></div>
        <div class="card"><div class="label">thin / cut</div><div class="value" id="raceConfidenceScore">-</div></div>
      </div>
      <p class="muted" id="raceMeta"></p>
      <div class="notice-panel" id="oldModelRaceNote"></div>
      <div class="panel">
        <div id="compareRaceTabs" class="segmented-tabs"></div>
        <div class="controls">
          <label class="control"><span>日付</span><select id="daySelect"></select></label>
          <label class="control"><span>レース</span><select id="raceSelect"></select></label>
          <label class="control"><span>検索</span><input id="horseSearch" type="search" placeholder="馬名で絞り込み"></label>
          <label class="control"><span>並び替え</span>
            <select id="sortSelect">
              <option value="multidim_rank">予測順位</option>
              <option value="multidim_score">自信度</option>
              <option value="combined_score">合成スコア</option>
              <option value="strength_score">強さスコア</option>
              <option value="absolute_time_field_score">絶対値スコア</option>
              <option value="_what_if_rank">What-if順位</option>
              <option value="distance_risk_score">距離リスク</option>
              <option value="combined_rank_in_race">合成順位</option>
              <option value="general_rank_in_race">強さ順位</option>
              <option value="time_field_rank_in_race">絶対値順位</option>
              <option value="model_win_prob">勝率proxy</option>
              <option value="model_top3_prob">3着内率</option>
              <option value="popularity">人気</option>
              <option value="odds">オッズ</option>
            </select>
          </label>
          <label class="control"><span>順序</span><select id="sortDir"><option value="asc">昇順</option><option value="desc">降順</option></select></label>
        </div>
        <details class="column-picker">
          <summary>表示列</summary>
          <div class="column-tools">
            <button type="button" data-column-preset="compact">重要列</button>
            <button type="button" data-column-preset="score">スコア列</button>
            <button type="button" data-column-preset="all">全列</button>
          </div>
          <div class="column-grid" id="columnGrid"></div>
        </details>
        <div class="scroll-wrap">
          <table>
            <thead><tr id="detailHead"></tr></thead>
            <tbody id="detailBody"></tbody>
          </table>
        </div>
      </div>
    </div>

    <div id="betsView" class="view">
      <div class="notice-panel">
        このタブは旧診断パイプライン由来の買い目表示です。旧モデル+V2減額買い目とは別です。
        「旧診断Decision」は旧診断の buy_decision、「最終表示Status」は action候補・参考・旧モデル+V2候補を含めた画面上の分類です。
        旧診断Decisionが見送りでも、最終表示Statusが完全見送りとは限りません。
        今回生成した週末買い目は「モデル別買い目」タブに表示します。
      </div>
      <div class="bet-summary">
        <div class="card"><div class="label">Race Count</div><div class="value" id="betRaceCount">-</div></div>
        <div class="card"><div class="label">Mode</div><div class="value">旧診断Plan</div></div>
        <div class="card"><div class="label">旧診断Decision</div><div class="value" id="betDecision">-</div></div>
        <div class="card"><div class="label">最終表示Status</div><div class="value" id="betFinalStatus">-</div></div>
        <div class="card"><div class="label">旧モデル+V2</div><div class="value" id="betOldModelStatus">-</div></div>
        <div class="card"><div class="label">Focus</div><div class="value" id="betFocus">-</div></div>
      </div>
      <div class="panel">
        <div id="betRaceTabs" class="segmented-tabs"></div>
        <div class="controls">
          <label class="control"><span>レース</span><select id="betRaceSelect"></select></label>
          <label class="control"><span>券種</span><select id="betTypeSelect"><option value="ALL">全部</option><option value="単勝">単勝</option><option value="馬連">馬連</option><option value="ワイド">ワイド</option><option value="3連複">3連複</option><option value="3連単">3連単</option><option value="シナリオ押さえ">シナリオ押さえ</option><option value="広めの抑え">広めの抑え</option><option value="スコア抑え">スコア抑え</option><option value="複勝">複勝</option><option value="買い候補">買い候補</option></select></label>
        </div>
        <div class="scroll-wrap">
          <table>
            <thead><tr><th>状態</th><th>券種</th><th>候補</th><th>券面</th><th>点数</th><th>自信度</th><th>目安</th><th>理由</th></tr></thead>
            <tbody id="ticketBody"></tbody>
          </table>
        </div>
        <h2>買い目の中身</h2>
        <div id="planDetail"></div>
      </div>
    </div>

    {consensus_html}

    {win5_html}

    {old_model_v2_html}

    <div id="modelsView" class="view active">
      <div class="summary-bar">
        <div class="card"><div class="label">対象モデル</div><div class="value">{len(model_data)}</div></div>
        <div class="card"><div class="label">対象レース</div><div class="value">{df['target_race_id'].nunique()}</div></div>
        <div class="card"><div class="label">モデル別買い目</div><div class="value">{int(sum(row['buy_count'] for row in model_summary_rows)) if model_summary_rows else 0}</div></div>
      </div>
      <div class="panel">
        <div id="modelRaceTabs" class="segmented-tabs"></div>
        <div class="controls">
          <label class="control"><span>モデル</span><select id="modelTrialSelect">{model_options}</select></label>
          <label class="control"><span>レース</span><select id="modelRaceSelect"></select></label>
          <label class="control"><span>表示</span><select id="modelBetTypeSelect"><option value="ALL">全部</option><option value="sanrenpuku">3連複</option><option value="単勝">単勝</option><option value="馬連">馬連</option><option value="ワイド">ワイド</option><option value="3連単">3連単</option><option value="シナリオ押さえ">シナリオ押さえ</option><option value="広めの抑え">広めの抑え</option><option value="スコア抑え">スコア抑え</option></select></label>
        </div>
        <div class="scroll-wrap">{model_summary_table}</div>
        <h2>モデル別のレース型 / 推奨判定分布</h2>
        <div class="notice-panel">
          各モデルが同じ週末レースに対して、診断パイプライン由来の old_diagnosis_type / recommendation / buy_decision をどう持ったかを集計しています。
          画面の主表示型は上部の display_race_type_distribution を確認してください。
        </div>
        <div class="scroll-wrap">{model_distribution_table}</div>
        <h2>モデル比較</h2>
        <div class="controls">
          <label class="control"><span>比較レース</span><select id="modelCompareRaceSelect"></select></label>
        </div>
        <div id="modelToggleList" class="toggle-list"></div>
        <div id="modelCompareGrid" class="compare-grid"></div>
        <h2>モデルごとの買い目</h2>
        <div class="bet-summary">
          <div class="card"><div class="label">Model</div><div class="value" id="modelName">-</div></div>
          <div class="card"><div class="label">Race Count</div><div class="value" id="modelRaceCount">-</div></div>
          <div class="card"><div class="label">Decision</div><div class="value" id="modelDecision">-</div></div>
          <div class="card"><div class="label">Stake</div><div class="value" id="modelStake">-</div></div>
        </div>
        <div class="scroll-wrap">
          <table>
            <thead><tr><th>状態</th><th>区分</th><th>券種</th><th>買い目</th><th>馬番</th><th>stake</th><th>自信度</th><th>理由</th></tr></thead>
            <tbody id="modelTicketBody"></tbody>
          </table>
        </div>
        <h2>レースの中身</h2>
        <div id="modelPlanDetail"></div>
      </div>
    </div>

    <div id="improvedView" class="view">
      <div class="notice-panel">
        改善適用タブは結果判定後のレシピ評価用です。このビューでは旧診断買い目タブに、出走前に使える候補セットと押さえを残しています。
      </div>
    </div>
    {fast_execution_html}
  </div>
  <script>
    (function() {{
      const summaryRows = {json.dumps(summary_view.fillna("").to_dict(orient="records"), ensure_ascii=False)};
      const detailRows = {json.dumps(detail_view.fillna("").to_dict(orient="records"), ensure_ascii=False)};
      const detailColumns = {json.dumps(list(detail_view.columns), ensure_ascii=False)};
      const visibleColumns = {json.dumps(visible_cols, ensure_ascii=False)};
      const compactColumns = {json.dumps(compact_cols, ensure_ascii=False)};
      const scoreColumns = {json.dumps(score_cols, ensure_ascii=False)};
      const columnLabels = {json.dumps(column_labels, ensure_ascii=False)};
      const raceOptions = {json.dumps(race_options, ensure_ascii=False)};
      const plans = {json.dumps(plans, ensure_ascii=False)};
      const modelData = {json.dumps(browser_model_data, ensure_ascii=False)};
      const oldModelV2BetDetails = {json.dumps(browser_old_model_v2_bet_details, ensure_ascii=False)};

      const daySelect = document.getElementById('daySelect');
      const raceSelect = document.getElementById('raceSelect');
      const betRaceSelect = document.getElementById('betRaceSelect');
      const sortSelect = document.getElementById('sortSelect');
      const sortDir = document.getElementById('sortDir');
      const horseSearch = document.getElementById('horseSearch');
      const detailHead = document.getElementById('detailHead');
      const detailBody = document.getElementById('detailBody');
      const raceMeta = document.getElementById('raceMeta');
      const raceType = document.getElementById('raceType');
      const oldDiagnosisType = document.getElementById('oldDiagnosisType');
      const finalDisplayStatus = document.getElementById('finalDisplayStatus');
      const recommendation = document.getElementById('recommendation');
      const actionRaceType = document.getElementById('actionRaceType');
      const actionRaceLevels = document.getElementById('actionRaceLevels');
      const top1Hit = document.getElementById('top1Hit');
      const maeRank = document.getElementById('maeRank');
      const top1Popularity = document.getElementById('top1Popularity');
      const top1Odds = document.getElementById('top1Odds');
      const confidenceScore = document.getElementById('confidenceScore');
      const raceConfidenceScore = document.getElementById('raceConfidenceScore');
      const oldModelRaceNote = document.getElementById('oldModelRaceNote');
      const columnGrid = document.getElementById('columnGrid');
      const betTypeSelect = document.getElementById('betTypeSelect');
      const ticketBody = document.getElementById('ticketBody');
      const planDetail = document.getElementById('planDetail');
      const betDecision = document.getElementById('betDecision');
      const betFinalStatus = document.getElementById('betFinalStatus');
      const betOldModelStatus = document.getElementById('betOldModelStatus');
      const betRaceCount = document.getElementById('betRaceCount');
      const betFocus = document.getElementById('betFocus');
      const oldModelFilterSelect = document.getElementById('oldModelFilterSelect');
      const oldModelRaceSelect = document.getElementById('oldModelRaceSelect');
      const oldModelActionStatusSelect = document.getElementById('oldModelActionStatusSelect');
      const oldModelFilterSummaryBody = document.getElementById('oldModelFilterSummaryBody');
      const oldModelRaceSummaryBody = document.getElementById('oldModelRaceSummaryBody');
      const oldModelRaceSummaryBottomBody = document.getElementById('oldModelRaceSummaryBottomBody');
      const oldModelBetDetailBody = document.getElementById('oldModelBetDetailBody');
      const oldModelBetDetailCount = document.getElementById('oldModelBetDetailCount');
      const oldModelRaceDetailCount = document.getElementById('oldModelRaceDetailCount');
      const oldModelFilterValue = document.getElementById('oldModelFilterValue');
      const oldModelRaceValue = document.getElementById('oldModelRaceValue');
      const oldModelSelectedBetCount = document.getElementById('oldModelSelectedBetCount');
      const oldModelSelectedOriginalStake = document.getElementById('oldModelSelectedOriginalStake');
      const oldModelSelectedAdjustedStake = document.getElementById('oldModelSelectedAdjustedStake');
      const oldModelSelectedStatusCounts = document.getElementById('oldModelSelectedStatusCounts');
      const modelTrialSelect = document.getElementById('modelTrialSelect');
      const modelRaceSelect = document.getElementById('modelRaceSelect');
      const modelBetTypeSelect = document.getElementById('modelBetTypeSelect');
      const modelTicketBody = document.getElementById('modelTicketBody');
      const modelPlanDetail = document.getElementById('modelPlanDetail');
      const modelName = document.getElementById('modelName');
      const modelRaceCount = document.getElementById('modelRaceCount');
      const modelDecision = document.getElementById('modelDecision');
      const modelStake = document.getElementById('modelStake');
      const compareRaceTabs = document.getElementById('compareRaceTabs');
      const betRaceTabs = document.getElementById('betRaceTabs');
      const modelRaceTabs = document.getElementById('modelRaceTabs');
      const modelCompareRaceSelect = document.getElementById('modelCompareRaceSelect');
      const modelToggleList = document.getElementById('modelToggleList');
      const modelCompareGrid = document.getElementById('modelCompareGrid');
      const copyUrlBtn = document.getElementById('copyUrlBtn');
      const tabs = Array.from(document.querySelectorAll('.tab'));
      const columnPresetButtons = Array.from(document.querySelectorAll('[data-column-preset]'));
      const views = {{
        compare: document.getElementById('compareView'),
        bets: document.getElementById('betsView'),
        models: document.getElementById('modelsView'),
        improved: document.getElementById('improvedView'),
        consensus: document.getElementById('consensusView'),
        win5: document.getElementById('win5View'),
        oldModelV2: document.getElementById('oldModelV2View'),
      }};
      const storageKey = {json.dumps(storage_key, ensure_ascii=False)};
      let visibleSet = new Set(visibleColumns);
      let selectedModelIds = new Set(modelData.map((m) => String(m.trial_id)));

      function escapeHtml(value) {{
        return String(value ?? '').replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;').replaceAll("'", '&#39;');
      }}
      function toNumber(value) {{
        const n = Number(value);
        return Number.isFinite(n) ? n : null;
      }}
      function fmt(value) {{
        if (value === null || value === undefined || value === '') return '';
        const n = toNumber(value);
        if (n !== null) return n.toFixed(4).replace(/0+$/, '').replace(/\\.$/, '');
        return String(value);
      }}
      function badgeLevel(score) {{
        const n = Number(score);
        if (!Number.isFinite(n)) return '抑え';
        if (n >= 0.85) return '本命';
        if (n >= 0.70) return '推奨';
        if (n >= 0.55) return '注目';
        return '抑え';
      }}
      function badgeClass(label) {{
        if (label === '本命') return 'badge badge-high';
        if (label === '推奨') return 'badge badge-mid';
        if (label === '注目') return 'badge badge-low';
        return 'badge badge-low';
      }}
      function statusBadge(label) {{
        const cls = label === '本線' ? 'badge-high' : label === '参考あり' ? 'badge-mid' : label === 'action候補あり' ? 'badge-mid' : label === '旧モデル+V2候補あり' ? 'badge-mid' : label === '減額候補' ? 'badge-mid' : label === '除外候補' ? 'badge-low' : label === '完全見送り' ? 'badge-low' : label === 'DB診断不可' ? 'badge-low' : label === '見送り' ? 'badge-low' : 'badge-mid';
        return `<span class="badge ${{cls}}">${{escapeHtml(label)}}</span>`;
      }}
      function currentSetStatus(plan, setIndex, setKind) {{
        if ((plan.buy_decision || '') !== '買い') return '参考あり';
        if (setKind === 'ticket') return '本線';
        return '参考';
      }}
      function modelBetStatus(bet, race) {{
        if (bet.reduced_by_rule) return '減額候補';
        if (bet.removed_by_rule) return '除外候補';
        if (bet.is_reference || bet.group === 'reference_main') return 'モデル別参考';
        if ((race.buy_decision || '') !== '買い') return '見送り';
        if (bet.group === 'main') return '本線';
        return '参考';
      }}
      function normalizeItems(value) {{
        if (!Array.isArray(value)) return value ? [String(value)] : [];
        if (value.length === 1 && Array.isArray(value[0])) return value[0].map((x) => String(x));
        return value.map((x) => Array.isArray(x) ? x.join(' / ') : String(x));
      }}
      function listText(value, separator = ' / ') {{
        return normalizeItems(value).filter(Boolean).join(separator);
      }}
      function labelFor(col) {{
        return columnLabels[col] || col;
      }}
      function shortRaceLabel(label) {{
        const text = String(label || '');
        return text.replace(/^\\d{{4}}-\\d{{2}}-\\d{{2}}\\s+/, '');
      }}
      function colClass(col) {{
        return `col-${{String(col).replaceAll('_', '-')}} col-${{String(col)}}`;
      }}
      function renderSegmentedTabs(root, items, activeValue, onSelect) {{
        if (!root) return;
        root.innerHTML = items.map((item) => {{
          const active = String(item.value) === String(activeValue) ? ' active' : '';
          return `<button type="button" class="segmented-tab${{active}}" data-value="${{escapeHtml(item.value)}}">${{escapeHtml(item.label)}}</button>`;
        }}).join('');
        root.querySelectorAll('button').forEach((button) => {{
          button.addEventListener('click', () => onSelect(button.dataset.value || ''));
        }});
      }}
      function uniqueDays() {{
        return Array.from(new Set(summaryRows.map((row) => String(row.race_date || '').trim()).filter(Boolean))).sort();
      }}
      function selectedDay() {{
        return daySelect ? String(daySelect.value || 'ALL') : 'ALL';
      }}
      function raceDateOf(raceId) {{
        const row = summaryRows.find((item) => String(item.race_id || '') === String(raceId || ''));
        return row ? String(row.race_date || '') : '';
      }}
      function visiblePlansForDay() {{
        const day = selectedDay();
        return day === 'ALL' ? plans : plans.filter((p) => String(p.race_date || raceDateOf(p.race_id)) === day);
      }}
      function renderRaceOptions() {{
        const days = uniqueDays();
        if (daySelect) {{
          const currentDay = selectedDay();
          daySelect.innerHTML = '<option value="ALL">全日</option>' + days.map((day) => `<option value="${{escapeHtml(day)}}">${{escapeHtml(day)}}</option>`).join('');
          daySelect.value = currentDay === 'ALL' || days.includes(currentDay) ? currentDay : 'ALL';
        }}
        const day = selectedDay();
        const visibleRaceOptions = day === 'ALL' ? raceOptions : raceOptions.filter((r) => String(r.race_date || '') === day);
        const visiblePlans = visiblePlansForDay();
        const currentRace = raceSelect.value;
        const currentBetRace = betRaceSelect.value;
        const currentModelRace = modelRaceSelect.value;
        raceSelect.innerHTML = visibleRaceOptions.map((r) => `<option value="${{escapeHtml(r.race_id)}}">${{escapeHtml(r.label)}}</option>`).join('');
        betRaceSelect.innerHTML = visiblePlans.map((p) => `<option value="${{escapeHtml(p.race_id)}}">${{escapeHtml(p.race_label)}}</option>`).join('');
        modelRaceSelect.innerHTML = visiblePlans.map((p) => `<option value="${{escapeHtml(p.race_id)}}">${{escapeHtml(p.race_label)}}</option>`).join('');
        if (modelCompareRaceSelect) modelCompareRaceSelect.innerHTML = visiblePlans.map((p) => `<option value="${{escapeHtml(p.race_id)}}">${{escapeHtml(p.race_label)}}</option>`).join('');
        if (visibleRaceOptions.length) {{
          raceSelect.value = visibleRaceOptions.some((r) => String(r.race_id) === String(currentRace)) ? currentRace : visibleRaceOptions[0].race_id;
        }}
        if (visiblePlans.length) {{
          betRaceSelect.value = visiblePlans.some((p) => String(p.race_id) === String(currentBetRace)) ? currentBetRace : visiblePlans[0].race_id;
          modelRaceSelect.value = visiblePlans.some((p) => String(p.race_id) === String(currentModelRace)) ? currentModelRace : visiblePlans[0].race_id;
          if (modelCompareRaceSelect) modelCompareRaceSelect.value = modelRaceSelect.value;
        }}
        const tabItems = visibleRaceOptions.map((r) => ({{ value: r.race_id, label: shortRaceLabel(r.race_label || r.label || r.race_id) }}));
        renderSegmentedTabs(compareRaceTabs, tabItems, raceSelect.value, (value) => {{
          raceSelect.value = value;
          renderComparison();
        }});
        renderSegmentedTabs(betRaceTabs, tabItems, betRaceSelect.value, (value) => {{
          betRaceSelect.value = value;
          renderBets();
        }});
        renderSegmentedTabs(modelRaceTabs, tabItems, modelRaceSelect.value, (value) => {{
          modelRaceSelect.value = value;
          if (modelCompareRaceSelect) modelCompareRaceSelect.value = value;
          renderModelBets();
          renderModelCompare();
        }});
      }}
      function renderHead() {{
        detailHead.innerHTML = detailColumns.map(col => `<th class="${{colClass(col)}}" data-col="${{escapeHtml(col)}}">${{escapeHtml(labelFor(col))}}</th>`).join('');
      }}
      function renderColumnPicker() {{
        columnGrid.innerHTML = detailColumns.map((col) => {{
          const checked = visibleSet.has(col) ? 'checked' : '';
          return `<label><input type="checkbox" data-col="${{escapeHtml(col)}}" ${{checked}}> ${{escapeHtml(labelFor(col))}}</label>`;
        }}).join('');
        columnGrid.querySelectorAll('input').forEach((el) => {{
          el.addEventListener('change', () => {{
            const col = el.dataset.col;
            if (!col) return;
            if (el.checked) visibleSet.add(col); else visibleSet.delete(col);
            applyColumnVisibility();
          }});
        }});
      }}
      function persistColumns() {{
        try {{ localStorage.setItem(storageKey, JSON.stringify(Array.from(visibleSet))); }} catch (e) {{}}
      }}
      function restoreColumns() {{
        try {{
          const raw = localStorage.getItem(storageKey);
          if (!raw) return;
          const parsed = JSON.parse(raw);
          if (Array.isArray(parsed) && parsed.length) {{
            visibleSet = new Set(parsed.filter((x) => detailColumns.includes(x)));
          }}
        }} catch (e) {{}}
      }}
      function setVisibleColumns(columns) {{
        visibleSet = new Set(columns.filter((col) => detailColumns.includes(col)));
        persistColumns();
        applyColumnVisibility();
      }}
      function applyColumnVisibility() {{
        detailHead.querySelectorAll('th').forEach((th) => th.classList.toggle('col-hidden', !visibleSet.has(th.dataset.col)));
        detailBody.querySelectorAll('tr').forEach((row) => {{
          row.querySelectorAll('td').forEach((td) => td.classList.toggle('col-hidden', !visibleSet.has(td.dataset.col)));
        }});
        columnGrid.querySelectorAll('input').forEach((el) => el.checked = visibleSet.has(el.dataset.col));
      }}
      function updateSummary(raceId) {{
        const row = summaryRows.find(r => String(r.race_id || '') === String(raceId));
        if (!row) return;
        raceMeta.textContent = `${{row.race_date || ''}} ${{row.race_label || ''}} / ${{row.race_id || ''}}`;
        raceType.textContent = `${{row.display_race_type || row.action_race_type || row.old_diagnosis_type || '-'}}`;
        if (oldDiagnosisType) oldDiagnosisType.textContent = `${{row.old_diagnosis_type || '-'}}`;
        if (finalDisplayStatus) finalDisplayStatus.innerHTML = statusBadge(row.final_display_status || '-');
        recommendation.textContent = `${{row.recommendation || '-'}} / ${{row.buy_decision || '-'}}`;
        actionRaceType.textContent = row.action_race_type || row.race_action_type || '-';
        actionRaceLevels.textContent = `conf ${{fmt(row.race_confidence)}} / chaos ${{row.race_chaos_level || '-'}} / value ${{row.race_value_level || '-'}} / risk ${{row.race_risk_level || '-'}}`;
        top1Hit.textContent = row.top1_horse || '-';
        maeRank.textContent = fmt(row.top1_score);
        top1Popularity.textContent = fmt(row.top1_popularity);
        top1Odds.textContent = fmt(row.top1_odds);
        confidenceScore.textContent = `${{fmt(row.core_candidate_count)}} / ${{fmt(row.partner_candidate_count)}}`;
        raceConfidenceScore.textContent = `${{fmt(row.thin_pick_count)}} / ${{fmt(row.cut_candidate_count)}}`;
        const oldBits = [];
        if (row.old_model_baseline_bet_count !== '' && row.old_model_baseline_bet_count !== undefined) oldBits.push(`旧モデル買い目あり ${{fmt(row.old_model_baseline_bet_count)}}点`);
        if (row.reduce_if_weak_v2_stake !== '' && row.reduce_if_weak_v2_stake !== undefined) oldBits.push(`adjusted stake ${{fmt(row.reduce_if_weak_v2_stake)}}`);
        if (row.reduce_if_weak_v2_reduced_bet_count !== '' && row.reduce_if_weak_v2_reduced_bet_count !== undefined) oldBits.push(`reduce_if_weak_v2対象あり / 減額買い目数 ${{fmt(row.reduce_if_weak_v2_reduced_bet_count)}}点`);
        if (row.skip_if_v2_cut_removed_bet_count !== '' && row.skip_if_v2_cut_removed_bet_count !== undefined) oldBits.push(`除外買い目数 ${{fmt(row.skip_if_v2_cut_removed_bet_count)}}点`);
        if (row.reduce_reason_pure_rank_9plus !== '' && row.reduce_reason_pure_rank_9plus !== undefined) oldBits.push(`理由 pure_rank>=9:${{fmt(row.reduce_reason_pure_rank_9plus)}} / V2 cut:${{fmt(row.reduce_reason_v2_cut)}} / risk高:${{fmt(row.reduce_reason_risk_high)}} / その他:${{fmt(row.reduce_reason_other)}}`);
        if (oldModelRaceNote) {{
          oldModelRaceNote.textContent = oldBits.length ? oldBits.join(' / ') : 'このレースに一致する旧モデル+V2減額のrace_id別集計はありません。全体評価は「旧モデル+V2減額」タブで確認してください。';
        }}
      }}
      function renderComparison() {{
        const raceId = raceSelect.value;
        const query = (horseSearch.value || '').trim().toLowerCase();
        const sortKey = sortSelect.value;
        const dir = sortDir.value;
        updateSummary(raceId);
        const rows = detailRows.filter(r => String(r.target_race_id || '') === String(raceId) && (!query || String(r.horse_name || '').toLowerCase().includes(query) || String(r.horse_no || '').includes(query)));
        rows.sort((a, b) => {{
          const av = a[sortKey];
          const bv = b[sortKey];
          const an = toNumber(av);
          const bn = toNumber(bv);
          let cmp = 0;
          if (an !== null && bn !== null) cmp = an - bn;
          else cmp = String(av ?? '').localeCompare(String(bv ?? ''), 'ja');
          return dir === 'asc' ? cmp : -cmp;
        }});
        detailBody.innerHTML = rows.map(row => {{
          const cells = detailColumns.map(col => {{
            let val = row[col];
            if (col === 'recommendation_type') val = `<span class="rec rec-${{String(row[col] || 'neutral').includes('軸') ? 'axis' : String(row[col] || '').includes('相手') ? 'partner' : String(row[col] || '').includes('拾う') ? 'bonus' : String(row[col] || '').includes('不安') ? 'warning' : String(row[col] || '').includes('消し') ? 'reject' : 'neutral'}}">${{escapeHtml(String(row[col] || ''))}}</span>`;
            else val = escapeHtml(fmt(row[col]));
            return `<td class="${{colClass(col)}}" data-col="${{escapeHtml(col)}}">${{val}}</td>`;
          }}).join('');
          return `<tr>${{cells}}</tr>`;
        }}).join('');
        applyColumnVisibility();
        renderSegmentedTabs(compareRaceTabs, raceOptions.map((r) => ({{ value: r.race_id, label: shortRaceLabel(r.race_label || r.label || r.race_id) }})), raceId, (value) => {{
          raceSelect.value = value;
          renderComparison();
        }});
      }}
      function currentBetPlan() {{
        return plans.find((p) => String(p.race_id) === String(betRaceSelect.value || '')) || plans[0];
      }}
      function renderBets() {{
        const plan = currentBetPlan();
        if (!plan) return;
        const raceRow = summaryRows.find(r => String(r.race_id || '') === String(plan.race_id || '')) || {{}};
        betDecision.textContent = plan.buy_decision || '-';
        betDecision.className = plan.buy_decision === '買い' ? 'value buy-yes' : 'value buy-no';
        if (betFinalStatus) betFinalStatus.innerHTML = statusBadge(raceRow.final_display_status || (plan.buy_decision === '買い' ? '本線' : '完全見送り'));
        const oldModelBits = [];
        if (raceRow.old_model_baseline_bet_count !== '' && raceRow.old_model_baseline_bet_count !== undefined) oldModelBits.push(`旧モデル ${{fmt(raceRow.old_model_baseline_bet_count)}}点`);
        if (raceRow.reduce_if_weak_v2_reduced_bet_count !== '' && raceRow.reduce_if_weak_v2_reduced_bet_count !== undefined) oldModelBits.push(`減額 ${{fmt(raceRow.reduce_if_weak_v2_reduced_bet_count)}}点`);
        if (raceRow.skip_if_v2_cut_removed_bet_count !== '' && raceRow.skip_if_v2_cut_removed_bet_count !== undefined) oldModelBits.push(`除外 ${{fmt(raceRow.skip_if_v2_cut_removed_bet_count)}}点`);
        if (betOldModelStatus) betOldModelStatus.textContent = oldModelBits.join(' / ') || '-';
        betRaceCount.textContent = String(plans.length);
        betFocus.textContent = (plan.focus_horses || []).join(' / ') || '-';
        const allSets = [
          ...(plan.ticket_sets || []).map((s) => ({{...s, _setKind: 'ticket'}})),
          ...(plan.scenario_sets || []).map((s) => ({{...s, _setKind: 'scenario'}})),
          ...(plan.hedge_sets || []).map((s) => ({{...s, _setKind: 'hedge'}})),
          ...(plan.score_suppress_sets || []).map((s) => ({{...s, _setKind: 'score'}})),
        ];
        const filter = betTypeSelect.value;
        const sets = filter === 'ALL' ? allSets : allSets.filter(x => x.bet_type === filter);
        ticketBody.innerHTML = sets.map(s => `
          <tr>
            <td>${{statusBadge(currentSetStatus(plan, 0, s._setKind))}}</td>
            <td>${{escapeHtml(s.bet_type)}}</td>
            <td>${{escapeHtml(listText(s.horse_numbers))}}</td>
            <td>${{escapeHtml((s.tickets || []).join(' / '))}}</td>
            <td>${{escapeHtml(String(s.ticket_count ?? 0))}}</td>
            <td>${{fmt(s.confidence_score)}}</td>
            <td><span class="${{badgeClass(badgeLevel(s.confidence_score))}}">${{escapeHtml(badgeLevel(s.confidence_score))}}</span></td>
            <td>${{escapeHtml(s.rationale || '')}}</td>
          </tr>
        `).join('') || `<tr><td colspan="8" class="muted">このレースは ${{escapeHtml(plan.buy_decision || '見送り')}} です。参考買い目がある場合も実購入指示ではありません。</td></tr>`;
        planDetail.innerHTML = `
          <div class="race-card">
            <div class="race-card-header">
              <div>
                <div class="race-card-title">${{escapeHtml(plan.race_label || '')}}</div>
                <div class="muted">旧診断: ${{escapeHtml(plan.race_type || '')}} / ${{escapeHtml(plan.recommendation || '')}} / ${{escapeHtml(plan.buy_reason || '')}}</div>
              </div>
              <div>${{statusBadge(raceRow.final_display_status || (plan.buy_decision === '買い' ? '本線' : '完全見送り'))}}</div>
            </div>
            <div class="notice-panel">旧診断Decision: ${{escapeHtml(plan.buy_decision || '-')}} / 最終表示Status: ${{escapeHtml(raceRow.final_display_status || '-')}} / 旧モデル+V2: ${{escapeHtml(oldModelBits.join(' / ') || '該当なし')}}</div>
            ${{plan.buy_decision === '買い' ? '' : '<div class="notice-panel">旧診断は買い条件未達です。下の候補セットは実購入指示ではなく、参考表示または構造確認用です。action layer型と旧モデル+V2候補は比較タブ/旧モデル+V2減額タブで分けて確認してください。</div>'}}
            <div class="ticket-block">
              <div class="ticket-title">狙い馬 <span class="badge badge-mid">推奨</span></div>
              <div class="ticket-list">${{escapeHtml((plan.focus_horses || []).join(' / ') || '-')}}</div>
            </div>
            <div class="ticket-block">
              <div class="ticket-title">穴候補 <span class="badge badge-low">抑え</span></div>
              <div class="ticket-list">${{escapeHtml((plan.hole_horses || []).join(' / ') || '-')}}</div>
            </div>
            <div class="ticket-block">
              <div class="ticket-title">候補セット <span class="badge badge-low">優先順</span></div>
              <div class="ticket-list">${{escapeHtml((plan.ticket_sets || []).map(s => `${{s.title}}: ${{listText(s.horse_numbers)}}`).join('\\n') || '-')}}</div>
            </div>
            <div class="ticket-block">
              <div class="ticket-title">シナリオ押さえ <span class="badge badge-mid">別枠</span></div>
              <div class="ticket-list">${{escapeHtml((plan.scenario_sets || []).map(s => `${{s.title}}: ${{listText(s.horse_numbers)}}`).join('\\n') || '-')}}</div>
              <div class="ticket-list">${{escapeHtml((plan.scenario_sets || []).map(s => `${{s.title}}: ${{(s.tickets || []).join(' / ')}}`).join('\\n') || '-')}}</div>
            </div>
            <div class="ticket-block">
              <div class="ticket-title">広めの抑え <span class="badge badge-low">優先順</span></div>
              <div class="ticket-list">${{escapeHtml((plan.hedge_sets || []).map(s => `${{s.title}}: ${{listText(s.horse_numbers)}}`).join(', ') || '-')}}</div>
              <div class="ticket-list">${{escapeHtml((plan.hedge_sets || []).map(s => `${{s.title}}: ${{(s.tickets || []).join(' / ')}}`).join(', ') || '-')}}</div>
            </div>
            <div class="ticket-block">
              <div class="ticket-title">スコア抑え <span class="badge badge-low">合成上位</span></div>
              <div class="ticket-list">${{escapeHtml((plan.score_suppress_sets || []).map(s => `${{s.title}}: ${{listText(s.horse_numbers)}}`).join(', ') || '-')}}</div>
              <div class="ticket-list">${{escapeHtml((plan.score_suppress_sets || []).map(s => `${{s.title}}: ${{(s.tickets || []).join(' / ')}}`).join(', ') || '-')}}</div>
            </div>
            ${{(plan.ticket_sets || []).map(s => `
              <div class="ticket-block">
                <div class="ticket-title">${{escapeHtml(s.bet_type)}}: ${{escapeHtml(s.title)}} / 点数 ${{s.ticket_count}} <span class="${{badgeClass(badgeLevel(s.confidence_score))}}">${{escapeHtml(badgeLevel(s.confidence_score))}}</span></div>
                <div class="ticket-list">${{escapeHtml(listText(s.horse_numbers) || '-')}}</div>
                <div class="ticket-list">${{escapeHtml((s.tickets || []).join('\\n'))}}</div>
                <div class="muted">${{escapeHtml(s.rationale || '')}}</div>
              </div>
            `).join('')}}
            ${{(plan.scenario_sets || []).map(s => `
              <div class="ticket-block">
                <div class="ticket-title">${{escapeHtml(s.bet_type)}}: ${{escapeHtml(s.title)}} / 点数 ${{s.ticket_count}} <span class="${{badgeClass(badgeLevel(s.confidence_score))}}">${{escapeHtml(badgeLevel(s.confidence_score))}}</span></div>
                <div class="ticket-list">${{escapeHtml(listText(s.horse_numbers) || '-')}}</div>
                <div class="ticket-list">${{escapeHtml((s.tickets || []).join('\\n'))}}</div>
                <div class="muted">${{escapeHtml(s.rationale || '')}}</div>
              </div>
            `).join('')}}
            ${{(plan.hedge_sets || []).map(s => `
              <div class="ticket-block">
                <div class="ticket-title">${{escapeHtml(s.bet_type)}}: ${{escapeHtml(s.title)}} / 点数 ${{s.ticket_count}} <span class="${{badgeClass(badgeLevel(s.confidence_score))}}">${{escapeHtml(badgeLevel(s.confidence_score))}}</span></div>
                <div class="ticket-list">${{escapeHtml(listText(s.horse_numbers) || '-')}}</div>
                <div class="ticket-list">${{escapeHtml((s.tickets || []).join('\\n'))}}</div>
                <div class="muted">${{escapeHtml(s.rationale || '')}}</div>
              </div>
            `).join('')}}
            ${{(plan.score_suppress_sets || []).map(s => `
              <div class="ticket-block">
                <div class="ticket-title">${{escapeHtml(s.bet_type)}}: ${{escapeHtml(s.title)}} / 点数 ${{s.ticket_count}} <span class="${{badgeClass(badgeLevel(s.confidence_score))}}">${{escapeHtml(badgeLevel(s.confidence_score))}}</span></div>
                <div class="ticket-list">${{escapeHtml(listText(s.horse_numbers) || '-')}}</div>
                <div class="ticket-list">${{escapeHtml((s.tickets || []).join('\\n'))}}</div>
                <div class="muted">${{escapeHtml(s.rationale || '')}}</div>
              </div>
            `).join('')}}
          </div>
        `;
        renderSegmentedTabs(betRaceTabs, visiblePlansForDay().map((p) => ({{ value: p.race_id, label: shortRaceLabel(p.race_label || p.race_id) }})), plan.race_id, (value) => {{
          betRaceSelect.value = value;
          renderBets();
        }});
      }}
      function currentModel() {{
        return modelData.find((x) => String(x.trial_id) === String(modelTrialSelect?.value)) || modelData[0];
      }}
      function currentModelRace() {{
        const m = currentModel();
        const selectedRaceId = String(modelRaceSelect?.value || '');
        return ((m && m.races) || []).find((race) => String(race.race_id) === selectedRaceId) || (m && m.races ? m.races[0] : null);
      }}
      function renderModelRaceOptions() {{
        if (!modelTrialSelect || !modelRaceSelect) return;
        const visiblePlans = visiblePlansForDay();
        const currentRaceId = modelRaceSelect.value || (visiblePlans[0] ? visiblePlans[0].race_id : '');
        modelRaceSelect.innerHTML = visiblePlans.map((p) => `<option value="${{escapeHtml(p.race_id)}}">${{escapeHtml(p.race_label || '')}}</option>`).join('');
        modelRaceSelect.value = visiblePlans.some((p) => String(p.race_id) === String(currentRaceId)) ? currentRaceId : (visiblePlans[0] ? visiblePlans[0].race_id : '');
        if (modelCompareRaceSelect) {{
          modelCompareRaceSelect.innerHTML = visiblePlans.map((p) => `<option value="${{escapeHtml(p.race_id)}}">${{escapeHtml(p.race_label || '')}}</option>`).join('');
          modelCompareRaceSelect.value = modelRaceSelect.value;
        }}
      }}
      function renderModelToggles() {{
        if (!modelToggleList) return;
        modelToggleList.innerHTML = modelData.map((m) => {{
          const checked = selectedModelIds.has(String(m.trial_id)) ? 'checked' : '';
          return `<label class="toggle-chip"><input type="checkbox" data-model-id="${{escapeHtml(String(m.trial_id))}}" ${{checked}}> ${{escapeHtml(m.trial_label)}} / ${{escapeHtml(m.class)}}</label>`;
        }}).join('');
        modelToggleList.querySelectorAll('input').forEach((input) => {{
          input.addEventListener('change', () => {{
            const key = String(input.dataset.modelId || '');
            if (!key) return;
            if (input.checked) selectedModelIds.add(key); else selectedModelIds.delete(key);
            renderModelCompare();
          }});
        }});
      }}
      function renderModelCompare() {{
        if (!modelCompareGrid) return;
        const raceId = String(modelCompareRaceSelect?.value || modelRaceSelect?.value || '');
        const activeModels = modelData.filter((m) => selectedModelIds.has(String(m.trial_id)));
        if (!raceId || !activeModels.length) {{
          modelCompareGrid.innerHTML = '<div class="notice-panel">比較対象のモデルがありません。</div>';
          return;
        }}
        const cards = activeModels.map((m) => {{
          const race = ((m.races || []).find((r) => String(r.race_id) === raceId)) || null;
          if (!race) return '';
          const bets = (race.bets || []).slice(0, 8);
          const hiddenText = Number(race.hidden_bet_count || 0) > 0 ? `\nほか ${{race.hidden_bet_count}} 件はCSVに保存済み` : '';
          return `
            <article class="model-compare-card">
              <div class="race-card-header">
                <div>
                  <div class="race-card-title">${{escapeHtml(m.trial_label || '')}} / ${{escapeHtml(m.class || '')}}</div>
                  <div class="muted">${{escapeHtml(race.race_label || '')}}</div>
                  <div class="muted">${{escapeHtml(race.race_type || '')}} / ${{escapeHtml(race.recommendation || '')}} / ${{escapeHtml(race.buy_reason || '')}}</div>
                </div>
                <div class="badge badge-mid">${{escapeHtml(race.buy_decision || '-')}}</div>
              </div>
              <div class="summary-bar compact">
                <div class="card"><div class="label">Stake</div><div class="value">${{fmt(race.stake)}}</div></div>
                <div class="card"><div class="label">Buy Count</div><div class="value">${{escapeHtml(String(race.buy_count ?? 0))}}</div></div>
                <div class="card"><div class="label">Purchase Rate</div><div class="value">${{fmt(m.purchase_rate)}}</div></div>
                <div class="card"><div class="label">Forward ROI</div><div class="value">${{fmt(m.forward_roi_2026)}}</div></div>
              </div>
              <div class="ticket-block">
                <div class="ticket-title">狙い馬</div>
                <div class="ticket-list">${{escapeHtml((race.focus_horses || []).join(' / ') || '-')}}</div>
              </div>
              <div class="ticket-block">
                <div class="ticket-title">買い目上位</div>
                <div class="ticket-list">${{escapeHtml((bets.map((b) => `${{b.group_label || b.group || ''}}:${{b.bet_type || ''}}:${{b.ticket || ''}}`).join('\\n') + hiddenText) || race.empty_reason || '-')}}</div>
              </div>
            </article>
          `;
        }}).filter(Boolean);
        modelCompareGrid.innerHTML = cards.join('') || '<div class="notice-panel">このレースで比較できるモデルがありません。</div>';
        renderSegmentedTabs(modelRaceTabs, plans.map((p) => ({{ value: p.race_id, label: shortRaceLabel(p.race_label || p.race_id) }})), raceId, (value) => {{
          modelRaceSelect.value = value;
          if (modelCompareRaceSelect) modelCompareRaceSelect.value = value;
          renderModelBets();
          renderModelCompare();
        }});
      }}
      function renderModelBets() {{
        if (!modelTrialSelect || !modelRaceSelect || !modelTicketBody) return;
        const m = currentModel();
        const race = currentModelRace();
        if (!m || !race) {{
          modelTicketBody.innerHTML = '<tr><td colspan="8" class="muted">モデル別買い目がありません。</td></tr>';
          return;
        }}
        modelName.textContent = `${{m.trial_label}} / ${{m.class}}`;
        modelRaceCount.textContent = String((m.races || []).length);
        modelDecision.textContent = race.buy_decision || '-';
        modelStake.textContent = fmt(race.stake);
        const filter = modelBetTypeSelect.value;
        const bets = (race.bets || []).filter((b) => filter === 'ALL' || b.bet_type === filter || b.group_label === filter);
        const emptyMessage = race.empty_reason || 'このモデルはこのレースで買い目なしです。';
        const hiddenNotice = Number(race.hidden_bet_count || 0) > 0
          ? `<tr><td colspan="8" class="muted">表示を軽くするため、このレースの残り ${{escapeHtml(String(race.hidden_bet_count))}} 件はCSV側に保存しています。</td></tr>`
          : '';
        const ticketHtml = bets.map((b) => `
          <tr>
            <td>${{statusBadge(modelBetStatus(b, race))}}</td>
            <td>${{escapeHtml(b.group_label || b.group || '')}}</td>
            <td>${{escapeHtml(b.bet_type || '')}}</td>
            <td>${{escapeHtml(b.ticket || '')}}</td>
            <td>${{escapeHtml(b.horse_numbers || '')}}</td>
            <td>${{fmt(b.stake)}}</td>
            <td>${{fmt(b.confidence_score)}}</td>
            <td>${{escapeHtml(b.rationale || '')}}</td>
          </tr>
        `).join('');
        modelTicketBody.innerHTML = ticketHtml
          ? ticketHtml + hiddenNotice
          : `<tr><td colspan="8" class="muted">${{escapeHtml(emptyMessage)}} / 参考本線は買い指示ではなくモデル構造確認用です。</td></tr>`;
        modelPlanDetail.innerHTML = `
          <div class="race-card">
            <div class="race-card-header">
              <div>
                <div class="race-card-title">${{escapeHtml(race.race_label || '')}}</div>
                <div class="muted">旧診断: ${{escapeHtml(race.race_type || '')}} / ${{escapeHtml(race.recommendation || '')}} / ${{escapeHtml(race.buy_reason || '')}}</div>
              </div>
              <div>${{statusBadge(race.buy_decision === '買い' ? '本線' : '見送り')}}</div>
            </div>
            ${{race.buy_decision === '買い' ? '' : '<div class="notice-panel">このモデル別買い目は、見送りレースでの参考表示です。実購入指示ではありません。</div>'}}
            <div class="ticket-block">
              <div class="ticket-title">モデル情報</div>
              <div class="ticket-list">
                recipe: ${{escapeHtml(m.recipe_name || '')}}<br>
                purchase_rate: ${{fmt(m.purchase_rate)}}<br>
                forward_roi_2026: ${{fmt(m.forward_roi_2026)}}<br>
                combined_roi_2025_2026: ${{fmt(m.combined_roi_2025_2026)}}<br>
                stake_dependency_label: ${{escapeHtml(m.stake_dependency_label || '')}}<br>
                oper_class: ${{escapeHtml(m.operational_class || '')}}
              </div>
            </div>
            <div class="ticket-block">
              <div class="ticket-title">狙い馬</div>
              <div class="ticket-list">${{escapeHtml((race.focus_horses || []).join(' / ') || '-')}}</div>
            </div>
            <div class="ticket-block">
              <div class="ticket-title">穴候補</div>
              <div class="ticket-list">${{escapeHtml((race.hole_horses || []).join(' / ') || '-')}}</div>
            </div>
          </div>
        `;
        if (modelCompareRaceSelect) modelCompareRaceSelect.value = race.race_id || modelCompareRaceSelect.value;
        renderSegmentedTabs(modelRaceTabs, plans.map((p) => ({{ value: p.race_id, label: shortRaceLabel(p.race_label || p.race_id) }})), race.race_id, (value) => {{
          modelRaceSelect.value = value;
          if (modelCompareRaceSelect) modelCompareRaceSelect.value = value;
          renderModelBets();
          renderModelCompare();
        }});
      }}
      function uniqueSorted(values) {{
        return Array.from(new Set(values.filter((v) => v !== null && v !== undefined && String(v).trim() !== '').map((v) => String(v)))).sort((a, b) => a.localeCompare(b, 'ja'));
      }}
      function sumRows(rows, key) {{
        return rows.reduce((acc, row) => {{
          const n = toNumber(row[key]);
          return acc + (n === null ? 0 : n);
        }}, 0);
      }}
      function renderOldModelV2Controls() {{
        if (!oldModelFilterSelect || !oldModelRaceSelect) return;
        const filters = uniqueSorted(oldModelV2BetDetails.map((row) => row.filter_name || '-'));
        const currentFilter = oldModelFilterSelect.value || 'ALL';
        oldModelFilterSelect.innerHTML = '<option value="ALL">全部</option>' + filters.map((filter) => `<option value="${{escapeHtml(filter)}}">${{escapeHtml(filter)}}</option>`).join('');
        oldModelFilterSelect.value = filters.includes(currentFilter) ? currentFilter : (filters.includes('reduce_if_weak_v2') ? 'reduce_if_weak_v2' : 'ALL');

        const rowsForFilter = oldModelFilterSelect.value === 'ALL'
          ? oldModelV2BetDetails
          : oldModelV2BetDetails.filter((row) => String(row.filter_name || '-') === oldModelFilterSelect.value);
        const races = uniqueSorted(rowsForFilter.map((row) => row.race_id || '-'));
        const currentRace = oldModelRaceSelect.value || (races[0] || '');
        oldModelRaceSelect.innerHTML = races.map((raceId) => {{
          const row = rowsForFilter.find((item) => String(item.race_id || '') === raceId) || {{}};
          return `<option value="${{escapeHtml(raceId)}}">${{escapeHtml(row.race_label || raceId)}}</option>`;
        }}).join('');
        oldModelRaceSelect.value = races.includes(currentRace) ? currentRace : (races[0] || '');
        if (oldModelBetDetailCount) oldModelBetDetailCount.textContent = String(oldModelV2BetDetails.length);
        if (oldModelRaceDetailCount) oldModelRaceDetailCount.textContent = String(uniqueSorted(oldModelV2BetDetails.map((row) => row.race_id)).length);
      }}
      function renderOldModelV2() {{
        if (!oldModelBetDetailBody) return;
        renderOldModelV2Controls();
        const selectedFilter = oldModelFilterSelect?.value || 'ALL';
        const selectedRace = oldModelRaceSelect?.value || '';
        const selectedStatus = oldModelActionStatusSelect?.value || 'ALL';
        const filtered = oldModelV2BetDetails.filter((row) => selectedFilter === 'ALL' || String(row.filter_name || '-') === selectedFilter);
        const raceFiltered = filtered.filter((row) => String(row.race_id || '') === String(selectedRace || ''));
        const detailRowsForView = raceFiltered.filter((row) => selectedStatus === 'ALL' || String(row.action_status || '') === selectedStatus);
        if (oldModelFilterValue) oldModelFilterValue.textContent = selectedFilter;
        const selectedRaceLabel = (raceFiltered[0] && (raceFiltered[0].race_label || raceFiltered[0].race_id)) || selectedRace || '-';
        if (oldModelRaceValue) oldModelRaceValue.textContent = selectedRaceLabel;
        if (oldModelSelectedBetCount) oldModelSelectedBetCount.textContent = String(raceFiltered.length);
        if (oldModelSelectedOriginalStake) oldModelSelectedOriginalStake.textContent = fmt(sumRows(raceFiltered, 'original_stake'));
        if (oldModelSelectedAdjustedStake) oldModelSelectedAdjustedStake.textContent = fmt(sumRows(raceFiltered, 'adjusted_stake'));
        if (oldModelSelectedStatusCounts) {{
          const reduced = raceFiltered.filter((row) => row.action_status === '減額').length;
          const removed = raceFiltered.filter((row) => row.action_status === '除外').length;
          const remain = raceFiltered.filter((row) => row.action_status !== '減額' && row.action_status !== '除外').length;
          oldModelSelectedStatusCounts.textContent = `${{reduced}} / ${{removed}} / ${{remain}}`;
        }}

        const byFilter = new Map();
        oldModelV2BetDetails.forEach((row) => {{
          const key = String(row.filter_name || '-');
          const rows = byFilter.get(key) || [];
          rows.push(row);
          byFilter.set(key, rows);
        }});
        if (oldModelFilterSummaryBody) {{
          oldModelFilterSummaryBody.innerHTML = Array.from(byFilter.entries()).sort((a, b) => a[0].localeCompare(b[0], 'ja')).map(([filterName, rows]) => `
            <tr>
              <td>${{escapeHtml(filterName)}}</td>
              <td>${{rows.length}}</td>
              <td>${{uniqueSorted(rows.map((row) => row.race_id)).length}}</td>
              <td>${{fmt(sumRows(rows, 'original_stake'))}}</td>
              <td>${{fmt(sumRows(rows, 'adjusted_stake'))}}</td>
              <td>${{rows.filter((row) => row.action_status === '減額').length}}</td>
              <td>${{rows.filter((row) => row.action_status === '除外').length}}</td>
            </tr>
          `).join('') || '<tr><td colspan="7" class="muted">旧モデル+V2のbet-level明細がありません。</td></tr>';
        }}

        const byRace = new Map();
        filtered.forEach((row) => {{
          const key = String(row.race_id || '-');
          const rows = byRace.get(key) || [];
          rows.push(row);
          byRace.set(key, rows);
        }});
        const raceSummaryHtml = Array.from(byRace.entries()).sort((a, b) => a[0].localeCompare(b[0], 'ja')).slice(0, 200).map(([raceId, rows]) => {{
            const first = rows[0] || {{}};
            const reduced = rows.filter((row) => row.action_status === '減額').length;
            const removed = rows.filter((row) => row.action_status === '除外').length;
            const remain = rows.filter((row) => row.action_status !== '減額' && row.action_status !== '除外').length;
            const selectedClass = String(raceId) === String(selectedRace || '') ? ' selected-row' : '';
            return `
              <tr class="selectable-row${{selectedClass}}" data-race-id="${{escapeHtml(raceId)}}">
                <td><button class="inline-action" type="button" data-race-id="${{escapeHtml(raceId)}}">表示</button> ${{escapeHtml(raceId)}}</td>
                <td>${{escapeHtml(first.race_label || raceId)}}</td>
                <td>${{rows.length}}</td>
                <td>${{fmt(sumRows(rows, 'original_stake'))}}</td>
                <td>${{fmt(sumRows(rows, 'adjusted_stake'))}}</td>
                <td>${{reduced}}</td>
                <td>${{removed}}</td>
                <td>${{remain}}</td>
                <td>${{escapeHtml(first.race_action_type || '-')}}</td>
              </tr>
            `;
          }}).join('') || '<tr><td colspan="9" class="muted">選択filterにrace別明細がありません。</td></tr>';
        [oldModelRaceSummaryBody, oldModelRaceSummaryBottomBody].filter(Boolean).forEach((body) => {{
          body.innerHTML = raceSummaryHtml;
          body.querySelectorAll('[data-race-id]').forEach((el) => {{
            el.addEventListener('click', (event) => {{
              const raceId = event.currentTarget.getAttribute('data-race-id');
              if (raceId && oldModelRaceSelect) {{
                oldModelRaceSelect.value = raceId;
                renderOldModelV2();
              }}
            }});
          }});
        }});

        oldModelBetDetailBody.innerHTML = detailRowsForView.map((row) => `
          <tr>
            <td>${{escapeHtml(row.race_id || '')}}</td>
            <td>${{escapeHtml(row.race_label || '')}}</td>
            <td>${{escapeHtml(row.filter_name || '')}}</td>
            <td>${{escapeHtml(row.bet_type || '')}}</td>
            <td>${{escapeHtml(row.ticket || '')}}</td>
            <td>${{escapeHtml(row.horse_numbers || '')}}</td>
            <td>${{fmt(row.original_stake)}}</td>
            <td>${{fmt(row.adjusted_stake)}}</td>
            <td>${{statusBadge(row.action_status || '通常')}}</td>
            <td>${{escapeHtml(row.reduce_reason || '')}}</td>
            <td>${{escapeHtml(row.horse_action_labels || '')}}</td>
            <td>${{fmt(row.pure_rank_max)}}</td>
            <td>${{escapeHtml(row.race_action_type || '')}}</td>
          </tr>
        `).join('') || '<tr><td colspan="13" class="muted">選択レースの買い目明細がありません。</td></tr>';
      }}
      function setTab(name) {{
        tabs.forEach((tab) => tab.classList.toggle('active', tab.dataset.tab === name));
        Object.entries(views).forEach(([k, el]) => el.classList.toggle('active', k === name));
        if (name === 'bets') renderBets();
        if (name === 'models') renderModelBets();
        if (name === 'oldModelV2') renderOldModelV2();
      }}

      restoreColumns();
      renderRaceOptions();
      renderHead();
      renderColumnPicker();
      renderComparison();
      renderBets();
      renderModelRaceOptions();
      renderModelToggles();
      renderModelBets();
      renderModelCompare();
      renderOldModelV2();
      daySelect?.addEventListener('change', () => {{
        renderRaceOptions();
        renderComparison();
        renderBets();
        renderModelRaceOptions();
        renderModelBets();
        renderModelCompare();
      }});
      raceSelect.addEventListener('change', renderComparison);
      sortSelect.addEventListener('change', renderComparison);
      sortDir.addEventListener('change', renderComparison);
      horseSearch.addEventListener('input', renderComparison);
      betRaceSelect.addEventListener('change', renderBets);
      betTypeSelect.addEventListener('change', renderBets);
      oldModelFilterSelect?.addEventListener('change', renderOldModelV2);
      oldModelRaceSelect?.addEventListener('change', renderOldModelV2);
      oldModelActionStatusSelect?.addEventListener('change', renderOldModelV2);
      modelTrialSelect?.addEventListener('change', () => {{
        renderModelRaceOptions();
        renderModelBets();
        renderModelCompare();
      }});
      modelRaceSelect?.addEventListener('change', () => {{
        if (modelCompareRaceSelect) modelCompareRaceSelect.value = modelRaceSelect.value;
        renderModelBets();
        renderModelCompare();
      }});
      modelCompareRaceSelect?.addEventListener('change', () => {{
        modelRaceSelect.value = modelCompareRaceSelect.value;
        renderModelBets();
        renderModelCompare();
      }});
      modelBetTypeSelect?.addEventListener('change', renderModelBets);
      tabs.forEach((tab) => tab.addEventListener('click', () => setTab(tab.dataset.tab)));
      columnPresetButtons.forEach((button) => {{
        button.addEventListener('click', () => {{
          const preset = button.dataset.columnPreset;
          if (preset === 'compact') setVisibleColumns(compactColumns);
          if (preset === 'score') setVisibleColumns(scoreColumns);
          if (preset === 'all') setVisibleColumns(detailColumns);
        }});
      }});
      copyUrlBtn.addEventListener('click', async () => {{
        try {{
          await navigator.clipboard.writeText(window.location.href);
          copyUrlBtn.textContent = 'コピー済み';
          setTimeout(() => copyUrlBtn.textContent = 'URLをコピー', 1200);
        }} catch (e) {{
          copyUrlBtn.textContent = 'コピー失敗';
          setTimeout(() => copyUrlBtn.textContent = 'URLをコピー', 1200);
        }}
      }});
    }})();
  </script>
</body>
</html>
"""


def main() -> int:
    args = parse_args()
    engine = create_engine(args.psql_url)
    csv_path = Path(args.csv)
    df = load_weekend_data(engine, csv_path, _target_dates(args.start_date, args.end_date))
    if args.start_date:
        df.attrs["start_date"] = args.start_date
    if args.end_date:
        df.attrs["end_date"] = args.end_date
    if args.shutuba_csv:
        df = merge_shutuba_data(df, Path(args.shutuba_csv))
        if args.start_date:
            df.attrs["start_date"] = args.start_date
        if args.end_date:
            df.attrs["end_date"] = args.end_date
    if not args.skip_diagnosis_pipeline:
        df = apply_weekend_diagnosis_pipeline(
            engine,
            df,
            args.diagnosis_simulations,
            longshot_normalization=args.longshot_normalization,
        )
    df = apply_weekend_reference_algorithms(engine, df)
    df.attrs["allow_old_diagnosis_fallback"] = bool(args.allow_old_diagnosis_fallback)
    html_text = render_html(df, args.title, Path(args.candidate_csv))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html_text, encoding="utf-8")
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
