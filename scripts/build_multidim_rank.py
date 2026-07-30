#!/usr/bin/env python3
"""
Build a multidimensional race ranking table from existing index and cluster outputs.

Prerequisite:
  python scripts/cluster_horse_profiles.py

Run:
  export PSQL_URL="postgresql://USER:PASSWORD@HOST:5432/DBNAME"
  python scripts/build_multidim_rank.py
  python scripts/build_multidim_rank.py --target-race-id 202605020910
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text

DEFAULT_PSQL_URL = ""
DEFAULT_CLUSTER_ASSIGNMENTS = "reports/profiles/cluster_assignments.csv"
DEFAULT_OUTPUT = "reports/profiles/multidim_rank.csv"
DEFAULT_WIN5_OUTPUT = "reports/win5/current/win5_multidim_rank.csv"
WIN5_RACE_IDS = [
    "202605020910",
    "202608030910",
    "202604010711",
    "202605020911",
    "202608030911",
]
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
    parser = argparse.ArgumentParser(description="Build multidimensional ranking from index and cluster reports.")
    parser.add_argument("--psql-url", default=os.getenv("PSQL_URL", DEFAULT_PSQL_URL))
    parser.add_argument("--cluster-assignments", default=DEFAULT_CLUSTER_ASSIGNMENTS)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--win5-output", default=DEFAULT_WIN5_OUTPUT)
    parser.add_argument("--target-race-id", action="append", default=[])
    return parser.parse_args()


def race_label(race_id: str) -> str:
    race_id = str(race_id)
    if len(race_id) < 12:
        return race_id
    venue = VENUE_MAP.get(race_id[4:6], f"場{race_id[4:6]}")
    return f"{venue}{int(race_id[10:12])}R"


def view_exists(engine, view_name: str) -> bool:
    sql = """
    select exists(
        select 1
        from information_schema.views
        where table_schema = 'public'
          and table_name = :view_name
    )
    """
    with engine.connect() as conn:
        return bool(conn.execute(text(sql), {"view_name": view_name}).scalar())


def load_index_data(engine) -> pd.DataFrame:
    sql = """
    select
        c.target_race_id,
        c.horse_id,
        c.horse_name,
        c.actual_finish_position,
        c.is_win,
        c.is_top3,
        c.past_race_count,
        c.past_time_race_count,
        c.strength_deviation,
        c.race_absolute_time_field_deviation,
        c.recent_field_adjusted_score,
        c.avg_past_field_level_score,
        c.avg_past_top5_level_score,
        c.avg_gap_to_winner_sec,
        c.combined_score,
        c.general_rank_in_race,
        c.time_field_rank_in_race,
        c.combined_rank_in_race,
        m.race_date,
        m.race_name as target_race_name
    from v_target_horse_combined_strength c
    left join target_race_metadata m
      on m.target_race_id = c.target_race_id
    """
    df = pd.read_sql(sql, engine)

    if view_exists(engine, "v_analysis_hidden_strength_rank"):
        hidden_sql = """
        select
            target_race_id,
            horse_id,
            hidden_strength_score,
            hidden_strength_rank_in_race,
            hidden_strength_type,
            hidden_strength_reason
        from v_analysis_hidden_strength_rank
        """
        hidden = pd.read_sql(hidden_sql, engine)
        df = df.merge(hidden, on=["target_race_id", "horse_id"], how="left")
    else:
        df["hidden_strength_score"] = np.nan
        df["hidden_strength_rank_in_race"] = np.nan
        df["hidden_strength_type"] = ""
        df["hidden_strength_reason"] = ""

    return df


def percentile_from_rank(rank: pd.Series, field_size: pd.Series) -> pd.Series:
    rank = pd.to_numeric(rank, errors="coerce")
    field_size = pd.to_numeric(field_size, errors="coerce")
    denom = (field_size - 1).replace(0, np.nan)
    score = 1.0 - ((rank - 1.0) / denom)
    return score.clip(0, 1).fillna(0.5)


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


def build_rank(df: pd.DataFrame, cluster_path: Path) -> pd.DataFrame:
    keep = [
        "target_race_id",
        "horse_id",
        "cluster_id",
        "cluster_probability",
        "cluster_label",
        "cluster_count",
        "cluster_win_rate",
        "cluster_top3_rate",
        "data_reliability",
        "model_win_prob",
        "model_top3_prob",
        "reason",
    ]
    if cluster_path.exists():
        clusters = pd.read_csv(cluster_path, dtype={"target_race_id": str, "horse_id": str})
        clusters = clusters[[c for c in keep if c in clusters.columns]]
    else:
        # Profile clustering is optional enrichment.  Downstream scoring uses
        # neutral defaults for these absent fields, so a fresh public checkout
        # can still generate a DB-backed weekend view.
        print(f"warning: optional cluster assignments unavailable: {cluster_path}; using neutral cluster features")
        clusters = pd.DataFrame(columns=keep)
    df = df.copy()
    df["target_race_id"] = df["target_race_id"].astype(str)
    df["horse_id"] = df["horse_id"].astype(str)
    out = df.merge(clusters, on=["target_race_id", "horse_id"], how="left")
    out["race"] = out.get("target_race_name")
    if "race" not in out.columns:
        out["race"] = out["target_race_id"].map(race_label)
    else:
        out["race"] = out["race"].fillna(out["target_race_id"].map(race_label))

    out["field_size"] = out.groupby("target_race_id")["horse_id"].transform("count")
    out["combined_rank_score"] = percentile_from_rank(out["combined_rank_in_race"], out["field_size"])
    out["general_rank_score"] = percentile_from_rank(out["general_rank_in_race"], out["field_size"])
    out["time_rank_score"] = percentile_from_rank(out["time_field_rank_in_race"], out["field_size"])
    out["hidden_rank_score"] = percentile_from_rank(out["hidden_strength_rank_in_race"], out["field_size"]).where(
        out["hidden_strength_rank_in_race"].notna(), 0.5
    )

    out["cluster_top3_score"] = minmax(out.get("cluster_top3_rate", pd.Series(index=out.index, dtype=float)))
    out["model_top3_score"] = pd.to_numeric(out.get("model_top3_prob"), errors="coerce").fillna(out["cluster_top3_score"])
    out["reliability_score"] = pd.to_numeric(out.get("data_reliability"), errors="coerce").fillna(0.5).clip(0, 1)
    out["cluster_confidence_score"] = pd.to_numeric(out.get("cluster_probability"), errors="coerce").fillna(0.5).clip(0, 1)

    out["gap_to_winner_score"] = minmax(out["avg_gap_to_winner_sec"], inverse=True)
    out["field_level_score"] = minmax(out["avg_past_field_level_score"])
    out["recent_score"] = minmax(out["recent_field_adjusted_score"])

    out["base_power_score"] = (
        out["combined_rank_score"] * 0.28
        + out["general_rank_score"] * 0.16
        + out["time_rank_score"] * 0.18
        + out["recent_score"] * 0.08
        + out["field_level_score"] * 0.06
        + out["gap_to_winner_score"] * 0.06
        + out["cluster_top3_score"] * 0.08
        + out["model_top3_score"] * 0.10
    )

    out["uncertainty_penalty"] = (
        (1.0 - out["reliability_score"]) * 0.55
        + (1.0 - out["cluster_confidence_score"]) * 0.25
        + out["combined_rank_score"].gt(0.80).astype(float)
        * out.get("cluster_label", pd.Series("", index=out.index)).astype(str).str.contains("危険").astype(float)
        * 0.20
    ).clip(0, 1)

    out["multidim_score"] = (out["base_power_score"] * (1.0 - out["uncertainty_penalty"] * 0.35)).clip(0, 1)
    out["multidim_rank"] = out.groupby("target_race_id")["multidim_score"].rank(method="min", ascending=False).astype(int)
    out["model_top3_rank"] = out.groupby("target_race_id")["model_top3_score"].rank(method="min", ascending=False).astype(int)
    out["cluster_expected_rank"] = out.groupby("target_race_id")["cluster_top3_score"].rank(method="min", ascending=False).astype(int)
    out["anomaly_risk_rank"] = out.groupby("target_race_id")["uncertainty_penalty"].rank(method="min", ascending=False).astype(int)

    out["rank_gap_combined_vs_multi"] = pd.to_numeric(out["combined_rank_in_race"], errors="coerce") - out["multidim_rank"]
    out["recommendation_type"] = np.select(
        [
            (out["multidim_rank"].le(2)) & (out["multidim_score"].ge(0.68)) & (out["reliability_score"].ge(0.67)),
            (out["multidim_rank"].le(5)) & (out["multidim_score"].ge(0.55)),
            (out["combined_rank_in_race"].gt(5)) & (out["multidim_rank"].le(5)),
            (out["combined_rank_in_race"].le(3)) & (out["uncertainty_penalty"].ge(0.35)),
            (out["multidim_rank"].gt(np.maximum(8, out["field_size"] * 0.65))) & (out["reliability_score"].ge(0.67)),
        ],
        [
            "軸候補",
            "相手候補",
            "指数以上に拾う候補",
            "高指数だが不安",
            "消し寄り",
        ],
        default="中立",
    )
    out["multidim_reason"] = out.apply(reason_text, axis=1)
    return out


def reason_text(row: pd.Series) -> str:
    reasons = []
    if row["combined_rank_score"] >= 0.8:
        reasons.append("総合上位")
    if row["time_rank_score"] >= 0.8:
        reasons.append("タイム上位")
    if row["general_rank_score"] >= 0.8:
        reasons.append("成績上位")
    if row["cluster_top3_score"] >= 0.75:
        reasons.append("クラスタ期待高")
    if row["model_top3_score"] >= 0.30:
        reasons.append("モデル3着内高")
    if row["field_level_score"] >= 0.75:
        reasons.append("相手経験高")
    if row["reliability_score"] < 0.67:
        reasons.append("データ不足")
    if row["cluster_confidence_score"] < 0.55:
        reasons.append("クラスタ境界")
    if not reasons:
        reasons.append("平均的")
    return " / ".join(reasons)


def print_report(df: pd.DataFrame, target_race_ids: list[str]) -> None:
    if target_race_ids:
        show = df[df["target_race_id"].isin(target_race_ids)]
    else:
        show = df[df["target_race_id"].isin(WIN5_RACE_IDS)]
        if show.empty:
            show = df.sort_values(["target_race_id", "multidim_rank"]).groupby("target_race_id").head(5)

    cols = [
        "race",
        "horse_name",
        "multidim_rank",
        "recommendation_type",
        "multidim_score",
        "combined_rank_in_race",
        "general_rank_in_race",
        "time_field_rank_in_race",
        "cluster_label",
        "cluster_top3_rate",
        "model_top3_prob",
        "data_reliability",
        "multidim_reason",
    ]
    show = show.sort_values(["target_race_id", "multidim_rank"])
    with pd.option_context("display.max_rows", 120, "display.max_columns", None, "display.width", 240):
        print(show[[c for c in cols if c in show.columns]].head(120).to_string(index=False))


def main() -> int:
    args = parse_args()
    cluster_path = Path(args.cluster_assignments)

    engine = create_engine(args.psql_url)
    index_df = load_index_data(engine)
    if args.target_race_id:
        target_ids = {str(race_id) for race_id in args.target_race_id}
        index_df["target_race_id"] = index_df["target_race_id"].astype(str)
        index_df = index_df[index_df["target_race_id"].isin(target_ids)].copy()
    ranked = build_rank(index_df, cluster_path)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    win5_output = Path(args.win5_output)
    win5_output.parent.mkdir(parents=True, exist_ok=True)

    cols = [
        "target_race_id",
        "race",
        "race_name",
        "horse_id",
        "horse_name",
        "field_size",
        "multidim_rank",
        "multidim_score",
        "recommendation_type",
        "combined_rank_in_race",
        "general_rank_in_race",
        "time_field_rank_in_race",
        "hidden_strength_rank_in_race",
        "model_top3_rank",
        "cluster_expected_rank",
        "anomaly_risk_rank",
        "rank_gap_combined_vs_multi",
        "cluster_id",
        "cluster_label",
        "cluster_probability",
        "cluster_top3_rate",
        "cluster_win_rate",
        "model_top3_prob",
        "model_win_prob",
        "data_reliability",
        "uncertainty_penalty",
        "combined_score",
        "strength_deviation",
        "race_absolute_time_field_deviation",
        "recent_field_adjusted_score",
        "avg_past_field_level_score",
        "avg_gap_to_winner_sec",
        "actual_finish_position",
        "is_win",
        "is_top3",
        "hidden_strength_type",
        "hidden_strength_reason",
        "multidim_reason",
    ]
    ranked[[c for c in cols if c in ranked.columns]].sort_values(
        ["target_race_id", "multidim_rank"]
    ).to_csv(output, index=False)
    ranked[ranked["target_race_id"].isin(WIN5_RACE_IDS)][[c for c in cols if c in ranked.columns]].sort_values(
        ["target_race_id", "multidim_rank"]
    ).to_csv(win5_output, index=False)

    finished = ranked[ranked["actual_finish_position"].notna()].copy()
    print("=== multidimensional rank ===")
    print(f"rows={len(ranked)} finished_rows={len(finished)} races={ranked['target_race_id'].nunique()}")
    if len(finished):
        top3_by_rank = (
            finished[finished["multidim_rank"].le(8)]
            .groupby("multidim_rank")
            .agg(count=("horse_id", "count"), win_rate=("is_win", "mean"), top3_rate=("is_top3", "mean"))
            .reset_index()
        )
        print("\n=== actual result by multidim_rank <= 8 ===")
        with pd.option_context("display.max_rows", 20, "display.width", 160):
            print(top3_by_rank.to_string(index=False))

    print("\n=== display ===")
    print_report(ranked, args.target_race_id)
    print("\n=== saved ===")
    print(output)
    print(win5_output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
