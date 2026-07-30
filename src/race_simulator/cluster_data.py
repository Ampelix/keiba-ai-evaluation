from __future__ import annotations

from pathlib import Path

import pandas as pd


DEFAULT_CLUSTER_ASSIGNMENTS = Path("reports/cluster_assignments.csv")


def load_cluster_assignments(path: str | Path | None = None) -> pd.DataFrame:
    cluster_path = Path(path) if path is not None else DEFAULT_CLUSTER_ASSIGNMENTS
    if not cluster_path.exists():
        return pd.DataFrame()

    df = pd.read_csv(cluster_path, dtype={"target_race_id": str, "race_id": str, "horse_id": str})
    if df.empty:
        return df

    out = df.copy()
    if "race_id" not in out.columns and "target_race_id" in out.columns:
        out["race_id"] = out["target_race_id"].astype(str)
    if "horse_id" in out.columns:
        out["horse_id"] = out["horse_id"].astype(str)
    if "race_id" in out.columns:
        out["race_id"] = out["race_id"].astype(str)

    keep = [
        "race_id",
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
    out = out[[c for c in keep if c in out.columns]].copy()
    return out


def merge_cluster_assignments(detail: pd.DataFrame, cluster_df: pd.DataFrame | None = None) -> pd.DataFrame:
    if detail.empty:
        return detail.copy()

    out = detail.copy()
    if cluster_df is None:
        cluster_df = load_cluster_assignments()
    if cluster_df is None or cluster_df.empty:
        return out
    if "race_id" not in out.columns or "horse_id" not in out.columns:
        return out

    cluster = cluster_df.copy()
    cluster["race_id"] = cluster["race_id"].astype(str)
    cluster["horse_id"] = cluster["horse_id"].astype(str)
    out["race_id"] = out["race_id"].astype(str)
    out["horse_id"] = out["horse_id"].astype(str)
    merged = out.merge(cluster, on=["race_id", "horse_id"], how="left", suffixes=("", "_cluster"))
    return merged
