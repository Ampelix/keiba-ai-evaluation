from __future__ import annotations

import pandas as pd

from .config import WeekendDashboardConfig
from .features.distance import distance_block
from .features.uncertainty import uncertainty_block
from .io.csv_io import read_csv, write_csv
from .io.snapshots import build_distance_risk_snapshot, build_market_snapshot, join_distance_risk_snapshot, join_market_snapshot
from .schema.columns import ACTION_LAYER_COLUMNS
from .scoring.labels import first_pass_label, legacy_hint
from .scoring.market_adjusted import market_adjusted_score, market_gap_score
from .scoring.probability_block import probability_block_score
from .scoring.pure_rank import pure_rank_score


def merge_shutuba(legacy: pd.DataFrame, shutuba: pd.DataFrame | None) -> pd.DataFrame:
    if shutuba is None or shutuba.empty:
        return legacy
    out = legacy.copy()
    out["target_race_id"] = out["target_race_id"].astype(str)
    out["horse_id"] = out["horse_id"].astype(str)
    shutuba = shutuba.copy()
    shutuba["target_race_id"] = shutuba["target_race_id"].astype(str)
    shutuba["horse_id"] = shutuba["horse_id"].astype(str)
    keep = ["target_race_id", "horse_id", "frame_no", "horse_no", "sex_age", "jockey", "odds", "popularity"]
    for col in keep:
        if col not in shutuba.columns:
            shutuba[col] = ""
    merged = out.merge(shutuba[keep], on=["target_race_id", "horse_id"], how="left", suffixes=("", "_shutuba"))
    for col in ["frame_no", "horse_no", "sex_age", "jockey", "odds", "popularity"]:
        alt = f"{col}_shutuba"
        if alt not in merged.columns:
            continue
        base = merged[col] if col in merged.columns else pd.Series("", index=merged.index)
        base_text = base.astype(str).str.strip()
        alt_text = merged[alt].astype(str).str.strip()
        needs = base.isna() | base_text.isin(["", "0", "00", "0.0", "nan", "None"])
        has_alt = merged[alt].notna() & ~alt_text.isin(["", "0", "00", "0.0", "nan", "None"])
        merged[col] = base.where(~(needs & has_alt), merged[alt])
        merged = merged.drop(columns=[alt], errors="ignore")
    return merged


def build_v2_frame(df: pd.DataFrame, cfg: WeekendDashboardConfig) -> pd.DataFrame:
    out = df.copy()
    out["target_race_id"] = out["target_race_id"].astype(str)
    out["horse_id"] = out["horse_id"].astype(str)
    if "race_name" not in out.columns:
        out["race_name"] = out.get("race", "")
    if "race_date" not in out.columns:
        out["race_date"] = out["target_race_id"].map(lambda rid: cfg.start_date if str(rid)[8:10] == "11" else cfg.end_date if str(rid)[8:10] == "12" else "")
    if "field_size" not in out.columns:
        out["field_size"] = out.groupby("target_race_id")["horse_id"].transform("count")

    dist = distance_block(out)
    uncertainty = uncertainty_block(out)
    out["distance_risk_score"] = dist["distance_risk_component"]
    out["uncertainty_score"] = uncertainty["uncertainty_component"]
    out["risk_uncertainty_component"] = out["uncertainty_score"] * 0.62
    out["risk_distance_component"] = out["distance_risk_score"] * 0.28
    out["risk_cluster_confidence_component"] = pd.NA
    out["risk_asof_component"] = pd.NA
    out["risk_total_before_cap"] = out["risk_uncertainty_component"] + out["risk_distance_component"] + dist["distance_cut_component"] * 0.10
    out["risk_score"] = out["risk_total_before_cap"].clip(0, 1)
    out["risk_rule_trace"] = (
        "risk_score=uncertainty_score*0.62 + distance_risk_score*0.28 + distance_cut_flag*0.10; "
        "cluster/as-of components not wired in V2"
    )

    out["pure_rank_score"] = pure_rank_score(out)
    out["pure_rank_in_race"] = out.groupby("target_race_id")["pure_rank_score"].rank(method="min", ascending=False).astype(int)
    out["probability_block_score"] = probability_block_score(out)
    out["market_gap_score"] = market_gap_score(out, out["pure_rank_score"])
    out["market_adjusted_score"] = market_adjusted_score(
        out["pure_rank_score"], out["probability_block_score"], out["market_gap_score"], out["risk_score"]
    )
    out["market_adjusted_rank_in_race"] = out.groupby("target_race_id")["market_adjusted_score"].rank(method="min", ascending=False).astype(int)

    out["first_pass_label"] = first_pass_label(out)
    out["betting_hint_legacy"] = legacy_hint(out["first_pass_label"])
    out["recommendation_type"] = out.get("recommendation_type", out["first_pass_label"])
    out["feature_asof"] = "as-of unknown; source database/report snapshot"
    if "odds_source" not in out.columns:
        out["odds_source"] = "unknown"
    out["odds_source"] = out["odds_source"].fillna("unknown")
    for col, default in [
        ("odds_snapshot_at", "unknown"),
        ("popularity_snapshot_at", "unknown"),
        ("odds_fetch_run_id", "unknown"),
        ("fetch_run_id", "unknown"),
        ("market_snapshot_phase", "unknown"),
        ("market_snapshot_status", "unknown"),
        ("db_table_source", ""),
        ("shutuba_fetch_run_id", f"shutuba_{cfg.stem}_local_csv"),
        ("jvlink_sync_run_id", "unknown"),
        ("distance_risk_reason", "unknown"),
        ("distance_risk_source", "unknown"),
        ("distance_risk_version", "unknown"),
    ]:
        if col not in out.columns:
            out[col] = default
        else:
            out[col] = out[col].fillna(default)
    out["cluster_stats_asof"] = "as-of unknown; cluster assignment snapshot"
    out["cluster_training_cutoff_date"] = "unknown"
    out["cluster_sample_size"] = pd.to_numeric(out.get("cluster_count"), errors="coerce") if "cluster_count" in out.columns else pd.NA
    out["cluster_source_version"] = "unknown"
    out["model_version"] = cfg.model_version
    out["score_version"] = cfg.score_version
    out["v2_explanation"] = out.apply(explain_horse, axis=1)
    return out


def explain_horse(row: pd.Series) -> str:
    bits = []
    if row.get("market_gap_score", 0) >= 0.55:
        bits.append("モデル評価に対して市場人気が低く、market_gap_scoreが高い")
    if row.get("pure_rank_in_race", 99) <= 3:
        bits.append("pure_rankが上位")
    if row.get("risk_score", 0) >= 0.55:
        bits.append("risk_scoreが高く、軸より相手観察寄り")
    if row.get("probability_block_score", 0) >= 0.6:
        bits.append("3着内系の確率ブロックが高い")
    if not bits:
        bits.append("first-passでは中立評価")
    return " / ".join(bits)


def action_layer_frame(v2: pd.DataFrame) -> pd.DataFrame:
    out = v2.copy()
    out["race_id"] = out["target_race_id"].astype(str)
    if "race_date" not in out.columns:
        out["race_date"] = ""
    if "distance_cut_flag" not in out.columns:
        out["distance_cut_flag"] = False
    for col in ACTION_LAYER_COLUMNS:
        if col not in out.columns:
            out[col] = ""
    return out[ACTION_LAYER_COLUMNS].copy()


def build_and_write_v2(cfg: WeekendDashboardConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    legacy = read_csv(cfg.legacy_rank_csv)
    shutuba = read_csv(cfg.legacy_shutuba_csv) if cfg.legacy_shutuba_csv.exists() else None
    legacy = merge_shutuba(legacy, shutuba)
    if cfg.use_existing_market_snapshot and cfg.market_snapshot_csv.exists():
        market_snapshot = read_csv(cfg.market_snapshot_csv)
    else:
        market_snapshot, _market_report = build_market_snapshot(legacy, shutuba, cfg)
        write_csv(market_snapshot, cfg.market_snapshot_csv)
    distance_snapshot, _distance_report = build_distance_risk_snapshot(legacy, cfg)
    write_csv(distance_snapshot, cfg.distance_risk_snapshot_csv)
    legacy = join_market_snapshot(legacy, market_snapshot)
    legacy = join_distance_risk_snapshot(legacy, distance_snapshot)
    v2 = build_v2_frame(legacy, cfg)
    write_csv(v2, cfg.v2_rank_csv)
    action = action_layer_frame(v2)
    write_csv(action, cfg.action_layer_csv)
    return v2, action
