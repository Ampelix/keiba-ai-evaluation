from __future__ import annotations

import re
from pathlib import Path

import pandas as pd


def _extract_race_id_from_url(value: object) -> str:
    match = re.search(r"race_id=(\d+)", str(value or ""))
    return match.group(1) if match else ""


def build_race_id_map(legacy: pd.DataFrame, shutuba: pd.DataFrame | None) -> pd.DataFrame:
    base = legacy[["target_race_id", "race"]].drop_duplicates().copy()
    base["canonical_race_id"] = base["target_race_id"].astype(str)
    base["v2_race_id"] = base["target_race_id"].astype(str)
    base["race_name"] = base["race"].astype(str)
    source = pd.DataFrame()
    if shutuba is not None and not shutuba.empty:
        source = shutuba[["target_race_id", "source_url"]].drop_duplicates().copy() if "source_url" in shutuba.columns else pd.DataFrame()
    if not source.empty:
        source["target_race_id"] = source["target_race_id"].astype(str)
        source["netkeiba_race_id"] = source["source_url"].map(_extract_race_id_from_url)
        base = base.merge(source[["target_race_id", "netkeiba_race_id"]], on="target_race_id", how="left")
    else:
        base["netkeiba_race_id"] = ""
    base["netkeiba_race_id"] = base["netkeiba_race_id"].where(base["netkeiba_race_id"].astype(str).str.strip().ne(""), base["v2_race_id"])
    base["jra_race_id"] = ""
    base["jvlink_race_id"] = ""
    base["race_date"] = base["v2_race_id"].map(lambda rid: "")
    base["track"] = "unknown"
    base["race_no"] = base["v2_race_id"].astype(str).str[-2:]
    base["match_status"] = base.apply(lambda r: "exact" if str(r["v2_race_id"]) == str(r["netkeiba_race_id"]) else "mapped_from_source_url", axis=1)
    base["match_reason"] = base.apply(
        lambda r: "source_url race_id matches target_race_id" if r["match_status"] == "exact" else "netkeiba_race_id parsed from source_url",
        axis=1,
    )
    return base[
        [
            "canonical_race_id",
            "v2_race_id",
            "netkeiba_race_id",
            "jra_race_id",
            "jvlink_race_id",
            "race_date",
            "track",
            "race_no",
            "race_name",
            "match_status",
            "match_reason",
        ]
    ].copy()


def write_race_id_map(path: Path, legacy: pd.DataFrame, shutuba: pd.DataFrame | None) -> pd.DataFrame:
    out = build_race_id_map(legacy, shutuba)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, encoding="utf-8-sig")
    return out
