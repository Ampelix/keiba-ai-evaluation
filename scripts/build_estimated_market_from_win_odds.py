#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.weekend_dashboard.io.snapshots import _load_market_from_jvlink_raw  # noqa: E402


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build weekend estimated market columns from real JV-Link O1 win odds.")
    ap.add_argument("--start-date", required=True)
    ap.add_argument("--end-date", required=True)
    ap.add_argument("--shutuba-csv", default=None)
    ap.add_argument("--output", default=None)
    return ap.parse_args()


def _stem(start_date: str, end_date: str) -> str:
    return f"{start_date}_{end_date}"


def _read_shutuba(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"shutuba CSV not found: {path}")
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
    if df.empty:
        raise RuntimeError(f"shutuba CSV is empty: {path}")
    if "target_race_id" not in df.columns and "race_id" in df.columns:
        df["target_race_id"] = df["race_id"]
    if "target_race_id" not in df.columns:
        raise RuntimeError(f"target_race_id/race_id column missing: {path}")
    if "horse_no" not in df.columns:
        raise RuntimeError(f"horse_no column missing: {path}")
    return df


def _normalize_horse_no(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric.map(lambda value: str(int(value)) if pd.notna(value) else "")


def _infer_race_date_from_id(race_id: object, start_date: str, end_date: str) -> str:
    text = str(race_id)
    if len(text) >= 10:
        day_code = text[8:10]
        if day_code == "11":
            return start_date
        if day_code == "12":
            return end_date
    return ""


def build_estimated_market(start_date: str, end_date: str, shutuba_csv: Path) -> pd.DataFrame:
    shutuba = _read_shutuba(shutuba_csv)
    race_ids = sorted(shutuba["target_race_id"].dropna().astype(str).unique().tolist())
    market, status = _load_market_from_jvlink_raw(race_ids)
    base = shutuba.copy()
    base["race_id"] = base["target_race_id"].astype(str)
    base["horse_no"] = _normalize_horse_no(base["horse_no"])
    if "race_date" not in base.columns:
        base["race_date"] = ""
    race_date_text = base["race_date"].fillna("").astype(str).str.strip()
    missing_date = race_date_text.isin(["", "nan", "NaN", "None"])
    base.loc[missing_date, "race_date"] = base.loc[missing_date, "race_id"].map(
        lambda race_id: _infer_race_date_from_id(race_id, start_date, end_date)
    )
    if "horse_name" not in base.columns:
        base["horse_name"] = ""

    out = base[["race_id", "race_date", "horse_no", "horse_name"]].drop_duplicates(
        ["race_id", "horse_no"], keep="first"
    )
    if market.empty:
        out["win_odds"] = pd.NA
        out["real_popularity"] = pd.NA
        out["estimated_popularity"] = pd.NA
        out["diagnosis_popularity"] = pd.NA
        out["estimated_market_source"] = "missing"
        out["estimated_market_provenance"] = status
        out["odds_source"] = "missing"
        out["popularity_source"] = "missing"
        return out

    market = market.copy()
    market["race_id"] = market["race_id"].astype(str)
    market["horse_no"] = _normalize_horse_no(market["horse_no"])
    market["win_odds"] = pd.to_numeric(market["odds"], errors="coerce")
    market["real_popularity"] = pd.to_numeric(market.get("popularity"), errors="coerce")
    market.loc[~market["win_odds"].gt(0), "win_odds"] = pd.NA
    market = market.sort_values(["race_id", "horse_no"]).drop_duplicates(["race_id", "horse_no"], keep="first")
    keep_cols = ["race_id", "horse_no", "win_odds", "real_popularity", "source_path", "source_record_key", "fetched_at"]
    out = out.merge(market[[c for c in keep_cols if c in market.columns]], on=["race_id", "horse_no"], how="left")

    # Stable dense ranking: same odds get the same popularity estimate; horse_no sort keeps output deterministic.
    out["estimated_popularity"] = (
        out.groupby("race_id", group_keys=False)["win_odds"]
        .rank(method="dense", ascending=True)
        .where(out["win_odds"].notna())
    )
    out["diagnosis_popularity"] = out["real_popularity"].where(out["real_popularity"].notna(), out["estimated_popularity"])
    has_odds = out["win_odds"].notna()
    has_real_pop = out["real_popularity"].notna()
    has_est_pop = out["estimated_popularity"].notna()
    out["estimated_market_source"] = "missing"
    out.loc[has_odds, "estimated_market_source"] = "jvlink_raw_o1_win_odds"
    out["odds_source"] = "missing"
    out.loc[has_odds, "odds_source"] = "jvlink_raw_o1_win_odds"
    out["popularity_source"] = "missing"
    out.loc[has_est_pop, "popularity_source"] = "estimated_from_win_odds"
    out.loc[has_real_pop, "popularity_source"] = "jvlink_raw_o1_real_popularity"
    out["estimated_market_provenance"] = out.apply(
        lambda row: (
            f"{row.get('source_path', '')}|record={row.get('source_record_key', '')}|"
            f"fetched_at={row.get('fetched_at', '')}|rank_rule=dense_odds_ascending"
        )
        if pd.notna(row.get("win_odds"))
        else status,
        axis=1,
    )
    return out[
        [
            "race_id",
            "race_date",
            "horse_no",
            "horse_name",
            "win_odds",
            "real_popularity",
            "estimated_popularity",
            "diagnosis_popularity",
            "estimated_market_source",
            "estimated_market_provenance",
            "odds_source",
            "popularity_source",
        ]
    ]


def main() -> int:
    args = parse_args()
    stem = _stem(args.start_date, args.end_date)
    shutuba_csv = Path(args.shutuba_csv) if args.shutuba_csv else Path(f"reports/weekend/weekend_shutuba_{stem}.csv")
    output = Path(args.output) if args.output else Path(f"outputs/weekend/estimated_market_from_win_odds_{stem}.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    out = build_estimated_market(args.start_date, args.end_date, shutuba_csv)
    out.to_csv(output, index=False, encoding="utf-8-sig")
    odds_count = int(pd.to_numeric(out["win_odds"], errors="coerce").notna().sum())
    pop_count = int(pd.to_numeric(out["diagnosis_popularity"], errors="coerce").notna().sum())
    race_count = int(out["race_id"].nunique())
    print(f"estimated_market={output} rows={len(out)} races={race_count} win_odds={odds_count} diagnosis_popularity={pop_count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
