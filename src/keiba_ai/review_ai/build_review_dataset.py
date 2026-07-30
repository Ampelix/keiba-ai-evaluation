from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, cast

import pandas as pd
from sqlalchemy import text

from keiba_ai.review_ai.common import (
    backtest_root,
    distance_band,
    dump_json,
    field_size_band,
    load_oof_predictions,
    maybe_create_engine,
    popularity_band,
    rank_within_race,
    review_root,
    safe_prob_to_odds,
    save_artifact_frame,
)


def _load_reference_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    base = Path("artifacts/keiba_ai/realdata_full/adapted")
    races = pd.read_parquet(base / "races.parquet")
    entries = pd.read_parquet(base / "entries.parquet")
    results = pd.read_parquet(base / "race_results.parquet")
    return races, entries, results


def _load_market_entries(year_from: int, year_to: int) -> pd.DataFrame:
    engine = cast(Any, maybe_create_engine())
    if engine is None:
        return pd.DataFrame(columns=["race_id", "horse_id", "odds", "popularity", "body_weight"])
    try:
        with engine.connect() as conn:
            rows = pd.read_sql_query(
                text(
                    """
                    select race_id, horse_id, odds, popularity, body_weight
                    from v_entries
                    where extract(year from race_date) between :year_from and :year_to
                    """
                ),
                conn,
                params={"year_from": year_from, "year_to": year_to},
            )
    except Exception:  # noqa: BLE001
        return pd.DataFrame(columns=["race_id", "horse_id", "odds", "popularity", "body_weight"])
    rows["race_id"] = rows["race_id"].astype(str)
    rows["horse_id"] = rows["horse_id"].astype(str)
    rows["odds"] = pd.to_numeric(rows["odds"], errors="coerce")
    rows["popularity"] = pd.to_numeric(rows["popularity"], errors="coerce").astype("Int64")
    return rows


def build_review_dataset(output_dir: str | Path, source_backtest_dir: str | Path | None = None) -> pd.DataFrame:
    oof = load_oof_predictions(source_backtest_dir).copy()
    races, _entries, results = _load_reference_tables()
    oof["race_id"] = oof["race_id"].astype(str)
    oof["horse_id"] = oof["horse_id"].astype(str)
    races["race_id"] = races["race_id"].astype(str)
    results["race_id"] = results["race_id"].astype(str)
    results["horse_id"] = results["horse_id"].astype(str)
    merged = oof.merge(
        races[
            [
                "race_id",
                "race_name",
                "race_date",
                "post_time",
                "course",
                "surface",
                "distance_m",
                "going",
                "field_size",
                "race_class",
            ]
        ],
        on="race_id",
        how="left",
        suffixes=("", "_race"),
    )
    merged = merged.merge(
        results[["race_id", "horse_id", "finish_position", "finish_time"]],
        on=["race_id", "horse_id"],
        how="left",
    )
    merged = rank_within_race(merged, "probability_market", "market_rank")
    merged = rank_within_race(merged, "probability_no_market", "no_market_rank")
    merged = rank_within_race(merged, "probability", "active_rank")
    year_from = int(pd.to_datetime(merged["race_date"], utc=True).dt.year.min())
    year_to = int(pd.to_datetime(merged["race_date"], utc=True).dt.year.max())
    market_entries = _load_market_entries(year_from, year_to)
    merged = merged.merge(market_entries, on=["race_id", "horse_id"], how="left")
    for base_name in ["course", "surface", "distance_m", "going", "field_size", "race_class", "race_date", "post_time", "race_name"]:
        race_name = f"{base_name}_race"
        if base_name not in merged.columns and race_name in merged.columns:
            merged[base_name] = merged[race_name]
    merged["odds"] = merged["odds"].fillna(safe_prob_to_odds(pd.to_numeric(merged["probability_market"], errors="coerce")))
    merged["popularity"] = merged["popularity"].fillna(merged["market_rank"]).astype("Int64")
    merged["distance_band"] = merged["distance_m"].map(distance_band)
    merged["field_size_band"] = merged["field_size"].map(field_size_band)
    merged["popularity_band"] = merged["popularity"].map(popularity_band)
    merged["market_no_market_rank_gap"] = (
        pd.to_numeric(merged["no_market_rank"], errors="coerce") - pd.to_numeric(merged["market_rank"], errors="coerce")
    ).astype("Int64")
    merged["market_no_market_prob_gap"] = (
        pd.to_numeric(merged["probability_market"], errors="coerce") - pd.to_numeric(merged["probability_no_market"], errors="coerce")
    )
    race_date_ts = pd.to_datetime(merged["race_date"], utc=True, errors="coerce")
    post_time_source = merged["race_post_time"] if "race_post_time" in merged.columns else merged.get("post_time")
    post_time_ts = pd.to_datetime(post_time_source, utc=True, errors="coerce")
    merged["as_of"] = pd.concat([race_date_ts, post_time_ts], axis=1).min(axis=1) - pd.Timedelta(minutes=1)
    out_root = review_root(output_dir)
    save_artifact_frame(merged, out_root, "review_dataset_v1")
    gap_cases = merged[
        merged["is_winner"].eq(1)
        & pd.to_numeric(merged["market_rank"], errors="coerce").le(3)
        & pd.to_numeric(merged["no_market_rank"], errors="coerce").gt(5)
    ].copy()
    save_artifact_frame(gap_cases, out_root, "market_no_market_gap_cases_v1")
    dump_json(
        out_root / "review_dataset_meta_v1.json",
        {
            "n_rows": int(len(merged)),
            "n_races": int(merged["race_id"].nunique()),
            "n_horses": int(merged["horse_id"].nunique()),
            "gap_case_count": int(len(gap_cases)),
            "source_backtest_dir": str(backtest_root(source_backtest_dir)),
        },
    )
    return merged


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="artifacts/review_ai_v1")
    parser.add_argument("--source-backtest-dir", default="artifacts/keiba_ai_realdata_full_all_races/backtests/latest")
    args = parser.parse_args()
    frame = build_review_dataset(args.output_dir, args.source_backtest_dir)
    print({"total_races": int(frame["race_id"].nunique()), "total_horses": int(frame["horse_id"].nunique())})


if __name__ == "__main__":
    main()
