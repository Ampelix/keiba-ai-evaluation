#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text


DEFAULT_PSQL_URL = ""


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build past-date market artifact from DB historical odds/popularity.")
    ap.add_argument("--start-date", required=True)
    ap.add_argument("--end-date", required=True)
    ap.add_argument("--psql-url", default=os.getenv("PSQL_URL") or os.getenv("DATABASE_URL") or DEFAULT_PSQL_URL)
    ap.add_argument("--shutuba-csv", type=Path, default=None)
    ap.add_argument("--output", type=Path, default=None)
    return ap.parse_args()


def _stem(start_date: str, end_date: str) -> str:
    return f"{start_date}_{end_date}"


def _race_ids_from_shutuba(path: Path | None) -> list[str]:
    if path is None or not path.exists():
        return []
    frame = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    race_col = "target_race_id" if "target_race_id" in frame.columns else "race_id" if "race_id" in frame.columns else ""
    if not race_col:
        return []
    return sorted(frame[race_col].dropna().astype(str).unique().tolist())


def build_market(psql_url: str, start_date: str, end_date: str, race_ids: list[str]) -> pd.DataFrame:
    race_filter = ""
    params: dict[str, object] = {"start_date": start_date, "end_date": end_date}
    if race_ids:
        placeholders = ", ".join(f":r{i}" for i in range(len(race_ids)))
        params.update({f"r{i}": race_id for i, race_id in enumerate(race_ids)})
        race_filter = f"and race_id in ({placeholders})"
    sql = text(
        f"""
        select
            race_id,
            race_date,
            lpad(nullif(horse_no::text, ''), 2, '0') as horse_no,
            horse_name,
            odds as historical_odds,
            popularity as historical_popularity,
            'historical_results'::text as market_source,
            'v_entries'::text as market_provenance
        from v_entries
        where race_date between :start_date and :end_date
          {race_filter}
          and odds is not null
          and popularity is not null
        order by race_date, race_id, nullif(horse_no::text, '')::int nulls last
        """
    )
    engine = create_engine(psql_url, future=True)
    with engine.connect() as conn:
        out = pd.read_sql(sql, conn, params=params)
    if out.empty:
        sql2 = text(
            f"""
            select
                race_id,
                race_date,
                lpad(nullif(horse_no::text, ''), 2, '0') as horse_no,
                horse_name,
                odds as historical_odds,
                popularity as historical_popularity,
                'historical_results'::text as market_source,
                'v_race_results'::text as market_provenance
            from v_race_results
            where race_date between :start_date and :end_date
              {race_filter}
              and odds is not null
              and popularity is not null
            order by race_date, race_id, nullif(horse_no::text, '')::int nulls last
            """
        )
        with engine.connect() as conn:
            out = pd.read_sql(sql2, conn, params=params)
    if out.empty and race_ids:
        sql3 = text(
            f"""
            select
                rr.race_id,
                tm.race_date,
                lpad(nullif(row.value ->> '馬 番', ''), 2, '0') as horse_no,
                coalesce(row.value ->> 'horse_name', row.value ->> '馬名') as horse_name,
                nullif(row.value ->> '単勝', '') as historical_odds,
                nullif(row.value ->> '人 気', '') as historical_popularity,
                'historical_results'::text as market_source,
                'raw_race_results'::text as market_provenance
            from raw_race_results rr
            join target_race_metadata tm
              on tm.target_race_id = rr.race_id
            cross join lateral jsonb_array_elements(rr.data) as row(value)
            where tm.race_date between :start_date and :end_date
              {race_filter.replace("race_id", "rr.race_id")}
              and jsonb_typeof(rr.data) = 'array'
              and nullif(row.value ->> '馬 番', '') is not null
              and nullif(row.value ->> '単勝', '') is not null
              and nullif(row.value ->> '人 気', '') is not null
            order by
                tm.race_date,
                rr.race_id,
                nullif(row.value ->> '馬 番', '')::int nulls last
            """
        )
        with engine.connect() as conn:
            out = pd.read_sql(sql3, conn, params=params)
    if out.empty:
        return pd.DataFrame(
            columns=[
                "race_id",
                "race_date",
                "horse_no",
                "horse_name",
                "historical_odds",
                "historical_popularity",
                "market_source",
                "market_provenance",
            ]
        )
    out["race_id"] = out["race_id"].astype(str)
    out["horse_no"] = out["horse_no"].fillna("").astype(str)
    out["historical_odds"] = pd.to_numeric(out["historical_odds"], errors="coerce")
    out["historical_popularity"] = pd.to_numeric(out["historical_popularity"], errors="coerce")
    return out.drop_duplicates(["race_id", "horse_no"], keep="first")


def main() -> int:
    args = parse_args()
    stem = _stem(args.start_date, args.end_date)
    shutuba = args.shutuba_csv or Path(f"reports/weekend/weekend_shutuba_{stem}.csv")
    output = args.output or Path(f"outputs/weekend/market_from_historical_results_{stem}.csv")
    race_ids = _race_ids_from_shutuba(shutuba)
    out = build_market(args.psql_url, args.start_date, args.end_date, race_ids)
    output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output, index=False, encoding="utf-8-sig")
    odds = int(pd.to_numeric(out.get("historical_odds"), errors="coerce").notna().sum()) if not out.empty else 0
    pop = int(pd.to_numeric(out.get("historical_popularity"), errors="coerce").notna().sum()) if not out.empty else 0
    print(f"historical_market={output} rows={len(out)} races={out['race_id'].nunique() if not out.empty else 0} odds={odds} popularity={pop}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
