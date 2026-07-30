#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text


DEFAULT_PSQL_URL = ""


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Export weekend_shutuba CSV from DB target_race_* tables without modifying the DB."
    )
    ap.add_argument("--start-date", required=True)
    ap.add_argument("--end-date", required=True)
    ap.add_argument("--psql-url", default=os.getenv("PSQL_URL") or os.getenv("DATABASE_URL") or DEFAULT_PSQL_URL)
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--golden-output", type=Path, default=None)
    return ap.parse_args()


def _stem(start_date: str, end_date: str) -> str:
    return f"{start_date}_{end_date}"


def export_shutuba(psql_url: str, start_date: str, end_date: str) -> pd.DataFrame:
    engine = create_engine(psql_url, future=True)
    sql = text(
        """
        select
            e.target_race_id as race_id,
            m.race_date,
            m.race_name,
            jm.venue_code as course,
            jm.race_no,
            e.horse_id,
            coalesce(nullif(j.horse_name, ''), e.horse_name) as horse_name,
            coalesce(nullif(j.frame_no, ''), '') as frame_no,
            coalesce(nullif(nullif(j.horse_no, ''), '00'), '') as horse_no,
            coalesce(nullif(j.sex_age, ''), '') as sex_age,
            coalesce(nullif(j.jockey, ''), '') as jockey,
            coalesce(nullif(j.trainer, ''), '') as trainer,
            coalesce(nullif(j.body_weight, ''), '') as weight,
            coalesce(nullif(j.carried_weight, ''), '') as carried_weight,
            coalesce(nullif(jm.surface, ''), '') as surface,
            jm.distance,
            coalesce(nullif(jm.grade_code, ''), '') as class_name,
            j.odds,
            j.popularity,
            e.target_race_id,
            count(*) over (partition by e.target_race_id) as field_size,
            e.source_file as target_source_file,
            j.source_record_key as jv_source_record_key,
            j.fetched_at as jv_fetched_at
        from target_race_entries e
        join target_race_metadata m
          on m.target_race_id = e.target_race_id
        left join jv_race_entries j
          on j.race_id = e.target_race_id
         and j.horse_id = e.horse_id
        left join jv_race_metadata jm
          on jm.race_id = e.target_race_id
        where m.race_date between :start_date and :end_date
        order by
            m.race_date,
            e.target_race_id,
            case when nullif(j.horse_no, '') ~ '^[0-9]+$' then nullif(j.horse_no, '')::int else null end nulls last,
            e.horse_id
        """
    )
    with engine.connect() as conn:
        frame = pd.read_sql(sql, conn, params={"start_date": start_date, "end_date": end_date})
    if frame.empty:
        raise RuntimeError(f"no target_race_entries found in DB for {start_date}..{end_date}")
    out = frame.copy()
    out["target_race_id"] = out["target_race_id"].astype(str)
    out["horse_id"] = out["horse_id"].astype(str)
    for col in [
        "race_id",
        "horse_name",
        "frame_no",
        "horse_no",
        "sex_age",
        "jockey",
        "trainer",
        "weight",
        "carried_weight",
        "surface",
        "class_name",
        "race_name",
        "course",
        "target_source_file",
        "jv_source_record_key",
    ]:
        if col not in out.columns:
            out[col] = ""
        out[col] = out[col].fillna("").astype(str)
    out["race_no"] = pd.to_numeric(out.get("race_no"), errors="coerce")
    out["distance"] = pd.to_numeric(out.get("distance"), errors="coerce")
    out["field_size"] = pd.to_numeric(out.get("field_size"), errors="coerce")
    out["odds"] = pd.to_numeric(out.get("odds"), errors="coerce")
    out["popularity"] = pd.to_numeric(out.get("popularity"), errors="coerce")
    out["source_url"] = out.apply(
        lambda row: (
            f"db:jv_race_entries:{row['jv_source_record_key']}"
            if str(row.get("jv_source_record_key") or "").strip()
            else f"db:target_race_entries:{row.get('target_source_file', '')}"
        ),
        axis=1,
    )
    keep = [
        "race_id",
        "race_date",
        "race_name",
        "course",
        "race_no",
        "horse_id",
        "horse_no",
        "horse_name",
        "frame_no",
        "sex_age",
        "jockey",
        "trainer",
        "weight",
        "carried_weight",
        "surface",
        "distance",
        "class_name",
        "field_size",
        "odds",
        "popularity",
        "target_race_id",
        "source_url",
    ]
    return out[keep]


def main() -> int:
    args = parse_args()
    stem = _stem(args.start_date, args.end_date)
    output = args.output or Path(f"reports/weekend/weekend_shutuba_{stem}.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    frame = export_shutuba(args.psql_url, args.start_date, args.end_date)
    frame.to_csv(output, index=False, encoding="utf-8-sig")
    if args.golden_output:
        args.golden_output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(output, args.golden_output)

    race_count = int(frame["target_race_id"].nunique())
    horse_count = int(len(frame))
    horse_no_count = int(frame["horse_no"].fillna("").astype(str).str.strip().ne("").sum())
    odds_count = int(pd.to_numeric(frame["odds"], errors="coerce").notna().sum())
    pop_count = int(pd.to_numeric(frame["popularity"], errors="coerce").notna().sum())
    print(f"wrote {output} rows={horse_count} races={race_count}")
    if args.golden_output:
        print(f"copied {args.golden_output}")
    print(f"horse_no={horse_no_count}/{horse_count}")
    print(f"odds={odds_count}/{horse_count}")
    print(f"popularity={pop_count}/{horse_count}")
    if horse_no_count == 0:
        print("warning: DB target rows have no horse_no enrichment; JV-Link O1 joins may be unavailable")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
