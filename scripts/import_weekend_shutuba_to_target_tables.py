#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd
import psycopg2
from psycopg2.extras import execute_values


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


WEEKEND_DAY_CODE_TO_DATE = {"11": "2026-05-30", "12": "2026-05-31"}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Upsert weekend shutuba CSV into target_race_entries/metadata without deleting existing rows.")
    ap.add_argument("--start-date", default="2026-05-30")
    ap.add_argument("--end-date", default="2026-05-31")
    ap.add_argument("--psql-url", default=None)
    ap.add_argument("--shutuba-csv", type=Path, default=None)
    ap.add_argument("--metadata-csv", type=Path, default=None)
    return ap.parse_args()


def _load_dotenv() -> None:
    env_path = Path(".env")
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        if "=" not in line or line.strip().startswith("#"):
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def _infer_date_from_race_id(race_id: object) -> str:
    text = str(race_id or "")
    if len(text) >= 10:
        return WEEKEND_DAY_CODE_TO_DATE.get(text[8:10], "")
    return ""


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path, dtype=str, encoding="utf-8-sig").fillna("")


def _metadata_from_csv(path: Path | None, shutuba: pd.DataFrame) -> pd.DataFrame:
    base = shutuba[["target_race_id"]].drop_duplicates().copy()
    if path is not None and path.exists():
        meta = _read_csv(path)
    else:
        meta = pd.DataFrame()
    if not meta.empty and "target_race_id" in meta.columns:
        race_id_col = "target_race_id"
        race_name_col = "race_name" if "race_name" in meta.columns else "race" if "race" in meta.columns else ""
        keep = [race_id_col]
        if "race_date" in meta.columns:
            keep.append("race_date")
        if race_name_col:
            keep.append(race_name_col)
        meta_out = meta[keep].drop_duplicates(subset=[race_id_col]).rename(columns={race_id_col: "target_race_id"})
        if race_name_col and race_name_col != "race_name":
            meta_out = meta_out.rename(columns={race_name_col: "race_name"})
        out = base.merge(meta_out, on="target_race_id", how="left")
    else:
        out = base
    if "race_date" not in out.columns:
        out["race_date"] = ""
    if "race_name" not in out.columns:
        out["race_name"] = ""
    shutuba_meta = shutuba.copy()
    if "target_race_id" in shutuba_meta.columns:
        fill_cols = ["target_race_id"]
        for col in ["race_date", "race_name"]:
            if col in shutuba_meta.columns:
                fill_cols.append(col)
        if len(fill_cols) > 1:
            fill = shutuba_meta[fill_cols].drop_duplicates("target_race_id")
            out = out.merge(fill, on="target_race_id", how="left", suffixes=("", "_shutuba"))
            for col in ["race_date", "race_name"]:
                alt = f"{col}_shutuba"
                if alt not in out.columns:
                    continue
                base = out[col].fillna("").astype(str).str.strip()
                alt_text = out[alt].fillna("").astype(str).str.strip()
                out[col] = out[col].where(base.ne(""), out[alt])
                out = out.drop(columns=[alt], errors="ignore")
    out["race_date"] = out["race_date"].where(out["race_date"].astype(str).str.strip().ne(""), out["target_race_id"].map(_infer_date_from_race_id))
    out["race_name"] = out["race_name"].fillna("").astype(str)
    return out[["target_race_id", "race_date", "race_name"]].drop_duplicates(subset=["target_race_id"])


def _fill_metadata_from_db(conn, metadata: pd.DataFrame) -> pd.DataFrame:
    ids = metadata["target_race_id"].fillna("").astype(str).tolist()
    if not ids:
        return metadata
    with conn.cursor() as cur:
        cur.execute(
            """
            select target_race_id, race_date::text, coalesce(race_name, '')
            from target_race_metadata
            where target_race_id = any(%s)
            """,
            (ids,),
        )
        existing = {str(race_id): (str(race_date or ""), str(race_name or "")) for race_id, race_date, race_name in cur.fetchall()}
    if not existing:
        return metadata
    out = metadata.copy()
    for idx, row in out.iterrows():
        race_id = str(row["target_race_id"])
        race_date, race_name = existing.get(race_id, ("", ""))
        if not str(row.get("race_date", "")).strip() and race_date:
            out.at[idx, "race_date"] = race_date
        if not str(row.get("race_name", "")).strip() and race_name:
            out.at[idx, "race_name"] = race_name
    return out


def main() -> int:
    args = parse_args()
    _load_dotenv()
    stem = f"{args.start_date}_{args.end_date}"
    psql_url = args.psql_url or os.getenv("PSQL_URL") or os.getenv("DATABASE_URL")
    if not psql_url:
        raise SystemExit("PSQL_URL or DATABASE_URL is required for database-backed generation.")
    shutuba_path = args.shutuba_csv or Path(f"reports/weekend/weekend_shutuba_{stem}.csv")
    metadata_path = args.metadata_csv
    if metadata_path is None:
        candidates = [
            Path(f"reports/weekend/weekend_multidim_rank_{stem}.csv"),
            Path(f"outputs/weekend/weekend_multidim_rank_v2_{stem}.csv"),
        ]
        metadata_path = next((path for path in candidates if path.exists()), None)

    shutuba = _read_csv(shutuba_path)
    required = {"target_race_id", "horse_id", "horse_name"}
    missing = required - set(shutuba.columns)
    if missing:
        raise RuntimeError(f"missing shutuba columns: {sorted(missing)}")
    entries = shutuba[["target_race_id", "horse_id", "horse_name"]].drop_duplicates(["target_race_id", "horse_id"]).copy()
    entries["source_file"] = str(shutuba_path)
    metadata = _metadata_from_csv(metadata_path, shutuba)
    race_ids = set(metadata["target_race_id"].astype(str))
    entries = entries[entries["target_race_id"].astype(str).isin(race_ids)].copy()

    with psycopg2.connect(psql_url) as conn:
        metadata = _fill_metadata_from_db(conn, metadata)
        if metadata["race_date"].fillna("").astype(str).str.strip().eq("").any():
            missing_dates = metadata.loc[
                metadata["race_date"].fillna("").astype(str).str.strip().eq(""),
                "target_race_id",
            ].astype(str).tolist()
            raise RuntimeError(f"race_date missing for target_race_ids: {missing_dates[:20]}")
        race_ids = set(metadata["target_race_id"].astype(str))
        entries = entries[entries["target_race_id"].astype(str).isin(race_ids)].copy()
        with conn.cursor() as cur:
            execute_values(
                cur,
                """
                insert into target_race_metadata (target_race_id, race_date, race_name)
                values %s
                on conflict (target_race_id) do update set
                  race_date = excluded.race_date,
                  race_name = excluded.race_name
                """,
                [tuple(row) for row in metadata.itertuples(index=False, name=None)],
            )
            execute_values(
                cur,
                """
                insert into target_race_entries (target_race_id, horse_id, horse_name, source_file)
                values %s
                on conflict (target_race_id, horse_id) do update set
                  horse_name = excluded.horse_name,
                  source_file = excluded.source_file
                """,
                [tuple(row) for row in entries[["target_race_id", "horse_id", "horse_name", "source_file"]].itertuples(index=False, name=None)],
            )
        conn.commit()
    print(f"shutuba_csv={shutuba_path}")
    print(f"metadata_csv={metadata_path}")
    print(f"upserted_metadata={len(metadata)}")
    print(f"upserted_entries={len(entries)}")
    print(f"race_dates={metadata.groupby('race_date')['target_race_id'].nunique().to_dict()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
