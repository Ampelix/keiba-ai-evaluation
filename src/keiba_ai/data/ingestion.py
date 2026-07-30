from __future__ import annotations

from pathlib import Path

import pandas as pd

from .contracts import TABLE_COLUMNS


TIME_COLUMNS = {
    "race_date",
    "post_time",
    "event_time",
    "available_at",
    "ingested_at",
    "birth_date",
    "observed_at",
    "log_date",
}


def _read_table(base_dir: Path, table_name: str) -> pd.DataFrame:
    csv_path = base_dir / f"{table_name}.csv"
    parquet_path = base_dir / f"{table_name}.parquet"
    if parquet_path.exists():
        frame = pd.read_parquet(parquet_path)
    elif csv_path.exists():
        frame = pd.read_csv(csv_path)
    else:
        return pd.DataFrame(columns=TABLE_COLUMNS[table_name])
    for column in TIME_COLUMNS.intersection(frame.columns):
        frame[column] = pd.to_datetime(frame[column], utc=True, errors="coerce")
    return frame


def load_dataset(base_dir: str | Path) -> dict[str, pd.DataFrame]:
    root = Path(base_dir)
    return {table: _read_table(root, table) for table in TABLE_COLUMNS}
