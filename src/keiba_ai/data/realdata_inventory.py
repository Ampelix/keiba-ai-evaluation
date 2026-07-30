from __future__ import annotations

import json
import os
import warnings
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import create_engine, text

pq: Any | None
try:
    import pyarrow.parquet as pq
except Exception:  # noqa: BLE001
    pq = None

INVENTORY_EXTENSIONS = {".csv", ".parquet", ".json", ".jsonl", ".duckdb", ".sqlite", ".db"}
SEARCH_DIRS = ("data", "artifacts", "outputs", "reports", "db")
KEYWORD_HINTS = (
    "race",
    "horse",
    "odds",
    "result",
    "lap",
    "section",
    "passing",
    "paddock",
    "training",
    "jv",
)
IGNORED_DIR_NAMES = {
    "__pycache__",
    ".git",
    ".venv",
    "node_modules",
}
MAX_TEXT_ROW_COUNT_BYTES = 8 * 1024 * 1024
MAX_JSON_SAMPLE_BYTES = 2 * 1024 * 1024
MAX_DATA_SAMPLE_BYTES = 64 * 1024 * 1024


def _database_url_from_env(root: Path) -> str | None:
    env_path = root / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("DATABASE_URL="):
                return line.split("=", 1)[1].strip().strip("'").strip('"')
    return os.getenv("DATABASE_URL")


def _candidate_files(root: Path) -> list[Path]:
    candidates: list[Path] = []
    for relative in SEARCH_DIRS:
        base = root / relative
        if not base.exists():
            continue
        for current_root, dir_names, file_names in os.walk(base):
            dir_names[:] = [
                name
                for name in dir_names
                if name not in IGNORED_DIR_NAMES
            ]
            current_path = Path(current_root)
            parent_hint = str(current_path.relative_to(root)).lower()
            for file_name in file_names:
                path = current_path / file_name
                if path.suffix.lower() not in INVENTORY_EXTENSIONS:
                    continue
                lowered = file_name.lower()
                if not any(token in lowered or token in parent_hint for token in KEYWORD_HINTS):
                    continue
                candidates.append(path)
    return sorted(set(candidates))


def _sample_frame(path: Path) -> tuple[pd.DataFrame | None, str | None]:
    try:
        suffix = path.suffix.lower()
        if suffix == ".csv":
            if path.stat().st_size > MAX_DATA_SAMPLE_BYTES:
                return pd.read_csv(path, nrows=0), "metadata_only_large_file"
            return pd.read_csv(path, nrows=50), None
        if suffix == ".parquet":
            if pq is not None:
                parquet_file = pq.ParquetFile(path)
                if path.stat().st_size > MAX_DATA_SAMPLE_BYTES:
                    return parquet_file.schema_arrow.empty_table().to_pandas(), "metadata_only_large_file"
                table = parquet_file.read_row_group(0) if parquet_file.num_row_groups else parquet_file.read()
                return table.slice(0, 50).to_pandas(), None
            return pd.read_parquet(path).head(50), None
        if suffix == ".jsonl":
            if path.stat().st_size > MAX_DATA_SAMPLE_BYTES:
                return None, "jsonl_too_large_for_inventory_sampling"
            return pd.read_json(path, lines=True).head(50), None
        if suffix == ".json":
            if path.stat().st_size > MAX_JSON_SAMPLE_BYTES:
                return None, "json_too_large_for_inventory_sampling"
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, list):
                return pd.DataFrame(payload).head(50), None
            if isinstance(payload, dict):
                return pd.DataFrame([payload]), None
            return None, "json_structure_unsupported"
        return None, "schema_only_file"
    except Exception as exc:  # noqa: BLE001
        return None, str(exc)


def _row_count(path: Path) -> int | None:
    try:
        if path.stat().st_size > MAX_TEXT_ROW_COUNT_BYTES:
            return None
        if path.suffix.lower() == ".csv":
            with path.open("r", encoding="utf-8", errors="ignore") as handle:
                return max(sum(1 for _ in handle) - 1, 0)
        if path.suffix.lower() == ".parquet" and pq is not None:
            return int(pq.ParquetFile(path).metadata.num_rows)
        return None
    except Exception:  # noqa: BLE001
        return None


def _infer_table_kind(columns: list[str], path: Path) -> str:
    lowered = {column.lower() for column in columns}
    name = path.name.lower()
    if {"race_id", "race_date", "distance", "surface"} & lowered:
        if "lap" in name or {"lap_1f", "race_first3f"} & lowered:
            return "lap_profile"
        if {"horse_id", "finish", "passing_order"} <= lowered:
            return "race_results"
        if {"horse_id", "odds", "popularity"} & lowered:
            return "entries_or_odds"
        return "race_metadata"
    if {"horse_id", "training_score"} & lowered:
        return "training_logs"
    if {"horse_id", "paddock_score"} & lowered:
        return "paddock"
    if "jv" in name:
        return "jvlink_asset"
    return "unknown"


def _coverage_flags(columns: list[str]) -> dict[str, bool]:
    lowered = {column.lower() for column in columns}
    return {
        "race_id_coverage": "race_id" in lowered or "target_race_id" in lowered,
        "horse_id_coverage": "horse_id" in lowered,
        "odds_coverage": bool({"odds", "popularity", "single_odds"} & lowered),
        "result_coverage": bool({"finish", "finish_position", "着順"} & lowered),
        "sectionals_coverage": bool({"split_time", "lap_1f", "race_first3f"} & lowered),
        "passing_positions_coverage": bool({"passing_order", "passing_positions", "通過"} & lowered),
        "training_logs_coverage": bool({"training_score", "training_type"} & lowered),
        "paddock_coverage": bool({"paddock_score", "paddock_note"} & lowered),
        "track_observations_coverage": bool({"track_condition", "inside_outside_features", "front_closer_features"} & lowered),
    }


def _date_range(frame: pd.DataFrame) -> dict[str, str | None]:
    if frame.empty:
        return {"column": None, "min": None, "max": None}
    date_candidates = [
        column
        for column in frame.columns
        if any(token in column.lower() for token in ("date", "time", "created", "fetched", "observed"))
    ]
    for column in date_candidates:
        sample = frame[column].dropna().astype("string").head(10)
        if sample.empty:
            continue
        if not sample.str.contains(r"[-/:T ]|\d{4}", regex=True).any():
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            parsed = pd.to_datetime(frame[column], utc=True, errors="coerce")
        if parsed.notna().any():
            return {
                "column": column,
                "min": None if parsed.dropna().empty else str(parsed.dropna().min()),
                "max": None if parsed.dropna().empty else str(parsed.dropna().max()),
            }
    return {"column": None, "min": None, "max": None}


def _file_entry(path: Path, root: Path) -> dict[str, Any]:
    frame, error = _sample_frame(path)
    if frame is None:
        return {
            "asset_type": "file",
            "path": str(path.relative_to(root)),
            "format": path.suffix.lower(),
            "estimated_table_kind": "unknown",
            "columns": [],
            "row_count": _row_count(path),
            "date_range": {"column": None, "min": None, "max": None},
            "coverage": {},
            "availability": "needs_mapping" if error not in {"schema_only_file", None} else "unknown",
            "blocking_issues": [] if error is None else [error],
            "recommended_ingestion_path": "csv_or_parquet_adapter",
        }
    columns = [str(column) for column in frame.columns]
    coverage = _coverage_flags(columns)
    required_columns = {"race_id", "horse_id"}
    availability = "usable" if required_columns & {column.lower() for column in columns} else "needs_mapping"
    if path.suffix.lower() in {".jsonl", ".json"} and not coverage["race_id_coverage"]:
        availability = "needs_mapping"
    return {
        "asset_type": "file",
        "path": str(path.relative_to(root)),
        "format": path.suffix.lower(),
        "estimated_table_kind": _infer_table_kind(columns, path),
        "columns": columns[:80],
        "row_count": _row_count(path),
        "date_range": _date_range(frame),
        "coverage": coverage,
        "availability": availability,
        "blocking_issues": [] if error is None else [error],
        "recommended_ingestion_path": "csv_or_parquet_adapter",
    }


def _db_inventory(database_url: str) -> dict[str, Any]:
    engine = create_engine(database_url)
    table_rows: list[dict[str, Any]] = []
    with engine.connect() as connection:
        tables = connection.execute(
            text(
                """
                select
                  table_schema,
                  table_name,
                  coalesce(cls.reltuples, 0)::bigint as estimated_row_count
                from information_schema.tables
                left join pg_class cls
                  on cls.relname = table_name
                left join pg_namespace nsp
                  on nsp.oid = cls.relnamespace
                 and nsp.nspname = table_schema
                where table_schema not in ('pg_catalog', 'information_schema')
                  and (
                    table_name like 'jv_%'
                    or table_name like 'target_race_%'
                    or table_name in ('raw_race_results', 'v_entries', 'v_race_results', 'v_target_horse_ml_dataset')
                  )
                order by table_schema, table_name
                """
            )
        ).fetchall()
        for schema, table_name, estimated_row_count in tables:
            columns = connection.execute(
                text(
                    """
                    select column_name
                    from information_schema.columns
                    where table_schema = :schema and table_name = :table_name
                    order by ordinal_position
                    """
                ),
                {"schema": schema, "table_name": table_name},
            ).fetchall()
            column_names = [str(row[0]) for row in columns]
            coverage = _coverage_flags(column_names)
            availability = "usable" if table_name in {"jv_race_metadata", "jv_race_entries", "v_race_results", "raw_race_results"} else "needs_mapping"
            table_rows.append(
                {
                    "asset_type": "database_table",
                    "path": f"{schema}.{table_name}",
                    "format": "postgres",
                    "estimated_table_kind": _infer_table_kind(column_names, Path(table_name)),
                    "columns": column_names[:80],
                    "row_count": None if estimated_row_count is None else max(int(estimated_row_count), 0),
                    "date_range": {"column": None, "min": None, "max": None},
                    "coverage": coverage,
                    "availability": availability,
                    "blocking_issues": [],
                    "recommended_ingestion_path": "postgres_adapter",
                }
            )
    return {"database_url": database_url, "assets": table_rows}


def build_realdata_inventory(root: str | Path) -> dict[str, Any]:
    base = Path(root)
    file_assets = [_file_entry(path, base) for path in _candidate_files(base)]
    database_url = _database_url_from_env(base)
    database_assets: dict[str, Any] | None = None
    database_error: str | None = None
    if database_url:
        try:
            database_assets = _db_inventory(database_url)
        except Exception as exc:  # noqa: BLE001
            database_error = str(exc)
    usable = [
        asset["path"]
        for asset in file_assets
        if asset.get("availability") == "usable"
    ]
    if database_assets is not None:
        usable.extend(
            asset["path"]
            for asset in database_assets["assets"]
            if asset.get("availability") == "usable"
        )
    recommended = "postgres_adapter" if database_assets is not None else "csv_or_parquet_adapter"
    return {
        "root": str(base),
        "file_assets": file_assets,
        "database_assets": None if database_assets is None else database_assets["assets"],
        "database_url_detected": database_url is not None,
        "database_error": database_error,
        "usable_assets": usable,
        "recommended_ingestion_path": recommended,
    }


def write_realdata_inventory(inventory: dict[str, Any], output_dir: str | Path) -> tuple[Path, Path, Path]:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    json_path = root / "realdata_inventory.json"
    md_path = root / "realdata_inventory.md"
    html_path = root / "realdata_inventory.html"
    json_path.write_text(json.dumps(inventory, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    lines = [
        "# Realdata Inventory",
        "",
        f"- root: {inventory['root']}",
        f"- database_url_detected: {inventory['database_url_detected']}",
        f"- recommended_ingestion_path: {inventory['recommended_ingestion_path']}",
        "",
        "## Usable Assets",
    ]
    usable_assets = [f"- {item}" for item in inventory["usable_assets"]]
    lines.extend(usable_assets if usable_assets else ["- none"])
    md_path.write_text("\n".join(lines), encoding="utf-8")
    html = [
        "<!doctype html><html><body><h1>Realdata Inventory</h1>",
        f"<p>database_url_detected={inventory['database_url_detected']}</p>",
        f"<p>recommended_ingestion_path={inventory['recommended_ingestion_path']}</p>",
        "<h2>File Assets</h2>",
        pd.DataFrame(inventory["file_assets"]).to_html(index=False, border=1) if inventory["file_assets"] else "<p>none</p>",
        "<h2>Database Assets</h2>",
        pd.DataFrame(inventory["database_assets"]).to_html(index=False, border=1) if inventory["database_assets"] else "<p>none</p>",
        "</body></html>",
    ]
    html_path.write_text("".join(html), encoding="utf-8")
    return json_path, md_path, html_path
