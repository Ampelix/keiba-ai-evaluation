from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from keiba_ai.config import AppConfig
from keiba_ai.data.contracts import TABLE_COLUMNS

REQUIRED_TABLES = [
    "races",
    "entries",
    "horses",
    "past_runs",
    "race_results",
    "odds_snapshots",
]

OPTIONAL_TABLES = [
    "sectionals",
    "track_observations",
    "training_logs",
    "paddock",
]

REALDATA_TABLES = REQUIRED_TABLES + OPTIONAL_TABLES

CORE_REQUIRED_COLUMNS: dict[str, list[str]] = {
    "races": ["race_id", "race_name", "race_date", "post_time", "course", "surface", "distance_m", "race_class", "field_size"],
    "entries": ["race_id", "horse_id", "gate", "horse_number", "carried_weight", "age", "sex"],
    "horses": ["horse_id", "birth_date", "sex"],
    "past_runs": ["race_id", "horse_id", "finish_position", "carried_weight", "gate"],
    "race_results": ["race_id", "horse_id", "finish_position"],
    "odds_snapshots": ["race_id", "horse_id", "odds_type", "odds", "observed_at"],
    "sectionals": ["race_id", "horse_id", "split_index", "split_distance_m", "elapsed_time", "split_time"],
    "track_observations": ["race_id", "course", "surface", "distance_m", "race_time"],
    "training_logs": ["horse_id", "log_date", "training_type"],
    "paddock": ["race_id", "horse_id"],
}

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

NATURAL_KEYS: dict[str, list[str]] = {
    "races": ["race_id"],
    "entries": ["race_id", "horse_id"],
    "horses": ["horse_id"],
    "past_runs": ["race_id", "horse_id"],
    "sectionals": ["race_id", "horse_id", "split_index"],
    "odds_snapshots": ["race_id", "horse_id", "odds_type", "observed_at"],
    "track_observations": ["race_id"],
    "race_results": ["race_id", "horse_id"],
    "training_logs": ["horse_id", "log_date", "training_type"],
    "paddock": ["race_id", "horse_id"],
}

BUILTIN_COLUMN_ALIASES: dict[str, dict[str, str]] = {
    "races": {
        "レースID": "race_id",
        "レース名": "race_name",
        "レース日": "race_date",
        "発走時刻": "post_time",
        "発走時間": "post_time",
        "競馬場": "course",
        "コース": "course",
        "馬場": "surface",
        "距離": "distance_m",
        "天候": "weather",
        "クラス": "race_class",
        "頭数": "field_size",
    },
    "entries": {
        "レースID": "race_id",
        "馬ID": "horse_id",
        "枠": "gate",
        "馬番": "horse_number",
        "斤量": "carried_weight",
        "騎手ID": "jockey_id",
        "調教師ID": "trainer_id",
        "年齢": "age",
        "性別": "sex",
        "脚質": "declared_running_style",
    },
    "horses": {
        "馬ID": "horse_id",
        "生年月日": "birth_date",
        "性別": "sex",
        "父ID": "sire_id",
        "母ID": "dam_id",
        "母父ID": "damsire_id",
    },
    "past_runs": {
        "レースID": "race_id",
        "馬ID": "horse_id",
        "着順": "finish_position",
        "走破時計": "finish_time",
        "着差": "margin",
        "単勝オッズ": "final_odds",
        "人気": "popularity_rank",
        "斤量": "carried_weight",
        "騎手ID": "jockey_id",
        "枠": "gate",
        "通過順": "passing_positions",
    },
    "sectionals": {
        "レースID": "race_id",
        "馬ID": "horse_id",
        "区間番号": "split_index",
        "区間距離": "split_distance_m",
        "経過時間": "elapsed_time",
        "区間タイム": "split_time",
        "位置": "position",
    },
    "odds_snapshots": {
        "レースID": "race_id",
        "馬ID": "horse_id",
        "オッズ種別": "odds_type",
        "オッズ": "odds",
        "観測時刻": "observed_at",
    },
    "track_observations": {
        "レースID": "race_id",
        "コース": "course",
        "馬場": "surface",
        "距離": "distance_m",
        "レース時刻": "race_time",
    },
    "race_results": {
        "レースID": "race_id",
        "馬ID": "horse_id",
        "着順": "finish_position",
        "走破時計": "finish_time",
        "失格": "disqualified",
    },
    "training_logs": {
        "馬ID": "horse_id",
        "調教日": "log_date",
        "調教種別": "training_type",
        "調教指数": "training_score",
    },
    "paddock": {
        "レースID": "race_id",
        "馬ID": "horse_id",
        "パドック評価": "paddock_score",
        "パドックメモ": "paddock_note",
    },
}


@dataclass
class RealDataAuditReport:
    passed: bool
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    required_tables_present: list[str] = field(default_factory=list)
    optional_tables_present: list[str] = field(default_factory=list)
    missing_optional_tables: list[str] = field(default_factory=list)
    table_rows: dict[str, int] = field(default_factory=dict)
    duplicate_counts: dict[str, int] = field(default_factory=dict)
    column_mapping_log: dict[str, dict[str, str]] = field(default_factory=dict)
    missingness_by_table: dict[str, dict[str, float]] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "warnings": self.warnings,
            "errors": self.errors,
            "required_tables_present": self.required_tables_present,
            "optional_tables_present": self.optional_tables_present,
            "missing_optional_tables": self.missing_optional_tables,
            "table_rows": self.table_rows,
            "duplicate_counts": self.duplicate_counts,
            "column_mapping_log": self.column_mapping_log,
            "missingness_by_table": self.missingness_by_table,
        }


def _read_any_table(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def _find_table_path(root: Path, table_name: str) -> Path | None:
    for suffix in (".parquet", ".csv"):
        candidate = root / f"{table_name}{suffix}"
        if candidate.exists():
            return candidate
    return None


def _normalize_time_series(series: pd.Series, source_timezone: str) -> pd.Series:
    parsed = pd.to_datetime(series, errors="coerce")
    if parsed.dt.tz is None:
        parsed = parsed.dt.tz_localize(source_timezone, nonexistent="shift_forward", ambiguous="NaT")
    return parsed.dt.tz_convert("UTC")


def _apply_column_mapping(
    frame: pd.DataFrame,
    table_name: str,
    config_mapping: dict[str, dict[str, str]],
    warnings: list[str],
    errors: list[str],
) -> tuple[pd.DataFrame, dict[str, str]]:
    alias_map = {**BUILTIN_COLUMN_ALIASES.get(table_name, {}), **config_mapping.get(table_name, {})}
    renamed: dict[str, str] = {}
    normalized_columns = [str(column).strip() for column in frame.columns]
    frame = frame.copy()
    frame.columns = normalized_columns
    for column in normalized_columns:
        target = alias_map.get(column, column)
        if target != column:
            renamed[column] = target
    frame = frame.rename(columns=renamed)
    duplicated = frame.columns[frame.columns.duplicated()].tolist()
    if duplicated:
        errors.append(f"{table_name}: duplicate mapped columns detected {duplicated}")
    unknown_aliases = [column for column in normalized_columns if column not in renamed and column not in TABLE_COLUMNS.get(table_name, [])]
    if unknown_aliases:
        warnings.append(f"{table_name}: unmapped columns retained {unknown_aliases[:10]}")
    return frame, renamed


def _coerce_core_types(frame: pd.DataFrame, table_name: str, source_timezone: str) -> pd.DataFrame:
    work = frame.copy()

    def _coerce_nullable_int(series: pd.Series) -> pd.Series:
        if pd.api.types.is_integer_dtype(series.dtype):
            return series.astype("Int64")
        numeric = pd.to_numeric(series.astype("string"), errors="coerce")
        return numeric.astype("Int64")

    def _coerce_float(series: pd.Series) -> pd.Series:
        if pd.api.types.is_numeric_dtype(series.dtype):
            return series.astype(float)
        return pd.to_numeric(series.astype("string"), errors="coerce")

    for column in TIME_COLUMNS.intersection(work.columns):
        work[column] = _normalize_time_series(work[column], source_timezone)
    for id_column in {"race_id", "horse_id", "jockey_id", "trainer_id", "sire_id", "dam_id", "damsire_id", "source_id"}.intersection(work.columns):
        work[id_column] = work[id_column].astype("string").str.strip()
    for numeric_column in {"distance_m", "field_size", "gate", "horse_number", "age", "finish_position", "popularity_rank", "split_index", "position"}.intersection(work.columns):
        work[numeric_column] = _coerce_nullable_int(work[numeric_column])
    for numeric_column in {"carried_weight", "finish_time", "margin", "final_odds", "split_distance_m", "elapsed_time", "split_time", "odds", "training_score", "paddock_score"}.intersection(work.columns):
        work[numeric_column] = _coerce_float(work[numeric_column])
    if "surface" in work.columns:
        work["surface"] = work["surface"].astype("string").str.lower()
    if "going" in work.columns:
        work["going"] = work["going"].astype("string").str.lower()
    if "declared_running_style" in work.columns:
        work["declared_running_style"] = work["declared_running_style"].astype("string").str.lower()
    if "disqualified" in work.columns:
        work["disqualified"] = work["disqualified"].astype("boolean")
    return work


def _attach_event_and_available_at(
    tables: dict[str, pd.DataFrame],
    table_name: str,
    frame: pd.DataFrame,
    strict: bool,
    warnings: list[str],
    errors: list[str],
) -> pd.DataFrame:
    work = frame.copy()
    ingested_at = pd.Timestamp(datetime.now(UTC))
    if "ingested_at" not in work.columns:
        work["ingested_at"] = ingested_at
    else:
        work["ingested_at"] = work["ingested_at"].fillna(ingested_at)
    if "source_id" not in work.columns:
        work["source_id"] = f"realdata:{table_name}"
    else:
        work["source_id"] = work["source_id"].fillna(f"realdata:{table_name}")
    race_times = (
        tables.get("races", pd.DataFrame(columns=["race_id", "post_time"]))[["race_id", "post_time"]]
        .dropna(subset=["race_id"])
        .assign(race_id=lambda df: df["race_id"].astype("string").str.strip())
        if "races" in tables
        else pd.DataFrame(columns=["race_id", "post_time"])
    )
    if "event_time" not in work.columns:
        work["event_time"] = pd.NaT
    if table_name in {"races", "entries"} and "post_time" in work.columns:
        work["event_time"] = work["event_time"].fillna(work["post_time"])
    elif table_name == "odds_snapshots" and "observed_at" in work.columns:
        work["event_time"] = work["event_time"].fillna(work["observed_at"])
    elif table_name == "training_logs" and "log_date" in work.columns:
        work["event_time"] = work["event_time"].fillna(work["log_date"])
    elif "race_id" in work.columns and not race_times.empty:
        work = work.merge(race_times, on="race_id", how="left", suffixes=("", "__race_post_time"))
        race_post_column = "post_time__race_post_time" if "post_time__race_post_time" in work.columns else "post_time"
        race_post = work.pop(race_post_column)
        if race_post_column == "post_time" and table_name == "entries":
            # Entries borrow race post time only for temporal derivation; keep schema stable without a post_time column.
            pass
        work["event_time"] = work["event_time"].fillna(race_post)
    if "available_at" not in work.columns:
        work["available_at"] = pd.NaT
    if table_name == "races" and "post_time" in work.columns:
        work["available_at"] = work["available_at"].fillna(work["post_time"] - pd.Timedelta(minutes=1))
    elif table_name == "entries" and "event_time" in work.columns:
        work["available_at"] = work["available_at"].fillna(work["event_time"] - pd.Timedelta(minutes=1))
    elif table_name == "odds_snapshots" and "observed_at" in work.columns:
        work["available_at"] = work["available_at"].fillna(work["observed_at"])
    elif table_name == "horses" and "birth_date" in work.columns:
        work["available_at"] = work["available_at"].fillna(work["birth_date"])
    elif table_name == "training_logs" and "event_time" in work.columns:
        work["available_at"] = work["available_at"].fillna(work["event_time"])
    elif table_name == "paddock" and "event_time" in work.columns:
        work["available_at"] = work["available_at"].fillna(work["event_time"])
    elif "event_time" in work.columns:
        work["available_at"] = work["available_at"].fillna(work["event_time"])
    missing_available = int(work["available_at"].isna().sum())
    if missing_available:
        message = f"{table_name}: available_at missing for {missing_available} rows after derivation"
        if strict:
            errors.append(message)
        else:
            warnings.append(message)
    return work


def _validate_columns(frame: pd.DataFrame, table_name: str, errors: list[str]) -> None:
    required_columns = CORE_REQUIRED_COLUMNS.get(table_name, [])
    missing = [column for column in required_columns if column not in frame.columns]
    if missing:
        errors.append(f"{table_name}: missing required columns {missing}")


def _finalize_contract(frame: pd.DataFrame, table_name: str) -> pd.DataFrame:
    contract_columns = TABLE_COLUMNS[table_name]
    work = frame.copy()
    for column in contract_columns:
        if column not in work.columns:
            work[column] = pd.NA
    extra_columns = [column for column in work.columns if column not in contract_columns]
    ordered_columns = contract_columns + sorted(extra_columns)
    return work.reindex(columns=ordered_columns).sort_values(
        [column for column in NATURAL_KEYS.get(table_name, []) if column in work.columns]
        or contract_columns[:1]
    ).reset_index(drop=True)


def _duplicate_count(frame: pd.DataFrame, table_name: str) -> int:
    keys = [column for column in NATURAL_KEYS.get(table_name, []) if column in frame.columns]
    if not keys:
        return 0
    return int(frame.duplicated(subset=keys).sum())


def _missingness(frame: pd.DataFrame) -> dict[str, float]:
    if frame.empty:
        return {}
    return {
        column: float(frame[column].isna().mean())
        for column in frame.columns
    }


def load_realdata_dataset(
    data_dir: str | Path,
    config: AppConfig,
    strict: bool | None = None,
    allow_missing_optional_tables: bool | None = None,
) -> tuple[dict[str, pd.DataFrame], RealDataAuditReport]:
    root = Path(data_dir)
    effective_strict = config.real_data.strict_available_at if strict is None else strict
    allow_optional = config.real_data.allow_missing_optional_tables if allow_missing_optional_tables is None else allow_missing_optional_tables
    warnings: list[str] = []
    errors: list[str] = []
    tables: dict[str, pd.DataFrame] = {}
    required_tables_present: list[str] = []
    optional_tables_present: list[str] = []
    missing_optional_tables: list[str] = []
    mapping_log: dict[str, dict[str, str]] = {}

    for table_name in REALDATA_TABLES:
        path = _find_table_path(root, table_name)
        if path is None:
            if table_name in REQUIRED_TABLES:
                errors.append(f"missing required table: {table_name}")
                tables[table_name] = pd.DataFrame(columns=TABLE_COLUMNS[table_name])
            else:
                missing_optional_tables.append(table_name)
                warnings.append(f"missing optional table: {table_name}")
                tables[table_name] = pd.DataFrame(columns=TABLE_COLUMNS[table_name])
            continue
        frame = _read_any_table(path)
        frame, renamed = _apply_column_mapping(
            frame,
            table_name,
            config.real_data.column_mappings,
            warnings,
            errors,
        )
        mapping_log[table_name] = renamed
        frame = _coerce_core_types(frame, table_name, config.real_data.source_timezone)
        _validate_columns(frame, table_name, errors)
        tables[table_name] = frame
        if table_name in REQUIRED_TABLES:
            required_tables_present.append(table_name)
        else:
            optional_tables_present.append(table_name)

    if missing_optional_tables and not allow_optional:
        errors.append(f"missing optional tables not allowed: {missing_optional_tables}")

    finalized_tables: dict[str, pd.DataFrame] = {}
    duplicate_counts: dict[str, int] = {}
    missingness_by_table: dict[str, dict[str, float]] = {}
    for table_name in REALDATA_TABLES:
        attached = _attach_event_and_available_at(tables, table_name, tables[table_name], effective_strict, warnings, errors)
        finalized = _finalize_contract(attached, table_name)
        duplicate_count = _duplicate_count(finalized, table_name)
        if duplicate_count:
            warnings.append(f"{table_name}: duplicate rows on natural key={duplicate_count}")
        finalized_tables[table_name] = finalized
        duplicate_counts[table_name] = duplicate_count
        missingness_by_table[table_name] = _missingness(finalized)

    report = RealDataAuditReport(
        passed=not errors,
        warnings=warnings,
        errors=errors,
        required_tables_present=required_tables_present,
        optional_tables_present=optional_tables_present,
        missing_optional_tables=missing_optional_tables,
        table_rows={name: int(len(frame)) for name, frame in finalized_tables.items()},
        duplicate_counts=duplicate_counts,
        column_mapping_log=mapping_log,
        missingness_by_table=missingness_by_table,
    )
    return finalized_tables, report


def write_realdata_dataset(tables: dict[str, pd.DataFrame], output_dir: str | Path) -> None:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    for table_name, frame in tables.items():
        frame.to_parquet(root / f"{table_name}.parquet", index=False)


def write_realdata_audit(report: RealDataAuditReport, output_dir: str | Path, stem: str) -> tuple[Path, Path]:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    payload = report.as_dict()
    json_path = root / f"{stem}.json"
    md_path = root / f"{stem}.md"
    html_path = root / f"{stem}.html"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    error_lines = [f"- {item}" for item in report.errors] or ["- none"]
    warning_lines = [f"- {item}" for item in report.warnings] or ["- none"]
    md_lines = [
        f"# {stem}",
        "",
        f"- passed: {report.passed}",
        f"- required_tables_present: {', '.join(report.required_tables_present)}",
        f"- optional_tables_present: {', '.join(report.optional_tables_present)}",
        f"- missing_optional_tables: {', '.join(report.missing_optional_tables) or 'none'}",
        "",
        "## Errors",
        *error_lines,
        "",
        "## Warnings",
        *warning_lines,
    ]
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    html_path.write_text(
        "<!doctype html><html><body>"
        f"<h1>{stem}</h1>"
        f"<pre>{json.dumps(payload, indent=2, ensure_ascii=False, default=str)}</pre>"
        "</body></html>",
        encoding="utf-8",
    )
    return json_path, md_path


def realdata_readiness(
    tables: dict[str, pd.DataFrame],
    report: RealDataAuditReport,
) -> dict[str, Any]:
    races = tables.get("races", pd.DataFrame())
    horses = tables.get("horses", pd.DataFrame())
    optional_presence = {table: bool(len(tables.get(table, pd.DataFrame()))) for table in OPTIONAL_TABLES}
    odds = tables.get("odds_snapshots", pd.DataFrame())
    available_at_coverage = {
        table: 1.0 - float(frame["available_at"].isna().mean()) if "available_at" in frame.columns and not frame.empty else 0.0
        for table, frame in tables.items()
    }
    id_consistency = bool(
        not tables.get("entries", pd.DataFrame()).empty
        and set(tables["entries"]["race_id"].dropna().astype(str)).issubset(set(races["race_id"].dropna().astype(str)))
        and set(tables["entries"]["horse_id"].dropna().astype(str)).issubset(set(horses["horse_id"].dropna().astype(str)))
    )
    duplicate_rate = {
        table: (
            float(report.duplicate_counts.get(table, 0) / max(len(frame), 1))
            if len(frame)
            else 0.0
        )
        for table, frame in tables.items()
    }
    date_range = {
        "min_race_date": None if races.empty else str(races["race_date"].min()),
        "max_race_date": None if races.empty else str(races["race_date"].max()),
    }
    leakage_risk = "high" if report.errors else ("medium" if report.warnings else "low")
    readiness_level = "ready"
    if report.errors:
        readiness_level = "not_ready"
    elif report.warnings:
        readiness_level = "partial"
    return {
        "required_tables_present": sorted(report.required_tables_present),
        "optional_tables_present": [table for table, present in optional_presence.items() if present],
        "available_at_coverage": available_at_coverage,
        "id_consistency": id_consistency,
        "duplicate_rate": duplicate_rate,
        "missingness_by_table": report.missingness_by_table,
        "date_range": date_range,
        "n_races": int(races["race_id"].nunique()) if not races.empty else 0,
        "n_horses": int(horses["horse_id"].nunique()) if not horses.empty else 0,
        "odds_coverage": 0.0 if odds.empty else float(odds["horse_id"].notna().mean()),
        "sectionals_coverage": float(optional_presence.get("sectionals", False)),
        "track_observation_coverage": float(optional_presence.get("track_observations", False)),
        "leakage_risk": leakage_risk,
        "no_market_feature_coverage": {
            "past_runs": int(len(tables.get("past_runs", pd.DataFrame()))),
            "sectionals": int(len(tables.get("sectionals", pd.DataFrame()))),
            "track_observations": int(len(tables.get("track_observations", pd.DataFrame()))),
        },
        "scenario_feature_coverage": {
            "entries": int(len(tables.get("entries", pd.DataFrame()))),
            "pace_inputs_present": "declared_running_style" in tables.get("entries", pd.DataFrame()).columns,
        },
        "readiness_level": readiness_level,
        "blocking_issues": report.errors,
        "recommended_next_data_to_add": [
            table
            for table in ["sectionals", "track_observations", "training_logs", "paddock"]
            if table in report.missing_optional_tables
        ],
    }
