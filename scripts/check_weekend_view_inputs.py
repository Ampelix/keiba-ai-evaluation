#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd
import psycopg2


DEFAULT_PSQL_URL = ""


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Dry-run health check for DB-first weekend view input generation.")
    ap.add_argument("--start-date", required=True)
    ap.add_argument("--end-date", required=True)
    ap.add_argument("--psql-url", default=os.getenv("PSQL_URL") or os.getenv("DATABASE_URL") or DEFAULT_PSQL_URL)
    ap.add_argument("--output", type=Path, default=None)
    return ap.parse_args()


def _stem(start_date: str, end_date: str) -> str:
    return f"{start_date}_{end_date}"


def _scalar(cur, sql: str, params: tuple[object, ...] = ()) -> object:
    cur.execute(sql, params)
    row = cur.fetchone()
    return row[0] if row else None


def _db_checks(psql_url: str, start_date: str, end_date: str) -> dict[str, object]:
    out: dict[str, object] = {"connection": "NG"}
    with psycopg2.connect(psql_url) as conn:
        with conn.cursor() as cur:
            out["connection"] = "OK"
            out["server_port"] = _scalar(cur, "select inet_server_port()")
            out["target_race_metadata_rows"] = int(
                _scalar(
                    cur,
                    "select count(*) from target_race_metadata where race_date between %s and %s",
                    (start_date, end_date),
                )
                or 0
            )
            out["target_race_entries_rows"] = int(
                _scalar(
                    cur,
                    """
                    select count(*)
                    from target_race_entries e
                    join target_race_metadata m on m.target_race_id = e.target_race_id
                    where m.race_date between %s and %s
                    """,
                    (start_date, end_date),
                )
                or 0
            )
            out["target_race_count"] = int(
                _scalar(
                    cur,
                    """
                    select count(distinct e.target_race_id)
                    from target_race_entries e
                    join target_race_metadata m on m.target_race_id = e.target_race_id
                    where m.race_date between %s and %s
                    """,
                    (start_date, end_date),
                )
                or 0
            )
            out["v_entries_rows"] = int(_scalar(cur, "select count(*) from v_entries") or 0)
            out["v_race_results_rows"] = int(_scalar(cur, "select count(*) from v_race_results") or 0)
            out["target_jv_entry_rows"] = int(
                _scalar(
                    cur,
                    """
                    select count(*)
                    from jv_race_entries j
                    join target_race_metadata m on m.target_race_id = j.race_id
                    where m.race_date between %s and %s
                    """,
                    (start_date, end_date),
                )
                or 0
            )
            out["target_jv_market_rows"] = int(
                _scalar(
                    cur,
                    """
                    select count(*)
                    from jv_race_entries j
                    join target_race_metadata m on m.target_race_id = j.race_id
                    where m.race_date between %s and %s
                      and (j.odds is not null or j.popularity is not null)
                    """,
                    (start_date, end_date),
                )
                or 0
            )
            cur.execute(
                """
                select
                    count(*) as total_rows,
                    count(j.horse_no) filter (where nullif(nullif(j.horse_no, ''), '00') is not null) as horse_no_rows,
                    count(j.frame_no) filter (where nullif(j.frame_no, '') is not null) as frame_no_rows,
                    count(j.jockey) filter (where nullif(j.jockey, '') is not null) as jockey_rows,
                    count(j.trainer) filter (where nullif(j.trainer, '') is not null) as trainer_rows,
                    count(j.carried_weight) filter (where nullif(j.carried_weight, '') is not null) as carried_weight_rows,
                    count(jm.surface) filter (where nullif(jm.surface, '') is not null) as surface_rows,
                    count(jm.distance) filter (where jm.distance is not null) as distance_rows,
                    count(j.odds) filter (where j.odds is not null and j.odds > 0) as odds_rows,
                    count(j.popularity) filter (where j.popularity is not null and j.popularity > 0) as popularity_rows,
                    count(*) filter (where e.source_file like 'db:jv_race_entries:%%' or e.source_file like 'JVLink:%%') as target_jv_source_rows,
                    count(*) filter (where e.source_file like 'reports/weekend/%%') as target_reports_weekend_source_rows,
                    count(*) filter (where e.source_file like 'recent_race_diagnosis%%') as target_reconstructed_source_rows
                from target_race_entries e
                join target_race_metadata m on m.target_race_id = e.target_race_id
                left join jv_race_entries j on j.race_id = e.target_race_id and j.horse_id = e.horse_id
                left join jv_race_metadata jm on jm.race_id = e.target_race_id
                where m.race_date between %s and %s
                """,
                (start_date, end_date),
            )
            row = cur.fetchone() or tuple([0] * 13)
            keys = [
                "total_rows",
                "horse_no_rows",
                "frame_no_rows",
                "jockey_rows",
                "trainer_rows",
                "carried_weight_rows",
                "surface_rows",
                "distance_rows",
                "odds_rows",
                "popularity_rows",
                "target_jv_source_rows",
                "target_reports_weekend_source_rows",
                "target_reconstructed_source_rows",
            ]
            out["db_export_coverage"] = {key: int(value or 0) for key, value in zip(keys, row)}
            out["has_v_target_horse_combined_strength"] = bool(
                _scalar(
                    cur,
                    """
                    select exists(
                      select 1 from information_schema.views
                      where table_schema='public' and table_name='v_target_horse_combined_strength'
                    )
                    """,
                )
            )
    return out


def _coverage_record(name: str, available: int, total: int, source: str) -> dict[str, object]:
    rate = float(available / total) if total else 0.0
    return {"field": name, "available": int(available), "total": int(total), "coverage": round(rate, 6), "source": source}


def _coverage_table(db: dict[str, object], artifacts: dict[str, dict[str, object]]) -> list[dict[str, object]]:
    cov = db.get("db_export_coverage", {})
    total = int(cov.get("total_rows", 0) or db.get("target_race_entries_rows", 0) or 0)
    table = [
        _coverage_record("horse_no", int(cov.get("horse_no_rows", 0)), total, "jv_race_entries"),
        _coverage_record("frame_no", int(cov.get("frame_no_rows", 0)), total, "jv_race_entries"),
        _coverage_record("jockey", int(cov.get("jockey_rows", 0)), total, "jv_race_entries"),
        _coverage_record("trainer", int(cov.get("trainer_rows", 0)), total, "jv_race_entries"),
        _coverage_record("carried_weight", int(cov.get("carried_weight_rows", 0)), total, "jv_race_entries"),
        _coverage_record("surface", int(cov.get("surface_rows", 0)), total, "jv_race_metadata"),
        _coverage_record("distance", int(cov.get("distance_rows", 0)), total, "jv_race_metadata"),
        _coverage_record("odds", int(cov.get("odds_rows", 0)), total, "jv_race_entries/RTODDS_O1"),
        _coverage_record("popularity", int(cov.get("popularity_rows", 0)), total, "jv_race_entries/RTODDS_O1"),
    ]
    estimated = artifacts.get("estimated_market_from_win_odds", {})
    if estimated.get("exists"):
        est_total = int(estimated.get("rows", 0) or total)
        table.append(_coverage_record("win_odds", int(estimated.get("win_odds_available", 0)), est_total, "reports/jvlink/raw/RTODDS_O1"))
        table.append(
            _coverage_record(
                "estimated_popularity",
                int(estimated.get("estimated_popularity_available", 0)),
                est_total,
                "reports/jvlink/raw/RTODDS_O1",
            )
        )
    return table


def _artifact_coverage_table(artifacts: dict[str, dict[str, object]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for name, info in artifacts.items():
        total = int(info.get("rows", 0) or 0)
        if total <= 0:
            rows.append(_coverage_record(name, 0, 0, str(info.get("path", ""))))
            continue
        for col in ["horse_no", "odds", "popularity", "win_odds", "estimated_popularity"]:
            key = f"{col}_available"
            if key in info:
                rows.append(_coverage_record(f"{name}.{col}", int(info.get(key, 0) or 0), total, str(info.get("path", ""))))
    return rows


def _supplement_plan() -> list[dict[str, str]]:
    return [
        {"field": "horse_no", "primary_source": "jv_race_entries", "fallback": "正規weekend_shutuba CSV", "full_quality_required": "yes"},
        {"field": "frame_no", "primary_source": "jv_race_entries", "fallback": "正規weekend_shutuba CSV", "full_quality_required": "yes"},
        {"field": "jockey", "primary_source": "jv_race_entries", "fallback": "正規weekend_shutuba CSV", "full_quality_required": "yes"},
        {"field": "trainer", "primary_source": "jv_race_entries", "fallback": "正規weekend_shutuba CSV", "full_quality_required": "no"},
        {"field": "carried_weight", "primary_source": "jv_race_entries", "fallback": "正規weekend_shutuba CSV", "full_quality_required": "yes"},
        {"field": "surface", "primary_source": "jv_race_metadata", "fallback": "正規weekend_shutuba CSV", "full_quality_required": "yes"},
        {"field": "distance", "primary_source": "jv_race_metadata", "fallback": "正規weekend_shutuba CSV", "full_quality_required": "yes"},
        {"field": "odds", "primary_source": "JV-Link RTODDS/O1 or jv_race_entries", "fallback": "正規weekend_shutuba CSV", "full_quality_required": "yes"},
        {"field": "popularity", "primary_source": "JV-Link RTODDS/O1 or jv_race_entries", "fallback": "estimated_popularity from win_odds", "full_quality_required": "yes"},
    ]


def _rtodds_files(start_date: str, end_date: str) -> list[str]:
    dates = pd.date_range(start_date, end_date).strftime("%Y%m%d").tolist()
    files: list[str] = []
    for ymd in dates:
        files.extend(str(path) for path in sorted(Path("reports/jvlink/raw").glob(f"RTODDS_{ymd}*.jsonl")))
    return files


def _artifact_info(path: Path) -> dict[str, object]:
    info: dict[str, object] = {"path": str(path), "exists": path.exists(), "rows": 0}
    if not path.exists():
        return info
    if path.suffix.lower() == ".csv":
        try:
            frame = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
        except Exception as exc:
            info["read_error"] = exc.__class__.__name__
            return info
        info["rows"] = int(len(frame))
        race_col = "target_race_id" if "target_race_id" in frame.columns else "race_id" if "race_id" in frame.columns else ""
        if race_col:
            info["races"] = int(frame[race_col].dropna().astype(str).nunique())
        for col in ["horse_no", "odds", "popularity", "win_odds", "estimated_popularity", "historical_odds", "historical_popularity"]:
            if col in frame.columns:
                values = frame[col]
                missing = values.isna() | values.astype(str).str.strip().isin(["", "nan", "None", "NaN", "0", "0.0", "00"])
                info[f"{col}_available"] = int((~missing).sum())
    elif path.suffix.lower() == ".json":
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            info["read_error"] = exc.__class__.__name__
            return info
        info["rows"] = len(data) if isinstance(data, list) else 1 if isinstance(data, dict) else 0
    return info


def _write_report(path: Path, result: dict[str, object]) -> None:
    lines = [f"# Weekend View Input Health {result['stem']}\n\n"]
    lines.append("## DB\n\n")
    for key, value in result["db"].items():
        lines.append(f"- {key}: `{value}`\n")
    lines.append("\n## JV-Link RTODDS Raw\n\n")
    lines.append(f"- files: `{len(result['rtodds_files'])}`\n")
    for file in result["rtodds_files"][:20]:
        lines.append(f"  - `{file}`\n")
    lines.append("\n## Artifacts\n\n")
    for name, info in result["artifacts"].items():
        lines.append(f"- {name}: `{info}`\n")
    lines.append("\n## Coverage Table\n\n")
    lines.append("This table is DB/JV-Link source coverage for the normal full-quality route.\n\n")
    lines.append("| field | available | total | coverage | source |\n")
    lines.append("|---|---:|---:|---:|---|\n")
    for row in result["coverage_table"]:
        lines.append(
            f"| {row['field']} | {row['available']} | {row['total']} | {row['coverage']} | {row['source']} |\n"
        )
    lines.append("\n## Existing Artifact Coverage\n\n")
    lines.append("| field | available | total | coverage | source |\n")
    lines.append("|---|---:|---:|---:|---|\n")
    for row in result["artifact_coverage_table"]:
        lines.append(
            f"| {row['field']} | {row['available']} | {row['total']} | {row['coverage']} | {row['source']} |\n"
        )
    lines.append("\n## Supplement Design\n\n")
    lines.append("| field | primary_source | fallback | full_quality_required |\n")
    lines.append("|---|---|---|---|\n")
    for row in result["supplement_plan"]:
        lines.append(
            f"| {row['field']} | {row['primary_source']} | {row['fallback']} | {row['full_quality_required']} |\n"
        )
    lines.append("\n## Dry-run Result\n\n")
    lines.append(f"- can_generate_from_db: `{result['can_generate_from_db']}`\n")
    lines.append(f"- expected_quality_level: `{result['expected_quality_level']}`\n")
    if result["missing_required_inputs"]:
        lines.append("- missing_required_inputs:\n")
        for item in result["missing_required_inputs"]:
            lines.append(f"  - `{item}`\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    stem = _stem(args.start_date, args.end_date)
    db = _db_checks(args.psql_url, args.start_date, args.end_date)
    rtodds = _rtodds_files(args.start_date, args.end_date)
    artifacts = {
        "weekend_shutuba": _artifact_info(Path(f"reports/weekend/weekend_shutuba_{stem}.csv")),
        "weekend_multidim_rank": _artifact_info(Path(f"reports/weekend/weekend_multidim_rank_{stem}.csv")),
        "weekend_multidim_rank_v2": _artifact_info(Path(f"outputs/weekend/weekend_multidim_rank_v2_{stem}.csv")),
        "estimated_market_from_win_odds": _artifact_info(Path(f"outputs/weekend/estimated_market_from_win_odds_{stem}.csv")),
        "market_from_historical_results": _artifact_info(Path(f"outputs/weekend/market_from_historical_results_{stem}.csv")),
        "market_snapshot": _artifact_info(Path(f"outputs/weekend/market_snapshot_{stem}.csv")),
    }
    coverage_table = _coverage_table(db, artifacts)
    artifact_coverage_table = _artifact_coverage_table(artifacts)
    coverage = {row["field"]: row for row in coverage_table}
    missing: list[str] = []
    if int(db.get("target_race_metadata_rows", 0)) <= 0:
        missing.append("target_race_metadata")
    if int(db.get("target_race_entries_rows", 0)) <= 0:
        missing.append("target_race_entries")
    if not db.get("has_v_target_horse_combined_strength"):
        missing.append("v_target_horse_combined_strength")
    if int(db.get("v_entries_rows", 0)) <= 0:
        missing.append("v_entries")
    historical = artifacts["market_from_historical_results"]
    historical_market_ok = bool(
        historical.get("exists")
        and int(historical.get("rows", 0) or 0) > 0
        and int(historical.get("historical_odds_available", 0) or 0) / max(int(db.get("target_race_entries_rows", 0) or historical.get("rows", 0) or 1), 1) >= 0.95
        and int(historical.get("historical_popularity_available", 0) or 0) / max(int(db.get("target_race_entries_rows", 0) or historical.get("rows", 0) or 1), 1) >= 0.95
    )
    if not historical_market_ok and not rtodds and int(db.get("target_jv_market_rows", 0)) <= 0:
        missing.append("RTODDS_O1_or_jv_market")
    for required in ["horse_no", "frame_no", "jockey", "carried_weight", "surface", "distance"]:
        row = coverage.get(required, {})
        if int(row.get("available", 0)) <= 0:
            missing.append(required)
    if not historical_market_ok and int(coverage.get("odds", {}).get("available", 0)) <= 0:
        missing.append("odds")
    if (
        not historical_market_ok
        and int(coverage.get("popularity", {}).get("available", 0)) <= 0
        and int(coverage.get("estimated_popularity", {}).get("available", 0)) <= 0
    ):
        missing.append("popularity_or_estimated_popularity")

    structural_missing = {"target_race_metadata", "target_race_entries", "v_target_horse_combined_strength", "v_entries"}
    can_generate = not any(item in missing for item in structural_missing)
    full_required_missing = [item for item in missing if item not in structural_missing]
    expected_quality = "full_historical" if can_generate and historical_market_ok else "full" if can_generate and not full_required_missing else "no_market" if can_generate else "invalid"
    result = {
        "stem": stem,
        "db": db,
        "rtodds_files": rtodds,
        "artifacts": artifacts,
        "coverage_table": coverage_table,
        "artifact_coverage_table": artifact_coverage_table,
        "supplement_plan": _supplement_plan(),
        "can_generate_from_db": can_generate,
        "expected_quality_level": expected_quality,
        "historical_market_ok": historical_market_ok,
        "missing_required_inputs": missing,
    }
    output = args.output or Path(f"outputs/reports/weekend_view_input_health_{stem}.md")
    _write_report(output, result)
    print(f"wrote {output}")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if can_generate else 1


if __name__ == "__main__":
    raise SystemExit(main())
