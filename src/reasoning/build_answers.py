from __future__ import annotations

import argparse
import os
import json
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text

from .report_writer import _normalize_id_series
from .utils import normalize_date, read_table


DEFAULT_PSQL_URL = ""
ANSWER_COLUMNS = ["race_id", "winner_horse_id", "winner_name", "finish_position", "source_table", "source_method"]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build reasoning answer CSV from DB race result views.")
    ap.add_argument("--date", help="Date used for default output filename, YYYYMMDD/YYYY-MM-DD.")
    ap.add_argument("--race-ids", required=True, help="CSV containing race_id or target_race_id.")
    ap.add_argument("--output", help="Output CSV path. Defaults to outputs/reasoning/answers_from_db_YYYYMMDD.csv.")
    ap.add_argument("--psql-url", default=os.getenv("PSQL_URL") or os.getenv("DATABASE_URL") or DEFAULT_PSQL_URL)
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    ymd, _ = normalize_date(args.date) if args.date else ("unknown", "")
    output = Path(args.output) if args.output else Path(f"outputs/reasoning/answers_from_db_{ymd}.csv")
    race_ids = race_ids_from_csv(Path(args.race_ids))
    answers, diagnostics = build_answers_from_db(race_ids, args.psql_url, return_diagnostics=True, expected_date=ymd)
    output.parent.mkdir(parents=True, exist_ok=True)
    answers.to_csv(output, index=False)
    diagnostics_path = output.with_name(output.stem + "_diagnostics.json")
    diagnostics_path.write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"answers_from_db={output} rows={len(answers)} races={answers['race_id'].nunique() if not answers.empty else 0}")
    print(f"answers_from_db_diagnostics={diagnostics_path}")
    return 0


def race_ids_from_csv(path: Path) -> list[str]:
    df = read_table(path)
    race_col = "race_id" if "race_id" in df.columns else "target_race_id" if "target_race_id" in df.columns else None
    if race_col is None:
        raise ValueError(f"{path} must contain race_id or target_race_id")
    return sorted(_normalize_id_series(df[race_col]).dropna().unique().tolist())


def build_answers_from_db(
    race_ids: list[str],
    psql_url: str,
    return_diagnostics: bool = False,
    runner_frame: pd.DataFrame | None = None,
    expected_date: str | None = None,
) -> pd.DataFrame | tuple[pd.DataFrame, dict[str, object]]:
    diagnostics: dict[str, object] = {
        "db_connection_status": "not_attempted",
        "searched_tables": [],
        "tables_with_race_id_column": [],
        "tables_containing_target_race_id": [],
        "tables_with_finish_position_column": [],
        "extracted_answer_count": 0,
        "missing_race_ids": list(race_ids),
        "reason": "",
        "jvlink_wf_race_ids": [],
        "jvlink_wf_answer_count": 0,
        "jvlink_wf_missing_horse_no_map": [],
    }
    if not race_ids:
        out = pd.DataFrame(columns=ANSWER_COLUMNS)
        diagnostics["reason"] = "no race_ids supplied"
        return (out, diagnostics) if return_diagnostics else out
    engine = create_engine(psql_url, future=True)
    wf_answers, wf_diag = _answers_from_jvlink_wf(engine, race_ids, runner_frame, expected_date)
    diagnostics.update(wf_diag)
    if not wf_answers.empty:
        diagnostics["db_connection_status"] = "ok"
        diagnostics["extracted_answer_count"] = int(wf_answers["race_id"].nunique())
        diagnostics["missing_race_ids"] = sorted(set(race_ids) - set(wf_answers["race_id"].astype(str)))
        diagnostics["reason"] = "adopted JV-Link WF winning_combo answers"
        print(f"answer db lookup adopted jv_raw_records.WF: rows={len(wf_answers)} races={wf_answers['race_id'].nunique()}")
        return (wf_answers, diagnostics) if return_diagnostics else wf_answers
    attempts = [
        (
            "v_race_results_with_finish",
            """
            select
                race_id::text as race_id,
                horse_id::text as winner_horse_id,
                horse_name::text as winner_name,
                actual_finish_position::int as finish_position,
                'v_race_results_with_finish'::text as source_table,
                'actual_finish_position_eq_1'::text as source_method
            from v_race_results_with_finish
            where race_id::text in ({placeholders})
              and actual_finish_position = 1
            """,
        ),
        (
            "v_entries",
            """
            select
                race_id::text as race_id,
                horse_id::text as winner_horse_id,
                horse_name::text as winner_name,
                finish_num::int as finish_position,
                'v_entries'::text as source_table,
                'finish_num_eq_1'::text as source_method
            from v_entries
            where race_id::text in ({placeholders})
              and finish_num = 1
            """,
        ),
        (
            "v_race_results",
            """
            with parsed as (
                select
                    race_id,
                    horse_id,
                    horse_name,
                    nullif(trim(translate(coalesce(finish::text, ''), '０１２３４５６７８９', '0123456789')), '') as finish_text
                from v_race_results
                where race_id::text in ({placeholders})
            )
            select
                race_id::text as race_id,
                horse_id::text as winner_horse_id,
                horse_name::text as winner_name,
                substring(finish_text from '^[0-9]+')::int as finish_position,
                'v_race_results'::text as source_table,
                'parsed_finish_eq_1'::text as source_method
            from parsed
            where substring(finish_text from '^[0-9]+')::int = 1
            """,
        ),
        (
            "jv_race_entries",
            """
            with parsed as (
                select
                    race_id,
                    horse_id,
                    horse_name,
                    nullif(trim(translate(coalesce(nullif(confirmed_finish, ''), finish, ''), '０１２３４５６７８９', '0123456789')), '') as finish_text
                from jv_race_entries
                where race_id::text in ({placeholders})
            )
            select
                race_id::text as race_id,
                horse_id::text as winner_horse_id,
                horse_name::text as winner_name,
                substring(finish_text from '^[0-9]+')::int as finish_position,
                'jv_race_entries'::text as source_table,
                'parsed_confirmed_finish_or_finish_eq_1'::text as source_method
            from parsed
            where substring(finish_text from '^[0-9]+')::int = 1
            """,
        ),
    ]
    params = {f"r{i}": race_id for i, race_id in enumerate(race_ids)}
    placeholders = ", ".join(f":r{i}" for i in range(len(race_ids)))
    try:
        generic_attempts, generic_diag = _generic_answer_attempts(engine, placeholders, race_ids)
        attempts.extend(generic_attempts)
        diagnostics.update(generic_diag)
        diagnostics["db_connection_status"] = "ok"
    except Exception as exc:
        print(f"answer db generic discovery skipped: {exc}")
        diagnostics["db_connection_status"] = "error"
        diagnostics["reason"] = str(exc)
    last_error = ""
    for source_name, sql_template in attempts:
        diagnostics["searched_tables"].append(source_name)
        try:
            with engine.connect() as conn:
                df = pd.read_sql(text(sql_template.format(placeholders=placeholders)), conn, params=params)
        except Exception as exc:
            last_error = f"{source_name}: {exc}"
            print(f"answer db lookup skipped {last_error}")
            continue
        if df.empty:
            print(f"answer db lookup {source_name}: rows=0")
            continue
        out = df[ANSWER_COLUMNS].copy()
        out["race_id"] = _normalize_id_series(out["race_id"])
        out["winner_horse_id"] = _normalize_id_series(out["winner_horse_id"])
        out["finish_position"] = pd.to_numeric(out["finish_position"], errors="coerce").astype("Int64")
        out = out.drop_duplicates(["race_id"], keep="first").sort_values("race_id")
        diagnostics["db_connection_status"] = "ok"
        diagnostics["extracted_answer_count"] = int(out["race_id"].nunique())
        diagnostics["missing_race_ids"] = sorted(set(race_ids) - set(out["race_id"].astype(str)))
        diagnostics["reason"] = f"adopted {source_name}"
        print(f"answer db lookup adopted {source_name}: rows={len(out)} races={out['race_id'].nunique()}")
        return (out, diagnostics) if return_diagnostics else out
    if last_error:
        print(f"answer db lookup produced no rows; last_error={last_error}")
    if diagnostics["db_connection_status"] == "not_attempted":
        diagnostics["db_connection_status"] = "ok"
    diagnostics["extracted_answer_count"] = 0
    diagnostics["missing_race_ids"] = list(race_ids)
    diagnostics["reason"] = "target race_ids were not present with a winner finish in discovered DB result tables"
    out = pd.DataFrame(columns=ANSWER_COLUMNS)
    return (out, diagnostics) if return_diagnostics else out


def _generic_answer_attempts(engine, placeholders: str, race_ids: list[str]) -> tuple[list[tuple[str, str]], dict[str, object]]:
    discovery_sql = text(
        """
        select table_schema, table_name, column_name
        from information_schema.columns
        where table_schema not in ('pg_catalog', 'information_schema')
        order by table_schema, table_name, ordinal_position
        """
    )
    with engine.connect() as conn:
        cols = pd.read_sql(discovery_sql, conn)
    if cols.empty:
        return [], {}
    grouped = cols.groupby(["table_schema", "table_name"])["column_name"].apply(list).reset_index()
    attempts: list[tuple[str, str]] = []
    diag = {
        "tables_with_race_id_column": [],
        "tables_containing_target_race_id": [],
        "tables_with_finish_position_column": [],
    }
    name_tokens = ["result", "race", "entry", "entries", "runner", "jv", "seiseki", "n_uma", "n_race"]
    params = {f"r{i}": race_id for i, race_id in enumerate(race_ids)}
    for _, row in grouped.iterrows():
        source = f"{row['table_schema']}.{row['table_name']}"
        if not any(token in source.lower() for token in name_tokens):
            continue
        col_map = {str(c).lower(): str(c) for c in row["column_name"]}
        race_col = _pick_col(
            col_map,
            ["race_id", "race_key", "jvd_race_id", "target_race_id"],
        )
        horse_col = _pick_col(
            col_map,
            ["winner_horse_id", "winning_horse_id", "first_horse_id", "rank1_horse_id", "horse_id"],
        )
        name_col = _pick_col(
            col_map,
            ["winner_name", "winning_horse_name", "first_horse_name", "rank1_horse_name", "horse_name"],
        )
        finish_col = _pick_col(
            col_map,
            [
                "is_win",
                "finish_position",
                "actual_finish_position",
                "finish_num",
                "rank",
                "arrival_order",
                "finish_order",
                "kakutei_chakujun",
                "confirmed_finish",
                "finish",
                "着順",
            ],
        )
        if not race_col or not finish_col or (not horse_col and not name_col):
            if race_col:
                diag["tables_with_race_id_column"].append(source)
            if finish_col:
                diag["tables_with_finish_position_column"].append(source)
            continue
        diag["tables_with_race_id_column"].append(source)
        diag["tables_with_finish_position_column"].append(source)
        contains_sql = text(
            f"""
            select count(*) as n
            from {_q(row['table_schema'])}.{_q(row['table_name'])}
            where {_q(race_col)}::text in ({placeholders})
            """
        )
        try:
            with engine.connect() as conn:
                contains = pd.read_sql(contains_sql, conn, params=params)
            if int(contains["n"].iloc[0]) > 0:
                diag["tables_containing_target_race_id"].append(source)
        except Exception:
            pass
        finish_expr = _finish_expr(finish_col)
        horse_expr = f"{_q(horse_col)}::text" if horse_col else "null::text"
        name_expr = f"{_q(name_col)}::text" if name_col else "null::text"
        sql = f"""
            with parsed as (
                select
                    {_q(race_col)}::text as race_id,
                    {horse_expr} as winner_horse_id,
                    {name_expr} as winner_name,
                    {finish_expr} as finish_position
                from {_q(row['table_schema'])}.{_q(row['table_name'])}
                where {_q(race_col)}::text in ({placeholders})
            )
            select
                race_id,
                winner_horse_id,
                winner_name,
                finish_position,
                '{source}'::text as source_table,
                '{finish_col}_eq_1'::text as source_method
            from parsed
            where finish_position = 1
        """
        attempts.append((source, sql))
    attempts.sort(key=lambda item: _source_priority(item[0]))
    print(f"answer db generic discovery candidates={len(attempts)}")
    for key in diag:
        diag[key] = sorted(set(diag[key]))
    return attempts, diag


def _answers_from_jvlink_wf(
    engine,
    race_ids: list[str],
    runner_frame: pd.DataFrame | None,
    expected_date: str | None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    diag: dict[str, object] = {
        "jvlink_wf_race_ids": [],
        "jvlink_wf_answer_count": 0,
        "jvlink_wf_missing_horse_no_map": [],
    }
    ymd = "".join(ch for ch in str(expected_date or "") if ch.isdigit())
    target_set = set(map(str, race_ids))
    try:
        if ymd:
            wf_sql = text(
                """
                select raw_text
                from jv_raw_records
                where record_spec = 'WF'
                  and substring(raw_text from 12 for 8) = :ymd
                order by fetched_at desc
                limit 20
                """
            )
            params = {"ymd": ymd}
        else:
            wf_sql = text(
                """
                select raw_text
                from jv_raw_records
                where record_spec = 'WF'
                order by fetched_at desc
                """
            )
            params = {}
        with engine.connect() as conn:
            raw = pd.read_sql(wf_sql, conn, params=params)
    except Exception as exc:
        diag["reason"] = f"WF lookup failed: {exc}"
        return pd.DataFrame(columns=ANSWER_COLUMNS), diag
    if raw.empty:
        diag["reason"] = f"no JV-Link WF raw record found for {ymd or 'all dates'}"
        return pd.DataFrame(columns=ANSWER_COLUMNS), diag

    runner_map = _runner_number_map(runner_frame, race_ids, expected_date)
    rows: list[dict[str, object]] = []
    wf_race_ids: list[str] = []
    missing: list[str] = []
    seen_dates: set[str] = set()
    for raw_text in raw["raw_text"].dropna().astype(str):
        parsed = _parse_wf_raw(raw_text)
        if not parsed or parsed["set_date"].replace("-", "") in seen_dates:
            continue
        seen_dates.add(parsed["set_date"].replace("-", ""))
        race_cols = [parsed[f"race_id_{i}"] for i in range(1, 6)]
        win_nums = str(parsed["winning_combo"]).split("-")
        if not target_set.intersection(race_cols):
            continue
        wf_race_ids.extend(race_cols)
        for race_id, horse_no in zip(race_cols, win_nums):
            if race_id not in target_set:
                continue
            key = (race_id, str(int(horse_no)) if str(horse_no).isdigit() else str(horse_no).lstrip("0"))
            mapped = runner_map.get(key)
            if not mapped:
                missing.append(f"{race_id}:{horse_no}")
                continue
            rows.append(
                {
                    "race_id": race_id,
                    "winner_horse_id": mapped["horse_id"],
                    "winner_name": mapped["horse_name"],
                    "finish_position": 1,
                    "source_table": "jv_raw_records.WF",
                    "source_method": f"wf_winning_combo_horse_no={horse_no}",
                }
            )
    out = pd.DataFrame(rows, columns=ANSWER_COLUMNS)
    if not out.empty:
        out = out.drop_duplicates(["race_id"], keep="first").sort_values("race_id")
    diag["jvlink_wf_race_ids"] = sorted(set(wf_race_ids))
    diag["jvlink_wf_answer_count"] = int(out["race_id"].nunique()) if not out.empty else 0
    diag["jvlink_wf_missing_horse_no_map"] = sorted(set(missing))
    return out, diag


def _parse_wf_raw(raw: str) -> dict[str, object] | None:
    if len(raw) < 176 or raw[:2] != "WF":
        return None
    race_year = raw[11:15]
    mmdd = raw[15:19]
    if not (race_year + mmdd).isdigit():
        return None
    race_ids = []
    for idx in range(5):
        part = raw[21 + idx * 8 : 21 + (idx + 1) * 8]
        if not part.isdigit():
            return None
        race_ids.append(f"{race_year}{part}")
    combo = raw[166:176]
    if not combo.strip() or combo == "0000000000":
        return None
    return {
        "set_date": f"{race_year}-{mmdd[:2]}-{mmdd[2:]}",
        "race_id_1": race_ids[0],
        "race_id_2": race_ids[1],
        "race_id_3": race_ids[2],
        "race_id_4": race_ids[3],
        "race_id_5": race_ids[4],
        "winning_combo": "-".join(combo[i : i + 2] for i in range(0, 10, 2)),
    }


def _runner_number_map(
    runner_frame: pd.DataFrame | None,
    race_ids: list[str],
    expected_date: str | None,
) -> dict[tuple[str, str], dict[str, str]]:
    frames: list[pd.DataFrame] = []
    if runner_frame is not None and not runner_frame.empty:
        frames.append(runner_frame)
    frames.extend(_default_runner_frames(expected_date))
    out: dict[tuple[str, str], dict[str, str]] = {}
    target = set(map(str, race_ids))
    for frame in frames:
        race_col = "race_id" if "race_id" in frame.columns else "target_race_id" if "target_race_id" in frame.columns else None
        if race_col is None or "horse_no" not in frame.columns or "horse_id" not in frame.columns:
            continue
        name_col = "horse_name" if "horse_name" in frame.columns else None
        work = frame.copy()
        work["_race_id"] = _normalize_id_series(work[race_col])
        work = work[work["_race_id"].isin(target)].copy()
        for _, row in work.iterrows():
            horse_no = str(row.get("horse_no", "")).strip()
            if horse_no.endswith(".0") and horse_no[:-2].isdigit():
                horse_no = horse_no[:-2]
            if horse_no.isdigit():
                horse_no = str(int(horse_no))
            key = (str(row["_race_id"]), horse_no)
            if key not in out:
                out[key] = {
                    "horse_id": str(row.get("horse_id", "")).strip(),
                    "horse_name": str(row.get(name_col, "")).strip() if name_col else "",
                }
    return out


def _default_runner_frames(expected_date: str | None) -> list[pd.DataFrame]:
    ymd = "".join(ch for ch in str(expected_date or "") if ch.isdigit())
    if len(ymd) != 8:
        return []
    hyphen = f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:8]}"
    paths = [
        Path(f"outputs/weekend/weekend_shutuba_{hyphen}_{hyphen}.csv"),
        Path(f"outputs/golden/weekend/weekend_shutuba_{hyphen}_{hyphen}.csv"),
    ]
    frames: list[pd.DataFrame] = []
    for path in paths:
        if not path.exists():
            continue
        try:
            frames.append(pd.read_csv(path, dtype=str))
        except Exception:
            continue
    return frames


def _pick_col(col_map: dict[str, str], candidates: list[str]) -> str | None:
    for candidate in candidates:
        if candidate.lower() in col_map:
            return col_map[candidate.lower()]
    return None


def _finish_expr(col: str) -> str:
    qcol = _q(col)
    if col.lower() == "is_win":
        return f"case when lower(coalesce({qcol}::text, '')) in ('1', 'true', 't', 'yes', 'y') then 1 else null end"
    normalized = f"nullif(trim(translate(coalesce({qcol}::text, ''), '０１２３４５６７８９', '0123456789')), '')"
    digits = f"substring({normalized} from '^[0-9]+')"
    return f"case when {digits} is not null then ({digits})::int else null end"


def _source_priority(source: str) -> tuple[int, str]:
    low = source.lower()
    if "race_results_with_finish" in low:
        return (0, source)
    if "race_results" in low or "result" in low or "seiseki" in low:
        return (1, source)
    if "jv_race_entries" in low or "race_entries" in low:
        return (2, source)
    if "entries" in low:
        return (3, source)
    return (4, source)


def _q(identifier: str) -> str:
    return '"' + str(identifier).replace('"', '""') + '"'


if __name__ == "__main__":
    raise SystemExit(main())
