from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import create_engine, text

from keiba_ai.config import AppConfig
from keiba_ai.data.contracts import TABLE_COLUMNS

DEFAULT_TARGET_RACES_PER_YEAR = 24


def _database_url(input_path: str) -> str:
    if input_path.startswith("postgresql://"):
        return input_path
    env_path = Path(".env")
    if input_path == "postgres" and env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("DATABASE_URL="):
                return line.split("=", 1)[1].strip().strip("'").strip('"')
    raise ValueError("postgres adapter requires postgresql://... or input='postgres' with DATABASE_URL in .env")


def _race_datetime(date_series: pd.Series, time_series: pd.Series, source_timezone: str) -> pd.Series:
    combined = date_series.astype("string").str.strip() + " " + time_series.fillna("00:00").astype("string").str.strip()
    parsed = pd.to_datetime(combined, errors="coerce")
    return parsed.dt.tz_localize(source_timezone, ambiguous="NaT", nonexistent="shift_forward").dt.tz_convert("UTC")


def _parse_finish_time(series: pd.Series) -> pd.Series:
    values: list[float | None] = []
    for item in series.astype("string"):
        text = str(item)
        if text in {"<NA>", "None", "nan"}:
            values.append(None)
            continue
        if ":" in text:
            try:
                minute_text, second_text = text.split(":", 1)
                values.append(float(minute_text) * 60.0 + float(second_text))
                continue
            except ValueError:
                values.append(None)
                continue
        try:
            values.append(float(text))
        except ValueError:
            values.append(None)
    return pd.Series(values, dtype="float64")


def _parse_sex_age(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    sex_values: list[str | None] = []
    age_values: list[int | None] = []
    for item in series.astype("string"):
        text = str(item)
        if text in {"<NA>", "None", "nan"} or not text:
            sex_values.append(None)
            age_values.append(None)
            continue
        sex_values.append(text[0])
        digits = "".join(char for char in text[1:] if char.isdigit())
        age_values.append(int(digits) if digits else None)
    return pd.Series(sex_values, dtype="string"), pd.Series(age_values, dtype="Int64")


def _safe_float(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.astype("string").str.replace("+", "", regex=False), errors="coerce")


def _official_win5_race_ids(engine, min_year: int, max_year: int) -> set[str]:
    frame = pd.read_sql_query(
        text(
            """
            with latest as (
                select *,
                       row_number() over (
                           partition by set_date
                           order by fetched_at desc nulls last, source_record_key desc
                       ) as rn
                from public.jv_win5_payouts
                where extract(year from set_date) between :min_year and :max_year
            )
            select race_id_1::text as race_id from latest where rn = 1
            union
            select race_id_2::text as race_id from latest where rn = 1
            union
            select race_id_3::text as race_id from latest where rn = 1
            union
            select race_id_4::text as race_id from latest where rn = 1
            union
            select race_id_5::text as race_id from latest where rn = 1
            """
        ),
        engine,
        params={"min_year": min_year, "max_year": max_year},
    )
    if frame.empty:
        return set()
    return set(frame["race_id"].astype(str))


def _select_target_races(races: pd.DataFrame, config: AppConfig, engine) -> pd.DataFrame:
    min_train_year = min(fold.train_start_year for fold in config.evaluation.folds)
    max_test_year = max(fold.test_year for fold in config.evaluation.folds)
    eligible = races[races["race_date"].dt.year.between(min_train_year, max_test_year)].copy()
    eligible = eligible.sort_values(["race_date", "post_time", "race_id"])
    selector = str(config.real_data.target_race_selector or "head_per_year")
    if selector == "official_win5":
        target_ids = _official_win5_race_ids(engine, min_train_year, max_test_year)
        return eligible.loc[eligible["race_id"].astype(str).isin(target_ids)].reset_index(drop=True)
    target_races_per_year = config.real_data.target_races_per_year
    if target_races_per_year is None or target_races_per_year <= 0:
        return eligible.reset_index(drop=True)
    target_rows: list[pd.DataFrame] = []
    for year, group in eligible.groupby(eligible["race_date"].dt.year, sort=True):
        del year
        target_rows.append(group.head(target_races_per_year))
    if not target_rows:
        return eligible.head(0)
    return pd.concat(target_rows, ignore_index=True)


def _empty_table(name: str) -> pd.DataFrame:
    frame = pd.DataFrame(columns=TABLE_COLUMNS[name])
    if name == "races":
        frame["race_date"] = pd.to_datetime(frame["race_date"], utc=True)
        frame["post_time"] = pd.to_datetime(frame["post_time"], utc=True)
    return frame


def adapt_postgres_dataset(input_path: str, config: AppConfig) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    database_url = _database_url(input_path)
    engine = create_engine(database_url)
    min_history_year = min(fold.train_start_year for fold in config.evaluation.folds) - 2
    max_test_year = max(fold.test_year for fold in config.evaluation.folds)
    warnings: list[str] = []

    races_raw = pd.read_sql_query(
        f"""
        select *
        from public.jv_race_metadata
        where extract(year from race_date) between {min_history_year} and {max_test_year}
        """,
        engine,
    )
    races_raw["race_date"] = pd.to_datetime(races_raw["race_date"], utc=False)
    races_raw["post_time"] = _race_datetime(races_raw["race_date"].dt.strftime("%Y-%m-%d"), races_raw["start_time"], config.real_data.source_timezone)
    races = pd.DataFrame(
        {
            "race_id": races_raw["race_id"].astype("string"),
            "race_name": races_raw["race_name_main"].fillna("").astype("string").str.strip().replace("", pd.NA).fillna(races_raw["race_name_subtitle"]).fillna(races_raw["race_id"]),
            "race_date": races_raw["race_date"].dt.tz_localize(config.real_data.source_timezone).dt.tz_convert("UTC"),
            "post_time": races_raw["post_time"],
            "course": races_raw["venue_code"].astype("string"),
            "surface": races_raw["surface"].astype("string"),
            "distance_m": pd.to_numeric(races_raw["distance"], errors="coerce").astype("Int64"),
            "going": races_raw["track_condition"].astype("string"),
            "weather": races_raw["weather"].astype("string"),
            "race_class": races_raw["grade_code"].fillna(races_raw["race_type_code"]).astype("string"),
            "age_condition": pd.NA,
            "sex_condition": pd.NA,
            "weight_rule": pd.NA,
            "field_size": pd.to_numeric(races_raw["run_horses"], errors="coerce").fillna(pd.to_numeric(races_raw["registered_horses"], errors="coerce")).astype("Int64"),
            "event_time": races_raw["post_time"],
            "available_at": races_raw["post_time"] - pd.Timedelta(minutes=1),
            "ingested_at": pd.Timestamp.utcnow(),
            "source_id": "postgres:jv_race_metadata",
        }
    )
    target_races = _select_target_races(races, config, engine)
    target_race_ids = set(target_races["race_id"].astype(str))
    races["is_prediction_target"] = races["race_id"].astype(str).isin(target_race_ids)

    entries_raw = pd.read_sql_query(
        f"""
        select *
        from public.jv_race_entries
        where race_id in ({",".join(repr(item) for item in sorted(target_race_ids))})
        """,
        engine,
    ) if target_race_ids else pd.DataFrame()
    sex_series, age_series = _parse_sex_age(entries_raw.get("sex_age", pd.Series(dtype="string"))) if not entries_raw.empty else (pd.Series(dtype="string"), pd.Series(dtype="Int64"))
    entries = _empty_table("entries")
    if not entries_raw.empty:
        race_time_lookup = races[["race_id", "post_time"]]
        entries = entries_raw.merge(race_time_lookup, on="race_id", how="left")
        entries = pd.DataFrame(
            {
                "race_id": entries["race_id"].astype("string"),
                "horse_id": entries["horse_id"].astype("string"),
                "gate": pd.to_numeric(entries["frame_no"], errors="coerce").astype("Int64"),
                "horse_number": pd.to_numeric(entries["horse_no"], errors="coerce").astype("Int64"),
                "carried_weight": _safe_float(entries["carried_weight"]),
                "jockey_id": entries["jockey_id"].astype("string"),
                "trainer_id": entries["trainer_id"].astype("string"),
                "age": age_series.astype("Int64"),
                "sex": sex_series.astype("string"),
                "declared_running_style": pd.NA,
                "event_time": entries["post_time"],
                "available_at": entries["post_time"] - pd.Timedelta(minutes=1),
                "ingested_at": pd.Timestamp.utcnow(),
                "source_id": "postgres:jv_race_entries",
            }
        )

    past_runs_raw = pd.read_sql_query(
        f"""
        select *
        from public.v_race_results
        where extract(year from race_date) between {min_history_year} and {max_test_year}
        """,
        engine,
    )
    past_runs_raw["race_date"] = pd.to_datetime(past_runs_raw["race_date"], utc=False)
    past_runs_raw["post_time"] = _race_datetime(past_runs_raw["race_date"].dt.strftime("%Y-%m-%d"), past_runs_raw["start_time"], config.real_data.source_timezone)
    past_runs = pd.DataFrame(
        {
            "race_id": past_runs_raw["race_id"].astype("string"),
            "horse_id": past_runs_raw["horse_id"].astype("string"),
            "finish_position": pd.to_numeric(past_runs_raw["finish"], errors="coerce").astype("Int64"),
            "finish_time": _parse_finish_time(past_runs_raw["time_text"]),
            "margin": pd.NA,
            "final_odds": pd.to_numeric(past_runs_raw["odds"], errors="coerce"),
            "popularity_rank": pd.to_numeric(past_runs_raw["popularity"], errors="coerce").astype("Int64"),
            "carried_weight": _safe_float(past_runs_raw["carried_weight"]),
            "jockey_id": past_runs_raw["jockey_id"].astype("string"),
            "gate": pd.to_numeric(past_runs_raw["frame_no"], errors="coerce").astype("Int64"),
            "passing_positions": past_runs_raw["passing_order"].astype("string"),
            "event_time": past_runs_raw["post_time"],
            "available_at": past_runs_raw["post_time"] + pd.Timedelta(hours=2),
            "ingested_at": pd.Timestamp.utcnow(),
            "source_id": "postgres:v_race_results",
        }
    )
    race_results = past_runs[past_runs["race_id"].astype(str).isin(target_race_ids)][["race_id", "horse_id", "finish_position", "finish_time", "event_time", "available_at", "ingested_at", "source_id"]].copy()
    race_results["disqualified"] = False
    race_results = race_results.reindex(columns=TABLE_COLUMNS["race_results"])

    if entries_raw.empty:
        odds_snapshots = _empty_table("odds_snapshots")
    else:
        entry_post = races[["race_id", "post_time"]]
        odds_rows = entries_raw.merge(entry_post, on="race_id", how="left")
        odds_snapshots = pd.DataFrame(
            {
                "race_id": odds_rows["race_id"].astype("string"),
                "horse_id": odds_rows["horse_id"].astype("string"),
                "odds_type": "win",
                "odds": pd.to_numeric(odds_rows["odds"], errors="coerce"),
                "observed_at": odds_rows["post_time"] - pd.Timedelta(minutes=1),
                "event_time": odds_rows["post_time"] - pd.Timedelta(minutes=1),
                "available_at": odds_rows["post_time"] - pd.Timedelta(minutes=1),
                "ingested_at": pd.Timestamp.utcnow(),
                "source_id": "postgres:jv_race_entries",
            }
        )

    entry_seen_dates = pd.DataFrame(columns=["horse_id", "sex_age", "seen_date"])
    if not entries_raw.empty:
        entry_seen_dates = entries_raw.merge(races[["race_id", "post_time"]], on="race_id", how="left")[
            ["horse_id", "sex_age", "post_time"]
        ].rename(columns={"post_time": "seen_date"})
    horses_base = pd.concat(
        [
            past_runs_raw[["horse_id", "sex_age", "race_date"]].rename(columns={"race_date": "seen_date"}),
            entry_seen_dates,
        ],
        ignore_index=True,
    ).drop_duplicates(subset=["horse_id", "sex_age"])
    horse_sex, _horse_age = _parse_sex_age(horses_base.get("sex_age", pd.Series(dtype="string")))
    horses = pd.DataFrame(
        {
            "horse_id": horses_base["horse_id"].astype("string"),
            "birth_date": pd.NaT,
            "sex": horse_sex.astype("string"),
            "sire_id": pd.NA,
            "dam_id": pd.NA,
            "damsire_id": pd.NA,
            "event_time": pd.to_datetime(horses_base["seen_date"], utc=False, errors="coerce").dt.tz_localize(config.real_data.source_timezone, ambiguous="NaT", nonexistent="shift_forward").dt.tz_convert("UTC"),
            "available_at": pd.to_datetime(horses_base["seen_date"], utc=False, errors="coerce").dt.tz_localize(config.real_data.source_timezone, ambiguous="NaT", nonexistent="shift_forward").dt.tz_convert("UTC"),
            "ingested_at": pd.Timestamp.utcnow(),
            "source_id": "postgres:v_race_results",
        }
    )
    horses = horses[horses["horse_id"].notna() & (horses["horse_id"].astype("string").str.strip() != "")]
    horses = horses.drop_duplicates(subset=["horse_id"]).reset_index(drop=True)
    if horses["birth_date"].isna().any():
        warnings.append("horses.birth_date unavailable in postgres source; left null")

    lap_raw = pd.read_sql_query(
        f"""
        select *
        from public.jv_race_lap_features
        where race_id in ({",".join(repr(item) for item in sorted(set(past_runs["race_id"].astype(str))))})
        """,
        engine,
    ) if not past_runs.empty else pd.DataFrame()
    track_observations = _empty_table("track_observations")
    if not lap_raw.empty:
        lap_time = pd.to_numeric(lap_raw["race_lap_total"], errors="coerce")
        race_lookup = races[["race_id", "course", "surface", "distance_m", "post_time"]]
        track_observations = lap_raw.merge(race_lookup, on="race_id", how="left")
        track_observations = pd.DataFrame(
            {
                "race_id": track_observations["race_id"].astype("string"),
                "course": track_observations["course"].astype("string"),
                "surface": track_observations["surface"].astype("string"),
                "distance_m": track_observations["distance_m"].astype("Int64"),
                "race_time": lap_time,
                "pace_features": "unknown",
                "inside_outside_features": "neutral",
                "front_closer_features": "neutral",
                "event_time": track_observations["post_time"],
                "available_at": track_observations["post_time"] + pd.Timedelta(hours=2),
                "ingested_at": pd.Timestamp.utcnow(),
                "source_id": "postgres:jv_race_lap_features",
            }
        )
    else:
        warnings.append("jv_race_lap_features unavailable; track_observations left empty")

    tables: dict[str, pd.DataFrame] = {
        "races": races.reset_index(drop=True),
        "entries": entries.reindex(columns=TABLE_COLUMNS["entries"]).reset_index(drop=True),
        "horses": horses.reindex(columns=TABLE_COLUMNS["horses"]).reset_index(drop=True),
        "past_runs": past_runs.reindex(columns=TABLE_COLUMNS["past_runs"]).reset_index(drop=True),
        "sectionals": _empty_table("sectionals"),
        "odds_snapshots": odds_snapshots.reindex(columns=TABLE_COLUMNS["odds_snapshots"]).reset_index(drop=True),
        "track_observations": track_observations.reindex(columns=TABLE_COLUMNS["track_observations"]).reset_index(drop=True),
        "race_results": race_results.reset_index(drop=True),
        "training_logs": _empty_table("training_logs"),
        "paddock": _empty_table("paddock"),
    }
    report = {
        "adapter": "postgres",
        "input": input_path,
        "database_url": database_url,
        "warnings": warnings,
        "mapped_tables": {name: len(frame) for name, frame in tables.items()},
        "target_races": int(races["is_prediction_target"].sum()) if "is_prediction_target" in races.columns else 0,
        "target_races_per_year": config.real_data.target_races_per_year if config.real_data.target_races_per_year is not None else "all",
        "history_races": int(len(races)),
        "years": {"history_start_year": min_history_year, "test_end_year": max_test_year},
    }
    return tables, report
