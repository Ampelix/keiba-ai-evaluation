from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from typing import TypeVar

import numpy as np
import pandas as pd
from pydantic import BaseModel

from keiba_ai.data.audit import audit_snapshot, validate_required_columns
from keiba_ai.data.ingestion import load_dataset
from keiba_ai.data.snapshots import stable_hash
from keiba_ai.schemas.race import (
    EntryRecord,
    HorseRecord,
    OddsSnapshotRecord,
    PaddockRecord,
    PastRunRecord,
    RaceRecord,
    RaceResultRecord,
    RaceSnapshot,
    SectionalRecord,
    TrackObservationRecord,
    TrainingLogRecord,
)

RecordT = TypeVar("RecordT", bound=BaseModel)


def _model_payload(model_cls: type[RecordT], payload: dict[str, object]) -> dict[str, object]:
    allowed = set(model_cls.model_fields)
    return {key: value for key, value in payload.items() if key in allowed}


def _records(frame: pd.DataFrame, model_cls: type[RecordT]) -> list[RecordT]:
    return [model_cls.model_validate(_model_payload(model_cls, item)) for item in frame.to_dict(orient="records")]


@dataclass
class DataRepository:
    tables: dict[str, pd.DataFrame]
    _prepared_tables: dict[str, pd.DataFrame] = field(init=False, repr=False, default_factory=dict)
    _available_at_ns: dict[str, np.ndarray] = field(init=False, repr=False, default_factory=dict)
    _indices_by_column: dict[tuple[str, str], dict[str, np.ndarray]] = field(init=False, repr=False, default_factory=dict)
    _race_lookup: pd.DataFrame = field(init=False, repr=False, default_factory=pd.DataFrame)

    def __post_init__(self) -> None:
        self._prepare_tables()

    @classmethod
    def from_dir(cls, base_dir: str) -> DataRepository:
        tables = load_dataset(base_dir)
        audit = validate_required_columns(tables)
        if not audit.passed:
            raise ValueError("; ".join(audit.findings))
        return cls(tables=tables)

    def _prepare_tables(self) -> None:
        prepared: dict[str, pd.DataFrame] = {}
        available_at_ns: dict[str, np.ndarray] = {}
        for name, raw in self.tables.items():
            frame = raw.copy()
            if "race_id" in frame.columns:
                frame["_race_id_str"] = frame["race_id"].astype(str)
            if "horse_id" in frame.columns:
                frame["_horse_id_str"] = frame["horse_id"].astype(str)
            if "available_at" in frame.columns:
                order = np.argsort(
                    pd.to_datetime(frame["available_at"], utc=True, errors="coerce").astype("int64").to_numpy(),
                    kind="stable",
                )
                frame = frame.iloc[order].reset_index(drop=True)
                available_at_ns[name] = pd.to_datetime(frame["available_at"], utc=True, errors="coerce").astype("int64").to_numpy()
            prepared[name] = frame
        self._prepared_tables = prepared
        self._available_at_ns = available_at_ns
        self.tables = prepared
        self._build_indices()

    def _build_indices(self) -> None:
        index_keys = [
            ("races", "_race_id_str"),
            ("entries", "_race_id_str"),
            ("entries", "_horse_id_str"),
            ("horses", "_horse_id_str"),
            ("past_runs", "_horse_id_str"),
            ("past_runs", "_race_id_str"),
            ("sectionals", "_horse_id_str"),
            ("sectionals", "_race_id_str"),
            ("odds_snapshots", "_race_id_str"),
            ("race_results", "_race_id_str"),
            ("race_results", "_horse_id_str"),
            ("training_logs", "_horse_id_str"),
            ("paddock", "_race_id_str"),
            ("paddock", "_horse_id_str"),
        ]
        for table_name, column in index_keys:
            frame = self._prepared_tables.get(table_name, pd.DataFrame())
            if frame.empty or column not in frame.columns:
                continue
            self._indices_by_column[(table_name, column)] = {
                key: value.astype(int, copy=False)
                for key, value in frame.groupby(column, sort=False).indices.items()
            }
        races = self._prepared_tables.get("races", pd.DataFrame())
        if not races.empty and "_race_id_str" in races.columns:
            self._race_lookup = races.drop_duplicates(subset=["_race_id_str"], keep="last").set_index("_race_id_str", drop=False)
        past_runs = self._prepared_tables.get("past_runs", pd.DataFrame())
        if not past_runs.empty and "race_id" in past_runs.columns and not races.empty:
            race_lookup = races[
                [
                    "race_id",
                    "race_date",
                    "course",
                    "surface",
                    "distance_m",
                    "going",
                    "race_class",
                    "field_size",
                ]
            ].rename(columns={"race_date": "history_race_date"})
            enriched = past_runs.merge(race_lookup, on="race_id", how="left")
            if "race_date" in enriched.columns and "history_race_date" in enriched.columns:
                enriched = enriched.drop(columns=["race_date"])
            enriched = enriched.rename(columns={"history_race_date": "race_date"})
            if "horse_id" in enriched.columns and "_horse_id_str" not in enriched.columns:
                enriched["_horse_id_str"] = enriched["horse_id"].astype(str)
            if "race_id" in enriched.columns and "_race_id_str" not in enriched.columns:
                enriched["_race_id_str"] = enriched["race_id"].astype(str)
            self._prepared_tables["past_runs_enriched"] = enriched
            if "available_at" in enriched.columns:
                self._available_at_ns["past_runs_enriched"] = pd.to_datetime(
                    enriched["available_at"], utc=True, errors="coerce"
                ).astype("int64").to_numpy()
            if "_horse_id_str" in enriched.columns:
                self._indices_by_column[("past_runs_enriched", "_horse_id_str")] = {
                    key: value.astype(int, copy=False)
                    for key, value in enriched.groupby("_horse_id_str", sort=False).indices.items()
                }
        tracks = self._prepared_tables.get("track_observations", pd.DataFrame())
        if not tracks.empty and "race_id" in tracks.columns and not races.empty:
            with_post_time = tracks.merge(races[["race_id", "post_time"]], on="race_id", how="left")
            if "_race_id_str" not in with_post_time.columns and "race_id" in with_post_time.columns:
                with_post_time["_race_id_str"] = with_post_time["race_id"].astype(str)
            self._prepared_tables["track_observations_enriched"] = with_post_time
            if "available_at" in with_post_time.columns:
                self._available_at_ns["track_observations_enriched"] = pd.to_datetime(
                    with_post_time["available_at"], utc=True, errors="coerce"
                ).astype("int64").to_numpy()

    def _filter_as_of(self, name: str, frame: pd.DataFrame, as_of: datetime | None) -> pd.DataFrame:
        if as_of is None or "available_at" not in frame.columns:
            return frame
        timestamps = self._available_at_ns.get(name)
        if timestamps is None:
            return frame[frame["available_at"].le(pd.Timestamp(as_of))]
        cutoff = np.searchsorted(timestamps, pd.Timestamp(as_of).value, side="right")
        return frame.iloc[:cutoff]

    def _subset_by_keys(self, name: str, column: str, values: Iterable[str], as_of: datetime | None = None) -> pd.DataFrame:
        frame = self._prepared_tables.get(name, pd.DataFrame())
        if frame.empty or column not in frame.columns:
            return frame.iloc[0:0].copy()
        indices = self._indices_by_column.get((name, column), {})
        positions = [indices[value] for value in dict.fromkeys(str(value) for value in values) if value in indices]
        if not positions:
            return frame.iloc[0:0].copy()
        merged = np.concatenate(positions)
        subset = frame.iloc[np.sort(merged)]
        if as_of is not None and "available_at" in subset.columns:
            subset = subset[subset["available_at"].le(pd.Timestamp(as_of))]
        return subset.copy()

    def table(self, name: str, as_of: datetime | None = None) -> pd.DataFrame:
        frame = self._prepared_tables[name]
        return self._filter_as_of(name, frame, as_of).copy()

    def race_ids(self) -> list[str]:
        races = self.tables["races"]
        if races.empty:
            return []
        return races.sort_values("post_time")["race_id"].astype(str).tolist()

    def races_by_year(self, years: Iterable[int]) -> pd.DataFrame:
        frame = self.tables["races"].copy()
        if frame.empty:
            return frame
        frame = frame[frame["race_date"].dt.year.isin(list(years))].copy()
        if "is_prediction_target" in frame.columns:
            target_mask = frame["is_prediction_target"].fillna(True).astype(bool)
            frame = frame[target_mask].copy()
        return frame

    def tables_as_of(self, as_of: datetime) -> dict[str, pd.DataFrame]:
        filtered: dict[str, pd.DataFrame] = {}
        for name in self.tables:
            filtered[name] = self.table(name, as_of=as_of)
        return filtered

    def build_snapshot(self, race_id: str, as_of: datetime) -> RaceSnapshot:
        race_key = str(race_id)
        race_row = self._race_lookup.loc[race_key] if race_key in self._race_lookup.index else None
        if race_row is None:
            raise KeyError(f"race_id not found or unavailable: {race_id}")
        if "available_at" in race_row.index and pd.notna(race_row["available_at"]) and pd.Timestamp(race_row["available_at"]) > pd.Timestamp(as_of):
            raise KeyError(f"race_id not found or unavailable: {race_id}")
        target_date = race_row["race_date"]
        target_entries = self._subset_by_keys("entries", "_race_id_str", [race_key], as_of=as_of)
        horse_ids = target_entries["_horse_id_str"].tolist() if "_horse_id_str" in target_entries.columns else target_entries["horse_id"].astype(str).tolist()
        target_horses = self._subset_by_keys("horses", "_horse_id_str", horse_ids, as_of=as_of)
        past_runs = self._subset_by_keys("past_runs_enriched", "_horse_id_str", horse_ids, as_of=as_of)
        if not past_runs.empty and "race_date" in past_runs.columns:
            past_runs = past_runs[past_runs["race_date"].lt(target_date)].copy()
        past_race_ids = past_runs["_race_id_str"].drop_duplicates().tolist() if "_race_id_str" in past_runs.columns else []
        target_sectionals = self._subset_by_keys("sectionals", "_horse_id_str", horse_ids, as_of=as_of)
        if not target_sectionals.empty and past_race_ids:
            target_sectionals = target_sectionals[target_sectionals["_race_id_str"].isin(past_race_ids)].copy()
        elif not target_sectionals.empty:
            target_sectionals = target_sectionals.iloc[0:0].copy()
        target_odds = self._subset_by_keys("odds_snapshots", "_race_id_str", [race_key], as_of=as_of)
        if not target_odds.empty and "observed_at" in target_odds.columns:
            target_odds = target_odds[target_odds["observed_at"].le(pd.Timestamp(as_of))].copy()
        tracks = self._filter_as_of(
            "track_observations_enriched",
            self._prepared_tables.get("track_observations_enriched", self._prepared_tables.get("track_observations", pd.DataFrame())),
            as_of,
        )
        target_tracks = tracks[
            tracks["course"].eq(race_row["course"])
            & tracks["surface"].eq(race_row["surface"])
            & tracks["distance_m"].sub(race_row["distance_m"]).abs().le(400)
            & tracks["_race_id_str"].ne(race_key)
        ].copy()
        if "post_time" in target_tracks.columns:
            target_tracks = target_tracks[target_tracks["post_time"].le(pd.Timestamp(as_of))].copy()
        target_results = self._subset_by_keys("race_results", "_race_id_str", [race_key], as_of=as_of)
        training_logs = self._subset_by_keys("training_logs", "_horse_id_str", horse_ids, as_of=as_of) if "training_logs" in self.tables else pd.DataFrame()
        target_training_logs = training_logs.copy() if not training_logs.empty else training_logs
        if not target_training_logs.empty and "log_date" in target_training_logs.columns:
            target_training_logs = target_training_logs[
                pd.to_datetime(target_training_logs["log_date"], utc=True, errors="coerce").lt(pd.Timestamp(target_date))
            ].copy()
        paddock = self._subset_by_keys("paddock", "_race_id_str", [race_key], as_of=as_of) if "paddock" in self.tables else pd.DataFrame()
        target_paddock = paddock[paddock["_horse_id_str"].isin(horse_ids)].copy() if not paddock.empty else paddock
        snapshot_hash = stable_hash(
            {
                "race_id": race_id,
                "as_of": as_of.isoformat(),
                "entries": target_entries.to_dict(orient="records"),
                "horses": target_horses.to_dict(orient="records"),
                "past_runs": past_runs.to_dict(orient="records"),
                "odds": target_odds.to_dict(orient="records"),
            }
        )
        snapshot = RaceSnapshot(
            race=RaceRecord.model_validate(_model_payload(RaceRecord, race_row.to_dict())),
            entries=_records(target_entries, EntryRecord),
            horses=_records(target_horses, HorseRecord),
            past_runs=_records(past_runs.drop(columns=["history_race_date"], errors="ignore"), PastRunRecord),
            sectionals=_records(target_sectionals, SectionalRecord),
            odds_snapshots=_records(target_odds, OddsSnapshotRecord),
            track_observations=_records(target_tracks.drop(columns=["post_time"], errors="ignore"), TrackObservationRecord),
            race_results=_records(target_results, RaceResultRecord),
            training_logs=_records(target_training_logs, TrainingLogRecord),
            paddock=_records(target_paddock, PaddockRecord),
            as_of=as_of,
            data_snapshot_hash=snapshot_hash,
            metadata={},
        )
        audit_snapshot(snapshot)
        return snapshot

    def latest_pre_race_odds(self, race_id: str, as_of: datetime) -> pd.DataFrame:
        odds = self._subset_by_keys("odds_snapshots", "_race_id_str", [str(race_id)], as_of=as_of)
        if odds.empty:
            return odds
        odds = odds.sort_values("observed_at")
        return odds.groupby(["race_id", "horse_id", "odds_type"], as_index=False).tail(1)
