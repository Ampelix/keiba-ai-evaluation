from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class TimedRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    available_at: datetime
    source_id: str


class RaceRecord(TimedRecord):
    race_id: str
    race_name: str
    race_date: datetime
    post_time: datetime
    course: str
    surface: str
    distance_m: int
    going: str | None = None
    weather: str | None = None
    race_class: str | None = None
    age_condition: str | None = None
    sex_condition: str | None = None
    weight_rule: str | None = None
    field_size: int
    event_time: datetime | None = None
    ingested_at: datetime | None = None


class EntryRecord(TimedRecord):
    race_id: str
    horse_id: str
    gate: int | None = None
    horse_number: int | None = None
    carried_weight: float | None = None
    jockey_id: str | None = None
    trainer_id: str | None = None
    age: int | None = None
    sex: str | None = None
    declared_running_style: str | None = None
    event_time: datetime | None = None
    ingested_at: datetime | None = None


class HorseRecord(TimedRecord):
    horse_id: str
    birth_date: datetime | None = None
    sex: str | None = None
    sire_id: str | None = None
    dam_id: str | None = None
    damsire_id: str | None = None
    event_time: datetime | None = None
    ingested_at: datetime | None = None


class PastRunRecord(TimedRecord):
    race_id: str
    horse_id: str
    finish_position: int | None = None
    finish_time: float | None = None
    margin: float | None = None
    final_odds: float | None = None
    popularity_rank: int | None = None
    carried_weight: float | None = None
    jockey_id: str | None = None
    gate: int | None = None
    passing_positions: str | None = None
    race_date: datetime | None = None
    course: str | None = None
    surface: str | None = None
    distance_m: int | None = None
    going: str | None = None
    race_class: str | None = None
    field_size: int | None = None
    event_time: datetime | None = None
    ingested_at: datetime | None = None


class SectionalRecord(TimedRecord):
    race_id: str
    horse_id: str
    split_index: int
    split_distance_m: int | None = None
    elapsed_time: float | None = None
    split_time: float | None = None
    position: int | None = None
    event_time: datetime | None = None
    ingested_at: datetime | None = None


class OddsSnapshotRecord(TimedRecord):
    race_id: str
    horse_id: str
    odds_type: str
    odds: float | None = None
    observed_at: datetime
    event_time: datetime | None = None
    ingested_at: datetime | None = None


class TrackObservationRecord(TimedRecord):
    race_id: str
    course: str
    surface: str
    distance_m: int
    race_time: float | None = None
    pace_features: str | None = None
    inside_outside_features: str | None = None
    front_closer_features: str | None = None
    event_time: datetime | None = None
    ingested_at: datetime | None = None


class RaceResultRecord(TimedRecord):
    race_id: str
    horse_id: str
    finish_position: int | None = None
    finish_time: float | None = None
    disqualified: bool | None = None
    event_time: datetime | None = None
    ingested_at: datetime | None = None


class TrainingLogRecord(TimedRecord):
    horse_id: str
    log_date: datetime | None = None
    training_type: str | None = None
    training_score: float | None = None
    event_time: datetime | None = None
    ingested_at: datetime | None = None


class PaddockRecord(TimedRecord):
    race_id: str
    horse_id: str
    paddock_score: float | None = None
    paddock_note: str | None = None
    event_time: datetime | None = None
    ingested_at: datetime | None = None


class SimilarRace(BaseModel):
    race_id: str
    race_name: str
    similarity: float
    differences: list[str] = Field(default_factory=list)
    similarities: list[str] = Field(default_factory=list)
    sample_size: int | None = None
    evidence_id: str | None = None
    used_signature_type: str | None = None
    future_excluded: bool = True
    self_excluded: bool = True
    effective_weight: float | None = None


class PaceScenario(BaseModel):
    scenario_id: str
    label: str
    probability: float
    favored_horses: list[str] = Field(default_factory=list)
    disadvantaged_horses: list[str] = Field(default_factory=list)
    break_conditions: list[str] = Field(default_factory=list)


class RaceSnapshot(BaseModel):
    race: RaceRecord
    entries: list[EntryRecord]
    horses: list[HorseRecord]
    past_runs: list[PastRunRecord]
    sectionals: list[SectionalRecord] = Field(default_factory=list)
    odds_snapshots: list[OddsSnapshotRecord] = Field(default_factory=list)
    track_observations: list[TrackObservationRecord] = Field(default_factory=list)
    race_results: list[RaceResultRecord] = Field(default_factory=list)
    training_logs: list[TrainingLogRecord] = Field(default_factory=list)
    paddock: list[PaddockRecord] = Field(default_factory=list)
    as_of: datetime
    data_snapshot_hash: str
    metadata: dict[str, Any] = Field(default_factory=dict)
