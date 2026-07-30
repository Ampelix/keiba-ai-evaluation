from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, Field, HttpUrl


class ObservationType(StrEnum):
    BUYABLE_LOSS = "buyable_loss"
    DANGER_FAVORITE = "danger_favorite"
    WORKOUT_POSITIVE = "workout_positive"
    RACE_REVIEW = "race_review"
    CONDITION_NOTE = "condition_note"
    INTENT_NOTE = "intent_note"
    UNKNOWN = "unknown"


class TimeValidity(StrEnum):
    PRE_RACE = "pre_race"
    POST_RACE = "post_race"
    TIMELESS = "timeless"
    UNKNOWN = "unknown"


class BackoffPolicy(BaseModel):
    status_429_minutes: int = 60
    status_403_disable_domain: bool = True
    status_503_initial_minutes: int = 30


class CrawlerPolicy(BaseModel):
    global_concurrency: int = 4
    per_domain_concurrency: int = 1
    default_delay_seconds: int = 15
    jitter_seconds: int = 10
    max_retries: int = 3
    timeout_seconds: int = 20
    respect_robots_txt: bool = True
    store_raw_html: bool = False
    raw_ttl_days: int = 7
    user_agent: str = "KeibaIntuitionResearchBot/0.1"
    user_contact: str | None = None
    backoff: BackoffPolicy = Field(default_factory=BackoffPolicy)


class SourceDefinition(BaseModel):
    name: str
    domain: str
    allowed_paths: list[str] = Field(default_factory=list)
    source_type: str
    enabled: bool = False


class SourceConfig(BaseModel):
    sources: list[SourceDefinition] = Field(default_factory=list)


class SourceDocument(BaseModel):
    document_id: str | None = None
    source_url: HttpUrl | str
    source_domain: str
    title: str
    published_at: datetime | None = None
    fetched_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    source_type: str
    content_hash: str
    summary: str
    raw_stored: bool = False
    license_note: str | None = None


class DocumentObservation(BaseModel):
    observation_id: str | None = None
    document_id: str | None = None
    race_id: str | None = None
    horse_id: str | None = None
    observation_type: ObservationType = ObservationType.UNKNOWN
    observation_text: str
    confidence: float = 0.1
    time_validity: TimeValidity = TimeValidity.UNKNOWN
    evidence_short: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ExtractedDocument(BaseModel):
    title: str
    published_at: datetime | None = None
    source_url: str
    source_domain: str
    source_type: str
    mentioned_horses: list[str] = Field(default_factory=list)
    mentioned_races: list[str] = Field(default_factory=list)
    mentioned_jockeys: list[str] = Field(default_factory=list)
    mentioned_trainers: list[str] = Field(default_factory=list)
    article_summary: str
    observations: list[DocumentObservation] = Field(default_factory=list)


class EmbeddingRecord(BaseModel):
    embedding_id: str | None = None
    target_type: str
    target_id: str
    model_name: str
    embedding_vector: list[float]
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class PreferencePair(BaseModel):
    pair_id: str | None = None
    race_id: str
    question_type: str
    horse_a_id: str
    horse_b_id: str
    preferred: str
    labeler: str
    confidence: float = 1.0
    memo: str = ""
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class SimilarCase(BaseModel):
    race_id: str
    horse_id: str | None = None
    similarity: float
    finish_position: int | None = None
    popularity: int | None = None
    short_reason: str


class IntuitionScores(BaseModel):
    hidden_upside_score: float = 0.0
    danger_favorite_score: float = 0.0
    buyable_loss_score: float = 0.0
    untrustworthy_good_result_score: float = 0.0
    ceiling_score: float = 0.0
    floor_risk_score: float = 0.0
    one_shot_score: float = 0.0


class SourceObservationView(BaseModel):
    source_url: str
    observation_type: str
    text: str
    confidence: float


class IntuitionScoreRow(BaseModel):
    race_id: str
    horse_id: str
    scores: IntuitionScores
    similar_cases: list[SimilarCase] = Field(default_factory=list)
    source_observations: list[SourceObservationView] = Field(default_factory=list)
