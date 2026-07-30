from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class EvidenceRef(BaseModel):
    evidence_id: str
    evidence_type: str
    source_id: str
    race_id: str | None = None
    horse_id: str | None = None
    observed_at: datetime | None = None
    summary: str


class CriticFinding(BaseModel):
    severity: str
    finding_type: str
    message: str
    affected_horses: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    suggested_action: str
