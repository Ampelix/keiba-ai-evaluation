from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class FeatureDomain(StrEnum):
    FUNDAMENTAL = "fundamental"
    MARKET = "market"
    RESULT_HISTORY = "result_history"
    METADATA = "metadata"


class FeatureManifestEntry(BaseModel):
    feature_name: str
    domain: FeatureDomain
    source_table: str
    source_columns: list[str] = Field(default_factory=list)
    available_at_rule: str
    description: str

