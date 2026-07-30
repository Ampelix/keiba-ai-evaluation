from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel


class ReviewLabel(BaseModel):
    race_id: str
    horse_id: str
    race_date: datetime
    as_of: datetime
    finish_position: int | None
    is_winner: bool
    field_size: int | None
    surface: str | None
    distance: int | None
    distance_band: str | None
    going: str | None
    course: str | None
    race_class_raw: str | None
    race_class_normalized: str | None
    popularity: int | None
    odds: float | None
    market_rank: int | None
    market_probability: float | None
    no_market_rank: int | None
    no_market_probability: float | None
    active_rank: int | None
    active_probability: float | None
    market_no_market_rank_gap: int | None
    market_no_market_prob_gap: float | None
    race_archetype_posthoc: str
    winner_win_path_label: str
    horse_role_label: str
    condition_fit_label: str
    previsible_level: str
    no_market_failure_mode: str
    market_gap_reason: str
    is_market_gap_case: bool = False
    gap_case_reason: str = "not_gap_case"
    winner_gap_severity: str = "none"
    no_market_under_ranked_winner: bool = False
    market_helped_winner: bool = False
    missing_signal_type: str
    review_confidence: float
    review_uncertainty_reason: str
    label_source: str
    uses_postrace_info: bool
    allowed_as_training_label: bool
    allowed_as_prerace_feature: bool
