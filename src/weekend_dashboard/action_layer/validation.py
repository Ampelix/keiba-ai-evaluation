from __future__ import annotations

import pandas as pd

from .rules import HORSE_ACTION_LABELS, RACE_ACTION_TYPES


REQUIRED_INPUT_COLUMNS = [
    "race_id",
    "race_date",
    "race_name",
    "horse_id",
    "horse_name",
    "pure_rank_score",
    "pure_rank_in_race",
    "probability_block_score",
    "market_gap_score",
    "market_adjusted_score",
    "market_adjusted_rank_in_race",
    "risk_score",
    "first_pass_label",
]


def validate_input(df: pd.DataFrame) -> None:
    missing = [col for col in REQUIRED_INPUT_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"missing action layer input columns: {missing}")


def validate_outputs(horses: pd.DataFrame, races: pd.DataFrame) -> None:
    bad_horse = sorted(set(horses["horse_action_label"].dropna()) - set(HORSE_ACTION_LABELS))
    bad_race = sorted(set(races["race_action_type"].dropna()) - set(RACE_ACTION_TYPES))
    missing_horse = [col for col in ["action_rule_trace", "action_reject_reason", "action_threshold_version"] if col not in horses.columns]
    missing_race = [col for col in ["race_rule_trace", "race_reject_reason", "race_threshold_version"] if col not in races.columns]
    if bad_horse:
        raise ValueError(f"unknown horse_action_label: {bad_horse}")
    if bad_race:
        raise ValueError(f"unknown race_action_type: {bad_race}")
    if missing_horse:
        raise ValueError(f"missing action layer horse output columns: {missing_horse}")
    if missing_race:
        raise ValueError(f"missing action layer race output columns: {missing_race}")
