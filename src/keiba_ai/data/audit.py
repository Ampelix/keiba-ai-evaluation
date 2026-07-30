from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from keiba_ai.schemas.race import RaceSnapshot


class LeakageError(RuntimeError):
    pass


@dataclass
class AuditResult:
    passed: bool
    warnings: list[str] = field(default_factory=list)
    findings: list[str] = field(default_factory=list)


def validate_required_columns(tables: dict[str, pd.DataFrame]) -> AuditResult:
    warnings: list[str] = []
    findings: list[str] = []
    for name, frame in tables.items():
        if "available_at" not in frame.columns:
            findings.append(f"{name}: missing available_at")
    return AuditResult(passed=not findings, warnings=warnings, findings=findings)


def audit_snapshot(snapshot: RaceSnapshot) -> AuditResult:
    warnings: list[str] = []
    findings: list[str] = []
    as_of = snapshot.as_of
    record_groups: dict[str, list[Any]] = {
        "entries": snapshot.entries,
        "horses": snapshot.horses,
        "past_runs": snapshot.past_runs,
        "sectionals": snapshot.sectionals,
        "odds_snapshots": snapshot.odds_snapshots,
        "track_observations": snapshot.track_observations,
    }
    for label, records in record_groups.items():
        future_records = [record for record in records if record.available_at > as_of]
        if future_records:
            raise LeakageError(f"{label}: found data with available_at after as_of")
    if any(result.finish_position is not None for result in snapshot.race_results):
        raise LeakageError("race_results for target race must not be present before prediction")
    horse_ids = [entry.horse_id for entry in snapshot.entries]
    if len(horse_ids) != len(set(horse_ids)):
        findings.append("duplicate_horse_entry")
    if not snapshot.sectionals:
        warnings.append("sectionals_unavailable")
    if not snapshot.odds_snapshots:
        warnings.append("market_unavailable")
    if len(snapshot.past_runs) == 0:
        warnings.append("no_past_runs_for_any_entry")
    return AuditResult(passed=not findings, warnings=warnings, findings=findings)
