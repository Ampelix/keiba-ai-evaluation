from __future__ import annotations

from keiba_ai.data.audit import LeakageError, audit_snapshot
from keiba_ai.experts.base import Expert
from keiba_ai.schemas.expert import ExpertOutput
from keiba_ai.schemas.race import RaceSnapshot


class DataAuditExpert(Expert):
    name = "data_audit"
    required = True

    def predict(self, race_snapshot: RaceSnapshot) -> ExpertOutput:
        try:
            audit = audit_snapshot(race_snapshot)
            status = "ok" if audit.passed else "warning"
            findings = [{"severity": "medium", "message": finding} for finding in audit.findings]
            warnings = list(audit.warnings)
            if not race_snapshot.odds_snapshots:
                findings.append({"severity": "low", "message": "market snapshots unavailable"})
            if not race_snapshot.sectionals:
                findings.append({"severity": "low", "message": "sectionals unavailable"})
            return ExpertOutput(
                expert_name=self.name,
                expert_version=self.version,
                race_id=race_snapshot.race.race_id,
                as_of=race_snapshot.as_of,
                status=status,
                trained=self.trained,
                warnings=warnings,
                metadata={
                    "findings": findings,
                    "future_record_rejection": True,
                    "future_odds_rejection": True,
                    "race_results_rejection": True,
                    "missing_sectionals": not race_snapshot.sectionals,
                    "missing_market": not race_snapshot.odds_snapshots,
                },
            )
        except LeakageError as exc:
            raise RuntimeError(str(exc)) from exc
