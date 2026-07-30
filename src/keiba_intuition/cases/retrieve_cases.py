from __future__ import annotations

from typing import Any

from keiba_ai.intuition.reasoner import retrieve_similar_cases_for_target
from keiba_intuition.db.repository import IntuitionRepository


def retrieve_and_store_similar_cases(
    intuition_repo: IntuitionRepository,
    *,
    race_id: str,
    horse_id: str,
    top_k: int,
) -> list[dict[str, Any]]:
    cases = intuition_repo.load_cases_frame()
    if cases.empty:
        return []
    similar = retrieve_similar_cases_for_target(cases, race_id=race_id, horse_id=horse_id, top_k=top_k)
    records = similar.to_dict(orient="records")
    intuition_repo.save_case_reasoning(
        target_race_id=race_id,
        target_horse_id=horse_id,
        similar_cases=records,
        reasoning={},
        scores={},
    )
    return records
