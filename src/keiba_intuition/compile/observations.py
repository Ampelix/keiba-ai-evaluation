from __future__ import annotations

from datetime import UTC, datetime

from keiba_intuition.llm.local_client import LocalLLMClient
from keiba_intuition.llm.prompts import observations_prompt

_OBSERVATION_TYPE_MAP = {
    "buyable_loss": "buyable_loss",
    "danger_favorite": "danger_favorite",
    "workout_positive": "workout_positive",
    "race_review": "race_review",
    "condition_note": "condition_note",
    "pace_note": "pace_note",
    "intent_note": "intent_note",
    "unknown": "unknown",
    "過去の成績": "buyable_loss",
    "条件変化": "condition_note",
    "調教": "workout_positive",
    "危険人気": "danger_favorite",
    "展開": "pace_note",
    "陣営": "intent_note",
    "レース回顧": "race_review",
}


def _normalize_observation_type(value: object) -> str:
    raw = str(value or "unknown").strip()
    if raw in _OBSERVATION_TYPE_MAP:
        return _OBSERVATION_TYPE_MAP[raw]
    lowered = raw.lower()
    if lowered in _OBSERVATION_TYPE_MAP:
        return _OBSERVATION_TYPE_MAP[lowered]
    if "条件" in raw:
        return "condition_note"
    if "展開" in raw or "ペース" in raw:
        return "pace_note"
    if "危険" in raw or "人気" in raw:
        return "danger_favorite"
    if "調教" in raw:
        return "workout_positive"
    if "陣営" in raw or "意図" in raw:
        return "intent_note"
    if "回顧" in raw:
        return "race_review"
    if "着順" in raw or "成績" in raw:
        return "buyable_loss"
    return "unknown"


def extract_observations(
    client: LocalLLMClient,
    *,
    text: str,
    source_url: str,
    job_id: str | None,
) -> list[dict[str, object]]:
    parsed = client.run_json(prompt=observations_prompt(text), job_id=job_id)
    if not isinstance(parsed, dict):
        raise ValueError("observations response must be an object")
    raw_observations = parsed.get("observations", [])
    if not isinstance(raw_observations, list):
        raise ValueError("observations field must be a list")
    normalized: list[dict[str, object]] = []
    for item in raw_observations:
        if not isinstance(item, dict):
            continue
        normalized.append(
            {
                "race_id": item.get("race_id"),
                "horse_id": item.get("horse_id"),
                "observation_type": _normalize_observation_type(item.get("observation_type", "unknown")),
                "observation_text": str(item.get("observation_text", "")),
                "confidence": float(item.get("confidence", 0.0)),
                "source_url": source_url,
                "time_validity": str(item.get("time_validity", "unknown")),
                "created_at": datetime.now(UTC).isoformat(),
            }
        )
    return normalized
