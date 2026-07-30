from __future__ import annotations

import re

from keiba_intuition.llm.local_client import LocalLLMClient
from keiba_intuition.llm.prompts import summarize_prompt

_RACE_ID_RE = re.compile(r"race_id=([A-Za-z0-9_-]+)")
_HORSE_ID_RE = re.compile(r"horse_id=([A-Za-z0-9_-]+)")


def summarize_text(client: LocalLLMClient, *, text: str, job_id: str | None) -> str:
    try:
        parsed = client.run_json(prompt=summarize_prompt(text), job_id=job_id)
    except Exception:
        return _heuristic_summary(text)
    if not isinstance(parsed, dict):
        return _heuristic_summary(text)
    summary = str(parsed.get("summary", "")).strip()
    if summary:
        return summary
    salient_points = parsed.get("salient_points", [])
    if isinstance(salient_points, list):
        joined = " / ".join(str(item).strip() for item in salient_points if str(item).strip())
        if joined:
            return joined[:40]
    return _heuristic_summary(text)


def _fallback_summary(text: str) -> str:
    compact = " ".join(text.strip().split())
    if not compact:
        return "summary unavailable"
    return compact[:40]


def _heuristic_summary(text: str) -> str:
    compact = " ".join(text.strip().split())
    if not compact:
        return "summary unavailable"

    race_match = _RACE_ID_RE.search(compact)
    horse_match = _HORSE_ID_RE.search(compact)
    prefix_parts = [part for part in [race_match.group(1) if race_match else "", horse_match.group(1) if horse_match else ""] if part]
    prefix = " ".join(prefix_parts)

    sentences = [
        part.strip(" 。\n\t")
        for part in re.split(r"[。.!?\n]+", compact)
        if part.strip(" 。\n\t")
    ]
    useful_sentences = []
    for sentence in sentences:
        normalized = sentence.lower()
        if "race_id=" in normalized or "horse_id=" in normalized:
            continue
        useful_sentences.append(sentence)
        if len(useful_sentences) >= 2:
            break

    body = " / ".join(useful_sentences).strip()
    if prefix and body:
        return f"{prefix} {body}"[:40]
    if body:
        return body[:40]
    if prefix:
        return prefix[:40]
    return _fallback_summary(compact)
