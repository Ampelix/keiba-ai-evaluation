from __future__ import annotations

import re
from collections.abc import Mapping


def _match_catalog(text: str, catalog: Mapping[str, str] | None) -> list[str]:
    if not catalog:
        return []
    lowered = text.lower()
    matched = [entity_id for alias, entity_id in catalog.items() if alias.lower() in lowered]
    return sorted(set(matched))


def link_entities(
    text: str,
    *,
    horse_catalog: Mapping[str, str] | None = None,
    race_catalog: Mapping[str, str] | None = None,
    jockey_catalog: Mapping[str, str] | None = None,
    trainer_catalog: Mapping[str, str] | None = None,
) -> dict[str, list[str]]:
    race_ids = set(re.findall(r"\b\d{12}\b", text))
    return {
        "mentioned_horses": _match_catalog(text, horse_catalog),
        "mentioned_races": sorted(race_ids | set(_match_catalog(text, race_catalog))),
        "mentioned_jockeys": _match_catalog(text, jockey_catalog),
        "mentioned_trainers": _match_catalog(text, trainer_catalog),
    }
