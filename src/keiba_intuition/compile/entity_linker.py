from __future__ import annotations

from typing import Any

from keiba_ai.data.repository import DataRepository
from keiba_ai.intuition.documents.link_entities import link_entities


def build_entity_catalogs(repository: DataRepository) -> dict[str, dict[str, str]]:
    races = repository.table("races")
    entries = repository.table("entries")
    race_catalog: dict[str, str] = {}
    horse_catalog: dict[str, str] = {}
    if not races.empty:
        for row in races.to_dict(orient="records"):
            race_catalog[str(row["race_id"])] = str(row["race_id"])
            race_name = row.get("race_name")
            if race_name:
                race_catalog[str(race_name)] = str(row["race_id"])
    if not entries.empty:
        for row in entries.to_dict(orient="records"):
            horse_catalog[str(row["horse_id"])] = str(row["horse_id"])
    return {"race_catalog": race_catalog, "horse_catalog": horse_catalog}


def infer_entity_links(
    text: str,
    repository: DataRepository,
    *,
    hinted_race_id: str | None = None,
    hinted_horse_id: str | None = None,
) -> dict[str, Any]:
    catalogs = build_entity_catalogs(repository)
    linked = link_entities(
        text,
        race_catalog=catalogs["race_catalog"],
        horse_catalog=catalogs["horse_catalog"],
    )
    race_ids = linked["mentioned_races"]
    horse_ids = linked["mentioned_horses"]
    race_id = hinted_race_id or (race_ids[0] if len(race_ids) == 1 else None)
    horse_id = hinted_horse_id or (horse_ids[0] if len(horse_ids) == 1 else None)
    return {
        "race_id": race_id,
        "horse_id": horse_id,
        "race_ids": race_ids,
        "horse_ids": horse_ids,
    }
