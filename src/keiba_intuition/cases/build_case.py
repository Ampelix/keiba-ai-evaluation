from __future__ import annotations

import json
from typing import Any

from keiba_ai.data.repository import DataRepository
from keiba_ai.intuition.memory.embeddings import EmbeddingModel
from keiba_ai.intuition.situation_cases import build_situation_cases
from keiba_intuition.db.repository import IntuitionRepository


def build_and_store_cases(
    repository: DataRepository,
    intuition_repo: IntuitionRepository,
    *,
    race_id: str,
    horse_id: str | None = None,
) -> list[dict[str, Any]]:
    observations = intuition_repo.observations_frame()
    cases = build_situation_cases(repository, observation_frame=observations)
    if cases.empty:
        return []
    embedding_model = EmbeddingModel()
    filtered = cases[cases["race_id"].astype(str).eq(str(race_id))].copy()
    if horse_id is not None:
        filtered = filtered[filtered["horse_id"].astype(str).eq(str(horse_id))].copy()
    saved: list[dict[str, Any]] = []
    for row in filtered.to_dict(orient="records"):
        case_json = {
            key: row[key]
            for key in row.keys()
            if key not in {"race_id", "horse_id", "race_date", "result_finish_position", "result_popularity"}
        }
        result_json = {
            "result_finish_position": row.get("result_finish_position"),
            "result_popularity": row.get("result_popularity"),
        }
        intuition_repo.save_situation_case(
            race_id=str(row["race_id"]),
            horse_id=str(row["horse_id"]),
            race_date=str(row["race_date"]),
            case_json=json.loads(json.dumps(case_json, ensure_ascii=False, default=str)),
            result_json=result_json,
        )
        vector = embedding_model.embed_texts([str(row.get("situation_text", ""))])[0].tolist()
        intuition_repo.replace_embedding(
            target_type="situation_case",
            target_id=f"{row['race_id']}::{row['horse_id']}",
            model_name=embedding_model.model_name,
            embedding=vector,
            metadata={"race_id": row["race_id"], "horse_id": row["horse_id"]},
        )
        saved.append(row)
    return saved
