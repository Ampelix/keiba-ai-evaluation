from __future__ import annotations

import json
import sqlite3

from keiba_ai.intuition.memory.embeddings import cosine_similarity


def _coerce_float(value: object) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return 0.0
    return 0.0


def retrieve_similar_cases(
    rows: list[sqlite3.Row],
    *,
    query_vector: list[float],
    top_k: int = 10,
) -> list[dict[str, object]]:
    scored: list[dict[str, object]] = []
    for row in rows:
        vector = json.loads(row["embedding_vector"])
        similarity = cosine_similarity(query_vector, vector)
        scored.append(
            {
                "target_id": row["target_id"],
                "target_type": row["target_type"],
                "similarity": float(similarity),
            }
        )
    scored.sort(key=lambda item: _coerce_float(item.get("similarity", 0.0)), reverse=True)
    return scored[:top_k]
