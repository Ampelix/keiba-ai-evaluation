from __future__ import annotations

from pathlib import Path

import pandas as pd

from keiba_ai.intuition.memory.embeddings import EmbeddingModel
from keiba_ai.intuition.memory.store import IntuitionMemoryStore
from keiba_ai.intuition.model.encoders import (
    build_horse_context_text,
    build_interaction_text,
    build_race_context_text,
)
from keiba_ai.intuition.schemas import EmbeddingRecord


def train_and_store_embeddings(
    *,
    memory_path: str | Path,
    horse_context: pd.DataFrame,
    race_context: pd.DataFrame,
) -> dict[str, int]:
    model = EmbeddingModel()
    store = IntuitionMemoryStore(memory_path)
    counts = {"horse_context": 0, "race_context": 0, "interaction_context": 0}

    race_index = race_context.set_index("race_id").to_dict(orient="index")
    horse_texts = horse_context.apply(lambda row: build_horse_context_text(row.to_dict()), axis=1).tolist()
    horse_vectors = model.embed_texts(horse_texts)
    for row, vector in zip(horse_context.to_dict(orient="records"), horse_vectors, strict=False):
        store.add_embedding(
            EmbeddingRecord(
                target_type="horse_context",
                target_id=f"{row['race_id']}::{row['horse_id']}",
                model_name=model.model_name,
                embedding_vector=vector.tolist(),
            )
        )
        counts["horse_context"] += 1

    race_texts = race_context.apply(lambda row: build_race_context_text(row.to_dict()), axis=1).tolist()
    race_vectors = model.embed_texts(race_texts)
    for row, vector in zip(race_context.to_dict(orient="records"), race_vectors, strict=False):
        store.add_embedding(
            EmbeddingRecord(
                target_type="race_context",
                target_id=str(row["race_id"]),
                model_name=model.model_name,
                embedding_vector=vector.tolist(),
            )
        )
        counts["race_context"] += 1

    interaction_texts = [
        build_interaction_text(race_index.get(str(row["race_id"]), {}), row)
        for row in horse_context.to_dict(orient="records")
    ]
    interaction_vectors = model.embed_texts(interaction_texts)
    for row, vector in zip(horse_context.to_dict(orient="records"), interaction_vectors, strict=False):
        store.add_embedding(
            EmbeddingRecord(
                target_type="interaction_context",
                target_id=f"{row['race_id']}::{row['horse_id']}",
                model_name=model.model_name,
                embedding_vector=vector.tolist(),
            )
        )
        counts["interaction_context"] += 1

    store.close()
    return counts
