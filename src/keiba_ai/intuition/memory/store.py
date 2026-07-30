from __future__ import annotations

import json
import sqlite3
import uuid
from importlib import resources
from pathlib import Path

from keiba_ai.intuition.schemas import (
    DocumentObservation,
    EmbeddingRecord,
    PreferencePair,
    SourceDocument,
)


class IntuitionMemoryStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path)
        self.connection.row_factory = sqlite3.Row
        self.ensure_schema()

    def ensure_schema(self) -> None:
        schema_text = resources.files("keiba_ai.intuition.memory").joinpath("schema.sql").read_text(encoding="utf-8")
        self.connection.executescript(schema_text)
        self.connection.commit()

    def add_document(self, document: SourceDocument) -> str:
        document_id = document.document_id or str(uuid.uuid4())
        payload = document.model_copy(update={"document_id": document_id})
        self.connection.execute(
            """
            INSERT OR REPLACE INTO source_documents
            (document_id, source_url, source_domain, title, published_at, fetched_at, source_type, content_hash, summary, raw_stored, license_note)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                payload.document_id,
                str(payload.source_url),
                payload.source_domain,
                payload.title,
                payload.published_at.isoformat() if payload.published_at else None,
                payload.fetched_at.isoformat(),
                payload.source_type,
                payload.content_hash,
                payload.summary,
                int(payload.raw_stored),
                payload.license_note,
            ),
        )
        self.connection.commit()
        return document_id

    def add_observation(self, observation: DocumentObservation, document_id: str) -> str:
        observation_id = observation.observation_id or str(uuid.uuid4())
        payload = observation.model_copy(update={"observation_id": observation_id, "document_id": document_id})
        self.connection.execute(
            """
            INSERT OR REPLACE INTO document_observations
            (observation_id, document_id, race_id, horse_id, observation_type, observation_text, confidence, time_validity, evidence_short, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                payload.observation_id,
                payload.document_id,
                payload.race_id,
                payload.horse_id,
                payload.observation_type.value,
                payload.observation_text,
                payload.confidence,
                payload.time_validity.value,
                payload.evidence_short,
                payload.created_at.isoformat(),
            ),
        )
        self.connection.commit()
        return observation_id

    def add_embedding(self, record: EmbeddingRecord) -> str:
        embedding_id = record.embedding_id or str(uuid.uuid4())
        payload = record.model_copy(update={"embedding_id": embedding_id})
        self.connection.execute(
            """
            INSERT OR REPLACE INTO embeddings
            (embedding_id, target_type, target_id, model_name, embedding_vector, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                payload.embedding_id,
                payload.target_type,
                payload.target_id,
                payload.model_name,
                json.dumps(payload.embedding_vector),
                payload.created_at.isoformat(),
            ),
        )
        self.connection.commit()
        return embedding_id

    def add_preference_pair(self, pair: PreferencePair) -> str:
        pair_id = pair.pair_id or str(uuid.uuid4())
        payload = pair.model_copy(update={"pair_id": pair_id})
        self.connection.execute(
            """
            INSERT OR REPLACE INTO preference_pairs
            (pair_id, race_id, question_type, horse_a_id, horse_b_id, preferred, labeler, confidence, memo, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                payload.pair_id,
                payload.race_id,
                payload.question_type,
                payload.horse_a_id,
                payload.horse_b_id,
                payload.preferred,
                payload.labeler,
                payload.confidence,
                payload.memo,
                payload.created_at.isoformat(),
            ),
        )
        self.connection.commit()
        return pair_id

    def fetch_observations_for_horse(self, horse_id: str, *, pre_race_only: bool = False) -> list[sqlite3.Row]:
        if pre_race_only:
            query = """
            SELECT * FROM document_observations
            WHERE horse_id = ? AND time_validity IN ('pre_race', 'timeless', 'unknown')
            ORDER BY created_at DESC
            """
        else:
            query = """
            SELECT * FROM document_observations WHERE horse_id = ? ORDER BY created_at DESC
            """
        return list(self.connection.execute(query, (horse_id,)))

    def fetch_embeddings(self, target_type: str, model_name: str) -> list[sqlite3.Row]:
        return list(
            self.connection.execute(
                "SELECT * FROM embeddings WHERE target_type = ? AND model_name = ?",
                (target_type, model_name),
            )
        )

    def fetch_preference_pairs(self) -> list[sqlite3.Row]:
        return list(self.connection.execute("SELECT * FROM preference_pairs ORDER BY created_at"))

    def fetch_documents(self) -> list[sqlite3.Row]:
        return list(self.connection.execute("SELECT * FROM source_documents ORDER BY fetched_at DESC"))

    def close(self) -> None:
        self.connection.close()
