from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine, RowMapping


def _utcnow() -> str:
    return datetime.now(UTC).isoformat()


def _json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def _db_url(value: str | Path) -> str:
    if isinstance(value, Path):
        path = value
    else:
        raw = str(value)
        if "://" in raw:
            return raw
        path = Path(raw)
    path.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{path}"


@dataclass
class JobRecord:
    job_id: str
    job_type: str
    target_type: str
    target_id: str
    payload: dict[str, Any]
    status: str
    attempt_count: int
    last_error: str | None


class IntuitionRepository:
    def __init__(self, path_or_url: str | Path) -> None:
        self.engine: Engine = create_engine(_db_url(path_or_url), future=True)
        self.ensure_schema()

    def ensure_schema(self) -> None:
        schema_path = Path(__file__).with_name("schema.sql")
        schema_text = schema_path.read_text(encoding="utf-8")
        with self.engine.begin() as conn:
            if self.engine.dialect.name == "sqlite":
                raw = conn.connection.driver_connection
                if raw is None:
                    raise RuntimeError("sqlite driver connection unavailable")
                raw.executescript(schema_text)
            else:
                for statement in schema_text.split(";"):
                    sql = statement.strip()
                    if sql:
                        conn.execute(text(sql))

    def close(self) -> None:
        self.engine.dispose()

    def _fetchone(self, sql: str, params: dict[str, Any]) -> RowMapping | None:
        with self.engine.begin() as conn:
            row = conn.execute(text(sql), params).mappings().first()
        return row

    def _fetchall(self, sql: str, params: dict[str, Any] | None = None) -> list[RowMapping]:
        with self.engine.begin() as conn:
            rows = conn.execute(text(sql), params or {}).mappings().all()
        return list(rows)

    def _execute(self, sql: str, params: dict[str, Any]) -> int:
        with self.engine.begin() as conn:
            result = conn.execute(text(sql), params)
        return int(result.rowcount or 0)

    def upsert_frontier_url(
        self,
        *,
        source_url: str,
        source_domain: str,
        source_type: str,
        priority_score: float = 0.5,
        allowed: bool,
        next_fetch_after: str | None = None,
    ) -> str:
        frontier_id = str(uuid.uuid5(uuid.NAMESPACE_URL, source_url))
        now = _utcnow()
        priority_merge_sql = "MAX(crawl_frontier.priority_score, excluded.priority_score)"
        if self.engine.dialect.name != "sqlite":
            priority_merge_sql = "GREATEST(crawl_frontier.priority_score, excluded.priority_score)"
        self._execute(
            f"""
            INSERT INTO crawl_frontier (
              frontier_id, source_url, source_domain, source_type, allowed, status,
              priority_score,
              discovered_at, next_fetch_after, last_fetched_at, last_content_hash,
              fetch_attempt_count, last_error
            ) VALUES (
              :frontier_id, :source_url, :source_domain, :source_type, :allowed, 'pending',
              :priority_score,
              :discovered_at, :next_fetch_after, NULL, NULL, 0, NULL
            )
            ON CONFLICT(source_url) DO UPDATE SET
              source_domain = excluded.source_domain,
              source_type = excluded.source_type,
              priority_score = {priority_merge_sql},
              allowed = excluded.allowed,
              next_fetch_after = COALESCE(crawl_frontier.next_fetch_after, excluded.next_fetch_after)
            """,
            {
                "frontier_id": frontier_id,
                "source_url": source_url,
                "source_domain": source_domain,
                "source_type": source_type,
                "priority_score": priority_score,
                "allowed": int(allowed),
                "discovered_at": now,
                "next_fetch_after": next_fetch_after,
            },
        )
        return frontier_id

    def update_frontier_after_fetch(
        self,
        *,
        source_url: str,
        status: str,
        content_hash: str | None,
        error: str | None,
        next_fetch_after: str | None,
    ) -> None:
        self._execute(
            """
            UPDATE crawl_frontier
            SET status = :status,
                last_fetched_at = :last_fetched_at,
                last_content_hash = COALESCE(:content_hash, last_content_hash),
                fetch_attempt_count = fetch_attempt_count + 1,
                last_error = :last_error,
                next_fetch_after = :next_fetch_after
            WHERE source_url = :source_url
            """,
            {
                "status": status,
                "last_fetched_at": _utcnow(),
                "content_hash": content_hash,
                "last_error": error,
                "next_fetch_after": next_fetch_after,
                "source_url": source_url,
            },
        )

    def get_frontier_row(self, source_url: str) -> RowMapping | None:
        return self._fetchone(
            "SELECT * FROM crawl_frontier WHERE source_url = :source_url",
            {"source_url": source_url},
        )

    def list_frontier(self, status: str | None = None) -> list[RowMapping]:
        if status is None:
            return self._fetchall("SELECT * FROM crawl_frontier ORDER BY priority_score DESC, discovered_at, source_url")
        return self._fetchall(
            "SELECT * FROM crawl_frontier WHERE status = :status ORDER BY priority_score DESC, discovered_at, source_url",
            {"status": status},
        )

    def list_due_frontier(self, *, limit: int = 100) -> list[RowMapping]:
        now = _utcnow()
        return self._fetchall(
            f"""
            SELECT *
            FROM crawl_frontier
            WHERE allowed = 1
              AND status != 'failed'
              AND (
                next_fetch_after IS NULL
                OR next_fetch_after <= :now
              )
            ORDER BY priority_score DESC, discovered_at, source_url
            LIMIT {int(limit)}
            """,
            {"now": now},
        )

    def upsert_source_document(self, payload: dict[str, Any]) -> str:
        now = _utcnow()
        existing = self.get_source_document_by_url(str(payload["source_url"]))
        document_id = str(
            payload.get("document_id")
            or (existing["document_id"] if existing is not None else None)
            or uuid.uuid4()
        )
        self._execute(
            """
            INSERT INTO source_documents (
              document_id, source_url, source_domain, title, published_at, fetched_at,
              content_hash, summary, raw_saved, status, created_at
            ) VALUES (
              :document_id, :source_url, :source_domain, :title, :published_at, :fetched_at,
              :content_hash, :summary, :raw_saved, :status, :created_at
            )
            ON CONFLICT(source_url) DO UPDATE SET
              source_domain = excluded.source_domain,
              title = excluded.title,
              published_at = excluded.published_at,
              fetched_at = excluded.fetched_at,
              content_hash = excluded.content_hash,
              summary = excluded.summary,
              raw_saved = excluded.raw_saved,
              status = excluded.status
            """,
            {
                "document_id": document_id,
                "source_url": payload["source_url"],
                "source_domain": payload["source_domain"],
                "title": payload.get("title", "") or "untitled",
                "published_at": payload.get("published_at"),
                "fetched_at": payload["fetched_at"],
                "content_hash": payload["content_hash"],
                "summary": payload.get("summary", ""),
                "raw_saved": int(bool(payload.get("raw_saved", False))),
                "status": payload.get("status", "fetched"),
                "created_at": payload.get("created_at", now),
            },
        )
        row = self.get_source_document_by_url(str(payload["source_url"]))
        if row is None:
            raise RuntimeError("failed to persist source document")
        return str(row["document_id"])

    def get_source_document(self, document_id: str) -> RowMapping | None:
        return self._fetchone(
            "SELECT * FROM source_documents WHERE document_id = :document_id",
            {"document_id": document_id},
        )

    def get_source_document_by_url(self, source_url: str) -> RowMapping | None:
        return self._fetchone(
            "SELECT * FROM source_documents WHERE source_url = :source_url",
            {"source_url": source_url},
        )

    def update_document_summary(self, document_id: str, summary: str, *, status: str = "summarized") -> None:
        self._execute(
            "UPDATE source_documents SET summary = :summary, status = :status WHERE document_id = :document_id",
            {"summary": summary, "status": status, "document_id": document_id},
        )

    def replace_observations(self, document_id: str, observations: list[dict[str, Any]]) -> None:
        self._execute("DELETE FROM observations WHERE document_id = :document_id", {"document_id": document_id})
        for item in observations:
            observation_id = str(item.get("observation_id") or uuid.uuid4())
            self._execute(
                """
                INSERT INTO observations (
                  observation_id, document_id, race_id, horse_id, observation_type,
                  observation_text, confidence, source_url, time_validity, created_at
                ) VALUES (
                  :observation_id, :document_id, :race_id, :horse_id, :observation_type,
                  :observation_text, :confidence, :source_url, :time_validity, :created_at
                )
                """,
                {
                    "observation_id": observation_id,
                    "document_id": document_id,
                    "race_id": item.get("race_id"),
                    "horse_id": item.get("horse_id"),
                    "observation_type": item.get("observation_type", "unknown"),
                    "observation_text": item.get("observation_text", ""),
                    "confidence": float(item.get("confidence", 0.0)),
                    "source_url": item.get("source_url", ""),
                    "time_validity": item.get("time_validity"),
                    "created_at": item.get("created_at", _utcnow()),
                },
            )

    def update_observations_links(
        self,
        document_id: str,
        *,
        race_id: str | None,
        horse_id: str | None,
    ) -> None:
        updated = self._execute(
            """
            UPDATE observations
            SET race_id = COALESCE(race_id, :race_id), horse_id = COALESCE(horse_id, :horse_id)
            WHERE document_id = :document_id
            """,
            {"race_id": race_id, "horse_id": horse_id, "document_id": document_id},
        )
        if updated == 0:
            self._execute(
                """
                INSERT INTO observations (
                  observation_id, document_id, race_id, horse_id, observation_type,
                  observation_text, confidence, source_url, time_validity, created_at
                ) VALUES (
                  :observation_id, :document_id, :race_id, :horse_id, 'unknown', '', 0.0, '', 'unknown', :created_at
                )
                """,
                {
                    "observation_id": str(uuid.uuid4()),
                    "document_id": document_id,
                    "race_id": race_id,
                    "horse_id": horse_id,
                    "created_at": _utcnow(),
                },
            )

    def observations_frame(self) -> pd.DataFrame:
        with self.engine.begin() as conn:
            frame = pd.read_sql_query(text("SELECT * FROM observations ORDER BY created_at"), conn)
        if frame.empty:
            return frame
        for column in ["race_id", "horse_id", "document_id"]:
            if column in frame.columns:
                frame[column] = frame[column].where(frame[column].notna(), None)
        return frame

    def save_situation_case(
        self,
        *,
        race_id: str,
        horse_id: str,
        race_date: str,
        case_json: dict[str, Any],
        result_json: dict[str, Any] | None,
    ) -> str:
        case_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{race_id}:{horse_id}"))
        self._execute(
            """
            INSERT INTO situation_cases (
              case_id, race_id, horse_id, race_date, case_json, result_json, created_at
            ) VALUES (
              :case_id, :race_id, :horse_id, :race_date, :case_json, :result_json, :created_at
            )
            ON CONFLICT(race_id, horse_id) DO UPDATE SET
              race_date = excluded.race_date,
              case_json = excluded.case_json,
              result_json = excluded.result_json
            """,
            {
                "case_id": case_id,
                "race_id": race_id,
                "horse_id": horse_id,
                "race_date": race_date,
                "case_json": _json_dumps(case_json),
                "result_json": _json_dumps(result_json) if result_json is not None else None,
                "created_at": _utcnow(),
            },
        )
        return case_id

    def load_cases_frame(self) -> pd.DataFrame:
        rows = self._fetchall(
            "SELECT case_id, race_id, horse_id, race_date, case_json, result_json FROM situation_cases ORDER BY race_date"
        )
        records: list[dict[str, Any]] = []
        for row in rows:
            payload = json.loads(str(row["case_json"]))
            result_payload = json.loads(str(row["result_json"])) if row["result_json"] else {}
            merged = {
                "case_id": row["case_id"],
                "race_id": row["race_id"],
                "horse_id": row["horse_id"],
                "race_date": row["race_date"],
                **payload,
                **result_payload,
            }
            records.append(merged)
        return pd.DataFrame(records)

    def save_case_reasoning(
        self,
        *,
        target_race_id: str,
        target_horse_id: str,
        similar_cases: list[dict[str, Any]],
        reasoning: dict[str, Any],
        scores: dict[str, Any],
    ) -> str:
        reasoning_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{target_race_id}:{target_horse_id}:reasoning"))
        self._execute(
            """
            INSERT INTO case_reasoning (
              reasoning_id, target_race_id, target_horse_id, similar_cases_json,
              reasoning_json, scores_json, created_at
            ) VALUES (
              :reasoning_id, :target_race_id, :target_horse_id, :similar_cases_json,
              :reasoning_json, :scores_json, :created_at
            )
            ON CONFLICT(target_race_id, target_horse_id) DO UPDATE SET
              similar_cases_json = excluded.similar_cases_json,
              reasoning_json = excluded.reasoning_json,
              scores_json = excluded.scores_json
            """,
            {
                "reasoning_id": reasoning_id,
                "target_race_id": target_race_id,
                "target_horse_id": target_horse_id,
                "similar_cases_json": _json_dumps(similar_cases),
                "reasoning_json": _json_dumps(reasoning),
                "scores_json": _json_dumps(scores),
                "created_at": _utcnow(),
            },
        )
        return reasoning_id

    def reasoning_rows_for_race(self, race_id: str) -> list[RowMapping]:
        return self._fetchall(
            "SELECT * FROM case_reasoning WHERE target_race_id = :race_id ORDER BY target_horse_id",
            {"race_id": race_id},
        )

    def reasoning_rows_for_horse(self, horse_id: str) -> list[RowMapping]:
        return self._fetchall(
            "SELECT * FROM case_reasoning WHERE target_horse_id = :horse_id ORDER BY created_at DESC",
            {"horse_id": horse_id},
        )

    def upsert_social_account(self, payload: dict[str, Any]) -> str:
        platform = str(payload.get("platform", "x"))
        handle = str(payload["handle"]).strip()
        account_id = str(payload.get("account_id") or uuid.uuid5(uuid.NAMESPACE_URL, f"{platform}:{handle}"))
        self._execute(
            """
            INSERT INTO social_accounts (
              account_id, platform, handle, display_name, trust_tier, source_weight, notes, created_at
            ) VALUES (
              :account_id, :platform, :handle, :display_name, :trust_tier, :source_weight, :notes, :created_at
            )
            ON CONFLICT(platform, handle) DO UPDATE SET
              display_name = excluded.display_name,
              trust_tier = excluded.trust_tier,
              source_weight = excluded.source_weight,
              notes = excluded.notes
            """,
            {
                "account_id": account_id,
                "platform": platform,
                "handle": handle,
                "display_name": payload.get("display_name"),
                "trust_tier": str(payload.get("trust_tier", "medium")),
                "source_weight": float(payload.get("source_weight", 0.5)),
                "notes": payload.get("notes"),
                "created_at": str(payload.get("created_at", _utcnow())),
            },
        )
        row = self._fetchone(
            "SELECT account_id FROM social_accounts WHERE platform = :platform AND handle = :handle",
            {"platform": platform, "handle": handle},
        )
        if row is None:
            raise RuntimeError("failed to persist social account")
        return str(row["account_id"])

    def list_social_accounts(self) -> list[RowMapping]:
        return self._fetchall("SELECT * FROM social_accounts ORDER BY source_weight DESC, created_at DESC")

    def upsert_social_post(self, payload: dict[str, Any]) -> str:
        platform = str(payload.get("platform", "x"))
        post_url = str(payload["post_url"])
        source_text = str(payload.get("source_text", ""))
        content_hash = str(payload.get("content_hash") or sha256(source_text.encode("utf-8")).hexdigest())
        post_id = str(payload.get("post_id") or uuid.uuid5(uuid.NAMESPACE_URL, post_url))
        self._execute(
            """
            INSERT INTO social_posts (
              post_id, account_id, platform, post_url, content_hash, posted_at, race_id,
              horse_id, source_text, summary, status, created_at
            ) VALUES (
              :post_id, :account_id, :platform, :post_url, :content_hash, :posted_at, :race_id,
              :horse_id, :source_text, :summary, :status, :created_at
            )
            ON CONFLICT(post_url) DO UPDATE SET
              account_id = excluded.account_id,
              platform = excluded.platform,
              content_hash = excluded.content_hash,
              posted_at = excluded.posted_at,
              race_id = excluded.race_id,
              horse_id = excluded.horse_id,
              source_text = excluded.source_text,
              summary = excluded.summary,
              status = excluded.status
            """,
            {
                "post_id": post_id,
                "account_id": payload.get("account_id"),
                "platform": platform,
                "post_url": post_url,
                "content_hash": content_hash,
                "posted_at": payload.get("posted_at"),
                "race_id": payload.get("race_id"),
                "horse_id": payload.get("horse_id"),
                "source_text": source_text,
                "summary": str(payload.get("summary", "")),
                "status": str(payload.get("status", "imported")),
                "created_at": str(payload.get("created_at", _utcnow())),
            },
        )
        row = self._fetchone("SELECT post_id FROM social_posts WHERE post_url = :post_url", {"post_url": post_url})
        if row is None:
            raise RuntimeError("failed to persist social post")
        return str(row["post_id"])

    def update_social_post_summary(self, post_url: str, summary: str, *, status: str = "summarized") -> None:
        self._execute(
            """
            UPDATE social_posts
            SET summary = :summary, status = :status
            WHERE post_url = :post_url
            """,
            {"summary": summary, "status": status, "post_url": post_url},
        )

    def fetch_social_posts(
        self,
        *,
        race_id: str | None = None,
        horse_id: str | None = None,
    ) -> list[RowMapping]:
        clauses: list[str] = []
        params: dict[str, Any] = {}
        if race_id is not None:
            clauses.append("p.race_id = :race_id")
            params["race_id"] = race_id
        if horse_id is not None:
            clauses.append("p.horse_id = :horse_id")
            params["horse_id"] = horse_id
        where_sql = ""
        if clauses:
            where_sql = " WHERE " + " AND ".join(clauses)
        return self._fetchall(
            f"""
            SELECT
              p.*,
              a.handle,
              a.display_name,
              a.trust_tier,
              a.source_weight
            FROM social_posts p
            LEFT JOIN social_accounts a ON a.account_id = p.account_id
            {where_sql}
            ORDER BY COALESCE(p.posted_at, p.created_at) DESC
            """,
            params,
        )

    def save_race_digest(self, *, race_id: str, digest: dict[str, Any]) -> str:
        self._execute(
            """
            INSERT INTO race_digests (
              race_id, digest_json, created_at
            ) VALUES (
              :race_id, :digest_json, :created_at
            )
            ON CONFLICT(race_id) DO UPDATE SET
              digest_json = excluded.digest_json,
              created_at = excluded.created_at
            """,
            {
                "race_id": race_id,
                "digest_json": _json_dumps(digest),
                "created_at": _utcnow(),
            },
        )
        return race_id

    def get_race_digest(self, race_id: str) -> dict[str, Any] | None:
        row = self._fetchone("SELECT digest_json FROM race_digests WHERE race_id = :race_id", {"race_id": race_id})
        if row is None:
            return None
        payload = json.loads(str(row["digest_json"]))
        return payload if isinstance(payload, dict) else None

    def list_race_digests(self) -> list[dict[str, Any]]:
        rows = self._fetchall("SELECT race_id, digest_json FROM race_digests ORDER BY created_at DESC")
        records: list[dict[str, Any]] = []
        for row in rows:
            payload = json.loads(str(row["digest_json"]))
            if isinstance(payload, dict):
                records.append(payload)
        return records

    def save_horse_digest(self, *, horse_id: str, digest: dict[str, Any]) -> str:
        self._execute(
            """
            INSERT INTO horse_digests (
              horse_id, digest_json, created_at
            ) VALUES (
              :horse_id, :digest_json, :created_at
            )
            ON CONFLICT(horse_id) DO UPDATE SET
              digest_json = excluded.digest_json,
              created_at = excluded.created_at
            """,
            {
                "horse_id": horse_id,
                "digest_json": _json_dumps(digest),
                "created_at": _utcnow(),
            },
        )
        return horse_id

    def get_horse_digest(self, horse_id: str) -> dict[str, Any] | None:
        row = self._fetchone("SELECT digest_json FROM horse_digests WHERE horse_id = :horse_id", {"horse_id": horse_id})
        if row is None:
            return None
        payload = json.loads(str(row["digest_json"]))
        return payload if isinstance(payload, dict) else None

    def list_horse_digests(self) -> list[dict[str, Any]]:
        rows = self._fetchall("SELECT horse_id, digest_json FROM horse_digests ORDER BY created_at DESC")
        records: list[dict[str, Any]] = []
        for row in rows:
            payload = json.loads(str(row["digest_json"]))
            if isinstance(payload, dict):
                records.append(payload)
        return records

    def save_corpus_reasoning(
        self,
        *,
        scope_type: str,
        scope_id: str,
        reasoning: dict[str, Any],
    ) -> str:
        reasoning_key = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{scope_type}:{scope_id}:corpus_reasoning"))
        self._execute(
            """
            INSERT INTO corpus_reasoning (
              reasoning_key, scope_type, scope_id, reasoning_json, created_at
            ) VALUES (
              :reasoning_key, :scope_type, :scope_id, :reasoning_json, :created_at
            )
            ON CONFLICT(scope_type, scope_id) DO UPDATE SET
              reasoning_json = excluded.reasoning_json,
              created_at = excluded.created_at
            """,
            {
                "reasoning_key": reasoning_key,
                "scope_type": scope_type,
                "scope_id": scope_id,
                "reasoning_json": _json_dumps(reasoning),
                "created_at": _utcnow(),
            },
        )
        return reasoning_key

    def get_corpus_reasoning(self, *, scope_type: str, scope_id: str) -> dict[str, Any] | None:
        row = self._fetchone(
            "SELECT reasoning_json FROM corpus_reasoning WHERE scope_type = :scope_type AND scope_id = :scope_id",
            {"scope_type": scope_type, "scope_id": scope_id},
        )
        if row is None:
            return None
        payload = json.loads(str(row["reasoning_json"]))
        return payload if isinstance(payload, dict) else None

    def list_corpus_reasoning(self, *, scope_type: str | None = None) -> list[dict[str, Any]]:
        if scope_type is None:
            rows = self._fetchall("SELECT reasoning_json FROM corpus_reasoning ORDER BY created_at DESC")
        else:
            rows = self._fetchall(
                "SELECT reasoning_json FROM corpus_reasoning WHERE scope_type = :scope_type ORDER BY created_at DESC",
                {"scope_type": scope_type},
            )
        records: list[dict[str, Any]] = []
        for row in rows:
            payload = json.loads(str(row["reasoning_json"]))
            if isinstance(payload, dict):
                records.append(payload)
        return records

    def replace_embedding(
        self,
        *,
        target_type: str,
        target_id: str,
        model_name: str,
        embedding: list[float],
        metadata: dict[str, Any] | None = None,
    ) -> str:
        embedding_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{target_type}:{target_id}:{model_name}"))
        self._execute(
            """
            INSERT INTO embeddings (
              embedding_id, target_type, target_id, model_name, embedding_json, metadata_json, created_at
            ) VALUES (
              :embedding_id, :target_type, :target_id, :model_name, :embedding_json, :metadata_json, :created_at
            )
            ON CONFLICT(target_type, target_id, model_name) DO UPDATE SET
              embedding_json = excluded.embedding_json,
              metadata_json = excluded.metadata_json
            """,
            {
                "embedding_id": embedding_id,
                "target_type": target_type,
                "target_id": target_id,
                "model_name": model_name,
                "embedding_json": _json_dumps(embedding),
                "metadata_json": _json_dumps(metadata) if metadata is not None else None,
                "created_at": _utcnow(),
            },
        )
        return embedding_id

    def fetch_embeddings(self, target_type: str, model_name: str) -> list[RowMapping]:
        return self._fetchall(
            """
            SELECT * FROM embeddings
            WHERE target_type = :target_type AND model_name = :model_name
            ORDER BY created_at
            """,
            {"target_type": target_type, "model_name": model_name},
        )

    def add_preference_pair(self, payload: dict[str, Any]) -> str:
        pair_id = str(payload.get("pair_id") or uuid.uuid4())
        self._execute(
            """
            INSERT INTO preference_pairs (
              pair_id, race_id, question_type, horse_a_id, horse_b_id,
              selected_horse_id, reason_short, confidence, created_at
            ) VALUES (
              :pair_id, :race_id, :question_type, :horse_a_id, :horse_b_id,
              :selected_horse_id, :reason_short, :confidence, :created_at
            )
            """,
            {
                "pair_id": pair_id,
                "race_id": payload["race_id"],
                "question_type": payload["question_type"],
                "horse_a_id": payload["horse_a_id"],
                "horse_b_id": payload["horse_b_id"],
                "selected_horse_id": payload["selected_horse_id"],
                "reason_short": payload.get("reason_short", ""),
                "confidence": float(payload.get("confidence", 0.0)),
                "created_at": payload.get("created_at", _utcnow()),
            },
        )
        return pair_id

    def add_postmortem(self, payload: dict[str, Any]) -> str:
        postmortem_id = str(payload.get("postmortem_id") or uuid.uuid4())
        self._execute(
            """
            INSERT INTO postmortems (
              postmortem_id, race_id, horse_id, judgement_quality,
              missed_factor, lesson, created_at
            ) VALUES (
              :postmortem_id, :race_id, :horse_id, :judgement_quality,
              :missed_factor, :lesson, :created_at
            )
            """,
            {
                "postmortem_id": postmortem_id,
                "race_id": payload["race_id"],
                "horse_id": payload.get("horse_id"),
                "judgement_quality": payload.get("judgement_quality", "unknown"),
                "missed_factor": payload.get("missed_factor", "unknown"),
                "lesson": payload.get("lesson", ""),
                "created_at": payload.get("created_at", _utcnow()),
            },
        )
        return postmortem_id

    def fetch_preference_pairs(self, race_id: str | None = None) -> list[RowMapping]:
        if race_id is None:
            return self._fetchall("SELECT * FROM preference_pairs ORDER BY created_at DESC")
        return self._fetchall(
            "SELECT * FROM preference_pairs WHERE race_id = :race_id ORDER BY created_at DESC",
            {"race_id": race_id},
        )

    def fetch_postmortems(self, race_id: str | None = None) -> list[RowMapping]:
        if race_id is None:
            return self._fetchall("SELECT * FROM postmortems ORDER BY created_at DESC")
        return self._fetchall(
            "SELECT * FROM postmortems WHERE race_id = :race_id ORDER BY created_at DESC",
            {"race_id": race_id},
        )

    def documents_frame(self) -> pd.DataFrame:
        with self.engine.begin() as conn:
            return pd.read_sql_query(text("SELECT * FROM source_documents ORDER BY fetched_at DESC"), conn)

    def enqueue_job(
        self,
        *,
        job_type: str,
        target_type: str,
        target_id: str,
        payload: dict[str, Any],
    ) -> str:
        existing = self._fetchone(
            """
            SELECT job_id FROM jobs
            WHERE job_type = :job_type AND target_type = :target_type AND target_id = :target_id
              AND status IN ('pending', 'running')
            ORDER BY created_at DESC
            LIMIT 1
            """,
            {
                "job_type": job_type,
                "target_type": target_type,
                "target_id": target_id,
            },
        )
        if existing is not None:
            return str(existing["job_id"])
        job_id = str(uuid.uuid4())
        now = _utcnow()
        self._execute(
            """
            INSERT INTO jobs (
              job_id, job_type, target_type, target_id, payload_json, status,
              attempt_count, last_error, created_at, updated_at
            ) VALUES (
              :job_id, :job_type, :target_type, :target_id, :payload_json, 'pending',
              0, NULL, :created_at, :updated_at
            )
            """,
            {
                "job_id": job_id,
                "job_type": job_type,
                "target_type": target_type,
                "target_id": target_id,
                "payload_json": _json_dumps(payload),
                "created_at": now,
                "updated_at": now,
            },
        )
        return job_id

    def claim_next_job(self) -> JobRecord | None:
        row = self._fetchone(
            """
            SELECT * FROM jobs
            WHERE status = 'pending'
            ORDER BY
              CASE job_type
                WHEN 'extract_observations' THEN 0
                WHEN 'summarize_document' THEN 1
                WHEN 'link_entities' THEN 2
                WHEN 'build_situation_case' THEN 3
                WHEN 'retrieve_similar_cases' THEN 4
                WHEN 'reason_case' THEN 5
                WHEN 'generate_race_report' THEN 6
                WHEN 'build_race_digest' THEN 7
                WHEN 'build_horse_digest' THEN 8
                WHEN 'reason_corpus' THEN 9
                WHEN 'compile_corpus_digest' THEN 10
                WHEN 'add_postmortem' THEN 11
                WHEN 'fetch_document' THEN 12
                ELSE 13
              END,
              created_at,
              job_id
            LIMIT 1
            """,
            {},
        )
        if row is None:
            return None
        self._execute(
            """
            UPDATE jobs
            SET status = 'running', attempt_count = attempt_count + 1, updated_at = :updated_at
            WHERE job_id = :job_id
            """,
            {"updated_at": _utcnow(), "job_id": str(row["job_id"])},
        )
        payload = json.loads(str(row["payload_json"]))
        return JobRecord(
            job_id=str(row["job_id"]),
            job_type=str(row["job_type"]),
            target_type=str(row["target_type"]),
            target_id=str(row["target_id"]),
            payload=payload,
            status="running",
            attempt_count=int(row["attempt_count"]) + 1,
            last_error=None if row["last_error"] is None else str(row["last_error"]),
        )

    def finish_job(self, job_id: str, *, status: str = "done", last_error: str | None = None) -> None:
        self._execute(
            """
            UPDATE jobs
            SET status = :status, last_error = :last_error, updated_at = :updated_at
            WHERE job_id = :job_id
            """,
            {"status": status, "last_error": last_error, "updated_at": _utcnow(), "job_id": job_id},
        )

    def retry_job(self, job_id: str, last_error: str) -> None:
        self._execute(
            """
            UPDATE jobs
            SET status = 'pending', last_error = :last_error, updated_at = :updated_at
            WHERE job_id = :job_id
            """,
            {"last_error": last_error, "updated_at": _utcnow(), "job_id": job_id},
        )

    def requeue_running_jobs(self, *, stale_after_minutes: int = 0) -> int:
        cutoff = None
        if stale_after_minutes > 0:
            cutoff = (datetime.now(UTC) - timedelta(minutes=stale_after_minutes)).isoformat()
        sql = """
            UPDATE jobs
            SET status = 'pending',
                last_error = CASE
                  WHEN last_error IS NULL OR last_error = '' THEN :resume_error
                  ELSE last_error || ' | ' || :resume_error
                END,
                updated_at = :updated_at
            WHERE status = 'running'
        """
        params: dict[str, Any] = {
            "resume_error": "requeued interrupted running job",
            "updated_at": _utcnow(),
        }
        if cutoff is not None:
            sql += " AND updated_at <= :cutoff"
            params["cutoff"] = cutoff
        return self._execute(sql, params)

    def get_job(self, job_id: str) -> RowMapping | None:
        return self._fetchone("SELECT * FROM jobs WHERE job_id = :job_id", {"job_id": job_id})

    def list_jobs(self, status: str | None = None) -> list[RowMapping]:
        if status is None:
            return self._fetchall("SELECT * FROM jobs ORDER BY created_at")
        return self._fetchall(
            "SELECT * FROM jobs WHERE status = :status ORDER BY created_at",
            {"status": status},
        )

    def count_jobs(self, *, status: str | None = None, job_type: str | None = None) -> int:
        clauses: list[str] = []
        params: dict[str, Any] = {}
        if status is not None:
            clauses.append("status = :status")
            params["status"] = status
        if job_type is not None:
            clauses.append("job_type = :job_type")
            params["job_type"] = job_type
        where_sql = ""
        if clauses:
            where_sql = " WHERE " + " AND ".join(clauses)
        row = self._fetchone(f"SELECT COUNT(*) AS count FROM jobs{where_sql}", params)
        if row is None:
            return 0
        return int(row["count"])

    def summarize_jobs(self) -> list[RowMapping]:
        return self._fetchall(
            """
            SELECT job_type, status, COUNT(*) AS job_count
            FROM jobs
            GROUP BY job_type, status
            ORDER BY job_type, status
            """
        )

    def reset_running_jobs(self, *, older_than_minutes: int = 5) -> int:
        cutoff = (datetime.now(UTC) - pd.Timedelta(minutes=older_than_minutes)).isoformat()
        return self._execute(
            """
            UPDATE jobs
            SET status = 'pending', last_error = 'reset_stuck_running_job', updated_at = :updated_at
            WHERE status = 'running' AND updated_at < :cutoff
            """,
            {"updated_at": _utcnow(), "cutoff": cutoff},
        )

    def add_llm_run(
        self,
        *,
        job_id: str | None,
        model_name: str,
        prompt_hash: str,
        prompt_text: str,
        response_text: str,
        parsed_json: dict[str, Any] | list[Any] | None,
        status: str,
        error: str | None,
    ) -> str:
        llm_run_id = str(uuid.uuid4())
        self._execute(
            """
            INSERT INTO llm_runs (
              llm_run_id, job_id, model_name, prompt_hash, prompt_text, response_text,
              parsed_json, status, error, created_at
            ) VALUES (
              :llm_run_id, :job_id, :model_name, :prompt_hash, :prompt_text, :response_text,
              :parsed_json, :status, :error, :created_at
            )
            """,
            {
                "llm_run_id": llm_run_id,
                "job_id": job_id,
                "model_name": model_name,
                "prompt_hash": prompt_hash,
                "prompt_text": prompt_text,
                "response_text": response_text,
                "parsed_json": _json_dumps(parsed_json) if parsed_json is not None else None,
                "status": status,
                "error": error,
                "created_at": _utcnow(),
            },
        )
        return llm_run_id
