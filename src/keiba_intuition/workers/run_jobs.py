from __future__ import annotations

import argparse
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

import pandas as pd
import yaml

from keiba_ai.data.repository import DataRepository
from keiba_ai.intuition.memory.embeddings import EmbeddingModel
from keiba_intuition.cases.build_case import build_and_store_cases
from keiba_intuition.cases.reason_case import generate_race_report, reason_and_store_case
from keiba_intuition.cases.retrieve_cases import retrieve_and_store_similar_cases
from keiba_intuition.compile.aggregate_digests import (
    build_corpus_reasoning,
    build_horse_digest,
    build_race_digest,
)
from keiba_intuition.compile.corpus_digest import write_corpus_digest
from keiba_intuition.compile.entity_linker import infer_entity_links
from keiba_intuition.compile.observations import extract_observations
from keiba_intuition.compile.summarize import summarize_text
from keiba_intuition.db.repository import IntuitionRepository, JobRecord
from keiba_intuition.ingestion.crawler import fetch_document, source_allowed
from keiba_intuition.llm.local_client import LocalLLMClient
from keiba_intuition.training.postmortem import add_postmortem


def _log(message: str) -> None:
    timestamp = datetime.now(UTC).isoformat()
    print(f"[{timestamp}] {message}", flush=True)


def _repository_from_payload(payload: dict[str, Any]) -> DataRepository:
    data_dir = payload.get("data_dir")
    if not isinstance(data_dir, str):
        raise ValueError("payload.data_dir is required for repository-backed jobs")
    return DataRepository.from_dir(data_dir)


def _schedule_due_frontier_jobs(
    intuition_repo: IntuitionRepository,
    *,
    data_dir: str | None,
    top_k: int,
    max_discovered_links: int,
    max_pending_fetch_jobs: int,
) -> int:
    current_pending_fetch = intuition_repo.count_jobs(status="pending", job_type="fetch_document")
    if current_pending_fetch >= max_pending_fetch_jobs:
        return 0
    available_slots = max_pending_fetch_jobs - current_pending_fetch
    scheduled = 0
    limit = min(100, available_slots)
    if limit <= 0:
        return 0
    for row in intuition_repo.list_due_frontier(limit=limit):
        source_url = str(row["source_url"])
        job_id = intuition_repo.enqueue_job(
            job_type="fetch_document",
            target_type="document",
            target_id=source_url,
            payload={
                "source_url": source_url,
                "source_type": str(row["source_type"]),
                "title": None,
                "published_at": None,
                "text": None,
                "race_id": None,
                "horse_id": None,
                "data_dir": data_dir,
                "top_k": top_k,
                "priority_score": float(row["priority_score"]),
                "max_discovered_links": max_discovered_links,
            },
        )
        if job_id:
            scheduled += 1
    return scheduled


def process_job(
    intuition_repo: IntuitionRepository,
    llm_client: LocalLLMClient,
    job: JobRecord,
    *,
    crawler_policy_path: str,
    source_config_path: str,
    artifact_root: str,
) -> None:
    payload = job.payload
    if job.job_type == "fetch_document":
        source_url = str(payload["source_url"])
        source_domain = urlparse(source_url).netloc or "manual"
        frontier = intuition_repo.get_frontier_row(source_url)
        intuition_repo.upsert_frontier_url(
            source_url=source_url,
            source_domain=source_domain,
            source_type=str(payload.get("source_type", "external_note")),
            priority_score=float(payload.get("priority_score", 0.9 if payload.get("race_id") else 0.5)),
            allowed=True,
        )
        if frontier is not None and frontier["next_fetch_after"] is not None:
            next_fetch_after = pd.Timestamp(str(frontier["next_fetch_after"]))
            if next_fetch_after > pd.Timestamp(datetime.now(UTC)):
                intuition_repo.update_frontier_after_fetch(
                    source_url=source_url,
                    status="skipped",
                    content_hash=None,
                    error=None,
                    next_fetch_after=str(frontier["next_fetch_after"]),
                )
                intuition_repo.finish_job(job.job_id, status="skipped")
                return
        fetched = fetch_document(
            source_url=source_url,
            crawler_policy_path=crawler_policy_path,
            source_config_path=source_config_path,
            inline_text=payload.get("text"),
        )
        existing = intuition_repo.get_source_document_by_url(source_url)
        if existing is not None and str(existing["content_hash"]) == str(fetched["content_hash"]):
            intuition_repo.update_frontier_after_fetch(
                source_url=source_url,
                status="done",
                content_hash=fetched["content_hash"],
                error=None,
                next_fetch_after=fetched.get("next_fetch_after"),
            )
            intuition_repo.finish_job(job.job_id, status="skipped")
            return
        document_id = intuition_repo.upsert_source_document(
            {
                "document_id": fetched["content_hash"],
                "source_url": source_url,
                "source_domain": fetched["source_domain"],
                "title": payload.get("title", fetched["title"]),
                "published_at": payload.get("published_at"),
                "fetched_at": fetched["fetched_at"],
                "content_hash": fetched["content_hash"],
                "summary": "",
                "raw_saved": False,
                "status": "fetched",
            }
        )
        intuition_repo.update_frontier_after_fetch(
            source_url=source_url,
            status="done",
            content_hash=fetched["content_hash"],
            error=None,
            next_fetch_after=fetched.get("next_fetch_after"),
        )
        next_payload = {**payload, "document_id": document_id, "cleaned_text": fetched["cleaned_text"]}
        discovered_links: list[object] = list(fetched.get("discovered_links", []))
        source_config = yaml.safe_load(Path(source_config_path).read_text(encoding="utf-8")) or {}
        if isinstance(discovered_links, list):
            for link in discovered_links[: int(payload.get("max_discovered_links", 10))]:
                if not isinstance(link, str) or not link.strip():
                    continue
                absolute = urljoin(source_url, link)
                parsed = urlparse(absolute)
                if parsed.scheme not in {"http", "https"}:
                    continue
                allowed, discovered_source_type = source_allowed(absolute, source_config)
                if not allowed:
                    continue
                intuition_repo.upsert_frontier_url(
                    source_url=absolute,
                    source_domain=parsed.netloc,
                    source_type=str(discovered_source_type or payload.get("source_type", fetched.get("source_type", "external_note"))),
                    priority_score=max(0.1, float(payload.get("priority_score", 0.5)) - 0.2),
                    allowed=True,
                )
                intuition_repo.enqueue_job(
                    job_type="fetch_document",
                    target_type="document",
                    target_id=absolute,
                    payload={
                        **payload,
                        "source_url": absolute,
                        "source_type": str(discovered_source_type or payload.get("source_type", fetched.get("source_type", "external_note"))),
                        "title": None,
                        "text": None,
                        "priority_score": max(0.1, float(payload.get("priority_score", 0.5)) - 0.2),
                    },
                )
        intuition_repo.enqueue_job(
            job_type="summarize_document",
            target_type="document",
            target_id=document_id,
            payload=next_payload,
        )
        intuition_repo.enqueue_job(
            job_type="extract_observations",
            target_type="document",
            target_id=document_id,
            payload=next_payload,
        )
        intuition_repo.finish_job(job.job_id)
        return

    if job.job_type == "summarize_document":
        summary = summarize_text(llm_client, text=str(payload["cleaned_text"]), job_id=job.job_id)
        intuition_repo.update_document_summary(str(payload["document_id"]), summary)
        intuition_repo.update_social_post_summary(str(payload.get("post_url", payload["source_url"])), summary)
        model = EmbeddingModel()
        vector = model.embed_texts([summary])[0].tolist()
        intuition_repo.replace_embedding(
            target_type="document_summary",
            target_id=str(payload["document_id"]),
            model_name=model.model_name,
            embedding=vector,
            metadata={"source_url": payload.get("source_url")},
        )
        intuition_repo.finish_job(job.job_id)
        return

    if job.job_type == "extract_observations":
        observations = extract_observations(
            llm_client,
            text=str(payload["cleaned_text"]),
            source_url=str(payload["source_url"]),
            job_id=job.job_id,
        )
        intuition_repo.replace_observations(str(payload["document_id"]), observations)
        model = EmbeddingModel()
        for index, item in enumerate(observations):
            vector = model.embed_texts([str(item.get("observation_text", ""))])[0].tolist()
            intuition_repo.replace_embedding(
                target_type="observation_note",
                target_id=f"{payload['document_id']}::{index}",
                model_name=model.model_name,
                embedding=vector,
                metadata={"document_id": payload["document_id"], "source_url": payload.get("source_url")},
            )
        intuition_repo.enqueue_job(
            job_type="link_entities",
            target_type="document",
            target_id=str(payload["document_id"]),
            payload=payload,
        )
        intuition_repo.finish_job(job.job_id)
        return

    if job.job_type == "link_entities":
        repository = _repository_from_payload(payload)
        linked = infer_entity_links(
            str(payload["cleaned_text"]),
            repository,
            hinted_race_id=payload.get("race_id"),
            hinted_horse_id=payload.get("horse_id"),
        )
        race_id = linked.get("race_id")
        horse_id = linked.get("horse_id")
        intuition_repo.update_observations_links(str(payload["document_id"]), race_id=race_id, horse_id=horse_id)
        if race_id is not None:
            intuition_repo.enqueue_job(
                job_type="build_situation_case",
                target_type="race",
                target_id=str(race_id),
                payload={**payload, "race_id": race_id, "horse_id": horse_id},
            )
        intuition_repo.finish_job(job.job_id)
        return

    if job.job_type == "build_situation_case":
        repository = _repository_from_payload(payload)
        saved = build_and_store_cases(
            repository,
            intuition_repo,
            race_id=str(payload["race_id"]),
            horse_id=payload.get("horse_id"),
        )
        if not saved:
            intuition_repo.finish_job(
                job.job_id,
                status="skipped",
                last_error=f"no situation cases built for race_id={payload['race_id']}",
            )
            return
        for row in saved:
            intuition_repo.enqueue_job(
                job_type="retrieve_similar_cases",
                target_type="case",
                target_id=f"{row['race_id']}::{row['horse_id']}",
                payload={**payload, "race_id": str(row["race_id"]), "horse_id": str(row["horse_id"])},
            )
            intuition_repo.enqueue_job(
                job_type="reason_case",
                target_type="case",
                target_id=f"{row['race_id']}::{row['horse_id']}",
                payload={**payload, "race_id": str(row["race_id"]), "horse_id": str(row["horse_id"])},
            )
            intuition_repo.enqueue_job(
                job_type="build_horse_digest",
                target_type="horse",
                target_id=str(row["horse_id"]),
                payload={**payload, "race_id": str(row["race_id"]), "horse_id": str(row["horse_id"])},
            )
        intuition_repo.enqueue_job(
            job_type="generate_race_report",
            target_type="race",
            target_id=str(payload["race_id"]),
            payload=payload,
        )
        intuition_repo.enqueue_job(
            job_type="build_race_digest",
            target_type="race",
            target_id=str(payload["race_id"]),
            payload=payload,
        )
        intuition_repo.enqueue_job(
            job_type="reason_corpus",
            target_type="corpus",
            target_id="global",
            payload={"scope_id": "global", "artifact_root": artifact_root},
        )
        intuition_repo.enqueue_job(
            job_type="compile_corpus_digest",
            target_type="corpus",
            target_id="global",
            payload={"artifact_root": artifact_root},
        )
        intuition_repo.finish_job(job.job_id)
        return

    if job.job_type == "retrieve_similar_cases":
        retrieve_and_store_similar_cases(
            intuition_repo,
            race_id=str(payload["race_id"]),
            horse_id=str(payload["horse_id"]),
            top_k=int(payload.get("top_k", 20)),
        )
        intuition_repo.finish_job(job.job_id)
        return

    if job.job_type == "reason_case":
        reason_and_store_case(
            intuition_repo,
            race_id=str(payload["race_id"]),
            horse_id=str(payload["horse_id"]),
            top_k=int(payload.get("top_k", 20)),
        )
        intuition_repo.finish_job(job.job_id)
        return

    if job.job_type == "generate_race_report":
        generate_race_report(
            intuition_repo,
            race_id=str(payload["race_id"]),
            artifact_root=artifact_root,
            top_k=int(payload.get("top_k", 20)),
        )
        intuition_repo.finish_job(job.job_id)
        return

    if job.job_type == "build_race_digest":
        build_race_digest(
            intuition_repo,
            llm_client,
            race_id=str(payload["race_id"]),
            artifact_root=artifact_root,
            job_id=job.job_id,
        )
        intuition_repo.finish_job(job.job_id)
        return

    if job.job_type == "build_horse_digest":
        build_horse_digest(
            intuition_repo,
            llm_client,
            horse_id=str(payload["horse_id"]),
            artifact_root=artifact_root,
            job_id=job.job_id,
        )
        intuition_repo.finish_job(job.job_id)
        return

    if job.job_type == "reason_corpus":
        build_corpus_reasoning(
            intuition_repo,
            llm_client,
            scope_id=str(payload.get("scope_id", "global")),
            artifact_root=payload.get("artifact_root", artifact_root),
            job_id=job.job_id,
        )
        intuition_repo.finish_job(job.job_id)
        return

    if job.job_type == "add_postmortem":
        add_postmortem(intuition_repo, payload)
        race_id = payload.get("race_id")
        horse_id = payload.get("horse_id")
        if race_id is not None:
            intuition_repo.enqueue_job(
                job_type="build_race_digest",
                target_type="race",
                target_id=str(race_id),
                payload={"race_id": str(race_id)},
            )
        if horse_id is not None:
            intuition_repo.enqueue_job(
                job_type="build_horse_digest",
                target_type="horse",
                target_id=str(horse_id),
                payload={"horse_id": str(horse_id)},
            )
        intuition_repo.enqueue_job(
            job_type="reason_corpus",
            target_type="corpus",
            target_id="global",
            payload={"scope_id": "global", "artifact_root": artifact_root},
        )
        intuition_repo.finish_job(job.job_id)
        return

    if job.job_type == "compile_corpus_digest":
        write_corpus_digest(intuition_repo, artifact_root=payload.get("artifact_root", artifact_root))
        intuition_repo.finish_job(job.job_id)
        return

    intuition_repo.finish_job(job.job_id, status="skipped", last_error=f"unknown job_type={job.job_type}")


def run_once(
    *,
    db_path: str,
    llm_config: str,
    crawler_policy_path: str,
    source_config_path: str,
    artifact_root: str,
    data_dir: str | None = None,
    top_k: int = 20,
    max_discovered_links: int = 10,
    max_pending_fetch_jobs: int = 200,
) -> bool:
    intuition_repo = IntuitionRepository(db_path)
    llm_client = LocalLLMClient(llm_config, intuition_repo)
    job = intuition_repo.claim_next_job()
    if job is None:
        scheduled = _schedule_due_frontier_jobs(
            intuition_repo,
            data_dir=data_dir,
            top_k=top_k,
            max_discovered_links=max_discovered_links,
            max_pending_fetch_jobs=max_pending_fetch_jobs,
        )
        if scheduled > 0:
            _log(f"scheduled {scheduled} due frontier jobs")
            job = intuition_repo.claim_next_job()
        if job is None:
            _log("no pending jobs")
            intuition_repo.close()
            return False
    _log(f"claimed job job_id={job.job_id} type={job.job_type} target={job.target_type}:{job.target_id} attempt={job.attempt_count}")
    try:
        process_job(
            intuition_repo,
            llm_client,
            job,
            crawler_policy_path=crawler_policy_path,
            source_config_path=source_config_path,
            artifact_root=artifact_root,
        )
        final_row = intuition_repo.get_job(job.job_id)
        final_status = "unknown" if final_row is None else str(final_row["status"])
        _log(f"finished job job_id={job.job_id} type={job.job_type} status={final_status}")
    except Exception as exc:
        if job.attempt_count <= 2:
            intuition_repo.retry_job(job.job_id, str(exc))
            _log(f"retrying job job_id={job.job_id} type={job.job_type} error={exc}")
        else:
            if job.job_type == "fetch_document":
                intuition_repo.update_frontier_after_fetch(
                    source_url=str(job.payload.get("source_url", job.target_id)),
                    status="failed",
                    content_hash=None,
                    error=str(exc),
                    next_fetch_after=None,
                )
            intuition_repo.finish_job(job.job_id, status="failed", last_error=str(exc))
            _log(f"failed job job_id={job.job_id} type={job.job_type} error={exc}")
    finally:
        intuition_repo.close()
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-path", default="artifacts/intuition/intuition.sqlite")
    parser.add_argument("--llm-config", default="configs/local_llm.yaml")
    parser.add_argument("--crawler-policy", default="configs/crawler_policy.yaml")
    parser.add_argument("--source-config", default="configs/intuition_sources.yaml")
    parser.add_argument("--artifact-root", default="artifacts/intuition")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--max-discovered-links", type=int, default=10)
    parser.add_argument("--max-pending-fetch-jobs", type=int, default=200)
    parser.add_argument("--poll-seconds", type=float, default=2.0)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true")
    mode.add_argument("--loop", action="store_true")
    args = parser.parse_args()

    Path(args.artifact_root).mkdir(parents=True, exist_ok=True)
    if args.loop:
        while True:
            handled = run_once(
                db_path=args.db_path,
                llm_config=args.llm_config,
                crawler_policy_path=args.crawler_policy,
                source_config_path=args.source_config,
                artifact_root=args.artifact_root,
                data_dir=args.data_dir,
                top_k=args.top_k,
                max_discovered_links=args.max_discovered_links,
                max_pending_fetch_jobs=args.max_pending_fetch_jobs,
            )
            if not handled:
                time.sleep(args.poll_seconds)
    run_once(
        db_path=args.db_path,
        llm_config=args.llm_config,
        crawler_policy_path=args.crawler_policy,
        source_config_path=args.source_config,
        artifact_root=args.artifact_root,
        data_dir=args.data_dir,
        top_k=args.top_k,
        max_discovered_links=args.max_discovered_links,
        max_pending_fetch_jobs=args.max_pending_fetch_jobs,
    )


if __name__ == "__main__":
    main()
