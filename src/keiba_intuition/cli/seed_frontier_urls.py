from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from urllib.parse import urlparse

from keiba_intuition.db.repository import IntuitionRepository


def _load_rows(path: Path) -> list[dict[str, object]]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        rows: list[dict[str, object]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            payload = json.loads(stripped)
            if isinstance(payload, dict):
                rows.append(payload)
        return rows
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            return [item for item in payload if isinstance(item, dict)]
        if isinstance(payload, dict):
            candidates = payload.get("sources")
            if isinstance(candidates, list):
                return [item for item in candidates if isinstance(item, dict)]
        return []
    if suffix in {".csv", ".tsv"}:
        delimiter = "\t" if suffix == ".tsv" else ","
        with path.open("r", encoding="utf-8", newline="") as handle:
            return [dict(row) for row in csv.DictReader(handle, delimiter=delimiter)]
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            rows.append({"source_url": stripped})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-path", default="artifacts/intuition/intuition.sqlite")
    parser.add_argument("--input-path", required=True)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--default-source-type", default="external_note")
    parser.add_argument("--default-priority-score", type=float, default=0.5)
    parser.add_argument("--max-discovered-links", type=int, default=10)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    input_path = Path(args.input_path)
    rows = _load_rows(input_path)
    if args.limit is not None:
        rows = rows[: args.limit]

    repo = IntuitionRepository(args.db_path)
    queued = 0
    discovered = 0
    try:
        for item in rows:
            source_url = str(item.get("source_url", "")).strip()
            if not source_url:
                continue
            parsed = urlparse(source_url)
            source_domain = parsed.netloc or "manual"
            source_type = str(item.get("source_type", args.default_source_type))
            priority_score = float(str(item.get("priority_score", args.default_priority_score)))
            repo.upsert_frontier_url(
                source_url=source_url,
                source_domain=source_domain,
                source_type=source_type,
                priority_score=priority_score,
                allowed=True,
            )
            discovered += 1
            repo.enqueue_job(
                job_type="fetch_document",
                target_type="document",
                target_id=source_url,
                payload={
                    "source_url": source_url,
                    "source_type": source_type,
                    "title": item.get("title"),
                    "published_at": item.get("published_at"),
                    "text": item.get("text"),
                    "race_id": item.get("race_id"),
                    "horse_id": item.get("horse_id"),
                    "data_dir": args.data_dir,
                    "top_k": args.top_k,
                    "priority_score": priority_score,
                    "max_discovered_links": int(
                        str(item.get("max_discovered_links", args.max_discovered_links))
                    ),
                },
            )
            queued += 1
        print(f"frontier_upserts={discovered}")
        print(f"fetch_jobs_queued={queued}")
    finally:
        repo.close()


if __name__ == "__main__":
    main()
