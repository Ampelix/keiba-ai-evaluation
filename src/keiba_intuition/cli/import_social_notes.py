from __future__ import annotations

import argparse
import csv
import json
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

from keiba_intuition.db.repository import IntuitionRepository


def _load_rows(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        rows: list[dict[str, Any]] = []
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
        return []
    delimiter = "\t" if suffix == ".tsv" else ","
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle, delimiter=delimiter)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-path", default="artifacts/intuition/intuition.sqlite")
    parser.add_argument("--input-path", required=True)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--default-platform", default="x")
    parser.add_argument("--default-trust-tier", default="medium")
    parser.add_argument("--default-source-weight", type=float, default=0.6)
    args = parser.parse_args()

    rows = _load_rows(Path(args.input_path))
    repo = IntuitionRepository(args.db_path)
    account_count = 0
    post_count = 0
    job_count = 0
    try:
        for item in rows:
            source_text = str(item.get("source_text", "")).strip()
            handle = str(item.get("account_handle", "")).strip()
            if not source_text or not handle:
                continue
            platform = str(item.get("platform", args.default_platform))
            account_id = repo.upsert_social_account(
                {
                    "platform": platform,
                    "handle": handle,
                    "display_name": item.get("display_name"),
                    "trust_tier": item.get("trust_tier", args.default_trust_tier),
                    "source_weight": float(str(item.get("source_weight", args.default_source_weight))),
                    "notes": item.get("notes"),
                }
            )
            account_count += 1
            post_url = str(item.get("post_url", "")).strip()
            digest = sha256(f"{platform}:{handle}:{source_text}".encode()).hexdigest()[:16]
            if not post_url:
                post_url = f"social://{platform}/{handle}/{digest}"
            source_url = f"social://{platform}/{handle}/{digest}"
            post_id = repo.upsert_social_post(
                {
                    "account_id": account_id,
                    "platform": platform,
                    "post_url": post_url,
                    "posted_at": item.get("posted_at") or datetime.now(UTC).isoformat(),
                    "race_id": item.get("race_id") or None,
                    "horse_id": item.get("horse_id") or None,
                    "source_text": source_text,
                    "summary": "",
                    "status": "imported",
                }
            )
            post_count += 1
            title = str(item.get("title", "")).strip() or f"{platform}:{handle}"
            repo.enqueue_job(
                job_type="fetch_document",
                target_type="document",
                target_id=source_url,
                payload={
                    "source_url": source_url,
                    "source_type": "social_note",
                    "title": title,
                    "published_at": item.get("posted_at"),
                    "text": source_text,
                    "race_id": item.get("race_id") or None,
                    "horse_id": item.get("horse_id") or None,
                    "data_dir": args.data_dir,
                    "top_k": args.top_k,
                    "post_id": post_id,
                    "post_url": post_url,
                },
            )
            job_count += 1
        print(f"social_accounts_upserted={account_count}")
        print(f"social_posts_upserted={post_count}")
        print(f"jobs_queued={job_count}")
    finally:
        repo.close()


if __name__ == "__main__":
    main()
