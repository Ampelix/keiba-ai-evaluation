from __future__ import annotations

import argparse
from pathlib import Path
from urllib.parse import urlparse

import yaml

from keiba_intuition.db.repository import IntuitionRepository


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-path", default="artifacts/intuition/intuition.sqlite")
    parser.add_argument("--sources-config", default="configs/sources.yaml")
    parser.add_argument("--source-policy-config", default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--top-k", type=int, default=20)
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.sources_config).read_text(encoding="utf-8")) or {}
    sources = config.get("sources", [])
    repo = IntuitionRepository(args.db_path)
    for item in sources:
        if not isinstance(item, dict):
            continue
        if not bool(item.get("enabled", True)):
            continue
        source_url = str(item["source_url"])
        repo.upsert_frontier_url(
            source_url=source_url,
            source_domain=urlparse(source_url).netloc or "manual",
            source_type=str(item.get("source_type", "external_note")),
            priority_score=float(item.get("priority_score", 0.9 if item.get("race_id") else 0.5)),
            allowed=True,
        )
        repo.enqueue_job(
            job_type="fetch_document",
            target_type="document",
            target_id=source_url,
            payload={
                "source_url": source_url,
                "source_type": item.get("source_type", "external_note"),
                "title": item.get("title"),
                "published_at": item.get("published_at"),
                "text": item.get("text"),
                "race_id": item.get("race_id"),
                "horse_id": item.get("horse_id"),
                "data_dir": args.data_dir,
                "top_k": args.top_k,
            },
        )
    if args.source_policy_config is not None:
        policy = yaml.safe_load(Path(args.source_policy_config).read_text(encoding="utf-8")) or {}
        policy_sources = policy.get("sources", [])
        for item in policy_sources:
            if not isinstance(item, dict):
                continue
            if not bool(item.get("enabled", False)):
                continue
            seed_urls = item.get("seed_urls", [])
            if not isinstance(seed_urls, list):
                continue
            for seed_url in seed_urls:
                if not isinstance(seed_url, str) or not seed_url.strip():
                    continue
                repo.upsert_frontier_url(
                    source_url=seed_url,
                    source_domain=urlparse(seed_url).netloc or str(item.get("domain", "manual")),
                    source_type=str(item.get("source_type", "external_note")),
                    priority_score=float(item.get("priority_score", 0.8)),
                    allowed=True,
                )
                repo.enqueue_job(
                    job_type="fetch_document",
                    target_type="document",
                    target_id=seed_url,
                    payload={
                        "source_url": seed_url,
                        "source_type": item.get("source_type", "external_note"),
                        "title": None,
                        "published_at": None,
                        "text": None,
                        "race_id": item.get("race_id"),
                        "horse_id": item.get("horse_id"),
                        "data_dir": args.data_dir,
                        "top_k": args.top_k,
                        "priority_score": float(item.get("priority_score", 0.8)),
                        "max_discovered_links": int(item.get("max_discovered_links", 10)),
                    },
                )
    repo.close()


if __name__ == "__main__":
    main()
