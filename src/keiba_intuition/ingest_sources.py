from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from keiba_ai.intuition.crawler.source_config import load_crawler_policy, load_source_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-config", default="configs/intuition_sources.yaml")
    parser.add_argument("--crawler-policy", default="configs/crawler_policy.yaml")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--artifact-root", default="artifacts/intuition")
    args = parser.parse_args()

    source_config = load_source_config(args.source_config)
    policy = load_crawler_policy(args.crawler_policy)
    rows = [
        {
            "name": source.name,
            "domain": source.domain,
            "enabled": source.enabled,
            "allowed_paths": "|".join(source.allowed_paths),
            "source_type": source.source_type,
            "dry_run": args.dry_run,
            "per_domain_concurrency": policy.per_domain_concurrency,
            "default_delay_seconds": policy.default_delay_seconds,
        }
        for source in source_config.sources
    ]
    root = Path(args.artifact_root)
    root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(root / "crawl_summary.csv", index=False)
    pd.DataFrame(
        columns=["source_url", "source_domain", "title", "published_at", "fetched_at", "source_type", "summary"]
    ).to_parquet(root / "source_documents.parquet", index=False)


if __name__ == "__main__":
    main()
