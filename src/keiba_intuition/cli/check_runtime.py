from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from keiba_intuition.db.repository import IntuitionRepository
from keiba_intuition.llm.local_client import LocalLLMClient


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-path", default="artifacts/intuition/intuition.sqlite")
    parser.add_argument("--llm-config", default="configs/local_llm.yaml")
    parser.add_argument("--source-config", default="configs/intuition_sources.yaml")
    parser.add_argument("--skip-llm", action="store_true")
    args = parser.parse_args()

    repo = IntuitionRepository(args.db_path)
    try:
        queue_summary = [dict(row) for row in repo.summarize_jobs()]
        source_config = yaml.safe_load(Path(args.source_config).read_text(encoding="utf-8")) or {}
        sources = source_config.get("sources", [])
        enabled_sources = [
            item for item in sources if isinstance(item, dict) and bool(item.get("enabled", False))
        ]
        seed_url_count = sum(
            len(item.get("seed_urls", []))
            for item in enabled_sources
            if isinstance(item.get("seed_urls", []), list)
        )
        payload: dict[str, object] = {
            "db": {
                "path_or_url": args.db_path,
                "documents": len(repo.documents_frame()),
                "observations": len(repo.observations_frame()),
                "cases": len(repo.load_cases_frame()),
                "race_digests": len(repo.list_race_digests()),
                "horse_digests": len(repo.list_horse_digests()),
                "corpus_reasoning": len(repo.list_corpus_reasoning()),
                "frontier": len(repo.list_frontier()),
            },
            "sources": {
                "config_path": args.source_config,
                "enabled_source_count": len(enabled_sources),
                "seed_url_count": seed_url_count,
            },
            "jobs": queue_summary,
        }
        if args.skip_llm:
            payload["llm"] = {"skipped": True}
        else:
            client = LocalLLMClient(args.llm_config, repo)
            parsed = client.run_json(prompt='{"ok": true, "note": "runtime_check"}', job_id=None)
            payload["llm"] = {
                "config_path": args.llm_config,
                "model_name": client.model_name,
                "provider": client.provider,
                "ok": isinstance(parsed, dict),
                "response_keys": sorted(parsed.keys()) if isinstance(parsed, dict) else [],
            }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    finally:
        repo.close()


if __name__ == "__main__":
    main()
