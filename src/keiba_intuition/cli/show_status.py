from __future__ import annotations

import argparse
import json

from keiba_intuition.db.repository import IntuitionRepository


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-path", default="artifacts/intuition/intuition.sqlite")
    parser.add_argument("--job-limit", type=int, default=20)
    parser.add_argument("--llm-run-limit", type=int, default=10)
    args = parser.parse_args()

    repo = IntuitionRepository(args.db_path)
    try:
        payload = {
            "counts": {
                "jobs": len(repo.list_jobs()),
                "documents": len(repo.documents_frame()),
                "observations": len(repo.observations_frame()),
                "cases": len(repo.load_cases_frame()),
                "race_digests": len(repo.list_race_digests()),
                "horse_digests": len(repo.list_horse_digests()),
                "corpus_reasoning": len(repo.list_corpus_reasoning()),
                "social_accounts": len(repo.list_social_accounts()),
                "social_posts": len(repo.fetch_social_posts()),
                "preference_pairs": len(repo.fetch_preference_pairs()),
                "postmortems": len(repo.fetch_postmortems()),
                "frontier": len(repo.list_frontier()),
            },
            "jobs": [dict(row) for row in repo.list_jobs()[: args.job_limit]],
            "llm_runs": [
                dict(row)
                for row in repo._fetchall(  # noqa: SLF001
                    f"SELECT * FROM llm_runs ORDER BY created_at DESC LIMIT {int(args.llm_run_limit)}"
                )
            ],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    finally:
        repo.close()


if __name__ == "__main__":
    main()
