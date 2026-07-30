from __future__ import annotations

import argparse
import json

from keiba_intuition.db.repository import IntuitionRepository


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-path", default="artifacts/intuition/intuition.sqlite")
    args = parser.parse_args()

    repo = IntuitionRepository(args.db_path)
    try:
        payload = {
            "counts": {
                "jobs": repo.count_jobs(),
                "pending_jobs": repo.count_jobs(status="pending"),
                "running_jobs": repo.count_jobs(status="running"),
                "done_jobs": repo.count_jobs(status="done"),
                "failed_jobs": repo.count_jobs(status="failed"),
                "frontier": len(repo.list_frontier()),
                "documents": len(repo.documents_frame()),
                "observations": len(repo.observations_frame()),
                "cases": len(repo.load_cases_frame()),
                "race_digests": len(repo.list_race_digests()),
                "horse_digests": len(repo.list_horse_digests()),
                "corpus_reasoning": len(repo.list_corpus_reasoning()),
                "social_accounts": len(repo.list_social_accounts()),
                "social_posts": len(repo.fetch_social_posts()),
            },
            "job_summary": [dict(row) for row in repo.summarize_jobs()],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    finally:
        repo.close()


if __name__ == "__main__":
    main()
