from __future__ import annotations

import argparse
import json

from keiba_intuition.db.repository import IntuitionRepository


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-path", default="artifacts/intuition/intuition.sqlite")
    parser.add_argument("--stale-after-minutes", type=int, default=0)
    args = parser.parse_args()

    repo = IntuitionRepository(args.db_path)
    try:
        running_before = repo.count_jobs(status="running")
        resumed = repo.requeue_running_jobs(stale_after_minutes=args.stale_after_minutes)
        payload = {
            "running_before": running_before,
            "resumed_to_pending": resumed,
            "running_after": repo.count_jobs(status="running"),
            "pending_after": repo.count_jobs(status="pending"),
            "stale_after_minutes": args.stale_after_minutes,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    finally:
        repo.close()


if __name__ == "__main__":
    main()
