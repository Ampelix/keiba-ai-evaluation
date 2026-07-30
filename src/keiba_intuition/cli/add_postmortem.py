from __future__ import annotations

import argparse
from datetime import UTC, datetime

from keiba_intuition.db.repository import IntuitionRepository


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-path", default="artifacts/intuition/intuition.sqlite")
    parser.add_argument("--race-id", required=True)
    parser.add_argument("--horse-id", default=None)
    parser.add_argument("--judgement-quality", default="unknown")
    parser.add_argument("--missed-factor", default="unknown")
    parser.add_argument("--lesson", required=True)
    args = parser.parse_args()

    repo = IntuitionRepository(args.db_path)
    repo.enqueue_job(
        job_type="add_postmortem",
        target_type="race",
        target_id=args.race_id,
        payload={
            "race_id": args.race_id,
            "horse_id": args.horse_id,
            "judgement_quality": args.judgement_quality,
            "missed_factor": args.missed_factor,
            "lesson": args.lesson,
            "created_at": datetime.now(UTC).isoformat(),
        },
    )
    repo.close()


if __name__ == "__main__":
    main()
