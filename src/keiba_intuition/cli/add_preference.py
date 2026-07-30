from __future__ import annotations

import argparse
from datetime import UTC, datetime

from keiba_intuition.db.repository import IntuitionRepository
from keiba_intuition.training.preference import add_preference


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-path", default="artifacts/intuition/intuition.sqlite")
    parser.add_argument("--race-id", required=True)
    parser.add_argument("--question-type", required=True)
    parser.add_argument("--horse-a-id", required=True)
    parser.add_argument("--horse-b-id", required=True)
    parser.add_argument("--selected-horse-id", required=True)
    parser.add_argument("--reason-short", default="")
    parser.add_argument("--confidence", type=float, default=0.5)
    args = parser.parse_args()

    repo = IntuitionRepository(args.db_path)
    add_preference(
        repo,
        {
            "race_id": args.race_id,
            "question_type": args.question_type,
            "horse_a_id": args.horse_a_id,
            "horse_b_id": args.horse_b_id,
            "selected_horse_id": args.selected_horse_id,
            "reason_short": args.reason_short,
            "confidence": args.confidence,
            "created_at": datetime.now(UTC).isoformat(),
        },
    )
    repo.close()


if __name__ == "__main__":
    main()
