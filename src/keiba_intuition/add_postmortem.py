from __future__ import annotations

import argparse
from datetime import UTC, datetime

from keiba_ai.intuition.feedback import append_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--race-id", required=True)
    parser.add_argument("--question-type", required=True)
    parser.add_argument("--selected-horse-id", required=True)
    parser.add_argument("--judgement-quality", default="unknown")
    parser.add_argument("--missed-factor", default="unknown")
    parser.add_argument("--lesson", default="")
    parser.add_argument("--output-path", default="data/intuition/postmortems.jsonl")
    args = parser.parse_args()

    append_jsonl(
        args.output_path,
        {
            "race_id": args.race_id,
            "question_type": args.question_type,
            "selected_horse_id": args.selected_horse_id,
            "judgement_quality": args.judgement_quality,
            "missed_factor": args.missed_factor,
            "lesson": args.lesson,
            "created_at": datetime.now(UTC).isoformat(),
        },
    )


if __name__ == "__main__":
    main()
