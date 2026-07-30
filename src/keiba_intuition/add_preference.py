from __future__ import annotations

import argparse
from datetime import UTC, datetime

from keiba_ai.intuition.feedback import append_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--race-id", required=True)
    parser.add_argument("--question-type", required=True)
    parser.add_argument("--horse-a-id", required=True)
    parser.add_argument("--horse-b-id", required=True)
    parser.add_argument("--selected-horse-id", required=True)
    parser.add_argument("--reason-short", default="")
    parser.add_argument("--confidence", type=float, default=0.5)
    parser.add_argument("--output-path", default="data/intuition/preference_pairs.jsonl")
    args = parser.parse_args()

    append_jsonl(
        args.output_path,
        {
            "race_id": args.race_id,
            "question_type": args.question_type,
            "horse_a_id": args.horse_a_id,
            "horse_b_id": args.horse_b_id,
            "selected_horse_id": args.selected_horse_id,
            "reason_short": args.reason_short,
            "confidence": args.confidence,
            "postmortem": None,
            "created_at": datetime.now(UTC).isoformat(),
        },
    )


if __name__ == "__main__":
    main()
