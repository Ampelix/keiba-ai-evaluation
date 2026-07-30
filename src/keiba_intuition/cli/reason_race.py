from __future__ import annotations

import argparse

from keiba_intuition.db.repository import IntuitionRepository


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-path", default="artifacts/intuition/intuition.sqlite")
    parser.add_argument("--race-id", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--top-k", type=int, default=20)
    args = parser.parse_args()

    repo = IntuitionRepository(args.db_path)
    repo.enqueue_job(
        job_type="build_situation_case",
        target_type="race",
        target_id=args.race_id,
        payload={
            "race_id": args.race_id,
            "data_dir": args.data_dir,
            "top_k": args.top_k,
        },
    )
    repo.close()


if __name__ == "__main__":
    main()
