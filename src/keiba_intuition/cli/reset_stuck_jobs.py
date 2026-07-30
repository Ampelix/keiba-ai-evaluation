from __future__ import annotations

import argparse

from keiba_intuition.db.repository import IntuitionRepository


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-path", default="artifacts/intuition/intuition.sqlite")
    parser.add_argument("--older-than-minutes", type=int, default=5)
    args = parser.parse_args()

    repo = IntuitionRepository(args.db_path)
    try:
        count = repo.reset_running_jobs(older_than_minutes=args.older_than_minutes)
        print(f"reset_jobs={count}")
    finally:
        repo.close()


if __name__ == "__main__":
    main()
