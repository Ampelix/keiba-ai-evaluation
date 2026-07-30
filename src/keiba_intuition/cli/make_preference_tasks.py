from __future__ import annotations

import argparse

from keiba_intuition.db.repository import IntuitionRepository
from keiba_intuition.training.tasks import build_preference_tasks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-path", default="artifacts/intuition/intuition.sqlite")
    parser.add_argument("--race-id", required=True)
    parser.add_argument("--artifact-root", default="artifacts/intuition")
    args = parser.parse_args()

    repo = IntuitionRepository(args.db_path)
    try:
        output = build_preference_tasks(repo, race_id=args.race_id, artifact_root=args.artifact_root)
        print(output)
    finally:
        repo.close()


if __name__ == "__main__":
    main()
