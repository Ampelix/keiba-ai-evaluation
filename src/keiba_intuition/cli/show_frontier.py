from __future__ import annotations

import argparse
import json

from keiba_intuition.db.repository import IntuitionRepository


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-path", default="artifacts/intuition/intuition.sqlite")
    parser.add_argument("--status", default=None)
    parser.add_argument("--limit", type=int, default=50)
    args = parser.parse_args()

    repo = IntuitionRepository(args.db_path)
    try:
        rows = repo.list_frontier(status=args.status)[: args.limit]
        print(json.dumps([dict(row) for row in rows], ensure_ascii=False, indent=2))
    finally:
        repo.close()


if __name__ == "__main__":
    main()
