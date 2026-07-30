from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from keiba_intuition.db.repository import IntuitionRepository


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-path", default="artifacts/intuition/intuition.sqlite")
    parser.add_argument("--artifact-root", default="artifacts/intuition/exports")
    args = parser.parse_args()

    root = Path(args.artifact_root)
    root.mkdir(parents=True, exist_ok=True)
    repo = IntuitionRepository(args.db_path)
    try:
        repo.documents_frame().to_csv(root / "source_documents.csv", index=False)
        repo.observations_frame().to_csv(root / "observations.csv", index=False)
        repo.load_cases_frame().to_csv(root / "situation_cases.csv", index=False)
        pd.DataFrame(repo.list_race_digests()).to_csv(root / "race_digests.csv", index=False)
        pd.DataFrame(repo.list_horse_digests()).to_csv(root / "horse_digests.csv", index=False)
        pd.DataFrame(repo.list_corpus_reasoning()).to_csv(root / "corpus_reasoning.csv", index=False)
        pd.DataFrame([dict(row) for row in repo.list_social_accounts()]).to_csv(
            root / "social_accounts.csv", index=False
        )
        pd.DataFrame([dict(row) for row in repo.fetch_social_posts()]).to_csv(
            root / "social_posts.csv", index=False
        )
        pd.DataFrame(
            [
                {
                    "scope_type": row["scope_type"],
                    "scope_id": row["scope_id"],
                    "reasoning_json": json.dumps(row, ensure_ascii=False),
                }
                for row in repo.list_corpus_reasoning()
            ]
        ).to_csv(root / "corpus_reasoning_raw.csv", index=False)
    finally:
        repo.close()


if __name__ == "__main__":
    main()
