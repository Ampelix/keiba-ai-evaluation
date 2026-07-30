from __future__ import annotations

import argparse

from keiba_intuition.db.repository import IntuitionRepository


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-path", default="artifacts/intuition/intuition.sqlite")
    parser.add_argument("--artifact-root", default="artifacts/intuition")
    parser.add_argument("--scope-id", default="global")
    args = parser.parse_args()

    repo = IntuitionRepository(args.db_path)
    try:
        cases = repo.load_cases_frame()
        race_count = 0
        horse_count = 0
        if not cases.empty:
            for race_id in sorted(cases["race_id"].dropna().astype(str).unique().tolist()):
                repo.enqueue_job(
                    job_type="build_race_digest",
                    target_type="race",
                    target_id=race_id,
                    payload={"race_id": race_id},
                )
                race_count += 1
            for horse_id in sorted(cases["horse_id"].dropna().astype(str).unique().tolist()):
                repo.enqueue_job(
                    job_type="build_horse_digest",
                    target_type="horse",
                    target_id=horse_id,
                    payload={"horse_id": horse_id},
                )
                horse_count += 1
        repo.enqueue_job(
            job_type="reason_corpus",
            target_type="corpus",
            target_id=args.scope_id,
            payload={"scope_id": args.scope_id, "artifact_root": args.artifact_root},
        )
        repo.enqueue_job(
            job_type="compile_corpus_digest",
            target_type="corpus",
            target_id=args.scope_id,
            payload={"artifact_root": args.artifact_root},
        )
        print(f"queued_race_digests={race_count}")
        print(f"queued_horse_digests={horse_count}")
        print("queued_corpus_reasoning=1")
    finally:
        repo.close()


if __name__ == "__main__":
    main()
