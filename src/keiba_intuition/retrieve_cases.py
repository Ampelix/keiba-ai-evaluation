from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from keiba_ai.intuition.reasoner import retrieve_similar_cases_for_target, save_similar_cases


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--race-id", required=True)
    parser.add_argument("--horse-id", required=True)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--cases-path", default="artifacts/intuition/situation_cases.parquet")
    parser.add_argument("--artifact-root", default="artifacts/intuition")
    args = parser.parse_args()

    cases = pd.read_parquet(args.cases_path)
    similar = retrieve_similar_cases_for_target(cases, race_id=args.race_id, horse_id=args.horse_id, top_k=args.top_k)
    output_path = Path(args.artifact_root) / f"similar_cases_{args.race_id}_{args.horse_id}.csv"
    save_similar_cases(similar, output_path)
    print(output_path)


if __name__ == "__main__":
    main()
