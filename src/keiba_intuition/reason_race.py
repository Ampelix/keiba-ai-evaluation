from __future__ import annotations

import argparse

import pandas as pd

from keiba_ai.intuition.disagreement import evaluate_disagreement
from keiba_ai.intuition.reasoner import build_case_reasoning_for_race, write_case_reasoning_outputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--race-id", required=True)
    parser.add_argument("--cases-path", default="artifacts/intuition/situation_cases.parquet")
    parser.add_argument("--artifact-root", default="artifacts/intuition")
    parser.add_argument("--top-k", type=int, default=20)
    args = parser.parse_args()

    cases = pd.read_parquet(args.cases_path)
    scores = build_case_reasoning_for_race(cases, race_id=args.race_id, top_k=args.top_k)
    write_case_reasoning_outputs(scores, cases, race_id=args.race_id, artifact_root=args.artifact_root)
    evaluate_disagreement(scores, args.artifact_root)


if __name__ == "__main__":
    main()
