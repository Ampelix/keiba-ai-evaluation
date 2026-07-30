from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from keiba_ai.intuition.disagreement import evaluate_disagreement


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores-csv", default=None)
    parser.add_argument("--artifact-root", default="artifacts/intuition")
    args = parser.parse_args()

    root = Path(args.artifact_root)
    scores_path = Path(args.scores_csv) if args.scores_csv is not None else _latest_scores(root)
    frame = pd.read_csv(scores_path)
    evaluate_disagreement(frame, root)


def _latest_scores(root: Path) -> Path:
    candidates = sorted(root.glob("case_reasoning_scores_*.csv"))
    if not candidates:
        raise FileNotFoundError("no case_reasoning_scores_*.csv found")
    return candidates[-1]


if __name__ == "__main__":
    main()
