from __future__ import annotations

import argparse
from pathlib import Path

from keiba_ai.intuition.baseline_discovery import (
    discover_baseline_candidates,
    select_best_baseline_candidate,
    select_best_baselines_by_type,
    summarize_candidate_categories,
    write_baseline_selection_report,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-root", default="artifacts")
    parser.add_argument("--output-csv", default="artifacts/intuition/discovered_baselines.csv")
    parser.add_argument("--summary-csv", default=None)
    parser.add_argument("--report-md", default=None)
    parser.add_argument("--selected-by-type-csv", default=None)
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--max-files", type=int, default=None)
    args = parser.parse_args()

    frame = discover_baseline_candidates(
        args.artifact_root,
        max_depth=args.max_depth,
        max_files=args.max_files,
    )
    output = Path(args.output_csv)
    summary_path = Path(args.summary_csv) if args.summary_csv is not None else output.parent / "discovered_baseline_categories.csv"
    report_path = Path(args.report_md) if args.report_md is not None else output.parent / "discovered_baseline_report.md"
    selected_by_type_path = Path(args.selected_by_type_csv) if args.selected_by_type_csv is not None else output.parent / "selected_baselines_by_type.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    selected_by_type_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    summarize_candidate_categories(frame).to_csv(summary_path, index=False)
    select_best_baselines_by_type(frame).to_csv(selected_by_type_path, index=False)
    best = select_best_baseline_candidate(frame)
    write_baseline_selection_report(frame, output_path=report_path, selected_path=best)
    if best is not None:
        (output.parent / "selected_baseline.txt").write_text(best, encoding="utf-8")
        print(best)


if __name__ == "__main__":
    main()
