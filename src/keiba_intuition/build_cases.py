from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from keiba_ai.data.repository import DataRepository
from keiba_ai.intuition.baseline_discovery import (
    discover_baseline_candidates,
    load_discovered_baseline,
    merge_discovered_baselines,
    select_best_baseline_candidate,
    select_best_baselines_by_type,
    summarize_candidate_categories,
    write_baseline_selection_report,
)
from keiba_ai.intuition.situation_cases import build_situation_cases, save_situation_cases
from keiba_intuition._common import (
    add_common_data_args,
    load_baseline_frame,
    load_observations,
    load_repository,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    add_common_data_args(parser)
    parser.add_argument("--from-date", default="2015-01-01")
    parser.add_argument("--to-date", default="2026-12-31")
    parser.add_argument("--observations-path", default="artifacts/intuition/document_observations.parquet")
    parser.add_argument("--baseline-csv", default=None)
    parser.add_argument("--baseline-root", default="artifacts")
    parser.add_argument("--baseline-max-depth", type=int, default=4)
    parser.add_argument("--baseline-max-files", type=int, default=None)
    args = parser.parse_args()

    repository = load_repository(args.config_path, args.data_dir)
    observations = load_observations(args.observations_path)
    baselines = load_baseline_frame(args.baseline_csv)
    root = Path(args.artifact_root)
    root.mkdir(parents=True, exist_ok=True)
    selected_by_type = pd.DataFrame()
    baseline_mode = "none"
    if baselines.empty and args.baseline_csv is None:
        baseline_mode = "auto_discovery"
        inventory = discover_baseline_candidates(
            args.baseline_root,
            max_depth=args.baseline_max_depth,
            max_files=args.baseline_max_files,
        )
        inventory.to_csv(root / "discovered_baselines.csv", index=False)
        summarize_candidate_categories(inventory).to_csv(root / "discovered_baseline_categories.csv", index=False)
        selected_by_type = select_best_baselines_by_type(inventory)
        selected_by_type.to_csv(root / "selected_baselines_by_type.csv", index=False)
        selected = select_best_baseline_candidate(inventory)
        write_baseline_selection_report(inventory, output_path=root / "discovered_baseline_report.md", selected_path=selected)
        if not selected_by_type.empty:
            baselines = merge_discovered_baselines(selected_by_type["path"].tolist())
        elif selected is not None:
            baselines = load_discovered_baseline(selected)
            (root / "selected_baseline.txt").write_text(selected, encoding="utf-8")
    elif not baselines.empty and args.baseline_csv is not None:
        baseline_mode = "manual_csv"
        selected_by_type = pd.DataFrame(
            [{"source_type": "manual", "path": args.baseline_csv, "usability_score": None, "row_count": len(baselines)}]
        )
    _write_baseline_join_audit(
        root=root,
        selected_by_type=selected_by_type,
        repository=repository,
        baselines=baselines,
        from_date=args.from_date,
        to_date=args.to_date,
        baseline_mode=baseline_mode,
    )
    cases = build_situation_cases(
        repository,
        from_date=args.from_date,
        to_date=args.to_date,
        observation_frame=observations,
        baseline_frame=baselines,
    )
    save_situation_cases(cases, root / "situation_cases.parquet")


def _write_baseline_join_audit(
    *,
    root: Path,
    selected_by_type: pd.DataFrame,
    repository: DataRepository,
    baselines: pd.DataFrame,
    from_date: str | None,
    to_date: str | None,
    baseline_mode: str,
) -> None:
    races = repository.table("races").copy()
    entries = repository.table("entries").copy()
    if races.empty or entries.empty:
        return
    races["race_id"] = races["race_id"].astype(str)
    entries["race_id"] = entries["race_id"].astype(str)
    entries["horse_id"] = entries["horse_id"].astype(str)
    races["race_date"] = pd.to_datetime(races["race_date"], utc=True, errors="coerce")
    if from_date is not None:
        races = races[races["race_date"].ge(pd.Timestamp(from_date, tz="UTC"))].copy()
    if to_date is not None:
        races = races[races["race_date"].le(pd.Timestamp(to_date, tz="UTC"))].copy()
    eval_entries = entries.merge(races[["race_id", "race_date"]], on="race_id", how="inner")
    manifest_rows: list[dict[str, object]] = []
    coverage_rows: list[dict[str, object]] = []

    if baselines.empty:
        manifest_rows.append(
            {
                "baseline_mode": baseline_mode,
                "source_type": "none",
                "path": None,
                "row_count": 0,
                "unique_race_horse_rows": 0,
                "matched_eval_rows": 0,
                "coverage_rate": 0.0,
                "notes": "public baseline falls back to odds snapshots only",
            }
        )
    else:
        frame = baselines.copy()
        frame["race_id"] = frame["race_id"].astype(str)
        frame["horse_id"] = frame["horse_id"].astype(str)
        unique_pairs = frame.drop_duplicates(subset=["race_id", "horse_id"], keep="first")
        joined = eval_entries.merge(unique_pairs, on=["race_id", "horse_id"], how="left", indicator=True)
        matched_mask = joined["_merge"].eq("both")
        manifest_rows.append(
            {
                "baseline_mode": baseline_mode,
                "source_type": "merged",
                "path": "|".join(selected_by_type["path"].astype(str).tolist()) if not selected_by_type.empty else None,
                "row_count": int(len(frame)),
                "unique_race_horse_rows": int(len(unique_pairs)),
                "matched_eval_rows": int(matched_mask.sum()),
                "coverage_rate": float(matched_mask.mean()) if len(joined) else 0.0,
                "notes": "discovered baselines enrich no_market/market/policy columns; public comes from odds snapshots",
            }
        )
        race_date_column = "race_date"
        if race_date_column not in joined.columns:
            for candidate in ["race_date_x", "race_date_y"]:
                if candidate in joined.columns:
                    race_date_column = candidate
                    break
        joined["race_year"] = pd.to_datetime(joined[race_date_column], utc=True, errors="coerce").dt.year
        grouped = joined.groupby("race_year", dropna=True)
        for race_year, group in grouped:
            coverage_rows.append(
                {
                    "race_year": int(race_year),
                    "eval_rows": int(len(group)),
                    "matched_rows": int(group["_merge"].eq("both").sum()),
                    "coverage_rate": float(group["_merge"].eq("both").mean()),
                }
            )

    if not selected_by_type.empty:
        for row in selected_by_type.to_dict(orient="records"):
            manifest_rows.append(
                {
                    "baseline_mode": baseline_mode,
                    "source_type": row.get("source_type"),
                    "path": row.get("path"),
                    "row_count": row.get("row_count"),
                    "unique_race_horse_rows": None,
                    "matched_eval_rows": None,
                    "coverage_rate": None,
                    "notes": "selected baseline candidate",
                }
            )

    pd.DataFrame(manifest_rows).to_csv(root / "selected_baseline_join_audit.csv", index=False)
    pd.DataFrame(coverage_rows).to_csv(root / "selected_baseline_coverage_by_year.csv", index=False)


if __name__ == "__main__":
    main()
