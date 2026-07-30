from __future__ import annotations

import argparse
import os
import json
from pathlib import Path

import pandas as pd

from .decision_layer import build_race_decisions
from .horse_thesis_layer import build_horse_thesis
from .report_writer import write_backtest, write_reasoning_report
from .utils import get_col, normalize_date, read_table
from .build_answers import DEFAULT_PSQL_URL, build_answers_from_db


ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build race scenario, horse thesis, and decision-layer outputs.")
    ap.add_argument(
        "--date",
        help="Backward-compatible date. If split date args are omitted, this is used as run-date, target-race-date, and answer-date. Use 'latest' to reuse latest reasoning output date.",
    )
    ap.add_argument("--run-date", help="Date used only for output filenames, YYYYMMDD/YYYY-MM-DD or latest.")
    ap.add_argument("--target-race-date", help="Date used to filter input race rows, YYYYMMDD/YYYY-MM-DD.")
    ap.add_argument("--answer-date", help="Date used to prioritize answer/winner file search, YYYYMMDD/YYYY-MM-DD.")
    ap.add_argument("--start-date", help="Start date for multi-day/year evaluation, YYYYMMDD/YYYY-MM-DD.")
    ap.add_argument("--end-date", help="End date for multi-day/year evaluation, YYYYMMDD/YYYY-MM-DD.")
    ap.add_argument("--input-feature-matrix")
    ap.add_argument("--input-model-scores")
    ap.add_argument("--input-answers", help="Explicit answers/results CSV for backtest winner resolution.")
    ap.add_argument("--output-dir", default="outputs/reasoning")
    ap.add_argument("--no-backtest", action="store_true")
    ap.add_argument("--backtest", action="store_true", help="Compatibility flag; backtest runs unless --no-backtest is set.")
    ap.add_argument("--build-answers-from-db", action="store_true", help="Build outputs/reasoning/answers_from_db_YYYYMMDD.csv from DB before backtest.")
    ap.add_argument("--psql-url", default=None)
    ap.add_argument("--infer-race-date-from-race-id", action="store_true", help="Optional legacy diagnostic for race_id formats that really start with YYYYMMDD.")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    range_mode = bool(args.start_date or args.end_date)
    if range_mode:
        if not args.start_date or not args.end_date:
            raise ValueError("--start-date and --end-date must be supplied together")
        start_ymd, start_hyphen = resolve_requested_date(args.start_date, output_dir)
        end_ymd, end_hyphen = resolve_requested_date(args.end_date, output_dir)
        run_ymd = args.run_date or _range_output_stem(start_ymd, end_ymd)
        run_hyphen = start_hyphen
        target_ymd, target_hyphen = start_ymd, start_hyphen
        answer_ymd = start_ymd
    else:
        run_ymd, run_hyphen = resolve_requested_date(args.run_date or args.date or "latest", output_dir)
        target_ymd, target_hyphen = resolve_requested_date(args.target_race_date or args.date or run_ymd, output_dir)
        answer_ymd, _ = resolve_requested_date(args.answer_date or args.date or target_ymd, output_dir)

    source = load_inputs(args.input_feature_matrix, args.input_model_scores, target_hyphen, range_mode=range_mode)
    source = normalize_identity_columns(source)
    source = filter_date_range(source, start_ymd, end_ymd) if range_mode else filter_date(source, target_ymd, target_hyphen)
    if source.empty:
        raise RuntimeError(f"No rows found for requested date/range. Pass --input-feature-matrix/--input-model-scores with matching rows.")

    thesis = build_horse_thesis(source)
    races = build_race_decisions(source, thesis)
    race_col = get_col(source, ["race_id", "target_race_id"])
    source_race_count = source[race_col].astype(str).nunique() if race_col else 0
    print(
        f"reasoning diagnostics: run_date={run_ymd}, target_race_date={target_ymd}, answer_date={answer_ymd}, "
        f"source_race_count={source_race_count}, reasoning_race_count={races['race_id'].astype(str).nunique()}"
    )

    race_path = output_dir / f"race_reasoning_{run_ymd}.csv"
    thesis_path = output_dir / f"horse_thesis_{run_ymd}.csv"
    report_path = output_dir / f"reasoning_report_{run_ymd}.md"
    output_dir.mkdir(parents=True, exist_ok=True)
    races.to_csv(race_path, index=False)
    thesis.drop(columns=[c for c in thesis.columns if c.startswith("_")], errors="ignore").to_csv(thesis_path, index=False)
    write_reasoning_report(races, thesis, report_path)

    backtest_written = False
    if not args.no_backtest:
        input_answers = args.input_answers
        if args.build_answers_from_db:
            answer_path = output_dir / f"answers_from_db_{run_ymd}.csv"
            race_ids = sorted(races["race_id"].astype(str).unique().tolist())
            psql_url = args.psql_url or os.getenv("PSQL_URL") or os.getenv("DATABASE_URL") or DEFAULT_PSQL_URL
            answers, answer_diagnostics = build_answers_from_db(
                race_ids,
                psql_url,
                return_diagnostics=True,
                runner_frame=source,
                expected_date=answer_ymd if not range_mode else None,
            )
            answers.to_csv(answer_path, index=False)
            diagnostics_path = answer_path.with_name(answer_path.stem + "_diagnostics.json")
            diagnostics_path.write_text(json.dumps(answer_diagnostics, ensure_ascii=False, indent=2), encoding="utf-8")
            input_answers = str(answer_path)
            print(f"wrote {answer_path}")
            print(f"wrote {diagnostics_path}")
            wf_race_ids = set(map(str, answer_diagnostics.get("jvlink_wf_race_ids", [])))
            if wf_race_ids:
                before = int(races["race_id"].astype(str).nunique())
                source = source[source["race_id"].astype(str).isin(wf_race_ids)].copy()
                races = races[races["race_id"].astype(str).isin(wf_race_ids)].copy()
                thesis = thesis[thesis["race_id"].astype(str).isin(wf_race_ids)].copy()
                after = int(races["race_id"].astype(str).nunique())
                print(f"jvlink WF filter applied: reasoning_races {before}->{after}")
                races.to_csv(race_path, index=False)
                thesis.drop(columns=[c for c in thesis.columns if c.startswith("_")], errors="ignore").to_csv(thesis_path, index=False)
                write_reasoning_report(races, thesis, report_path)
        backtest_written = write_backtest(
            source,
            races,
            thesis,
            output_dir / f"backtest_reasoning_detail_{run_ymd}.csv",
            output_dir / f"backtest_reasoning_summary_{run_ymd}.md",
            expected_date=answer_ymd,
            input_answers=input_answers,
            infer_race_date_from_race_id=args.infer_race_date_from_race_id,
        )
        legacy_detail = output_dir / f"backtest_reasoning_{run_ymd}.csv"
        detail_path = output_dir / f"backtest_reasoning_detail_{run_ymd}.csv"
        if detail_path.exists() and legacy_detail != detail_path:
            legacy_detail.write_text(detail_path.read_text(encoding="utf-8"), encoding="utf-8")

    print(f"wrote {race_path}")
    print(f"wrote {thesis_path}")
    print(f"wrote {report_path}")
    if backtest_written:
        print(f"wrote {output_dir / f'backtest_reasoning_detail_{run_ymd}.csv'}")
        print(f"wrote {output_dir / f'backtest_reasoning_{run_ymd}.csv'}")
        print(f"wrote {output_dir / f'backtest_reasoning_summary_{run_ymd}.md'}")
    return 0


def load_inputs(feature_path: str | None, model_path: str | None, hyphen_date: str, range_mode: bool = False) -> pd.DataFrame:
    if feature_path:
        feature = read_table(Path(feature_path))
    elif range_mode:
        feature = read_table(find_default_range_input())
    else:
        feature = read_table(find_default_input(hyphen_date))

    if model_path:
        model = read_table(Path(model_path))
        return merge_feature_model(feature, model)
    return feature


def find_default_range_input() -> Path:
    candidates = [
        ROOT / "outputs/win5_feature_search/win5_runner_feature_matrix_2023_2025.csv",
        ROOT / "outputs/win5_2021_2025/win5_feature_search/win5_runner_feature_matrix_2023_2025.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError("No default range feature matrix found. Pass --input-feature-matrix.")


def find_default_input(hyphen_date: str) -> Path:
    patterns = [
        f"outputs/win5_candidate_view/race_candidate_view_WITH_CAPTURE_INDEX_*{hyphen_date}*latest_db.csv",
        f"outputs/weekend/weekend_multidim_rank_v2_*{hyphen_date}*.csv",
        f"outputs/weekend/weekend_multidim_rank_*{hyphen_date}*.csv",
    ]
    matches: list[Path] = []
    for pattern in patterns:
        matches.extend(ROOT.glob(pattern))
        if matches:
            return sorted(matches, key=lambda p: p.stat().st_mtime, reverse=True)[0]
    searched = "\n".join(f"- {p}" for p in patterns)
    raise FileNotFoundError(
        f"No default reasoning input found for {hyphen_date}. Searched:\n{searched}\n"
        "Pass --input-feature-matrix path/to/file.csv."
    )


def resolve_requested_date(value: str, output_dir: Path) -> tuple[str, str]:
    if str(value).strip().lower() == "latest":
        latest = find_latest_reasoning_date(output_dir)
        if latest is None:
            raise FileNotFoundError(f"No existing race_reasoning_YYYYMMDD.csv found under {output_dir}")
        return latest, f"{latest[:4]}-{latest[4:6]}-{latest[6:8]}"
    return normalize_date(value)


def find_latest_reasoning_date(output_dir: Path) -> str | None:
    dates: list[str] = []
    for path in output_dir.glob("race_reasoning_*.csv"):
        stem = path.stem.removeprefix("race_reasoning_")
        if len(stem) == 8 and stem.isdigit():
            dates.append(stem)
    return sorted(dates)[-1] if dates else None


def _range_output_stem(start_ymd: str, end_ymd: str) -> str:
    if start_ymd[:4] == end_ymd[:4] and start_ymd[4:] == "0101" and end_ymd[4:] == "1231":
        return start_ymd[:4]
    return f"{start_ymd}_{end_ymd}"


def merge_feature_model(feature: pd.DataFrame, model: pd.DataFrame) -> pd.DataFrame:
    keys = [k for k in ["race_id", "target_race_id", "horse_id"] if k in feature.columns and k in model.columns]
    if "horse_id" not in keys:
        raise ValueError("feature/model merge requires horse_id plus race_id or target_race_id")
    race_keys = [k for k in keys if k in {"race_id", "target_race_id"}]
    if not race_keys:
        raise ValueError("feature/model merge requires race_id or target_race_id")
    return feature.merge(model, on=race_keys + ["horse_id"], how="left", suffixes=("", "_model"))


def normalize_identity_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "race_id" not in out.columns and "target_race_id" in out.columns:
        out["race_id"] = out["target_race_id"].astype(str)
    if "horse_id" not in out.columns:
        raise ValueError("input must contain horse_id")
    if "horse_name" not in out.columns:
        out["horse_name"] = out["horse_id"].astype(str)
    return out


def filter_date(df: pd.DataFrame, ymd: str, hyphen: str) -> pd.DataFrame:
    col = get_col(df, ["race_date", "date"])
    if col is None:
        return df
    s = df[col].astype(str)
    compact = s.str.replace("-", "", regex=False).str.slice(0, 8)
    out = df[compact.eq(ymd) | s.str.contains(hyphen, regex=False)].copy()
    return out


def filter_date_range(df: pd.DataFrame, start_ymd: str, end_ymd: str) -> pd.DataFrame:
    col = get_col(df, ["race_date", "date"])
    if col is None:
        return df
    compact = df[col].astype(str).str.replace("-", "", regex=False).str.slice(0, 8)
    return df[compact.ge(start_ymd) & compact.le(end_ymd)].copy()


if __name__ == "__main__":
    raise SystemExit(main())
