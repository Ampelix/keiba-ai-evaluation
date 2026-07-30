#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run fast weekend view generation from existing prediction inputs.")
    ap.add_argument("--start-date", default="2026-05-30")
    ap.add_argument("--end-date", default="2026-05-31")
    ap.add_argument("--market-phase", default="db")
    ap.add_argument("--psql-url", default=None)
    ap.add_argument("--rebuild", action="store_true", help="Rebuild V2/action/fluid CSVs before fast rendering. Default reuses existing CSVs.")
    ap.add_argument("--skip-build", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--skip-sanity", action="store_true")
    ap.add_argument("--longshot-normalization", choices=["current_sum", "clipped_sum"], default="clipped_sum")
    ap.add_argument(
        "--allow-reconstructed",
        action="store_true",
        help="Emergency/debug only: allow recent_race_diagnosis-derived weekend inputs instead of regenerating DB-derived artifacts.",
    )
    return ap.parse_args()


def _load_dotenv() -> None:
    env_path = Path(".env")
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        if "=" not in line or line.strip().startswith("#"):
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def run(cmd: list[str]) -> float:
    start = time.perf_counter()
    print("+ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    elapsed = time.perf_counter() - start
    print(f"# elapsed {elapsed:.2f}s", flush=True)
    return elapsed


def _is_reconstructed_csv(path: Path) -> bool:
    if not path.exists() or path.suffix.lower() != ".csv":
        return False
    try:
        df = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    except Exception:
        return False
    for col in ["source_url", "data_reliability", "source"]:
        if col in df.columns and df[col].fillna("").astype(str).str.contains("recent_race_diagnosis", regex=False).any():
            return True
    return False


def _needs_db_materialization(path: Path, allow_reconstructed: bool) -> bool:
    if not path.exists():
        return True
    return (not allow_reconstructed) and _is_reconstructed_csv(path)


def _race_ids_from_shutuba(path: Path) -> list[str]:
    df = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    race_col = "target_race_id" if "target_race_id" in df.columns else "race_id" if "race_id" in df.columns else ""
    if not race_col:
        raise RuntimeError(f"race_id column missing from {path}")
    return sorted(df[race_col].dropna().astype(str).unique().tolist())


def _race_ids_from_csv(path: Path) -> set[str]:
    if not path.exists():
        return set()
    try:
        df = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    except Exception:
        return set()
    race_col = "target_race_id" if "target_race_id" in df.columns else "race_id" if "race_id" in df.columns else ""
    if not race_col:
        return set()
    return set(df[race_col].dropna().astype(str).unique().tolist())


def _ensure_db_weekend_inputs(start_date: str, end_date: str, psql_url: str, py: str, allow_reconstructed: bool) -> list[tuple[str, float]]:
    stem = f"{start_date}_{end_date}"
    timings: list[tuple[str, float]] = []
    reports_dir = Path("reports/weekend")
    golden_dir = Path("outputs/golden/weekend")
    reports_shutuba = reports_dir / f"weekend_shutuba_{stem}.csv"
    golden_shutuba = golden_dir / f"weekend_shutuba_{stem}.csv"
    reports_rank = reports_dir / f"weekend_multidim_rank_{stem}.csv"
    golden_rank = golden_dir / f"weekend_multidim_rank_{stem}.csv"
    win5_rank = Path("reports/win5/current") / f"weekend_win5_multidim_rank_{stem}.csv"

    if _needs_db_materialization(reports_shutuba, allow_reconstructed) or _needs_db_materialization(golden_shutuba, allow_reconstructed):
        timings.append(
            (
                "export_weekend_shutuba_from_db",
                run(
                    [
                        py,
                        "scripts/export_weekend_shutuba_from_db.py",
                        "--start-date",
                        start_date,
                        "--end-date",
                        end_date,
                        "--psql-url",
                        psql_url,
                        "--output",
                        str(reports_shutuba),
                        "--golden-output",
                        str(golden_shutuba),
                    ]
                ),
            )
        )
    elif reports_shutuba.exists() and not golden_shutuba.exists():
        golden_shutuba.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(reports_shutuba, golden_shutuba)

    race_ids = _race_ids_from_shutuba(reports_shutuba)
    reports_rank_ids = _race_ids_from_csv(reports_rank)
    golden_rank_ids = _race_ids_from_csv(golden_rank)
    rank_race_ids = set(race_ids)
    rank_mismatch = (
        bool(rank_race_ids)
        and (reports_rank_ids != rank_race_ids or (golden_rank.exists() and golden_rank_ids != rank_race_ids))
    )
    if (
        _needs_db_materialization(reports_rank, allow_reconstructed)
        or _needs_db_materialization(golden_rank, allow_reconstructed)
        or rank_mismatch
    ):
        cmd = [
            py,
            "scripts/build_multidim_rank.py",
            "--psql-url",
            psql_url,
            "--output",
            str(reports_rank),
            "--win5-output",
            str(win5_rank),
        ]
        for race_id in race_ids:
            cmd.extend(["--target-race-id", race_id])
        timings.append(("build_classic_weekend_multidim_rank_from_db", run(cmd)))
        golden_rank.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(reports_rank, golden_rank)
    elif reports_rank.exists() and not golden_rank.exists():
        golden_rank.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(reports_rank, golden_rank)

    if not allow_reconstructed:
        for path in [reports_shutuba, golden_shutuba, reports_rank, golden_rank]:
            if _is_reconstructed_csv(path):
                raise RuntimeError(
                    f"reconstructed weekend input is not allowed in normal mode: {path}. "
                    "Use DB/JV-Link materialization or pass --allow-reconstructed for emergency/debug only."
                )
    return timings


def _mtime_iso(path: Path) -> str:
    if not path.exists():
        return ""
    return datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds")


def _csv_info(path: Path, start_date: str, end_date: str) -> dict[str, object]:
    info: dict[str, object] = {
        "path": str(path),
        "exists": path.exists(),
        "modified_time": _mtime_iso(path),
        "row_count": 0,
        "race_id_min": "",
        "race_id_max": "",
        "date_min": "",
        "date_max": "",
        "warnings": [],
    }
    if not path.exists():
        info["warnings"].append("missing")
        return info
    if path.suffix.lower() == ".json":
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            info["warnings"].append(f"read_failed:{exc.__class__.__name__}")
            return info
        if isinstance(data, list):
            info["row_count"] = int(len(data))
            race_ids = [str(row.get("race_id", "")) for row in data if isinstance(row, dict) and row.get("race_id")]
            if race_ids:
                info["race_id_min"] = min(race_ids)
                info["race_id_max"] = max(race_ids)
                if any(race_id.startswith(("2022", "2023", "2024", "2025")) for race_id in race_ids):
                    info["warnings"].append("historical_race_id_prefix_detected")
            dates = [
                str(row.get("race_date", ""))
                for row in data
                if isinstance(row, dict) and str(row.get("race_date", "")).strip()
            ]
            parsed_dates = pd.to_datetime(pd.Series(dates), errors="coerce").dropna() if dates else pd.Series(dtype="datetime64[ns]")
            if not parsed_dates.empty:
                date_min = parsed_dates.min().strftime("%Y-%m-%d")
                date_max = parsed_dates.max().strftime("%Y-%m-%d")
                info["date_min"] = date_min
                info["date_max"] = date_max
                if date_min < start_date or date_max > end_date:
                    info["warnings"].append(f"date_range_outside_target:{date_min}_{date_max}")
        elif isinstance(data, dict):
            info["row_count"] = 1
        else:
            info["warnings"].append("json_not_list")
        return info
    try:
        df = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    except Exception as exc:
        info["warnings"].append(f"read_failed:{exc.__class__.__name__}")
        return info
    info["row_count"] = int(len(df))
    race_col = next((c for c in ["target_race_id", "race_id"] if c in df.columns), "")
    if race_col:
        race_ids = df[race_col].dropna().astype(str)
        if not race_ids.empty:
            info["race_id_min"] = str(race_ids.min())
            info["race_id_max"] = str(race_ids.max())
            if race_ids.str.startswith(("2022", "2023", "2024", "2025")).any():
                info["warnings"].append("historical_race_id_prefix_detected")
    date_col = next((c for c in ["race_date", "date"] if c in df.columns), "")
    if date_col:
        dates = pd.to_datetime(df[date_col], errors="coerce").dropna()
        if not dates.empty:
            date_min = dates.min().strftime("%Y-%m-%d")
            date_max = dates.max().strftime("%Y-%m-%d")
            info["date_min"] = date_min
            info["date_max"] = date_max
            if date_min < start_date or date_max > end_date:
                info["warnings"].append(f"date_range_outside_target:{date_min}_{date_max}")
    return info


def _manifest_paths(stem: str) -> list[Path]:
    return [
        Path(f"reports/weekend/weekend_shutuba_{stem}.csv"),
        Path(f"reports/weekend/weekend_multidim_rank_{stem}.csv"),
        Path(f"outputs/weekend/weekend_multidim_rank_v2_{stem}.csv"),
        Path(f"outputs/weekend/action_layer_input_{stem}.csv"),
        Path(f"outputs/weekend/action_layer_v1_{stem}.csv"),
        Path(f"outputs/weekend/race_strategy_v1_{stem}.csv"),
        Path(f"outputs/weekend/race_classification_v1_{stem}.csv"),
        Path(f"outputs/weekend/classic_payload_metadata_{stem}.json"),
        Path(f"outputs/weekend/classic_diagnosis_race_summary_{stem}.csv"),
        Path(f"outputs/weekend/classic_diagnosis_horse_detail_{stem}.csv"),
        Path(f"outputs/weekend/classic_plan_cache_{stem}.json"),
        Path(f"outputs/weekend/classic_plans_payload_{stem}.json"),
        Path(f"outputs/weekend/classic_model_data_{stem}.json"),
        Path(f"outputs/weekend/classic_consensus_race_{stem}.csv"),
        Path(f"outputs/weekend/classic_consensus_horse_support_{stem}.csv"),
        Path(f"outputs/weekend/classic_consensus_ticket_overlap_{stem}.csv"),
        Path(f"outputs/weekend/market_from_historical_results_{stem}.csv"),
        Path(f"outputs/weekend/estimated_market_from_win_odds_{stem}.csv"),
        Path(f"outputs/weekend/old_diagnosis_race_decision_{stem}.csv"),
        Path(f"outputs/weekend/weekend_old_diagnosis_bet_plan_{stem}.csv"),
        Path(f"outputs/backtest/old_diagnosis_trial_class_summary_{stem}.csv"),
        Path(f"outputs/weekend/weekend_fluid_trio_bet_details_{stem}.csv"),
        Path(f"outputs/weekend/weekend_old_model_v2_bet_level_{stem}.csv"),
        Path(f"outputs/weekend/weekend_old_model_v2_race_level_{stem}.csv"),
        Path(f"outputs/weekend/market_snapshot_{stem}.csv"),
    ]


def _target_counts(v2_path: Path) -> tuple[int, int]:
    if not v2_path.exists():
        return 0, 0
    try:
        df = pd.read_csv(v2_path, dtype=str, encoding="utf-8-sig")
    except Exception:
        return 0, 0
    race_col = "target_race_id" if "target_race_id" in df.columns else "race_id" if "race_id" in df.columns else ""
    horse_col = "horse_id" if "horse_id" in df.columns else ""
    race_count = int(df[race_col].dropna().astype(str).nunique()) if race_col else 0
    horse_count = int(df[horse_col].dropna().astype(str).nunique()) if horse_col else int(len(df))
    return race_count, horse_count


def _read_json_dict(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def _decision_source_distribution(stem: str) -> dict[str, int]:
    path = Path(f"outputs/weekend/old_diagnosis_race_decision_{stem}.csv")
    if not path.exists():
        return {}
    try:
        df = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    except Exception:
        return {}
    if "decision_source" not in df.columns:
        return {}
    return {str(k): int(v) for k, v in df["decision_source"].fillna("").astype(str).value_counts(dropna=False).to_dict().items()}


def _classic_current_match_counts() -> dict[str, object]:
    path = Path("outputs/weekend/view_debug/classic_vs_current_consensus_diff.csv")
    if not path.exists():
        return {}
    try:
        df = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    except Exception:
        return {}
    out: dict[str, object] = {"rows": int(len(df))}
    for col in ["race_type_match", "recommendation_match", "buy_decision_match"]:
        if col not in df.columns:
            out[col] = {"match": 0, "total": int(len(df)), "rate": 0.0}
            continue
        values = df[col].fillna("").astype(str).str.lower().isin(["true", "1"])
        total = int(len(values))
        match = int(values.sum())
        out[col] = {"match": match, "total": total, "rate": float(match / total) if total else 0.0}
    return out


def _csv_frame(path: Path) -> pd.DataFrame:
    if not path.exists() or path.suffix.lower() != ".csv":
        return pd.DataFrame()
    try:
        return pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    except Exception:
        return pd.DataFrame()


def _missing_and_zero_counts(frame: pd.DataFrame, column: str) -> tuple[int, int]:
    if frame.empty or column not in frame.columns:
        return 0, 0
    values = frame[column]
    missing = values.isna() | values.astype(str).str.strip().isin(["", "nan", "None", "NaN"])
    zero_like = values.astype(str).str.strip().isin(["0", "0.0", "00"])
    return int(missing.sum()), int(zero_like.sum())


def _quality_info(stem: str) -> dict[str, object]:
    shutuba = _csv_frame(Path(f"reports/weekend/weekend_shutuba_{stem}.csv"))
    classic_rank = _csv_frame(Path(f"reports/weekend/weekend_multidim_rank_{stem}.csv"))
    market = _csv_frame(Path(f"outputs/weekend/market_snapshot_{stem}.csv"))
    estimated = _csv_frame(Path(f"outputs/weekend/estimated_market_from_win_odds_{stem}.csv"))
    historical = _csv_frame(Path(f"outputs/weekend/market_from_historical_results_{stem}.csv"))

    reconstructed = False
    if not shutuba.empty and "source_url" in shutuba.columns:
        reconstructed = reconstructed or bool(
            shutuba["source_url"].fillna("").astype(str).str.contains("recent_race_diagnosis", regex=False).any()
        )
    if not classic_rank.empty and "data_reliability" in classic_rank.columns:
        reconstructed = reconstructed or bool(
            classic_rank["data_reliability"].fillna("").astype(str).str.contains("recent_race_diagnosis", regex=False).any()
        )
    shutuba_source = "missing"
    if not shutuba.empty and reconstructed:
        shutuba_source = "reconstructed_recent_diagnosis"
    elif not shutuba.empty and "source_url" in shutuba.columns and shutuba["source_url"].fillna("").astype(str).str.startswith("db:").any():
        shutuba_source = "db_target_tables"
    elif not shutuba.empty:
        shutuba_source = "reports_weekend_csv"
    rank_source = "missing"
    if not classic_rank.empty and reconstructed:
        rank_source = "reconstructed_recent_diagnosis"
    elif not classic_rank.empty:
        rank_source = "db_build_multidim_rank"

    horse_rows = int(len(classic_rank)) if not classic_rank.empty else int(len(shutuba))
    odds_missing, odds_zero = _missing_and_zero_counts(market, "odds")
    pop_missing, pop_zero = _missing_and_zero_counts(market, "popularity")
    win_missing, _win_zero = _missing_and_zero_counts(estimated, "win_odds")
    est_pop_missing, _est_pop_zero = _missing_and_zero_counts(estimated, "estimated_popularity")
    combined_missing, _ = _missing_and_zero_counts(classic_rank, "combined_score")
    strength_missing, _ = _missing_and_zero_counts(classic_rank, "strength_score")

    odds_available = max(int(len(market)) - odds_missing - odds_zero, 0) if not market.empty else 0
    pop_available = max(int(len(market)) - pop_missing - pop_zero, 0) if not market.empty else 0
    estimated_available = max(int(len(estimated)) - win_missing, 0) if not estimated.empty else 0
    hist_odds_missing, hist_odds_zero = _missing_and_zero_counts(historical, "historical_odds")
    hist_pop_missing, hist_pop_zero = _missing_and_zero_counts(historical, "historical_popularity")
    historical_odds_available = max(int(len(historical)) - hist_odds_missing - hist_odds_zero, 0) if not historical.empty else 0
    historical_pop_available = max(int(len(historical)) - hist_pop_missing - hist_pop_zero, 0) if not historical.empty else 0
    historical_total = int(len(historical)) if not historical.empty else horse_rows
    historical_market_ok = bool(
        horse_rows
        and historical_total
        and historical_odds_available / max(horse_rows, 1) >= 0.95
        and historical_pop_available / max(horse_rows, 1) >= 0.95
    )
    horse_no_missing, _horse_no_zero = _missing_and_zero_counts(shutuba, "horse_no")
    missing_required_inputs: list[str] = []
    if shutuba.empty:
        missing_required_inputs.append("weekend_shutuba")
    if classic_rank.empty:
        missing_required_inputs.append("weekend_multidim_rank")
    if horse_rows and horse_no_missing >= horse_rows:
        missing_required_inputs.append("horse_no")
    if horse_rows and odds_available == 0:
        missing_required_inputs.append("market_snapshot.odds")
    if horse_rows and pop_available == 0:
        missing_required_inputs.append("market_snapshot.popularity")
    if horse_rows and estimated_available == 0 and not historical_market_ok:
        missing_required_inputs.append("estimated_market_from_win_odds")

    if reconstructed:
        quality_level = "reconstructed"
    elif historical_market_ok:
        quality_level = "full_historical"
    elif missing_required_inputs:
        quality_level = "no_market"
    elif horse_rows:
        quality_level = "full"
    else:
        quality_level = "invalid"

    summary = {
        "source": "recent_race_diagnosis reconstructed" if reconstructed else "regular weekend inputs",
        "weekend_shutuba_source": shutuba_source,
        "rank_source": rank_source,
        "market_source": "historical_results" if historical_market_ok else "jvlink_raw_o1" if estimated_available else "market_snapshot" if odds_available and pop_available else "missing",
        "horse_rows": horse_rows,
        "odds_coverage": {"available": odds_available, "total": int(len(market)) if not market.empty else horse_rows},
        "popularity_coverage": {"available": pop_available, "total": int(len(market)) if not market.empty else horse_rows},
        "historical_market": "available" if historical_market_ok else "unavailable",
        "historical_market_coverage": {
            "odds_available": historical_odds_available,
            "popularity_available": historical_pop_available,
            "total": historical_total,
        },
        "estimated_market": "available" if estimated_available else "unavailable",
        "estimated_market_coverage": {"available": estimated_available, "total": int(len(estimated)) if not estimated.empty else horse_rows},
        "horse_no_missing": horse_no_missing,
        "combined_score_missing": combined_missing,
        "strength_score_missing": strength_missing,
    }
    warnings: list[str] = []
    if quality_level not in {"full", "full_historical"}:
        warnings.append(f"quality_level={quality_level}")
    if quality_level == "full_historical":
        warnings.append("historical_results market is final-result odds/popularity and may differ from pre-race odds")
    if reconstructed:
        warnings.append("regular weekend_shutuba/classic rank were reconstructed from recent_race_diagnosis artifacts")
    if odds_available == 0:
        warnings.append("odds coverage is zero in market_snapshot")
    if pop_available == 0:
        warnings.append("popularity coverage is zero in market_snapshot")
    if estimated_available == 0 and not historical_market_ok:
        warnings.append("estimated market from JV-Link O1 is unavailable")
    return {
        "quality_level": quality_level,
        "weekend_shutuba_source": shutuba_source,
        "rank_source": rank_source,
        "market_source": summary["market_source"],
        "odds_coverage": summary["odds_coverage"],
        "popularity_coverage": summary["popularity_coverage"],
        "missing_required_inputs": missing_required_inputs,
        "quality_summary": summary,
        "quality_warnings": warnings,
    }


def _write_manifest(
    *,
    path: Path,
    start_date: str,
    end_date: str,
    rebuild: bool,
    csv_infos: list[dict[str, object]],
    html_outputs: list[Path],
    sanity_result: str,
) -> dict[str, object]:
    stem = f"{start_date}_{end_date}"
    race_count, horse_count = _target_counts(Path(f"outputs/weekend/weekend_multidim_rank_v2_{stem}.csv"))
    classic_meta = _read_json_dict(Path(f"outputs/weekend/classic_payload_metadata_{stem}.json"))
    classic_plans_path = str(classic_meta.get("classic_plans_payload_path") or f"outputs/weekend/classic_plans_payload_{stem}.json")
    classic_model_path = str(classic_meta.get("classic_model_data_path") or f"outputs/weekend/classic_model_data_{stem}.json")
    classic_consensus_path = str(classic_meta.get("classic_consensus_race_path") or f"outputs/weekend/classic_consensus_race_{stem}.csv")
    warnings = []
    for info in csv_infos:
        warnings.extend(f"{info['path']}: {warning}" for warning in info.get("warnings", []))
    manifest = {
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "start_date": start_date,
        "end_date": end_date,
        "rebuild": bool(rebuild),
        "used_csvs": csv_infos,
        "target_race_count": race_count,
        "target_horse_count": horse_count,
        "classic_payload_source": classic_meta.get("classic_payload_source", ""),
        "longshot_normalization": classic_meta.get("longshot_normalization", "clipped_sum"),
        "bootstrap_from_html": bool(classic_meta.get("bootstrap_from_html", False)),
        "classic_plans_payload_path": classic_plans_path,
        "classic_model_data_path": classic_model_path,
        "classic_consensus_race_path": classic_consensus_path,
        "decision_source_distribution": _decision_source_distribution(stem),
        "classic_current_match_counts": _classic_current_match_counts(),
        "generated_html": [str(p) for p in html_outputs],
        "sanity_check_result": sanity_result,
        "warnings": warnings,
    }
    manifest.update(_quality_info(stem))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def _enforce_quality_gate(stem: str, allow_reconstructed: bool) -> dict[str, object]:
    quality = _quality_info(stem)
    level = str(quality.get("quality_level", "invalid"))
    if level in {"full", "full_historical"}:
        return quality
    if allow_reconstructed and level in {"reconstructed", "no_market"}:
        print(f"warning: quality_level={level}; continuing because --allow-reconstructed was passed", flush=True)
        return quality
    raise RuntimeError(
        "weekend view input quality is not full. "
        f"quality_level={level}; missing_required_inputs={quality.get('missing_required_inputs', [])}. "
        "Normal mode stops here. Supply DB/JV-Link market data or use --allow-reconstructed for emergency/debug output."
    )


def _print_csv_infos(csv_infos: list[dict[str, object]]) -> None:
    print("## fast input CSVs", flush=True)
    for info in csv_infos:
        warning_text = ", ".join(info.get("warnings", [])) or "-"
        print(
            " | ".join(
                [
                    f"path={info['path']}",
                    f"exists={info['exists']}",
                    f"mtime={info['modified_time']}",
                    f"rows={info['row_count']}",
                    f"race_id={info['race_id_min']}..{info['race_id_max']}",
                    f"date={info['date_min']}..{info['date_max']}",
                    f"warnings={warning_text}",
                ]
            ),
            flush=True,
        )


def main() -> int:
    args = parse_args()
    _load_dotenv()
    psql_url = args.psql_url or os.getenv("PSQL_URL") or os.getenv("DATABASE_URL")
    if not psql_url:
        raise SystemExit("PSQL_URL or DATABASE_URL is required for database-backed generation.")
    common = ["--start-date", args.start_date, "--end-date", args.end_date]
    py = sys.executable
    timings: list[tuple[str, float]] = []
    stem = f"{args.start_date}_{args.end_date}"
    manifest_path = Path("outputs/weekend/fast_run_manifest.json")

    timings.append(("check_weekend_view_inputs", run([py, "scripts/check_weekend_view_inputs.py", *common, "--psql-url", psql_url])))
    timings.extend(_ensure_db_weekend_inputs(args.start_date, args.end_date, psql_url, py, args.allow_reconstructed))
    timings.append(("import_weekend_shutuba_to_target_tables", run([py, "scripts/import_weekend_shutuba_to_target_tables.py", *common, "--psql-url", psql_url])))
    timings.append(("build_market_from_historical_results", run([py, "scripts/build_market_from_historical_results.py", *common, "--psql-url", psql_url])))
    timings.append(("build_estimated_market_from_win_odds", run([py, "scripts/build_estimated_market_from_win_odds.py", *common])))
    if args.rebuild and not args.skip_build:
        timings.append(("build_weekend_multidim_rank_v2", run([py, "scripts/build_weekend_multidim_rank_v2.py", *common, "--market-phase", args.market_phase])))
        timings.append(("build_action_layer_v1", run([py, "scripts/build_action_layer_v1.py", *common])))
        timings.append(("predict_weekend_fluid_trio_bets", run([py, "scripts/predict_weekend_fluid_trio_bets.py", *common])))
    else:
        print("# reuse existing V2/action/fluid CSVs; pass --rebuild to regenerate them", flush=True)

    classic_cmd = [
        py,
        "scripts/build_classic_weekend_payload_artifacts.py",
        *common,
        "--psql-url",
        psql_url,
        "--longshot-normalization",
        args.longshot_normalization,
    ]
    if args.rebuild and not args.skip_build:
        classic_cmd.append("--force-prehtml")
    timings.append(("build_classic_weekend_payload_artifacts", run(classic_cmd)))
    timings.append(("build_old_diagnosis_artifacts", run([py, "scripts/build_old_diagnosis_artifacts.py", *common])))
    timings.append(("build_race_classification_v1", run([py, "scripts/build_race_classification_v1.py", *common])))
    csv_infos = [_csv_info(path, args.start_date, args.end_date) for path in _manifest_paths(stem)]
    _print_csv_infos(csv_infos)
    _enforce_quality_gate(stem, args.allow_reconstructed)
    html_outputs = [
        Path(f"outputs/weekend/weekend_race_dashboard_v2_{stem}.html"),
        Path(f"outputs/weekend/weekend_race_dashboard_v2_{stem}_static.html"),
        Path(f"outputs/weekend/action_layer_dashboard_v1_{stem}.html"),
    ]
    _write_manifest(
        path=manifest_path,
        start_date=args.start_date,
        end_date=args.end_date,
        rebuild=args.rebuild and not args.skip_build,
        csv_infos=csv_infos,
        html_outputs=html_outputs,
        sanity_result="pending",
    )
    timings.append(
        (
            "render_weekend_race_dashboard_v2_fast",
            run([py, "scripts/render_weekend_race_dashboard_v2.py", *common, "--static", "--fast", "--fast-manifest", str(manifest_path), "--psql-url", psql_url]),
        )
    )
    timings.append(("render_action_layer_dashboard_v1", run([py, "scripts/render_action_layer_dashboard_v1.py", *common])))
    sanity_result = "skipped"
    if not args.skip_sanity:
        timings.append(("check_weekend_view_sanity", run([py, "scripts/check_weekend_view_sanity.py", *common])))
        sanity_result = "ok"

    outputs = [
        Path(f"outputs/weekend/weekend_multidim_rank_v2_{stem}.csv"),
        Path(f"outputs/weekend/action_layer_v1_{stem}.csv"),
        Path(f"outputs/weekend/race_strategy_v1_{stem}.csv"),
        Path(f"outputs/weekend/race_classification_v1_{stem}.csv"),
        Path(f"outputs/weekend/classic_payload_metadata_{stem}.json"),
        Path(f"outputs/weekend/classic_diagnosis_race_summary_{stem}.csv"),
        Path(f"outputs/weekend/classic_diagnosis_horse_detail_{stem}.csv"),
        Path(f"outputs/weekend/classic_plan_cache_{stem}.json"),
        Path(f"outputs/weekend/classic_plans_payload_{stem}.json"),
        Path(f"outputs/weekend/classic_model_data_{stem}.json"),
        Path(f"outputs/weekend/classic_consensus_race_{stem}.csv"),
        Path(f"outputs/weekend/classic_consensus_horse_support_{stem}.csv"),
        Path(f"outputs/weekend/classic_consensus_ticket_overlap_{stem}.csv"),
        Path(f"outputs/weekend/estimated_market_from_win_odds_{stem}.csv"),
        Path(f"outputs/weekend/old_diagnosis_race_decision_{stem}.csv"),
        Path(f"outputs/weekend/weekend_old_diagnosis_bet_plan_{stem}.csv"),
        Path(f"outputs/backtest/old_diagnosis_trial_class_summary_{stem}.csv"),
        Path(f"outputs/weekend/weekend_fluid_trio_bet_details_{stem}.csv"),
        Path(f"outputs/weekend/weekend_old_model_v2_bet_level_{stem}.csv"),
        Path(f"outputs/weekend/weekend_old_model_v2_race_level_{stem}.csv"),
        Path(f"outputs/weekend/weekend_race_dashboard_v2_{stem}.html"),
        Path(f"outputs/weekend/weekend_race_dashboard_v2_{stem}_static.html"),
        Path(f"outputs/weekend/action_layer_dashboard_v1_{stem}.html"),
    ]
    print("## fast timings", flush=True)
    for label, elapsed in timings:
        print(f"{label}: {elapsed:.2f}s", flush=True)
    print(f"total: {sum(elapsed for _, elapsed in timings):.2f}s", flush=True)
    print("## fast outputs", flush=True)
    for path in outputs:
        status = "exists" if path.exists() else "missing"
        print(f"{status} {path}", flush=True)
    _write_manifest(
        path=manifest_path,
        start_date=args.start_date,
        end_date=args.end_date,
        rebuild=args.rebuild and not args.skip_build,
        csv_infos=csv_infos,
        html_outputs=html_outputs,
        sanity_result=sanity_result,
    )
    print(f"wrote {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
