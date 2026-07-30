#!/usr/bin/env python3
from __future__ import annotations

import argparse
import io
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.weekend_dashboard.action_layer.horse_action import classify_horses
from src.weekend_dashboard.action_layer.race_strategy import race_strategy
from src.weekend_dashboard.action_layer.validation import validate_input, validate_outputs
from src.weekend_dashboard.config import default_config
from src.weekend_dashboard.io.csv_io import read_csv, write_csv
from src.weekend_dashboard.reports.action_layer_report import write_action_layer_calibration_report, write_action_layer_report
from src.weekend_dashboard.reports.signal_wiring_report import (
    write_cluster_signal_quality_report,
    write_action_layer_input_quality_report,
    write_data_readiness_report,
    write_db_connection_audit_report,
    write_db_data_source_audit_report,
    write_db_market_table_audit_report,
    write_distance_risk_join_report,
    write_market_signal_wiring_report,
    write_market_snapshot_join_report,
    write_risk_signal_wiring_report,
)


def read_committed_csv(path: Path) -> pd.DataFrame | None:
    try:
        result = subprocess.run(
            ["git", "show", f"HEAD:{path.as_posix()}"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    if not result.stdout.strip():
        return None
    return pd.read_csv(io.StringIO(result.stdout))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build second-stage weekend action layer V1.")
    ap.add_argument("--start-date", default="2026-05-30")
    ap.add_argument("--end-date", default="2026-05-31")
    ap.add_argument("--input", type=Path, default=None)
    ap.add_argument("--horse-output", type=Path, default=None)
    ap.add_argument("--race-output", type=Path, default=None)
    ap.add_argument("--report-output", type=Path, default=None)
    ap.add_argument("--calibration-report-output", type=Path, default=None)
    ap.add_argument("--audit", action="store_true", help="Write calibration, wiring, readiness, and audit reports.")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    cfg = default_config(args.start_date, args.end_date)
    input_path = args.input or cfg.action_layer_csv
    horse_output = args.horse_output or Path(f"outputs/weekend/action_layer_v1_{cfg.stem}.csv")
    race_output = args.race_output or Path(f"outputs/weekend/race_strategy_v1_{cfg.stem}.csv")
    report_output = args.report_output or Path(f"outputs/reports/action_layer_report_{cfg.stem}.md")
    calibration_report_output = args.calibration_report_output or Path(f"outputs/reports/action_layer_calibration_report_{cfg.stem}.md")

    df = read_csv(input_path)
    validate_input(df)
    horses = classify_horses(df)
    races = race_strategy(horses)
    horses = horses.merge(races[["race_id", "race_action_type"]], on="race_id", how="left")
    validate_outputs(horses, races)

    write_csv(horses, horse_output)
    write_csv(races, race_output)
    print(f"wrote {horse_output} rows={len(horses)}")
    print(f"wrote {race_output} rows={len(races)}")
    if args.audit:
        previous_horses = read_committed_csv(horse_output)
        if previous_horses is None and horse_output.exists():
            previous_horses = read_csv(horse_output)
        previous_races = read_committed_csv(race_output)
        if previous_races is None and race_output.exists():
            previous_races = read_csv(race_output)
        write_action_layer_report(report_output, horses, races)
        write_action_layer_calibration_report(calibration_report_output, df, horses, races, previous_horses, previous_races)
        write_market_signal_wiring_report(
            cfg.report_dir / f"market_signal_wiring_report_{cfg.stem}.md",
            ROOT,
            cfg.legacy_shutuba_csv,
            cfg.legacy_rank_csv,
            cfg.v2_rank_csv,
            input_path,
            horse_output,
            cfg.market_snapshot_csv,
        )
        write_risk_signal_wiring_report(cfg.report_dir / f"risk_signal_wiring_report_{cfg.stem}.md", input_path, horse_output)
        write_action_layer_input_quality_report(cfg.report_dir / f"action_layer_input_quality_{cfg.stem}.md", input_path)
        write_db_connection_audit_report(cfg.report_dir / f"db_connection_audit_{cfg.stem}.md", ROOT)
        write_db_data_source_audit_report(cfg.report_dir / f"db_data_source_audit_{cfg.stem}.md", ROOT)
        write_db_market_table_audit_report(cfg.report_dir / f"db_market_table_audit_{cfg.stem}.md", ROOT)
        write_market_snapshot_join_report(
            cfg.report_dir / f"market_snapshot_join_report_{cfg.stem}.md",
            cfg.market_snapshot_csv,
            cfg.v2_rank_csv,
            input_path,
            horse_output,
        )
        write_cluster_signal_quality_report(cfg.report_dir / f"cluster_signal_quality_{cfg.stem}.md", input_path)
        write_data_readiness_report(
            cfg.report_dir / f"data_readiness_report_{cfg.stem}.md",
            cfg.report_dir / f"db_data_source_audit_{cfg.stem}.md",
            cfg.market_snapshot_csv,
            cfg.distance_risk_snapshot_csv,
            input_path,
            horse_output,
        )
        write_distance_risk_join_report(
            cfg.report_dir / f"distance_risk_join_report_{cfg.stem}.md",
            cfg.distance_risk_snapshot_csv,
            cfg.v2_rank_csv,
            input_path,
            horse_output,
        )
        print(f"wrote {report_output}")
        print(f"wrote {calibration_report_output}")
        print(f"wrote {cfg.report_dir / f'market_signal_wiring_report_{cfg.stem}.md'}")
        print(f"wrote {cfg.report_dir / f'risk_signal_wiring_report_{cfg.stem}.md'}")
        print(f"wrote {cfg.report_dir / f'action_layer_input_quality_{cfg.stem}.md'}")
        print(f"wrote {cfg.report_dir / f'db_connection_audit_{cfg.stem}.md'}")
        print(f"wrote {cfg.report_dir / f'db_data_source_audit_{cfg.stem}.md'}")
        print(f"wrote {cfg.report_dir / f'db_market_table_audit_{cfg.stem}.md'}")
        print(f"wrote {cfg.report_dir / f'market_snapshot_join_report_{cfg.stem}.md'}")
        print(f"wrote {cfg.report_dir / f'distance_risk_join_report_{cfg.stem}.md'}")
        print(f"wrote {cfg.report_dir / f'cluster_signal_quality_{cfg.stem}.md'}")
        print(f"wrote {cfg.report_dir / f'data_readiness_report_{cfg.stem}.md'}")
    else:
        print("skipped action layer audit reports; pass --audit to write them")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
