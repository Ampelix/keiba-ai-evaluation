#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.weekend_dashboard.config import default_config
from src.weekend_dashboard.pipeline import build_and_write_v2
from src.weekend_dashboard.reports.leakage_audit import write_leakage_audit
from src.weekend_dashboard.reports.redundancy_report import write_redundancy_report


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build weekend multidimensional rank V2 from golden legacy output.")
    ap.add_argument("--start-date", default="2026-05-30")
    ap.add_argument("--end-date", default="2026-05-31")
    ap.add_argument("--legacy-csv", type=Path, default=None)
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--action-layer-output", type=Path, default=None)
    ap.add_argument("--market-phase", default=None, help="Use outputs/weekend/market_snapshot_<stem>_<phase>.csv if present.")
    ap.add_argument("--market-snapshot", type=Path, default=None, help="Use an explicit pre-captured market snapshot CSV.")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    cfg = default_config(args.start_date, args.end_date)
    if args.legacy_csv:
        cfg = cfg.__class__(**{**cfg.__dict__, "legacy_rank_csv": args.legacy_csv})
    if args.output:
        cfg = cfg.__class__(**{**cfg.__dict__, "v2_rank_csv": args.output})
    if args.action_layer_output:
        cfg = cfg.__class__(**{**cfg.__dict__, "action_layer_csv": args.action_layer_output})
    if args.market_phase:
        cfg = cfg.__class__(
            **{
                **cfg.__dict__,
                "market_snapshot_csv": Path(f"outputs/weekend/market_snapshot_{cfg.stem}_{args.market_phase}.csv"),
                "use_existing_market_snapshot": True,
            }
        )
    if args.market_snapshot:
        cfg = cfg.__class__(**{**cfg.__dict__, "market_snapshot_csv": args.market_snapshot, "use_existing_market_snapshot": True})

    v2, action = build_and_write_v2(cfg)
    if (args.market_phase or args.market_snapshot) and cfg.market_snapshot_csv.exists():
        active_snapshot = default_config(args.start_date, args.end_date).market_snapshot_csv
        if cfg.market_snapshot_csv.resolve() != active_snapshot.resolve():
            active_snapshot.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(cfg.market_snapshot_csv, active_snapshot)
            print(f"synced active market snapshot {cfg.market_snapshot_csv} -> {active_snapshot}")
    write_leakage_audit(cfg.report_dir / f"leakage_audit_{cfg.stem}.md", cfg.start_date, cfg.end_date)
    write_redundancy_report(cfg.report_dir / f"redundancy_report_{cfg.stem}.md", cfg.start_date, cfg.end_date)
    print(f"wrote {cfg.v2_rank_csv} rows={len(v2)}")
    print(f"wrote {cfg.action_layer_csv} rows={len(action)}")
    print(f"wrote {cfg.report_dir / f'leakage_audit_{cfg.stem}.md'}")
    print(f"wrote {cfg.report_dir / f'redundancy_report_{cfg.stem}.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
