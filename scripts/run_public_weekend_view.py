#!/usr/bin/env python3
"""Run the supported database-backed weekend-view pipeline.

The operational generator can optionally refresh entries from an external site.
That behaviour is intentionally disabled here: this public entry point only uses
the caller's normalized database, then produces the rank, action, ticket,
diagnosis, dashboard, and (unless skipped) WIN5 artifacts.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate the full DB-backed weekend view without external fetching.")
    parser.add_argument("--date", default=datetime.now().strftime("%Y-%m-%d"), help="Target date (YYYY-MM-DD).")
    parser.add_argument("--psql-url", help="PostgreSQL URL. Defaults to PSQL_URL/DATABASE_URL/.env.")
    parser.add_argument("--market-phase", default="db")
    parser.add_argument("--skip-win5", action="store_true", help="Do not create the optional WIN5 view.")
    parser.add_argument("--fast-render", action="store_true", help="Skip optional DB-backed display enrichment.")
    parser.add_argument("--validate-only", action="store_true", help="Validate a previously generated target date.")
    parser.add_argument("--yes", action="store_true", help="Run without the interactive confirmation.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.validate_only and not args.yes:
        answer = input(
            f"{args.date} の正規化DBを使って週末ビュー成果物を生成します。続行しますか？ [y/N]: "
        ).strip().lower()
        if answer not in {"y", "yes"}:
            print("キャンセルしました。")
            return 0

    command = [
        sys.executable,
        "scripts/generate_current_day_views.py",
        "--date",
        args.date,
        "--market-phase",
        args.market_phase,
        "--skip-netkeiba-refresh",
    ]
    if args.psql_url:
        command.extend(["--psql-url", args.psql_url])
    if args.skip_win5:
        command.append("--skip-win5")
    if args.fast_render:
        command.append("--fast-render")
    if args.validate_only:
        command.append("--validate-only")
    print("$ " + " ".join(command), flush=True)
    return subprocess.run(command, cwd=ROOT, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
