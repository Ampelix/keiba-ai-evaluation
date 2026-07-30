#!/usr/bin/env python3
"""Interactive launcher for the supported public evaluation workflows."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEMO_CONFIG = "configs/demo.yaml"
REALDATA_CONFIG = "configs/realdata_full_all_races_2022_2025.yaml"
REALDATA_OUTPUT = "artifacts/reproducible_realdata_evaluation_2022_2025"

MENU = {
    "1": "合成データでデモを実行する",
    "2": "合成データの評価ダッシュボードを生成する",
    "3": "JV-Link正規化DBから正式評価を実行する（時間がかかります）",
    "4": "中断した実DB評価を再開する",
    "5": "保存済みprediction JSONを監査する",
    "6": "正規化DBから週末ビューを生成する",
    "q": "終了する",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive launcher for keiba-ai evaluation workflows.")
    parser.add_argument("--action", choices=[*MENU.keys()], help="Run an action without showing the menu.")
    parser.add_argument("--demo-config", default=DEMO_CONFIG)
    parser.add_argument("--realdata-config", default=REALDATA_CONFIG)
    parser.add_argument("--output-root", default=REALDATA_OUTPUT)
    parser.add_argument("--prediction-json", help="Required for --action 5.")
    parser.add_argument("--weekend-date", help="Target date for --action 6 (YYYY-MM-DD).")
    parser.add_argument("--psql-url", help="PostgreSQL URL for --action 6.")
    parser.add_argument("--skip-win5", action="store_true", help="Skip the optional WIN5 view for --action 6.")
    parser.add_argument("--yes", action="store_true", help="Skip confirmation for real-data evaluation.")
    return parser.parse_args()


def keiba_ai_command() -> list[str]:
    candidate = Path(sys.executable).with_name("keiba-ai")
    if candidate.exists():
        return [str(candidate)]
    discovered = shutil.which("keiba-ai")
    if discovered is not None:
        return [discovered]
    raise RuntimeError("keiba-ai command is unavailable; install the project with `pip install -e '.[dev]'`.")


def run(command: list[str]) -> int:
    print("\n$ " + " ".join(command) + "\n")
    return subprocess.run(command, cwd=ROOT, check=False).returncode


def confirm(prompt: str, assume_yes: bool) -> bool:
    if assume_yes:
        return True
    return input(f"{prompt} [y/N]: ").strip().lower() in {"y", "yes"}


def audit_prediction(prediction_json: str) -> int:
    path = Path(prediction_json)
    if not path.is_file():
        print(f"prediction JSON が見つかりません: {path}")
        return 2
    result = 0
    for action in ("validate-prediction", "compare-market", "audit-report", "explain-report"):
        result = max(result, run(keiba_ai_command() + [action, "--prediction-json", str(path)]))
    return result


def run_action(action: str, args: argparse.Namespace) -> int:
    if action == "1":
        return run(keiba_ai_command() + ["demo", "--config-path", args.demo_config])
    if action == "2":
        return run(keiba_ai_command() + ["evaluate-run", "--config-path", args.demo_config])
    if action in {"3", "4"}:
        if not confirm("実DB評価を開始します。成果物を生成してよいですか？", args.yes):
            print("キャンセルしました。")
            return 0
        command = [
            sys.executable,
            "scripts/run_reproducible_realdata_evaluation.py",
            "--config-path",
            args.realdata_config,
            "--output-root",
            args.output_root,
        ]
        if action == "4":
            command.append("--resume")
        return run(command)
    if action == "5":
        prediction_json = args.prediction_json or input("prediction JSON のパス: ").strip()
        return audit_prediction(prediction_json)
    if action == "6":
        date = args.weekend_date or input("対象日 (YYYY-MM-DD): ").strip()
        if not date:
            print("対象日が未指定です。")
            return 2
        if not confirm("正規化DBから週末ビューを生成します。成果物を生成してよいですか？", args.yes):
            print("キャンセルしました。")
            return 0
        command = [sys.executable, "scripts/run_public_weekend_view.py", "--date", date, "--yes"]
        if args.psql_url:
            command.extend(["--psql-url", args.psql_url])
        if args.skip_win5:
            command.append("--skip-win5")
        return run(command)
    return 0


def choose_action() -> str:
    print("\nkeiba-ai evaluation menu\n")
    for key, description in MENU.items():
        print(f"  {key}. {description}")
    return input("\n番号を選択: ").strip().lower()


def main() -> int:
    args = parse_args()
    action = args.action
    while action is None:
        action = choose_action()
        if action not in MENU:
            print("番号が不正です。もう一度選んでください。")
            action = None
    if action == "q":
        return 0
    return run_action(action, args)


if __name__ == "__main__":
    raise SystemExit(main())
