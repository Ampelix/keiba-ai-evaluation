#!/usr/bin/env python3
"""Rebuild the supported real-data evaluation suite from a PostgreSQL source.

The database is the only required input.  Normalized tables and every report
written beneath ``--output-root`` are derived artifacts and may be discarded
and rebuilt.  This runner deliberately does not invoke the legacy v4 artifact
chain; that chain is not yet database-bootstrap reproducible.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "realdata_full_all_races_2022_2025.yaml"
DEFAULT_OUTPUT_ROOT = ROOT / "artifacts" / "reproducible_realdata_evaluation"
MANIFEST_NAME = "reproducibility_manifest.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rebuild supported keiba_ai evaluation artifacts from PostgreSQL/JV-Link tables."
    )
    parser.add_argument("--config-path", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--input", default="postgres", help="'postgres' uses DATABASE_URL from .env.")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--skip-review-ai", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Skip stages with an existing success marker.")
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit() -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, check=False, capture_output=True, text=True
    )
    return result.stdout.strip() if result.returncode == 0 else None


def _command() -> list[str]:
    executable = Path(sys.executable).with_name("keiba-ai")
    if executable.exists():
        return [str(executable)]
    discovered = shutil.which("keiba-ai")
    if discovered:
        return [discovered]
    raise RuntimeError("keiba-ai command is unavailable; install the project with `pip install -e .[dev]`")


def _run(command: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    rendered = " ".join(command)
    print(f"$ {rendered}")
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
    if process.returncode != 0:
        raise RuntimeError(f"stage failed ({process.returncode}): {rendered}; see {log_path}")


def _write_manifest(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")


def _stage_done(
    payload: dict[str, Any], name: str, resume: bool, expected_outputs: list[Path]
) -> bool:
    if not resume:
        return False
    if payload.get("stages", {}).get(name, {}).get("status") == "completed":
        return True
    if expected_outputs and all(output.is_file() for output in expected_outputs):
        _record_stage(payload, name, expected_outputs)
        return True
    return False


def _record_stage(payload: dict[str, Any], name: str, outputs: list[Path]) -> None:
    payload.setdefault("stages", {})[name] = {
        "status": "completed",
        "completed_at": datetime.now(UTC).isoformat(),
        "outputs": [
            {
                "path": str(output.relative_to(payload["output_root"])),
                "sha256": _sha256(output),
                "bytes": output.stat().st_size,
            }
            for output in outputs
            if output.is_file()
        ],
    }


def main() -> int:
    args = parse_args()
    config_path = args.config_path.resolve()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / MANIFEST_NAME
    payload: dict[str, Any] = {
        "schema_version": 1,
        "purpose": "Reproducible supported keiba_ai evaluation from PostgreSQL/JV-Link normalized tables",
        "created_at": datetime.now(UTC).isoformat(),
        "git_commit": _git_commit(),
        "config_path": str(config_path),
        "config_sha256": _sha256(config_path),
        "input": args.input,
        "output_root": str(output_root),
        "legacy_v4_artifact_chain_included": False,
        "stages": {},
    }
    if args.resume and manifest_path.exists():
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        payload["resumed_at"] = datetime.now(UTC).isoformat()
    _write_manifest(manifest_path, payload)

    cli = _command()
    normalized = output_root / "normalized"
    backtest = output_root / "backtest"
    logs = output_root / "logs"
    stages: list[tuple[str, list[str], list[Path]]] = [
        (
            "adapt_postgres",
            cli
            + [
                "adapt-real-data",
                "--input",
                args.input,
                "--adapter",
                "postgres",
                "--output-dir",
                str(normalized),
                "--config-path",
                str(config_path),
            ],
            [normalized / "adapter_mapping_report.json", normalized / "races.parquet"],
        ),
        (
            "validate_normalized_data",
            cli + ["validate-real-data", "--data-dir", str(normalized), "--config-path", str(config_path)],
            [],
        ),
        (
            "readiness",
            cli + ["realdata-readiness", "--data-dir", str(normalized), "--config-path", str(config_path)],
            [],
        ),
        (
            "backtest",
            cli
            + [
                "realdata-backtest",
                "--data-dir",
                str(normalized),
                "--config-path",
                str(config_path),
                "--output-dir",
                str(backtest),
            ],
            [backtest / "backtest_summary.md", backtest / "evaluation_dashboard.html"],
        ),
    ]
    for name, command, outputs in stages:
        if _stage_done(payload, name, args.resume, outputs):
            print(f"skip completed stage: {name}")
            _write_manifest(manifest_path, payload)
            continue
        _run(command, logs / f"{name}.log")
        _record_stage(payload, name, outputs)
        _write_manifest(manifest_path, payload)

    if not args.skip_review_ai:
        name = "review_ai"
        review_dir = output_root / "review_ai"
        review_outputs = [review_dir / "REVIEW_AI_V1_REPORT.md"]
        if not _stage_done(payload, name, args.resume, review_outputs):
            _run(
                ["bash", "scripts/run_review_ai_v1.sh", str(review_dir), str(backtest)],
                logs / f"{name}.log",
            )
            _record_stage(payload, name, review_outputs)
            _write_manifest(manifest_path, payload)

    payload["completed_at"] = datetime.now(UTC).isoformat()
    _write_manifest(manifest_path, payload)
    print(f"reproducibility manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
