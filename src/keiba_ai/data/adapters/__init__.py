from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from keiba_ai.config import AppConfig
from keiba_ai.data.adapters.csv_adapter import adapt_csv_or_parquet_directory
from keiba_ai.data.adapters.postgres_adapter import adapt_postgres_dataset
from keiba_ai.data.realdata import write_realdata_dataset


def adapt_realdata_input(
    input_path: str,
    adapter: str,
    output_dir: str | Path,
    config: AppConfig,
) -> dict[str, Any]:
    normalized_output = Path(output_dir)
    normalized_output.mkdir(parents=True, exist_ok=True)
    adapter_name = adapter
    if adapter == "auto":
        candidate = Path(input_path)
        if input_path.startswith("postgresql://") or input_path == "postgres":
            adapter_name = "postgres"
        elif candidate.is_dir():
            adapter_name = "csv"
        else:
            mapping_template = {
                "adapter": "unknown",
                "input": input_path,
                "reason": "auto adapter could not classify input",
                "mapping_template": {"races": {}, "entries": {}, "horses": {}, "past_runs": {}, "race_results": {}, "odds_snapshots": {}},
            }
            (normalized_output / "adapter_mapping_report.json").write_text(json.dumps(mapping_template, indent=2, ensure_ascii=False), encoding="utf-8")
            raise ValueError("adapter auto could not classify input; see adapter_mapping_report.json")
    if adapter_name == "postgres":
        tables, report = adapt_postgres_dataset(input_path, config)
    elif adapter_name in {"csv", "parquet"}:
        tables, report = adapt_csv_or_parquet_directory(input_path, config)
    else:
        raise ValueError(f"unsupported adapter: {adapter_name}")
    write_realdata_dataset(tables, normalized_output)
    (normalized_output / "adapter_mapping_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (normalized_output / "adapter_warnings.json").write_text(json.dumps(report.get("warnings", []), indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    for table_name, frame in tables.items():
        if isinstance(frame, pd.DataFrame):
            frame.to_parquet(normalized_output / f"{table_name}.parquet", index=False)
    return report
