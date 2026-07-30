from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from keiba_ai.config import AppConfig
from keiba_ai.data.realdata import load_realdata_dataset


def adapt_csv_or_parquet_directory(input_path: str, config: AppConfig) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    tables, audit = load_realdata_dataset(Path(input_path), config, strict=False, allow_missing_optional_tables=True)
    report = {
        "adapter": "csv_or_parquet_directory",
        "input": input_path,
        "warnings": audit.warnings,
        "errors": audit.errors,
        "required_tables_present": audit.required_tables_present,
        "optional_tables_present": audit.optional_tables_present,
        "table_rows": audit.table_rows,
    }
    return tables, report
