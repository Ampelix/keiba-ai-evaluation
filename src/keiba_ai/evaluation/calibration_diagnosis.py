from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

from keiba_ai.evaluation.common import variant_columns, write_structured_outputs


def generate_calibration_diagnosis(scored: pd.DataFrame, output_dir: str | Path, bins: int = 10) -> list[dict[str, object]]:
    work = scored.copy()
    rows: list[dict[str, object]] = []
    for variant, column in variant_columns().items():
        if column not in work.columns:
            continue
        probabilities = pd.to_numeric(work[column], errors="coerce").fillna(0.0)
        bin_series = pd.cut(probabilities, bins=bins, include_lowest=True, duplicates="drop")
        for interval, group in work.groupby(bin_series, dropna=False, observed=False):
            if len(group) == 0:
                continue
            average_predicted = float(pd.to_numeric(group[column], errors="coerce").fillna(0.0).mean())
            empirical = float(pd.to_numeric(group["is_winner"], errors="coerce").fillna(0.0).mean())
            gap = empirical - average_predicted
            rows.append(
                {
                    "variant": variant,
                    "reliability_bins": str(interval),
                    "predicted_probability_bin": average_predicted,
                    "n_horses": int(len(group)),
                    "n_races": int(group["race_id"].nunique()),
                    "average_predicted": average_predicted,
                    "empirical_win_rate": empirical,
                    "calibration_gap": gap,
                    "overconfident": gap < -0.03,
                    "underconfident": gap > 0.03,
                    "bin_warning": "low_sample" if len(group) < 20 else "",
                }
            )
    output_root = Path(output_dir)
    write_structured_outputs(rows, output_root, "calibration_bins", "Calibration Diagnosis", summary_lines=["market / no-market / active reliability bins"])
    shutil.copyfile(output_root / "calibration_bins.md", output_root / "calibration_report.md")
    shutil.copyfile(output_root / "calibration_bins.html", output_root / "calibration_report.html")
    return rows
