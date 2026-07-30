from __future__ import annotations

import pandas as pd


def expected_calibration_error(frame: pd.DataFrame, bins: int = 10) -> float:
    work = frame.copy()
    work["bin"] = pd.cut(work["probability"], bins=bins, labels=False, include_lowest=True)
    total = len(work)
    if total == 0:
        return 0.0
    ece = 0.0
    for _, group in work.groupby("bin"):
        acc = float(group["is_winner"].mean())
        conf = float(group["probability"].mean())
        ece += abs(acc - conf) * len(group) / total
    return float(ece)
