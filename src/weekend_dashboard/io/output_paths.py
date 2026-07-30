from __future__ import annotations

from pathlib import Path


def stem(start_date: str, end_date: str) -> str:
    return f"{start_date}_{end_date}"


def golden_weekend_path(name: str, start_date: str, end_date: str) -> Path:
    return Path("outputs/golden/weekend") / f"{name}_{stem(start_date, end_date)}"
