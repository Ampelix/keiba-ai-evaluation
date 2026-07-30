from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd


def get_col(df: pd.DataFrame, candidates: Iterable[str]) -> str | None:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def first_value(frame: pd.DataFrame, candidates: Iterable[str], default: object = "") -> object:
    col = get_col(frame, candidates)
    if col is None or frame.empty:
        return default
    values = frame[col].dropna()
    if values.empty:
        return default
    return values.iloc[0]


def numeric_series(df: pd.DataFrame, candidates: Iterable[str], default: float = 0.0) -> pd.Series:
    col = get_col(df, candidates)
    if col is None:
        return pd.Series([default] * len(df), index=df.index, dtype="float64")
    return pd.to_numeric(df[col], errors="coerce").fillna(default)


def numeric_coalesce(df: pd.DataFrame, candidates: Iterable[str], default: float = 0.0) -> pd.Series:
    out = pd.Series([pd.NA] * len(df), index=df.index, dtype="object")
    for col in candidates:
        if col not in df.columns:
            continue
        values = pd.to_numeric(df[col], errors="coerce")
        out = out.where(out.notna(), values)
    return pd.to_numeric(out, errors="coerce").fillna(default)


def string_series(df: pd.DataFrame, candidates: Iterable[str], default: str = "") -> pd.Series:
    col = get_col(df, candidates)
    if col is None:
        return pd.Series([default] * len(df), index=df.index, dtype="object")
    return df[col].fillna(default).astype(str)


def bool_series(df: pd.DataFrame, candidates: Iterable[str], default: bool = False) -> pd.Series:
    col = get_col(df, candidates)
    if col is None:
        return pd.Series([default] * len(df), index=df.index, dtype="bool")
    s = df[col]
    if s.dtype == bool:
        return s.fillna(default)
    return s.astype(str).str.lower().isin(["1", "true", "yes", "y", "t"])


def clip(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


def join_reasons(values: Iterable[str]) -> str:
    clean = [str(v).strip() for v in values if str(v).strip()]
    return " | ".join(dict.fromkeys(clean))


def normalize_date(value: str) -> tuple[str, str]:
    raw = str(value).strip()
    digits = "".join(ch for ch in raw if ch.isdigit())
    if len(digits) != 8:
        raise ValueError("--date must be YYYYMMDD or YYYY-MM-DD")
    return digits, f"{digits[:4]}-{digits[4:6]}-{digits[6:8]}"


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)
