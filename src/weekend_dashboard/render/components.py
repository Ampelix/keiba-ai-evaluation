from __future__ import annotations

import html

import pandas as pd


def esc(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    return html.escape(str(value))


def fmt(value: object, digits: int = 3) -> str:
    try:
        n = float(value)
        return f"{n:.{digits}f}".rstrip("0").rstrip(".")
    except Exception:
        return esc(value)


def table(df: pd.DataFrame, columns: list[str]) -> str:
    view = df[[c for c in columns if c in df.columns]].copy()
    return view.to_html(index=False, escape=True, classes="table", border=0, float_format=lambda x: fmt(x, 3))


def horse_explanation(row: pd.Series) -> str:
    return esc(row.get("v2_explanation", ""))
