from __future__ import annotations

from pathlib import Path

import pandas as pd

from .html_renderer import write_html


def write_static_html(df: pd.DataFrame, path: Path, title: str) -> None:
    write_html(df, path, title)
