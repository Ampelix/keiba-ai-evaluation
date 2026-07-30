from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.win5.value_models import ModelSpec, add_target_columns, fit_predict


@dataclass(frozen=True)
class YearSplit:
    name: str
    train_years: tuple[int, ...]
    valid_year: int


def rolling_year_splits(df: pd.DataFrame, min_train_years: int = 1) -> list[YearSplit]:
    years = sorted(pd.to_numeric(df["race_year"], errors="coerce").dropna().astype(int).unique().tolist())
    splits: list[YearSplit] = []
    for valid in years:
        train = tuple(y for y in years if y < valid)
        if len(train) >= min_train_years:
            splits.append(YearSplit(f"rolling_train_lt_{valid}", train, valid))
    return splits


def leave_one_year_out_past_only(df: pd.DataFrame, min_train_years: int = 1) -> list[YearSplit]:
    return rolling_year_splits(df, min_train_years=min_train_years)


def fixed_2024_valid_2025_test_splits(df: pd.DataFrame) -> list[YearSplit]:
    years = set(pd.to_numeric(df["race_year"], errors="coerce").dropna().astype(int).unique().tolist())
    out: list[YearSplit] = []
    if {2019, 2020, 2021, 2022, 2023, 2024}.issubset(years):
        out.append(YearSplit("fixed_2019_2023_valid_2024", (2019, 2020, 2021, 2022, 2023), 2024))
    if {2019, 2020, 2021, 2022, 2023, 2024, 2025}.issubset(years):
        out.append(YearSplit("fixed_2019_2024_test_2025", (2019, 2020, 2021, 2022, 2023, 2024), 2025))
    return out


def build_oof_predictions(df: pd.DataFrame, specs: list[ModelSpec]) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = add_target_columns(df)
    out = data.copy()
    for spec in specs:
        out[f"pred_{spec.name}"] = np.nan
    rows = []
    for split in rolling_year_splits(data):
        train = data[data["race_year"].isin(split.train_years)].copy()
        valid = data[data["race_year"].eq(split.valid_year)].copy()
        if train.empty or valid.empty:
            continue
        for spec in specs:
            print(f"OOF {split.name} model={spec.name} train={len(train)} valid={len(valid)}", flush=True)
            pred = fit_predict(train, valid, spec)
            out.loc[valid.index, f"pred_{spec.name}"] = pred
            rows.append(
                {
                    "split": split.name,
                    "valid_year": split.valid_year,
                    "train_years": "|".join(map(str, split.train_years)),
                    "model": spec.name,
                    "target": spec.target,
                    "train_rows": len(train),
                    "valid_rows": len(valid),
                    "pred_mean": float(pd.Series(pred).mean()),
                }
            )
    pred_cols = [f"pred_{s.name}" for s in specs]
    out = out[out[pred_cols].notna().any(axis=1)].copy()
    return out, pd.DataFrame(rows)
