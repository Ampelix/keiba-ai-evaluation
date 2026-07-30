from __future__ import annotations

import math

import pandas as pd


def _top_k_by_race(frame: pd.DataFrame, k: int) -> pd.DataFrame:
    ordered = (
        frame.sort_values(["race_id", "probability"], ascending=[True, False], kind="mergesort")
        .reset_index(drop=True)
    )
    kept_rows: list[int] = []
    seen_per_race: dict[object, int] = {}
    for row_index, race_id in enumerate(ordered["race_id"].tolist()):
        seen = seen_per_race.get(race_id, 0)
        if seen < k:
            kept_rows.append(row_index)
            seen_per_race[race_id] = seen + 1
    return ordered.iloc[kept_rows].reset_index(drop=True)


def winner_log_loss_sum(frame: pd.DataFrame) -> float:
    grouped = frame.loc[frame["is_winner"].eq(1), "probability"].map(lambda value: math.log(max(float(value), 1e-8)))
    return float(-grouped.sum())


def winner_log_loss_mean(frame: pd.DataFrame) -> float:
    n_races = max(int(frame["race_id"].nunique()), 1)
    return float(winner_log_loss_sum(frame) / n_races)


def racewise_brier(frame: pd.DataFrame) -> float:
    work = frame.copy()
    work["probability"] = pd.to_numeric(work["probability"], errors="coerce").fillna(0.0)
    work["is_winner"] = pd.to_numeric(work["is_winner"], errors="coerce").fillna(0.0)
    return float(((work["probability"] - work["is_winner"]) ** 2).groupby(work["race_id"]).sum().mean())


def top1_accuracy(frame: pd.DataFrame) -> float:
    top = _top_k_by_race(frame, k=1)
    return float(top["is_winner"].mean())


def top3_recall(frame: pd.DataFrame) -> float:
    top = _top_k_by_race(frame, k=3)
    return float(top.groupby("race_id")["is_winner"].max().mean())


def race_probability_sum_error(frame: pd.DataFrame) -> float:
    sums = frame.groupby("race_id")["probability"].sum()
    return float((sums - 1.0).abs().mean())
