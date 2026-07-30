from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Iterable

import pandas as pd


@dataclass(frozen=True)
class CandidateSelection:
    row: pd.Series
    reason: str


def split_by_holdout_dates(
    summary: pd.DataFrame,
    detail: pd.DataFrame,
    holdout_ratio: float = 0.2,
    holdout_dates: Iterable[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    if summary.empty or detail.empty:
        raise ValueError("summary/detail must not be empty")

    summary = summary.copy()
    detail = detail.copy()
    summary["race_date"] = pd.to_datetime(summary["race_date"], errors="coerce")
    detail["race_date"] = pd.to_datetime(detail["race_date"], errors="coerce")
    summary = summary[summary["race_date"].notna()].copy()
    detail = detail[detail["race_date"].notna()].copy()
    if summary.empty or detail.empty:
        raise ValueError("race_date parsing failed")

    if holdout_dates is not None:
        holdout_set = {pd.to_datetime(d).date().isoformat() for d in holdout_dates}
    else:
        unique_dates = sorted({d.date().isoformat() for d in summary["race_date"]})
        if len(unique_dates) < 2:
            raise ValueError("need at least two race dates for a holdout split")
        holdout_count = max(1, int(round(len(unique_dates) * float(holdout_ratio))))
        holdout_set = set(unique_dates[-holdout_count:])

    summary["race_date_key"] = summary["race_date"].dt.date.astype(str)
    detail["race_date_key"] = detail["race_date"].dt.date.astype(str)
    train_summary = summary[~summary["race_date_key"].isin(holdout_set)].copy()
    holdout_summary = summary[summary["race_date_key"].isin(holdout_set)].copy()
    train_detail = detail[~detail["race_date_key"].isin(holdout_set)].copy()
    holdout_detail = detail[detail["race_date_key"].isin(holdout_set)].copy()

    if train_summary.empty or holdout_summary.empty:
        raise ValueError("holdout split produced an empty train or holdout set")

    return train_summary, train_detail, holdout_summary, holdout_detail, sorted(holdout_set)


def _nearest_row_by_score(trials: pd.DataFrame, score_value: float, excluded: set[int]) -> pd.Series | None:
    if trials.empty:
        return None
    pool = trials[~trials["trial"].isin(excluded)].copy()
    if pool.empty:
        return None
    pool["_dist"] = (pool["objective_score"] - score_value).abs()
    pool = pool.sort_values(["_dist", "objective_score", "hit_rate", "roi", "net_return"], ascending=[True, False, False, False, False])
    return pool.iloc[0]


def select_candidate_trials(
    trials: pd.DataFrame,
    top_k: int = 8,
    random_k: int = 2,
    seed: int = 42,
) -> pd.DataFrame:
    if trials.empty:
        raise ValueError("trials is empty")

    trials = trials.copy()
    for col in ["trial", "objective_score", "hit_rate", "roi", "net_return"]:
        if col in trials.columns:
            trials[col] = pd.to_numeric(trials[col], errors="coerce")

    ranked = trials.sort_values(["objective_score", "hit_rate", "roi", "net_return"], ascending=[False, False, False, False]).reset_index(drop=True)
    selected: list[CandidateSelection] = []
    seen_trials: set[int] = set()

    def add(row: pd.Series, reason: str) -> None:
        trial_no = int(row["trial"])
        if trial_no in seen_trials:
            return
        seen_trials.add(trial_no)
        selected.append(CandidateSelection(row=row.copy(), reason=reason))

    if not ranked.empty:
        add(ranked.iloc[0], "best_objective")
        hit_best = trials.sort_values(["hit_rate", "roi", "objective_score"], ascending=[False, False, False]).iloc[0]
        add(hit_best, "best_hit_rate")
        roi_best = trials.sort_values(["roi", "hit_rate", "objective_score"], ascending=[False, False, False]).iloc[0]
        add(roi_best, "best_roi")

        quantiles = [0.75, 0.50, 0.25]
        for q in quantiles:
            target = float(trials["objective_score"].quantile(q))
            nearest = _nearest_row_by_score(trials, target, seen_trials)
            if nearest is not None:
                add(nearest, f"objective_q{int(q * 100)}")

        rng = random.Random(seed)
        sample_pool = ranked[~ranked["trial"].isin(seen_trials)].copy()
        if not sample_pool.empty:
            sample_count = min(max(1, random_k), len(sample_pool))
            picks = sample_pool.sample(n=sample_count, random_state=rng.randint(0, 2**31 - 1))
            for _, row in picks.iterrows():
                add(row, "random_sample")

    out = pd.DataFrame([{"selection_reason": sel.reason, **sel.row.to_dict()} for sel in selected])
    if out.empty:
        raise ValueError("No candidate trials selected")
    out = out.sort_values(["selection_reason", "objective_score", "hit_rate", "roi", "net_return"], ascending=[True, False, False, False, False]).reset_index(drop=True)
    return out

