from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PAYOUT_CAPS = {
    "500k": 500_000,
    "1M": 1_000_000,
    "2M": 2_000_000,
    "5M": 5_000_000,
}


@dataclass(frozen=True)
class LabelingResult:
    labeled_candidates: pd.DataFrame
    summary_by_candidate_type: pd.DataFrame
    summary_by_rank_band: pd.DataFrame


def _bool(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.fillna(False)
    return s.astype(str).str.lower().isin(["true", "1", "yes"])


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _date_str(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s).dt.date.astype(str)


def _rank_band(rank: pd.Series) -> pd.Series:
    r = _num(rank)
    return pd.Series(
        np.select(
            [
                r.between(1, 2, inclusive="both"),
                r.eq(3),
                r.between(4, 5, inclusive="both"),
                r.between(6, 10, inclusive="both"),
                r.gt(10),
            ],
            ["rank1_2", "rank3", "rank4_5", "rank6_10", "outside10"],
            default="unknown",
        ),
        index=rank.index,
    )


def build_truth_tables(
    runners: pd.DataFrame,
    race_matrix: pd.DataFrame,
    day_features: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    runner = runners.copy()
    runner["race_id"] = runner["race_id"].astype(str)
    runner["horse_id"] = runner["horse_id"].astype(str)
    runner["date"] = _date_str(runner["race_date"])
    runner["is_winner"] = _bool(runner["is_winner"])

    winners = runner.loc[runner["is_winner"], ["date", "race_id", "horse_id", "horse_power_rank"]].rename(
        columns={"horse_id": "winner_horse_id", "horse_power_rank": "winner_horse_power_rank"}
    )
    winner_agg = (
        winners.groupby(["date", "race_id"], as_index=False)
        .agg(
            winner_horse_ids=("winner_horse_id", lambda s: "|".join(sorted(set(s.astype(str))))),
            winner_min_horse_power_rank=("winner_horse_power_rank", "min"),
        )
    )

    race = race_matrix.copy()
    race["race_id"] = race["race_id"].astype(str)
    race["date"] = _date_str(race["race_date"])
    if "assigned_heads" in race.columns:
        race["base_heads_truth"] = _num(race["assigned_heads"]).astype(int)
    elif "base_heads" in race.columns:
        race["base_heads_truth"] = _num(race["base_heads"]).astype(int)
    else:
        raise ValueError("race_matrix must include assigned_heads or base_heads")

    race = race.merge(winner_agg, on=["date", "race_id"], how="left")
    race["winner_min_horse_power_rank"] = _num(race["winner_min_horse_power_rank"])
    race["base_hit"] = race["winner_min_horse_power_rank"].le(race["base_heads_truth"])
    race["race_base_missed"] = ~race["base_hit"]
    race_truth = race[
        [
            "date",
            "race_id",
            "base_heads_truth",
            "winner_horse_ids",
            "winner_min_horse_power_rank",
            "base_hit",
            "race_base_missed",
        ]
    ]

    day = day_features.copy()
    day["date"] = _date_str(day["race_date"])
    payout_col = "win5_payout_yen" if "win5_payout_yen" in day.columns else "win5_payout"
    day = day[["date", payout_col]].rename(columns={payout_col: "win5_payout_yen"})
    day["win5_payout_yen"] = _num(day["win5_payout_yen"]).fillna(0.0)

    day_base = (
        race_truth.groupby("date", as_index=False)
        .agg(
            day_base_points=("base_heads_truth", "prod"),
            base_hit_all=("base_hit", "all"),
            base_hit_races=("base_hit", "sum"),
            day_races=("race_id", "nunique"),
        )
        .merge(day, on="date", how="left")
    )
    return winners, race_truth, day_base


def label_candidate_table(
    candidate_table: pd.DataFrame,
    runners: pd.DataFrame,
    race_matrix: pd.DataFrame,
    day_features: pd.DataFrame,
    *,
    unit_cost_yen: int = 100,
) -> LabelingResult:
    candidates = candidate_table.copy()
    candidates["date"] = _date_str(candidates["date"])
    candidates["race_id"] = candidates["race_id"].astype(str)
    candidates["horse_id"] = candidates["horse_id"].astype(str)
    candidates["base_heads"] = _num(candidates["base_heads"]).astype(int)
    candidates["in_base_heads"] = _bool(candidates["in_base_heads"])

    _, race_truth, day_base = build_truth_tables(runners, race_matrix, day_features)
    out = candidates.merge(
        race_truth,
        on=["date", "race_id"],
        how="left",
        suffixes=("", "_truth"),
    ).merge(day_base, on="date", how="left")

    winner_sets = out["winner_horse_ids"].fillna("").astype(str).str.split("|")
    out["horse_win_label"] = [
        horse_id in set(winners)
        for horse_id, winners in zip(out["horse_id"].astype(str), winner_sets, strict=False)
    ]
    out["race_base_missed"] = _bool(out["race_base_missed"])
    out["base_hit"] = _bool(out["base_hit"])
    out["other4_base_hit"] = (out["base_hit_races"].fillna(0).astype(int) - out["base_hit"].astype(int)).eq(4)
    out["conditional_rescue_label"] = out["race_base_missed"] & out["other4_base_hit"] & out["horse_win_label"]
    out["day_rescue_label"] = out["conditional_rescue_label"] & ~_bool(out["base_hit_all"])
    out["is_base_candidate"] = out["in_base_heads"]

    other4_points = out["day_base_points"] / out["base_heads"].replace(0, np.nan)
    out["marginal_cost_points"] = np.where(out["in_base_heads"], 0.0, other4_points)
    out["marginal_cost_yen"] = out["marginal_cost_points"] * float(unit_cost_yen)
    out["marginal_payout_gain"] = np.where(out["day_rescue_label"], out["win5_payout_yen"].fillna(0.0), 0.0)
    out["marginal_profit"] = out["marginal_payout_gain"] - out["marginal_cost_yen"]
    out["marginal_roi"] = np.where(
        out["marginal_cost_yen"].gt(0),
        out["marginal_payout_gain"] / out["marginal_cost_yen"],
        np.nan,
    )
    for suffix, cap in PAYOUT_CAPS.items():
        capped_gain = np.where(out["day_rescue_label"], out["win5_payout_yen"].fillna(0.0).clip(upper=cap), 0.0)
        out[f"capped_marginal_profit_{suffix}"] = capped_gain - out["marginal_cost_yen"]
    out["rank_band"] = _rank_band(out["horse_power_rank"])

    ordered_labels = [
        "horse_win_label",
        "race_base_missed",
        "other4_base_hit",
        "conditional_rescue_label",
        "day_rescue_label",
        "is_base_candidate",
        "marginal_cost_points",
        "marginal_cost_yen",
        "marginal_payout_gain",
        "marginal_profit",
        "marginal_roi",
        "capped_marginal_profit_500k",
        "capped_marginal_profit_1M",
        "capped_marginal_profit_2M",
        "capped_marginal_profit_5M",
        "rank_band",
    ]
    base_cols = [c for c in candidate_table.columns if c in out.columns]
    out = out[base_cols + ordered_labels]
    summary_type = summarize_labels(out, "candidate_type")
    summary_rank = summarize_labels(out, "rank_band")
    return LabelingResult(out, summary_type, summary_rank)


def summarize_labels(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for key, g in df.groupby(group_col, dropna=False, sort=True):
        added = g[~g["is_base_candidate"]]
        rows.append(
            {
                group_col: key,
                "rows": int(len(g)),
                "added_rows": int(len(added)),
                "avg_marginal_cost_points_added": float(added["marginal_cost_points"].mean()) if len(added) else 0.0,
                "horse_win_rate": float(g["horse_win_label"].mean()) if len(g) else np.nan,
                "race_base_missed_rate": float(g["race_base_missed"].mean()) if len(g) else np.nan,
                "other4_base_hit_rate": float(g["other4_base_hit"].mean()) if len(g) else np.nan,
                "conditional_rescue_rate": float(g["conditional_rescue_label"].mean()) if len(g) else np.nan,
                "day_rescue_rate": float(g["day_rescue_label"].mean()) if len(g) else np.nan,
                "day_rescue_count": int(g["day_rescue_label"].sum()),
                "total_marginal_cost_yen_added": float(added["marginal_cost_yen"].sum()),
                "total_marginal_payout_gain": float(g["marginal_payout_gain"].sum()),
                "total_marginal_profit": float(g["marginal_profit"].sum()),
                "positive_marginal_profit_rows": int((g["marginal_profit"] > 0).sum()),
                "avg_marginal_roi_added": float(added["marginal_roi"].mean()) if len(added) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def write_label_outputs(result: LabelingResult, out_dir: str | Path = "outputs") -> tuple[Path, Path, Path]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    labeled_path = out_path / "candidate_labeled.parquet"
    by_type_path = out_path / "label_summary_by_candidate_type.csv"
    by_rank_path = out_path / "label_summary_by_rank_band.csv"
    result.labeled_candidates.to_parquet(labeled_path, index=False)
    result.summary_by_candidate_type.to_csv(by_type_path, index=False, encoding="utf-8-sig")
    result.summary_by_rank_band.to_csv(by_rank_path, index=False, encoding="utf-8-sig")
    return labeled_path, by_type_path, by_rank_path
