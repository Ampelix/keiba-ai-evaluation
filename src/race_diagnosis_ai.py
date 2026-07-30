#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import lightgbm as lgb
import numpy as np
import pandas as pd


DEFAULT_TABLE_CANDIDATES = (
    "race_features",
    "v_race_features",
    "model_entries",
    "v_model_entries",
    "v_entries",
)

ID_COLUMNS = {
    "race_id",
    "target_race_id",
    "horse_id",
    "horse_name",
    "race_date",
    "race_name",
    "page_title",
}

LEAKAGE_COLUMNS = {
    "finish",
    "finish_num",
    "actual_finish_position",
    "actual_time_text",
    "actual_last_3f",
    "is_win",
    "is_top3",
    "is_top5",
    "is_non_finish",
    "finish_status",
    "time_text",
    "time_sec",
    "last_3f",
    "margin",
}

POPULARITY_COLUMNS = ("popularity", "popular_rank", "odds_rank")
ODDS_COLUMNS = ("odds", "win_odds")


@dataclass
class RaceScores:
    certainty: float
    chaos: float
    value: float
    skip: float
    race_type: str
    recommendation: str


def table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    row = conn.execute(
        "select 1 from sqlite_master where type in ('table', 'view') and name = ?",
        (table_name,),
    ).fetchone()
    return row is not None


def resolve_table(conn: sqlite3.Connection, requested: str | None) -> str:
    if requested:
        if not table_exists(conn, requested):
            raise ValueError(f"table/view not found: {requested}")
        return requested
    for name in DEFAULT_TABLE_CANDIDATES:
        if table_exists(conn, name):
            return name
    raise ValueError("No feature table found. Use --table.")


def read_feature_frame(db_path: str | Path, table: str | None = None) -> tuple[pd.DataFrame, str]:
    db_path = Path(db_path)
    if not db_path.exists():
        raise FileNotFoundError(db_path)
    with sqlite3.connect(db_path) as conn:
        table_name = resolve_table(conn, table)
        df = pd.read_sql_query(f'select * from "{table_name}"', conn)

    if "target_race_id" in df.columns and "race_id" not in df.columns:
        df = df.rename(columns={"target_race_id": "race_id"})
    if "finish_num" not in df.columns and "actual_finish_position" in df.columns:
        df["finish_num"] = df["actual_finish_position"]

    missing = {"race_id", "horse_id"} - set(df.columns)
    if missing:
        raise ValueError(f"{table_name} missing required columns: {sorted(missing)}")

    df["race_id"] = df["race_id"].astype(str)
    df["horse_id"] = df["horse_id"].astype(str)
    if "race_date" in df.columns:
        df["race_date"] = pd.to_datetime(df["race_date"], errors="coerce")
    else:
        df["race_date"] = pd.NaT
    return df, table_name


def select_feature_columns(df: pd.DataFrame, explicit: Iterable[str] | None = None) -> list[str]:
    if explicit:
        cols = [c for c in explicit if c in df.columns]
        if not cols:
            raise ValueError("No requested feature columns exist in the data")
        return cols

    blocked = ID_COLUMNS | LEAKAGE_COLUMNS
    cols: list[str] = []
    for col in df.columns:
        if col in blocked:
            continue
        numeric = pd.to_numeric(df[col], errors="coerce")
        if numeric.notna().any():
            cols.append(col)
    if not cols:
        raise ValueError("No numeric feature columns found after leakage exclusion")
    return cols


def split_train_target(df: pd.DataFrame, race_id: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    race_id = str(race_id)
    target = df[df["race_id"].eq(race_id)].copy()
    if target.empty:
        raise ValueError(f"race_id not found: {race_id}")
    if "finish_num" not in df.columns:
        raise ValueError("finish_num or actual_finish_position is required for training")

    train = df[~df["race_id"].eq(race_id)].copy()
    target_dates = target["race_date"].dropna()
    if not target_dates.empty:
        target_date = target_dates.max()
        train = train[train["race_date"].notna() & train["race_date"].lt(target_date)].copy()

    train["finish_num"] = pd.to_numeric(train["finish_num"], errors="coerce")
    train = train[train["finish_num"].notna() & train["finish_num"].gt(0)].copy()
    train["field_size"] = train.groupby("race_id")["horse_id"].transform("count")
    train = train[train["field_size"].ge(2)].copy()
    train["rank_label"] = (train["field_size"] + 1 - train["finish_num"]).clip(lower=0).astype(int)
    if train["race_id"].nunique() < 2:
        raise ValueError("Need at least two historical finished races before the target race")
    return train, target


def build_training_matrix(
    train: pd.DataFrame,
    target: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, list[int]]:
    train_sorted = train.sort_values(["race_id", "finish_num"]).copy()
    groups = train_sorted.groupby("race_id", sort=False).size().astype(int).tolist()
    x_train = train_sorted[feature_cols].apply(pd.to_numeric, errors="coerce")
    medians = x_train.median(numeric_only=True).fillna(0.0)
    x_train = x_train.fillna(medians)
    y_train = train_sorted["rank_label"].astype(int)
    x_target = target[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(medians)
    return x_train, y_train, x_target, groups


def train_ranker(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    groups: list[int],
    random_state: int = 42,
) -> lgb.LGBMRanker:
    max_label = int(max(32, y_train.max() + 1))
    model = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        n_estimators=120,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=5,
        subsample=0.9,
        colsample_bytree=0.9,
        label_gain=list(range(max_label + 1)),
        random_state=random_state,
        verbose=-1,
    )
    model.fit(x_train, y_train, group=groups)
    return model


def simulate_finish_distribution(
    horses: pd.DataFrame,
    model_scores: np.ndarray,
    n_simulations: int = 10000,
    noise_scale: float | None = None,
    score_adjustment: np.ndarray | pd.Series | None = None,
    random_state: int = 42,
) -> pd.DataFrame:
    scores = np.asarray(model_scores, dtype=float)
    if score_adjustment is not None:
        adjustment = np.asarray(score_adjustment, dtype=float)
        if len(adjustment) != len(scores):
            raise ValueError("score_adjustment must have the same length as model_scores")
        scores = scores + adjustment
    n = len(scores)
    if n < 2:
        raise ValueError("Need at least two horses to simulate a race")
    if noise_scale is None:
        noise_scale = max(0.35, float(np.nanstd(scores)) * 0.65)

    rng = np.random.default_rng(random_state)
    simulated_scores = scores.reshape(1, -1) + rng.normal(0.0, noise_scale, size=(int(n_simulations), n))
    order = np.argsort(-simulated_scores, axis=1)
    ranks = np.empty_like(order)
    ranks[np.arange(order.shape[0])[:, None], order] = np.arange(1, n + 1)

    out = horses.copy().reset_index(drop=True)
    out["model_score"] = scores
    out["model_rank"] = pd.Series(scores).rank(method="first", ascending=False).astype(int).to_numpy()
    out["win_rate"] = (ranks <= 1).mean(axis=0)
    out["top3_rate"] = (ranks <= min(3, n)).mean(axis=0)
    out["top5_rate"] = (ranks <= min(5, n)).mean(axis=0)
    out["top10_rate"] = (ranks <= min(10, n)).mean(axis=0)
    out["expected_rank"] = ranks.mean(axis=0)
    out["rank_std"] = ranks.std(axis=0)
    std_max = max(float(np.nanmax(out["rank_std"].to_numpy(dtype=float))) if np.isfinite(np.nanmax(out["rank_std"].to_numpy(dtype=float))) else 0.0, 1.0)
    out["confidence_score"] = (
        0.58 * out["win_rate"]
        + 0.27 * out["top3_rate"]
        + 0.10 * out["top5_rate"]
        + 0.05 * np.clip(1.0 - out["rank_std"] / std_max, 0.0, 1.0)
    ).clip(0.0, 1.0)
    out["noise_scale"] = noise_scale
    out["effective_score"] = scores
    return out.sort_values(["model_rank", "horse_id"]).reset_index(drop=True)


def first_existing(cols: Iterable[str], df: pd.DataFrame) -> str | None:
    for col in cols:
        if col in df.columns:
            return col
    return None


def add_market_metrics(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    pop_col = first_existing(POPULARITY_COLUMNS, out)
    odds_col = first_existing(ODDS_COLUMNS, out)
    if pop_col:
        popularity = pd.to_numeric(out[pop_col], errors="coerce")
        out["popularity_rank"] = popularity.where(popularity > 0)
    elif odds_col:
        odds_for_popularity = pd.to_numeric(out[odds_col], errors="coerce")
        odds_for_popularity = odds_for_popularity.where(odds_for_popularity > 0)
        out["popularity_rank"] = odds_for_popularity.rank(method="min", ascending=True)
    else:
        out["popularity_rank"] = np.nan

    if odds_col:
        odds_numeric = pd.to_numeric(out[odds_col], errors="coerce")
        out["odds_numeric"] = odds_numeric.where(odds_numeric > 0)
        out["win_expected_value"] = out["win_rate"] * out["odds_numeric"]
    else:
        out["odds_numeric"] = np.nan
        out["win_expected_value"] = np.nan

    out["model_popularity_gap"] = out["popularity_rank"] - out["model_rank"]
    return out


def _normalize_longshot_intrusion(raw_sum: float, method: str, longshot_count: int, field_size: int) -> float:
    if method == "current_sum":
        return float(raw_sum)
    if method == "clipped_sum":
        return float(np.clip(raw_sum, 0.0, 1.0))
    raise ValueError(f"unsupported longshot_normalization: {method}")


def race_level_metrics(simulated: pd.DataFrame, longshot_normalization: str = "clipped_sum") -> dict[str, float]:
    df = add_market_metrics(simulated)
    n = len(df)
    top3 = df.nsmallest(min(3, n), "model_rank")
    top1_sorted = df.nsmallest(min(2, n), "model_rank")
    win_probs = df["win_rate"].clip(lower=0).to_numpy(dtype=float)
    entropy = float(-(win_probs * np.log(np.clip(win_probs, 1e-12, 1.0))).sum() / np.log(max(n, 2)))
    top1_win = float(df["win_rate"].max())
    top2_win = float(top1_sorted["win_rate"].sum())
    top3_dominance = float(top3["top3_rate"].sum() / min(3, n))
    top1_gap = float(top1_sorted.iloc[0]["win_rate"] - top1_sorted.iloc[1]["win_rate"]) if len(top1_sorted) >= 2 else float(top1_win)
    confidence_score = float(df["confidence_score"].mean()) if "confidence_score" in df.columns else float(np.clip(top1_win * 0.7 + top3_dominance * 0.3, 0.0, 1.0))

    if df["popularity_rank"].notna().any():
        longshot_mask = df["popularity_rank"].ge(max(6, np.ceil(n * 0.5)))
        longshot_top3_sum = float(df.loc[longshot_mask, "top3_rate"].sum())
        longshot_count = int(longshot_mask.sum())
        longshot_intrusion = _normalize_longshot_intrusion(
            longshot_top3_sum,
            longshot_normalization,
            longshot_count,
            n,
        )
        pop_gap = float(df.nsmallest(min(5, n), "model_rank")["model_popularity_gap"].abs().mean())
    else:
        longshot_top3_sum = 0.0
        longshot_count = 0
        longshot_intrusion = 0.0
        pop_gap = 0.0

    certainty = float(np.clip(0.42 * top1_win + 0.25 * top2_win + 0.15 * top1_gap + 0.18 * confidence_score, 0.0, 1.0))
    chaos = float(np.clip(0.42 * entropy + 0.20 * longshot_intrusion + 0.18 * (1.0 - confidence_score) + 0.20 * (1.0 - top1_gap), 0.0, 1.0))
    market_available = bool(df["win_expected_value"].notna().any() or df["popularity_rank"].notna().any())
    if market_available and df["win_expected_value"].notna().any():
        best_ev = float(df["win_expected_value"].max(skipna=True))
        value_signal = float(np.clip((best_ev - 1.0) / 1.5, 0.0, 1.0))
    else:
        best_ev = float("nan")
        value_signal = float(np.clip(0.55 * confidence_score + 0.30 * certainty + 0.15 * top1_gap, 0.0, 1.0))

    if market_available:
        value = float(np.clip(0.55 * value_signal + 0.25 * min(pop_gap / max(n, 1), 1.0) + 0.20 * longshot_intrusion, 0.0, 1.0))
    else:
        value = float(np.clip(0.60 * value_signal + 0.25 * certainty + 0.15 * confidence_score, 0.0, 1.0))
    skip = float(np.clip(0.45 * chaos + 0.30 * (1.0 - certainty) + 0.15 * (1.0 - min(top3_dominance, 1.0)) + 0.10 * (1.0 - confidence_score), 0.0, 1.0))

    return {
        "top1_win_dominance": top1_win,
        "top2_win_dominance": top2_win,
        "top3_place_dominance": top3_dominance,
        "top1_gap": top1_gap,
        "race_confidence_score": confidence_score,
        "longshot_top3_sum": longshot_top3_sum,
        "longshot_intrusion_norm_method": longshot_normalization,
        "longshot_intrusion_count": longshot_count,
        "longshot_intrusion_rate": longshot_intrusion,
        "model_popularity_gap": pop_gap,
        "score_entropy": entropy,
        "best_win_expected_value": best_ev,
        "certainty": certainty,
        "chaos": chaos,
        "value": value,
        "skip": skip,
    }


def classify_race(metrics: dict[str, float]) -> RaceScores:
    certainty = metrics["certainty"]
    chaos = metrics["chaos"]
    value = metrics["value"]
    skip = metrics["skip"]
    top1 = metrics["top1_win_dominance"]

    if skip >= 0.72:
        race_type = "判断不能型"
        recommendation = "見送り"
    elif top1 >= 0.38 and certainty >= 0.52 and chaos < 0.45:
        race_type = "軸信頼型"
        recommendation = "買い候補"
    elif certainty >= 0.45 and chaos < 0.55:
        race_type = "順当型"
        recommendation = "条件付き買い"
    elif value >= 0.35 and chaos >= 0.45:
        race_type = "穴期待型"
        recommendation = "少額・穴狙い"
    elif chaos >= 0.58:
        race_type = "混戦型"
        recommendation = "原則見送り"
    else:
        race_type = "判断不能型"
        recommendation = "見送り"

    return RaceScores(certainty, chaos, value, skip, race_type, recommendation)


def diagnose_race(
    db_path: str | Path,
    race_id: str,
    table: str | None = None,
    feature_cols: Iterable[str] | None = None,
    n_simulations: int = 10000,
    random_state: int = 42,
    longshot_normalization: str = "clipped_sum",
) -> dict[str, object]:
    df, table_name = read_feature_frame(db_path, table)
    result = diagnose_race_frame(
        df=df,
        race_id=race_id,
        feature_cols=feature_cols,
        n_simulations=n_simulations,
        random_state=random_state,
        longshot_normalization=longshot_normalization,
    )
    result["table"] = table_name
    return result


def diagnose_race_frame(
    df: pd.DataFrame,
    race_id: str,
    feature_cols: Iterable[str] | None = None,
    n_simulations: int = 10000,
    random_state: int = 42,
    longshot_normalization: str = "clipped_sum",
) -> dict[str, object]:
    train, target = split_train_target(df, race_id)
    features = select_feature_columns(df, feature_cols)
    x_train, y_train, x_target, groups = build_training_matrix(train, target, features)
    model = train_ranker(x_train, y_train, groups, random_state=random_state)
    scores = model.predict(x_target)

    keep_cols = [
        c
        for c in [
            "race_id",
            "horse_id",
            "horse_name",
            "popularity",
            "popular_rank",
            "odds_rank",
            "odds",
            "win_odds",
            "strength_score",
            "absolute_time_field_score",
            "combined_score",
        ]
        if c in target.columns
    ]
    simulated = simulate_finish_distribution(
        target[keep_cols],
        scores,
        n_simulations=n_simulations,
        random_state=random_state,
    )
    simulated = add_market_metrics(simulated)
    metrics = race_level_metrics(simulated, longshot_normalization=longshot_normalization)
    diagnosis = classify_race(metrics)
    return {
        "race_id": str(race_id),
        "feature_columns": features,
        "race": asdict(diagnosis),
        "metrics": metrics,
        "horses": simulated,
    }


def print_report(result: dict[str, object], top_n: int = 18) -> None:
    race = result["race"]
    metrics = result["metrics"]
    horses = result["horses"]
    assert isinstance(race, dict)
    assert isinstance(metrics, dict)
    assert isinstance(horses, pd.DataFrame)
    print(f"race_id: {result['race_id']}")
    print(f"source_table: {result['table']}")
    print(f"race_type: {race['race_type']}")
    print(f"recommendation: {race['recommendation']}")
    print(
        "scores: "
        f"certainty={race['certainty']:.3f} "
        f"chaos={race['chaos']:.3f} "
        f"value={race['value']:.3f} "
        f"skip={race['skip']:.3f}"
    )
    print(
        "race_metrics: "
        f"top1={metrics['top1_win_dominance']:.3f} "
        f"top2={metrics['top2_win_dominance']:.3f} "
        f"top3_dom={metrics['top3_place_dominance']:.3f} "
        f"longshot_intrusion={metrics['longshot_intrusion_rate']:.3f} "
        f"pop_gap={metrics['model_popularity_gap']:.3f}"
    )
    print()
    cols = [
        "model_rank",
        "horse_id",
        "horse_name",
        "strength_score",
        "absolute_time_field_score",
        "combined_score",
        "model_score",
        "win_rate",
        "top3_rate",
        "top5_rate",
        "top10_rate",
        "expected_rank",
        "popularity_rank",
        "odds_numeric",
        "win_expected_value",
    ]
    display = horses[[c for c in cols if c in horses.columns]].head(top_n).copy()
    for col in ["model_score", "win_rate", "top3_rate", "top5_rate", "top10_rate", "expected_rank", "win_expected_value"]:
        if col in display.columns:
            display[col] = pd.to_numeric(display[col], errors="coerce").round(4)
    print(display.to_string(index=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Race diagnosis AI and finish-order simulator for SQLite.")
    parser.add_argument("--db", required=True, help="SQLite database path")
    parser.add_argument("--race-id", required=True)
    parser.add_argument("--table", default=None, help="Feature table/view name. Default: auto-detect")
    parser.add_argument("--features", default="", help="Comma-separated feature columns. Default: auto numeric columns")
    parser.add_argument("--simulations", type=int, default=10000)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--longshot-normalization",
        choices=["current_sum", "clipped_sum"],
        default="clipped_sum",
        help="Normalize the longshot intrusion input used by race_level_metrics.",
    )
    parser.add_argument("--top-n", type=int, default=18)
    parser.add_argument("--json", action="store_true", help="Print JSON instead of text table")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    features = [c.strip() for c in args.features.split(",") if c.strip()] or None
    result = diagnose_race(
        db_path=args.db,
        race_id=args.race_id,
        table=args.table,
        feature_cols=features,
        n_simulations=args.simulations,
        random_state=args.random_state,
        longshot_normalization=args.longshot_normalization,
    )
    if args.json:
        serializable = dict(result)
        horses = serializable.pop("horses")
        assert isinstance(horses, pd.DataFrame)
        serializable["horses"] = horses.to_dict(orient="records")
        print(json.dumps(serializable, ensure_ascii=False, indent=2, default=str))
    else:
        print_report(result, top_n=args.top_n)


if __name__ == "__main__":
    main()
