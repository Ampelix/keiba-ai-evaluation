from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sqlalchemy import create_engine

from keiba_ai.config import AppConfig, load_config
from keiba_ai.evaluation.metrics import (
    racewise_brier,
    top1_accuracy,
    top3_recall,
    winner_log_loss_mean,
)

DEFAULT_BACKTEST_ROOT = Path("artifacts/keiba_ai_realdata_full_all_races/backtests/latest")
DEFAULT_REVIEW_ROOT = Path("artifacts/review_ai_v1")
REVIEW_RANDOM_SEED = 42


def artifact_version(root: str | Path | None = None) -> str:
    target = Path(root) if root is not None else DEFAULT_REVIEW_ROOT
    match = re.search(r"(v\d+)", target.name)
    return match.group(1) if match else "v1"


def versioned_stem(root: str | Path | None, stem: str) -> str:
    version = artifact_version(root)
    if re.search(r"_v\d+$", stem):
        return re.sub(r"_v\d+$", f"_{version}", stem)
    return f"{stem}_{version}"


def artifact_frame_paths(root: str | Path, stem: str) -> tuple[Path, Path]:
    base = review_root(root)
    return base / f"{stem}.parquet", base / f"{stem}.csv"


def save_artifact_frame(frame: pd.DataFrame, root: str | Path, stem: str) -> None:
    parquet_path, csv_path = artifact_frame_paths(root, stem)
    tmp_parquet = parquet_path.with_suffix(".parquet.tmp")
    tmp_csv = csv_path.with_suffix(".csv.tmp")
    frame.to_parquet(tmp_parquet, index=False)
    frame.to_csv(tmp_csv, index=False)
    tmp_parquet.replace(parquet_path)
    tmp_csv.replace(csv_path)
    alias_stem = versioned_stem(root, stem)
    if alias_stem != stem:
        alias_parquet, alias_csv = artifact_frame_paths(root, alias_stem)
        frame.to_parquet(alias_parquet, index=False)
        frame.to_csv(alias_csv, index=False)


def load_artifact_frame(root: str | Path, stem: str, *, low_memory: bool = False) -> pd.DataFrame:
    parquet_path, csv_path = artifact_frame_paths(root, stem)
    if parquet_path.exists():
        return pd.read_parquet(parquet_path)
    alias_stem = versioned_stem(root, stem)
    alias_parquet, alias_csv = artifact_frame_paths(root, alias_stem)
    if alias_parquet.exists():
        return pd.read_parquet(alias_parquet)
    if alias_csv.exists():
        return pd.read_csv(alias_csv, low_memory=low_memory)
    return pd.read_csv(csv_path, low_memory=low_memory)


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - np.max(values)
    exp = np.exp(shifted)
    denom = exp.sum()
    if denom <= 0:
        return np.full_like(values, 1.0 / max(len(values), 1), dtype=float)
    return exp / denom


def _numeric_matrix(frame: pd.DataFrame, feature_names: list[str]) -> np.ndarray:
    if not feature_names:
        return np.zeros((len(frame), 0), dtype=float)
    return frame.reindex(columns=feature_names).apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)


def _fit_race_softmax(frame: pd.DataFrame, feature_names: list[str], l2: float = 0.1) -> tuple[np.ndarray, float]:
    groups = [list(indexes) for _, indexes in frame.groupby("race_id").groups.items()]
    x = _numeric_matrix(frame, feature_names)
    y = pd.to_numeric(frame["is_winner"], errors="coerce").fillna(0.0).to_numpy(dtype=float)

    def objective(params: np.ndarray) -> float:
        coef = params[:-1]
        intercept = params[-1]
        logits = x @ coef + intercept
        loss = 0.0
        for idxs in groups:
            probs = _softmax(logits[idxs])
            loss -= float(np.sum(y[idxs] * np.log(np.clip(probs, 1e-8, 1.0))))
        penalty = l2 * float(np.sum(coef**2))
        return loss / max(len(groups), 1) + penalty

    initial = np.zeros(len(feature_names) + 1, dtype=float)
    result = minimize(objective, initial, method="L-BFGS-B")
    params = result.x if result.success else initial
    return params[:-1], float(params[-1])


def load_app_config(config_path: str | Path) -> AppConfig:
    return load_config(config_path)


def review_root(root: str | Path | None = None) -> Path:
    target = Path(root) if root is not None else DEFAULT_REVIEW_ROOT
    target.mkdir(parents=True, exist_ok=True)
    return target


def backtest_root(root: str | Path | None = None) -> Path:
    return Path(root) if root is not None else DEFAULT_BACKTEST_ROOT


def load_oof_predictions(base: str | Path | None = None) -> pd.DataFrame:
    root = backtest_root(base)
    parquet_path = root / "oof_predictions.parquet"
    csv_path = root / "oof_predictions.csv"
    if parquet_path.exists():
        return pd.read_parquet(parquet_path)
    return pd.read_csv(csv_path)


def load_json(path: str | Path) -> object:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dump_json(path: str | Path, payload: object) -> None:
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def distance_band(distance: object) -> str:
    numeric = pd.to_numeric(pd.Series([distance]), errors="coerce").iloc[0]
    if pd.isna(numeric):
        return "missing"
    value = int(numeric)
    if value <= 1400:
        return "short"
    if value <= 1800:
        return "mile"
    if value <= 2200:
        return "intermediate"
    if value <= 2600:
        return "long"
    return "marathon"


def field_size_band(field_size: object) -> str:
    numeric = pd.to_numeric(pd.Series([field_size]), errors="coerce").iloc[0]
    if pd.isna(numeric):
        return "missing"
    if numeric <= 10:
        return "small"
    if numeric <= 14:
        return "medium"
    return "large"


def popularity_band(popularity: object) -> str:
    numeric = pd.to_numeric(pd.Series([popularity]), errors="coerce").iloc[0]
    if pd.isna(numeric):
        return "missing"
    rank = int(numeric)
    if rank <= 3:
        return "favorite"
    if rank <= 6:
        return "mid"
    if rank <= 9:
        return "longshot_7_9"
    return "longshot_10plus"


def rank_within_race(frame: pd.DataFrame, probability_column: str, rank_column: str) -> pd.DataFrame:
    ranked = frame.copy()
    ranked[rank_column] = (
        ranked.groupby("race_id")[probability_column]
        .rank(method="first", ascending=False)
        .astype("Int64")
    )
    return ranked


def safe_prob_to_odds(probability: pd.Series) -> pd.Series:
    clipped = probability.clip(lower=1e-6)
    return (1.0 / clipped).replace([np.inf, -np.inf], np.nan)


def maybe_create_engine() -> object | None:
    env_path = Path(".env")
    database_url: str | None = None
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("DATABASE_URL="):
                database_url = line.split("=", 1)[1].strip().strip('"').strip("'")
                break
    if database_url is None:
        database_url = "postgresql+psycopg2://keiba:keiba_password@localhost:5432/keiba"
    try:
        return create_engine(database_url)
    except Exception:  # noqa: BLE001
        return None


def summary_metrics(frame: pd.DataFrame, probability_column: str, rank_column: str) -> dict[str, float]:
    metrics_frame = frame[["race_id", "is_winner", probability_column, rank_column]].copy()
    metrics_frame = metrics_frame.rename(columns={probability_column: "probability", rank_column: "rank"})
    return {
        "winner_log_loss_mean": float(winner_log_loss_mean(metrics_frame)),
        "racewise_brier": float(racewise_brier(metrics_frame)),
        "top1_accuracy": float(top1_accuracy(metrics_frame)),
        "top3_recall": float(top3_recall(metrics_frame)),
        "top5_recall": float((metrics_frame.loc[metrics_frame["is_winner"].eq(1), "rank"] <= 5).mean()),
        "MRR": float((1.0 / metrics_frame.loc[metrics_frame["is_winner"].eq(1), "rank"].clip(lower=1)).mean()),
        "winner_rank_mean": float(metrics_frame.loc[metrics_frame["is_winner"].eq(1), "rank"].mean()),
    }


def fit_augmented_no_market(frame: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    coefficients, intercept = _fit_race_softmax(frame, feature_columns)
    logits = _numeric_matrix(frame, feature_columns) @ coefficients + intercept
    out = frame.copy()
    probabilities = pd.Series(index=out.index, dtype=float)
    for _, idx in out.groupby("race_id").groups.items():
        probabilities.loc[idx] = _softmax(logits[list(idx)])
    out["review_augmented_probability"] = probabilities
    out["review_augmented_rank"] = (
        out.groupby("race_id")["review_augmented_probability"]
        .rank(method="first", ascending=False)
        .astype("Int64")
    )
    out["review_augmented_logit"] = logits
    return out
