from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from keiba_ai.config import load_config
from keiba_ai.data.repository import DataRepository
from keiba_ai.intuition.situation_cases import load_observation_frame


def add_common_data_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config-path", default="configs/demo.yaml")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--artifact-root", default="artifacts/intuition")


def load_repository(config_path: str, data_dir: str | None) -> DataRepository:
    config = load_config(config_path)
    resolved = data_dir or str(config.paths.data_dir)
    return DataRepository.from_dir(resolved)


def load_baseline_frame(path: str | None) -> pd.DataFrame:
    if path is None:
        return pd.DataFrame()
    resolved = Path(path)
    if not resolved.exists():
        return pd.DataFrame()
    if resolved.suffix == ".parquet":
        frame = pd.read_parquet(resolved)
    else:
        frame = pd.read_csv(resolved, dtype={"race_id": str, "horse_id": str})
    if "race_id" in frame.columns:
        frame["race_id"] = frame["race_id"].astype(str)
    if "horse_id" in frame.columns:
        frame["horse_id"] = frame["horse_id"].astype(str)
    frame = normalize_baseline_frame(frame)
    return frame


def load_observations(path: str | None) -> pd.DataFrame:
    return load_observation_frame(path)


def normalize_baseline_frame(frame: pd.DataFrame) -> pd.DataFrame:
    normalized = frame.copy()
    rename_map: dict[str, str] = {}
    candidate_groups = {
        "no_market_rank": ["no_market_rank", "ranking_hgb_no_market_rank", "rank_no_market", "model_rank_no_market"],
        "market_rank": ["market_rank", "market_model_rank", "market_hotfixed_rank", "rank_market"],
        "win_score": ["win_score", "score", "model_score", "ranking_score"],
        "baseline_model_name": ["baseline_model_name", "model_name", "source_model"],
        "baseline_probability": ["baseline_probability", "probability", "model_probability", "win_probability"],
    }
    for canonical, aliases in candidate_groups.items():
        if canonical in normalized.columns:
            continue
        for alias in aliases:
            if alias in normalized.columns:
                rename_map[alias] = canonical
                break
    if rename_map:
        normalized = normalized.rename(columns=rename_map)
    for column in ["no_market_rank", "market_rank", "win_score", "baseline_probability"]:
        if column in normalized.columns:
            normalized[column] = pd.to_numeric(normalized[column], errors="coerce")
    return normalized
