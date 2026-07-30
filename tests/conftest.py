# ruff: noqa: E402
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from keiba_ai.config import AppConfig
from keiba_ai.data.repository import DataRepository
from keiba_ai.data.snapshots import stable_hash
from keiba_ai.data.synthetic import generate_synthetic_dataset
from keiba_ai.evaluation.walk_forward import run_backtest
from keiba_ai.models.bundle import ModelRegistry, create_bundle_id, save_model_bundle
from keiba_ai.orchestration.pipeline import KeibaAIPipeline


def build_test_config(tmp_path: Path) -> AppConfig:
    return AppConfig.from_dict(
        {
            "project_name": "keiba-ai-test",
            "version": "0.1.0",
            "paths": {
                "data_dir": str(tmp_path / "data"),
                "artifact_dir": str(tmp_path / "artifacts"),
                "report_dir": str(tmp_path / "artifacts" / "reports"),
                "model_dir": str(tmp_path / "artifacts" / "models"),
                "bundle_dir": str(tmp_path / "artifacts" / "models" / "bundles"),
            },
            "simulation": {"n_simulations": 64, "random_seed": 7},
            "evaluation": {
                "folds": [
                    {"train_start_year": 2018, "train_end_year": 2020, "test_year": 2021},
                    {"train_start_year": 2018, "train_end_year": 2021, "test_year": 2022},
                ]
            },
        }
    )


def build_test_repository(tmp_path: Path) -> tuple[AppConfig, DataRepository]:
    config = build_test_config(tmp_path)
    dataset = generate_synthetic_dataset(start_year=2018, end_year=2022, races_per_year=6, horses_per_race=8, seed=11)
    dataset.write(config.paths.data_dir)
    return config, DataRepository.from_dir(str(config.paths.data_dir))


def build_trained_bundle(tmp_path: Path, as_of: pd.Timestamp | None = None) -> tuple[AppConfig, DataRepository, Path]:
    config, repository = build_test_repository(tmp_path)
    latest_race = repository.tables["races"].sort_values("post_time").iloc[-1]
    cutoff = (pd.Timestamp(latest_race["post_time"]) - pd.Timedelta(minutes=1)) if as_of is None else as_of
    training_tables = repository.tables_as_of(cutoff.to_pydatetime())
    scored, summary, integrator = run_backtest(config, repository, config.paths.artifact_dir / "backtests" / "latest")
    pipeline = KeibaAIPipeline(config, repository, integrator=integrator)
    pipeline.fit_experts(training_tables)
    races = training_tables["races"].sort_values("post_time")
    available_times = [
        pd.to_datetime(frame["available_at"], utc=True).max()
        for frame in training_tables.values()
        if "available_at" in frame.columns and not frame.empty
    ]
    bundle_path = save_model_bundle(
        root=config.paths.bundle_dir,
        config=config,
        bundle_id=create_bundle_id(),
        experts=pipeline.experts,
        integrator=integrator,
        feature_manifest=integrator.feature_manifest,
        training_metrics=summary,
        oof_identifier=str(config.paths.artifact_dir / "backtests" / "latest" / "oof_predictions.parquet"),
        training_start=races["race_date"].min().to_pydatetime(),
        training_end=races["race_date"].max().to_pydatetime(),
        training_data_max_available_at=max(available_times).to_pydatetime() if available_times else cutoff.to_pydatetime(),
        data_snapshot_hash=stable_hash({name: len(frame) for name, frame in training_tables.items()}),
    )
    return config, repository, bundle_path


@pytest.fixture
def keiba_repo(tmp_path: Path) -> tuple[AppConfig, DataRepository]:
    return build_test_repository(tmp_path)


@pytest.fixture
def trained_bundle(tmp_path: Path) -> tuple[AppConfig, DataRepository, Path]:
    return build_trained_bundle(tmp_path)


@pytest.fixture
def bundle_registry(trained_bundle: tuple[AppConfig, DataRepository, Path]) -> ModelRegistry:
    config, _repository, _bundle_path = trained_bundle
    return ModelRegistry(config.paths.bundle_dir)


def write_realdata_fixture(
    tmp_path: Path,
    *,
    japanese_columns: bool = False,
    drop_optional_tables: bool = False,
    drop_available_at_from: str | None = None,
    future_results: bool = False,
    future_odds: bool = False,
) -> tuple[AppConfig, Path]:
    config, _repository = build_test_repository(tmp_path)
    source_dir = config.paths.data_dir
    realdata_dir = tmp_path / "realdata"
    realdata_dir.mkdir(parents=True, exist_ok=True)
    for path in source_dir.glob("*"):
        if path.is_file():
            shutil.copyfile(path, realdata_dir / path.name)
    if drop_optional_tables:
        for table_name in ["sectionals", "track_observations", "training_logs", "paddock"]:
            for suffix in [".csv", ".parquet"]:
                target = realdata_dir / f"{table_name}{suffix}"
                if target.exists():
                    target.unlink()
    if japanese_columns:
        rename_map = {
            "races": {"race_id": "レースID", "race_name": "レース名", "race_date": "レース日", "post_time": "発走時刻", "course": "競馬場", "surface": "馬場", "distance_m": "距離", "race_class": "クラス", "field_size": "頭数"},
            "entries": {"race_id": "レースID", "horse_id": "馬ID", "gate": "枠", "horse_number": "馬番", "carried_weight": "斤量", "age": "年齢", "sex": "性別", "declared_running_style": "脚質"},
            "past_runs": {"race_id": "レースID", "horse_id": "馬ID", "finish_position": "着順", "final_odds": "単勝オッズ", "popularity_rank": "人気", "passing_positions": "通過順"},
            "odds_snapshots": {"race_id": "レースID", "horse_id": "馬ID", "odds": "オッズ", "observed_at": "観測時刻"},
            "race_results": {"race_id": "レースID", "horse_id": "馬ID", "finish_position": "着順"},
        }
        for table_name, columns in rename_map.items():
            csv_path = realdata_dir / f"{table_name}.csv"
            if csv_path.exists():
                frame = pd.read_csv(csv_path)
                frame = frame.rename(columns=columns)
                frame.to_csv(csv_path, index=False)
            parquet_path = realdata_dir / f"{table_name}.parquet"
            if parquet_path.exists():
                parquet_path.unlink()
    if drop_available_at_from is not None:
        csv_path = realdata_dir / f"{drop_available_at_from}.csv"
        frame = pd.read_csv(csv_path)
        if "available_at" in frame.columns:
            frame = frame.drop(columns=["available_at"])
        frame.to_csv(csv_path, index=False)
        parquet_path = realdata_dir / f"{drop_available_at_from}.parquet"
        if parquet_path.exists():
            parquet_path.unlink()
    if future_results:
        path = realdata_dir / "race_results.csv"
        frame = pd.read_csv(path)
        frame["available_at"] = pd.to_datetime(frame["available_at"], utc=True) + pd.Timedelta(days=400)
        frame.to_csv(path, index=False)
        parquet_path = realdata_dir / "race_results.parquet"
        if parquet_path.exists():
            parquet_path.unlink()
    if future_odds:
        path = realdata_dir / "odds_snapshots.csv"
        frame = pd.read_csv(path)
        frame["available_at"] = pd.to_datetime(frame["available_at"], utc=True) + pd.Timedelta(days=400)
        frame["observed_at"] = pd.to_datetime(frame["observed_at"], utc=True) + pd.Timedelta(days=400)
        frame.to_csv(path, index=False)
        parquet_path = realdata_dir / "odds_snapshots.parquet"
        if parquet_path.exists():
            parquet_path.unlink()
    return config, realdata_dir
