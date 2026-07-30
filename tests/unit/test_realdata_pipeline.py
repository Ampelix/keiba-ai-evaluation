from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml
from typer.testing import CliRunner

from keiba_ai.cli import app
from keiba_ai.data.realdata import load_realdata_dataset, realdata_readiness
from keiba_ai.data.repository import DataRepository
from tests.conftest import build_test_config, write_realdata_fixture


def test_realdata_validate_required_tables(tmp_path: Path) -> None:
    config, realdata_dir = write_realdata_fixture(tmp_path)
    missing = realdata_dir / "races.csv"
    missing.unlink()
    parquet = realdata_dir / "races.parquet"
    if parquet.exists():
        parquet.unlink()
    _tables, report = load_realdata_dataset(realdata_dir, config)
    assert not report.passed
    assert any("missing required table: races" in error for error in report.errors)


def test_realdata_column_mapping(tmp_path: Path) -> None:
    config, realdata_dir = write_realdata_fixture(tmp_path, japanese_columns=True)
    tables, report = load_realdata_dataset(realdata_dir, config)
    assert report.passed, report.errors
    assert "race_id" in tables["races"].columns
    assert "horse_id" in tables["entries"].columns


def test_realdata_available_at_required(tmp_path: Path) -> None:
    config, realdata_dir = write_realdata_fixture(tmp_path, drop_available_at_from="horses")
    horses_path = realdata_dir / "horses.csv"
    horses = pd.read_csv(horses_path)
    horses["birth_date"] = pd.NA
    horses.to_csv(horses_path, index=False)
    tables, report = load_realdata_dataset(realdata_dir, config, strict=True)
    del tables
    assert not report.passed
    assert any("horses: available_at missing" in error for error in report.errors)


def test_realdata_future_results_rejected(tmp_path: Path) -> None:
    config, realdata_dir = write_realdata_fixture(tmp_path, future_results=True)
    tables, report = load_realdata_dataset(realdata_dir, config)
    assert report.passed, report.errors
    normalized_dir = tmp_path / "normalized"
    from keiba_ai.data.realdata import write_realdata_dataset

    write_realdata_dataset(tables, normalized_dir)
    repository = DataRepository.from_dir(str(normalized_dir))
    race = repository.tables["races"].sort_values("post_time").iloc[-1]
    as_of = (pd.Timestamp(race["post_time"]) - pd.Timedelta(minutes=1)).to_pydatetime()
    snapshot = repository.build_snapshot(str(race["race_id"]), as_of)
    assert snapshot.race_results == []


def test_realdata_future_odds_rejected(tmp_path: Path) -> None:
    config, realdata_dir = write_realdata_fixture(tmp_path, future_odds=True)
    tables, report = load_realdata_dataset(realdata_dir, config)
    assert report.passed, report.errors
    from keiba_ai.data.realdata import write_realdata_dataset

    normalized_dir = tmp_path / "normalized"
    write_realdata_dataset(tables, normalized_dir)
    repository = DataRepository.from_dir(str(normalized_dir))
    race = repository.tables["races"].sort_values("post_time").iloc[-1]
    as_of = (pd.Timestamp(race["post_time"]) - pd.Timedelta(minutes=1)).to_pydatetime()
    snapshot = repository.build_snapshot(str(race["race_id"]), as_of)
    assert snapshot.odds_snapshots == []


def test_realdata_optional_tables_warning(tmp_path: Path) -> None:
    config, realdata_dir = write_realdata_fixture(tmp_path, drop_optional_tables=True)
    tables, report = load_realdata_dataset(realdata_dir, config, allow_missing_optional_tables=True)
    assert report.passed, report.errors
    assert "sectionals" in report.missing_optional_tables
    readiness = realdata_readiness(tables, report)
    for key in ["required_tables_present", "available_at_coverage", "id_consistency", "leakage_risk", "readiness_level"]:
        assert key in readiness


def test_realdata_parquet_nullable_int_columns_are_preserved(tmp_path: Path) -> None:
    config, realdata_dir = write_realdata_fixture(tmp_path)
    tables, report = load_realdata_dataset(realdata_dir, config)
    assert report.passed, report.errors
    assert tables["past_runs"]["finish_position"].notna().any()
    assert tables["race_results"]["finish_position"].notna().any()


def test_realdata_backtest_dry_run(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "\n".join(
            [
                "project_name: test",
                "version: 0.1.0",
                "paths:",
                f"  data_dir: {tmp_path / 'data'}",
                f"  artifact_dir: {tmp_path / 'artifacts'}",
                f"  report_dir: {tmp_path / 'artifacts' / 'reports'}",
                f"  model_dir: {tmp_path / 'artifacts' / 'models'}",
                f"  bundle_dir: {tmp_path / 'artifacts' / 'models' / 'bundles'}",
                "evaluation:",
                "  folds:",
                "    - train_start_year: 2018",
                "      train_end_year: 2019",
                "      test_year: 2020",
            ]
        ),
        encoding="utf-8",
    )
    result = CliRunner().invoke(
        app,
        ["realdata-backtest", "--config-path", str(config_path), "--output-dir", str(tmp_path / "realdata_backtests"), "--demo-synthetic"],
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / "realdata_backtests" / "realdata_backtest_summary.md").exists()


def test_realdata_predict_requires_bundle(tmp_path: Path) -> None:
    _config, realdata_dir = write_realdata_fixture(tmp_path)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(build_test_config(tmp_path).model_dump(mode="json"), sort_keys=False), encoding="utf-8")
    race_id = str(pd.read_csv(realdata_dir / "races.csv").sort_values("post_time").iloc[-1]["race_id"])
    as_of = "2022-01-01T00:00:00Z"
    result = CliRunner().invoke(
        app,
        ["realdata-predict", "--data-dir", str(realdata_dir), "--race-id", race_id, "--as-of", as_of, "--config-path", str(config_path)],
    )
    assert result.exit_code != 0


def test_realdata_predict_uses_as_of_filter(trained_bundle: tuple, tmp_path: Path) -> None:
    config, _repository, bundle_path = trained_bundle
    _config2, realdata_dir = write_realdata_fixture(tmp_path, future_odds=True)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False), encoding="utf-8")
    race_id = str(pd.read_csv(realdata_dir / "races.csv").sort_values("post_time").iloc[-1]["race_id"])
    race_post = pd.to_datetime(pd.read_csv(realdata_dir / "races.csv").sort_values("post_time").iloc[-1]["post_time"], utc=True)
    as_of = (race_post - pd.Timedelta(minutes=1)).isoformat()
    result = CliRunner().invoke(
        app,
        [
            "realdata-predict",
            "--data-dir",
            str(realdata_dir),
            "--race-id",
            race_id,
            "--as-of",
            as_of,
            "--config-path",
            str(config_path),
            "--model-path",
            str(bundle_path),
            "--output-dir",
            str(tmp_path / "predictions"),
        ],
    )
    # direct repository check is the core behavioral assertion
    tables, report = load_realdata_dataset(realdata_dir, config)
    assert report.passed, report.errors
    from keiba_ai.data.realdata import write_realdata_dataset

    normalized_dir = tmp_path / "normalized"
    write_realdata_dataset(tables, normalized_dir)
    repository = DataRepository.from_dir(str(normalized_dir))
    snapshot = repository.build_snapshot(race_id, pd.Timestamp(as_of).to_pydatetime())
    assert snapshot.odds_snapshots == []
    assert result.exit_code == 0, result.output


def test_realdata_no_synthetic_fallback_without_flag(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["realdata-backtest", "--output-dir", str(tmp_path / "out")])
    assert result.exit_code != 0


def test_realdata_smoke_prefers_prediction_target_race(tmp_path: Path) -> None:
    config, realdata_dir = write_realdata_fixture(tmp_path)
    races_path = realdata_dir / "races.csv"
    races = pd.read_csv(races_path)
    races["is_prediction_target"] = False
    target_race_id = str(races.iloc[-1]["race_id"])
    races.loc[races.index[-1], "is_prediction_target"] = True
    races.to_csv(races_path, index=False)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False), encoding="utf-8")
    result = CliRunner().invoke(
        app,
        ["realdata-smoke", "--data-dir", str(realdata_dir), "--config-path", str(config_path)],
    )
    assert result.exit_code == 0, result.output
    assert target_race_id in result.output
