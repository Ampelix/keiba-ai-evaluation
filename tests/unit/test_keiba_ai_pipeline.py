from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from typer.testing import CliRunner

from keiba_ai.api import routes
from keiba_ai.cli import app
from keiba_ai.config import AppConfig
from keiba_ai.data.repository import DataRepository
from keiba_ai.data.synthetic import generate_synthetic_dataset
from keiba_ai.ensemble.integrator import Integrator, blend_active_probabilities, build_feature_manifest, flatten_expert_outputs
from keiba_ai.evaluation.metrics import top1_accuracy, top3_recall
from keiba_ai.evaluation.reports import write_ablation_artifacts
from keiba_ai.evaluation.scenario_evaluation import generate_scenario_evaluation
from keiba_ai.evaluation.strict_audits import (
    generate_active_market_identity_audit,
    generate_no_market_asof_leakage_audit,
    normalize_stage_timing_history,
)
from keiba_ai.evaluation.walk_forward import build_oof_predictions, run_backtest
from keiba_ai.orchestration.pipeline import KeibaAIPipeline
from keiba_ai.schemas.feature import FeatureDomain, FeatureManifestEntry


def _config(tmp_path: Path) -> AppConfig:
    return AppConfig.from_dict(
        {
            "paths": {
                "data_dir": str(tmp_path / "data"),
                "artifact_dir": str(tmp_path / "artifacts"),
                "report_dir": str(tmp_path / "artifacts" / "reports"),
                "model_dir": str(tmp_path / "artifacts" / "models"),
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


def _repository(tmp_path: Path) -> tuple[AppConfig, DataRepository]:
    config = _config(tmp_path)
    dataset = generate_synthetic_dataset(start_year=2018, end_year=2022, races_per_year=6, horses_per_race=8, seed=11)
    dataset.write(config.paths.data_dir)
    return config, DataRepository.from_dir(str(config.paths.data_dir))


def test_available_at_filter_excludes_future_odds(tmp_path: Path) -> None:
    config, repository = _repository(tmp_path)
    race = repository.tables["races"].sort_values("post_time").iloc[-1]
    as_of = pd.Timestamp(race["post_time"]) - pd.Timedelta(minutes=1)
    snapshot = repository.build_snapshot(str(race["race_id"]), as_of.to_pydatetime())
    assert all(pd.Timestamp(item.available_at) <= as_of for item in snapshot.odds_snapshots)


def test_similar_races_exclude_self_and_future(tmp_path: Path) -> None:
    config, repository = _repository(tmp_path)
    race = repository.tables["races"].sort_values("post_time").iloc[-1]
    pipeline = KeibaAIPipeline(config, repository)
    pipeline.fit_experts(repository.tables)
    bundle = pipeline.predict(str(race["race_id"]), (pd.Timestamp(race["post_time"]) - pd.Timedelta(minutes=1)).to_pydatetime())
    assert all(item.race_id != str(race["race_id"]) for item in bundle.similar_races)
    assert all(pd.Timestamp(repository.tables["races"].set_index("race_id").loc[item.race_id, "post_time"]) < pd.Timestamp(bundle.as_of) for item in bundle.similar_races)


def test_probabilities_are_normalized_and_non_negative(tmp_path: Path) -> None:
    config, repository = _repository(tmp_path)
    race = repository.tables["races"].sort_values("post_time").iloc[-1]
    pipeline = KeibaAIPipeline(config, repository)
    pipeline.fit_experts(repository.tables)
    bundle = pipeline.predict(str(race["race_id"]), (pd.Timestamp(race["post_time"]) - pd.Timedelta(minutes=1)).to_pydatetime())
    total = sum(item.probability for item in bundle.final_win_probabilities)
    assert abs(total - 1.0) < 1e-6
    assert all(item.probability >= 0.0 for item in bundle.final_win_probabilities)
    assert abs(sum(item.probability for item in bundle.pace_scenarios) - 1.0) < 1e-6


def test_runtime_active_probability_uses_post_family_mixture_variants(tmp_path: Path) -> None:
    config, repository = _repository(tmp_path)
    race = repository.tables["races"].sort_values("post_time").iloc[-1]
    pipeline = KeibaAIPipeline(config, repository)
    pipeline.fit_experts(repository.tables)
    as_of = (pd.Timestamp(race["post_time"]) - pd.Timedelta(minutes=1)).to_pydatetime()
    bundle = pipeline.predict(str(race["race_id"]), as_of, persist=False)
    frame = pd.DataFrame(
        {
            "race_id": str(race["race_id"]),
            "horse_id": [item.horse_id for item in bundle.final_win_probabilities],
            "probability_pure_market": [item.probability_pure_market for item in bundle.final_win_probabilities],
            "probability_market_integrated": [item.probability_market_integrated for item in bundle.final_win_probabilities],
            "probability_no_market": [item.probability_no_market for item in bundle.final_win_probabilities],
        }
    )
    inputs = bundle.metadata["integrator_inputs_by_horse"]
    required_columns = [
        key
        for key in next(iter(inputs.values())).keys()
        if key.endswith("_available")
        or key.endswith("_uncertainty")
        or key in {
            "hidden_upside_score",
            "robust_win_path_score",
            "scenario_dependence",
            "intent_proxy_score",
            "hidden_risk_score",
            "ability_uncertainty",
            "missing_info_score",
        }
    ]
    for column in required_columns:
        frame[column] = frame["horse_id"].map({horse_id: values.get(column) for horse_id, values in inputs.items()})
    expected, _weights = blend_active_probabilities(
        frame,
        market_integrated_column="probability_market_integrated",
        no_market_column="probability_no_market",
        pure_market_column="probability_pure_market",
    )
    observed = pd.Series([item.probability_active for item in bundle.final_win_probabilities], index=frame.index, dtype=float)
    assert (expected - observed).abs().max() <= 1e-12


def test_same_seed_is_reproducible(tmp_path: Path) -> None:
    config, repository = _repository(tmp_path)
    race = repository.tables["races"].sort_values("post_time").iloc[-1]
    pipeline = KeibaAIPipeline(config, repository)
    pipeline.fit_experts(repository.tables)
    as_of = (pd.Timestamp(race["post_time"]) - pd.Timedelta(minutes=1)).to_pydatetime()
    bundle_a = pipeline.predict(str(race["race_id"]), as_of)
    bundle_b = pipeline.predict(str(race["race_id"]), as_of)
    probs_a = [item.probability for item in bundle_a.final_win_probabilities]
    probs_b = [item.probability for item in bundle_b.final_win_probabilities]
    assert probs_a == probs_b


def test_market_features_are_isolated_from_no_market_integrator(tmp_path: Path) -> None:
    config, repository = _repository(tmp_path)
    oof = build_oof_predictions(config, repository)
    pipeline = KeibaAIPipeline(config, repository)
    pipeline.fit_experts(repository.tables)
    sample_race = repository.tables["races"].sort_values("post_time").iloc[-1]
    sample_bundle = pipeline.predict(
        str(sample_race["race_id"]),
        (pd.Timestamp(sample_race["post_time"]) - pd.Timedelta(minutes=1)).to_pydatetime(),
        persist=False,
    )
    integrator = Integrator().fit(oof, feature_manifest=build_feature_manifest(sample_bundle.expert_outputs))
    manifest_by_name = {item.feature_name: item.domain for item in integrator.feature_manifest}
    assert all(manifest_by_name[name].value != "market" for name in integrator.feature_names_no_market)
    assert any(manifest_by_name[name].value == "market" for name in integrator.feature_names_with_market)


def test_non_predictive_experts_are_excluded_from_integrator_features(tmp_path: Path) -> None:
    config, repository = _repository(tmp_path)
    race = repository.tables["races"].sort_values("post_time").iloc[-1]
    pipeline = KeibaAIPipeline(config, repository)
    pipeline.fit_experts(repository.tables)
    bundle = pipeline.predict(
        str(race["race_id"]),
        (pd.Timestamp(race["post_time"]) - pd.Timedelta(minutes=1)).to_pydatetime(),
        persist=False,
    )
    frame = flatten_expert_outputs(
        str(race["race_id"]),
        [item.horse_id for item in bundle.final_win_probabilities],
        bundle.expert_outputs,
    )
    manifest = build_feature_manifest(bundle.expert_outputs)
    feature_names = {item.feature_name for item in manifest}
    assert "expert_data_audit" not in frame.columns
    assert "expert_data_audit_available" not in frame.columns
    assert "expert_data_audit" not in feature_names


def test_constant_score_expert_is_marked_unavailable_per_race(tmp_path: Path) -> None:
    config, repository = _repository(tmp_path)
    race = repository.tables["races"].sort_values("post_time").iloc[-1]
    pipeline = KeibaAIPipeline(config, repository)
    pipeline.fit_experts(repository.tables)
    bundle = pipeline.predict(
        str(race["race_id"]),
        (pd.Timestamp(race["post_time"]) - pd.Timedelta(minutes=1)).to_pydatetime(),
        persist=False,
    )
    frame = flatten_expert_outputs(
        str(race["race_id"]),
        [item.horse_id for item in bundle.final_win_probabilities],
        bundle.expert_outputs,
    )
    if "expert_track_bias" in frame.columns:
        track_bias = pd.to_numeric(frame["expert_track_bias"], errors="coerce")
        if track_bias.dropna().empty:
            assert frame["expert_track_bias_available"].eq(0).all()


def test_critic_and_explainer_do_not_modify_probabilities(tmp_path: Path) -> None:
    config, repository = _repository(tmp_path)
    race = repository.tables["races"].sort_values("post_time").iloc[-1]
    pipeline = KeibaAIPipeline(config, repository)
    pipeline.fit_experts(repository.tables)
    bundle = pipeline.predict(str(race["race_id"]), (pd.Timestamp(race["post_time"]) - pd.Timedelta(minutes=1)).to_pydatetime())
    probs_before = [item.probability for item in bundle.final_win_probabilities]
    _ = bundle.explanation
    _ = bundle.critic_findings
    probs_after = [item.probability for item in bundle.final_win_probabilities]
    assert probs_before == probs_after


def test_oof_mode_predict_skips_heavy_bundle_enrichment(tmp_path: Path) -> None:
    config, repository = _repository(tmp_path)
    race = repository.tables["races"].sort_values("post_time").iloc[-1]
    pipeline = KeibaAIPipeline(config, repository)
    pipeline.fit_experts(repository.tables)
    bundle = pipeline.predict(
        str(race["race_id"]),
        (pd.Timestamp(race["post_time"]) - pd.Timedelta(minutes=1)).to_pydatetime(),
        persist=False,
        oof_mode=True,
    )
    assert bundle.critic_findings == []
    assert bundle.explanation == ""
    assert bundle.run_log_path is None
    assert bundle.metadata == {}
    assert bundle.consistency_checks["active_probability_variant"] in {"market_calibrated", "no_market_calibrated", "blended_active"}


def test_ranking_metrics_handle_non_unique_index() -> None:
    frame = pd.DataFrame(
        {
            "race_id": ["r1", "r1", "r1", "r2", "r2", "r2"],
            "probability": [0.2, 0.7, 0.1, 0.3, 0.4, 0.3],
            "is_winner": [0, 1, 0, 0, 1, 0],
        },
        index=[10, 10, 11, 20, 20, 21],
    )
    assert top1_accuracy(frame) == 1.0
    assert top3_recall(frame) == 1.0


def test_integrator_save_load_is_stable(tmp_path: Path) -> None:
    config, repository = _repository(tmp_path)
    scored, _, integrator = run_backtest(config, repository, tmp_path / "bt")
    path = tmp_path / "bt" / "integrator.joblib"
    reloaded = Integrator.load(path)
    original = integrator.predict_frame(scored.copy())["probability_market"].tolist()
    restored = reloaded.predict_frame(scored.copy())["probability_market"].tolist()
    assert original == restored


def test_run_backtest_resumes_from_scored_checkpoint(tmp_path: Path, monkeypatch) -> None:
    config, repository = _repository(tmp_path)
    backtest_dir = tmp_path / "bt"
    scored, summary, integrator = run_backtest(config, repository, backtest_dir)

    for path in [
        backtest_dir / "oof_predictions.parquet",
        backtest_dir / "oof_predictions.csv",
        backtest_dir / "backtest_summary.md",
        backtest_dir / "evaluation_dashboard.html",
        backtest_dir / "evaluation_dashboard.json",
    ]:
        if path.exists():
            path.unlink()

    def _unexpected_build(*args: object, **kwargs: object) -> object:
        raise AssertionError("build_oof_predictions should not run when scored checkpoint exists")

    monkeypatch.setattr("keiba_ai.evaluation.walk_forward.build_oof_predictions", _unexpected_build)

    resumed_scored, resumed_summary, resumed_integrator = run_backtest(config, repository, backtest_dir)

    assert resumed_summary == summary
    assert resumed_scored["probability_market"].tolist() == scored["probability_market"].tolist()
    assert resumed_integrator.predict_frame(scored.copy())["probability_market"].tolist() == integrator.predict_frame(scored.copy())["probability_market"].tolist()
    assert (backtest_dir / "evaluation_dashboard.html").exists()


def test_run_backtest_resumes_from_oof_checkpoint(tmp_path: Path, monkeypatch) -> None:
    config, repository = _repository(tmp_path)
    backtest_dir = tmp_path / "bt"
    _scored, _summary, _integrator = run_backtest(config, repository, backtest_dir)

    for path in [
        backtest_dir / "scored_checkpoint.parquet",
        backtest_dir / "integrator.joblib",
        backtest_dir / "backtest_summary.json",
        backtest_dir / "feature_manifest.json",
        backtest_dir / "oof_predictions.parquet",
        backtest_dir / "oof_predictions.csv",
        backtest_dir / "backtest_summary.md",
        backtest_dir / "evaluation_dashboard.html",
        backtest_dir / "evaluation_dashboard.json",
    ]:
        if path.exists():
            path.unlink()

    def _unexpected_build(*args: object, **kwargs: object) -> object:
        raise AssertionError("build_oof_predictions should not run when OOF checkpoint exists")

    monkeypatch.setattr("keiba_ai.evaluation.walk_forward.build_oof_predictions", _unexpected_build)

    resumed_scored, resumed_summary, _ = run_backtest(config, repository, backtest_dir)

    assert not resumed_scored.empty
    assert resumed_summary["n_races"] > 0


def test_ablation_removes_derived_family_features(tmp_path: Path) -> None:
    scored = pd.DataFrame(
        {
            "race_id": ["R1", "R1", "R2", "R2"],
            "horse_id": ["H1", "H2", "H3", "H4"],
            "is_winner": [1, 0, 0, 1],
            "probability": [0.7, 0.3, 0.2, 0.8],
            "expert_ability": [0.9, 0.1, 0.2, 0.8],
            "ability_class_adjusted_finish_index": [0.8, 0.2, 0.1, 0.9],
            "expert_market": [0.7, 0.3, 0.3, 0.7],
        }
    )
    manifest = [
        FeatureManifestEntry(
            feature_name="expert_ability",
            domain=FeatureDomain.FUNDAMENTAL,
            source_table="past_runs",
            source_columns=["finish_position"],
            available_at_rule="available_at <= as_of",
            description="",
        ),
        FeatureManifestEntry(
            feature_name="ability_class_adjusted_finish_index",
            domain=FeatureDomain.FUNDAMENTAL,
            source_table="past_runs",
            source_columns=["finish_position"],
            available_at_rule="available_at <= as_of",
            description="",
        ),
        FeatureManifestEntry(
            feature_name="expert_market",
            domain=FeatureDomain.MARKET,
            source_table="odds_snapshots",
            source_columns=["odds"],
            available_at_rule="available_at <= as_of",
            description="",
        ),
    ]
    rows = write_ablation_artifacts(scored, tmp_path / "ablation", feature_manifest=manifest)
    ability_row = next(row for row in rows if row["ablation_name"] == "ability")
    assert "expert_ability" in str(ability_row["removed_features"])
    assert "ability_class_adjusted_finish_index" in str(ability_row["removed_features"])
    assert ability_row["removed_feature_count"] == 2


def test_scenario_evaluation_marks_dummy_without_true_labels(tmp_path: Path) -> None:
    scored = pd.DataFrame(
        {
            "race_id": ["R1", "R1", "R2", "R2"],
            "horse_id": ["H1", "H2", "H3", "H4"],
            "is_winner": [1, 0, 0, 1],
            "probability": [0.6, 0.4, 0.6, 0.4],
            "scenario_prob__a": [0.5, 0.5, 0.5, 0.5],
            "scenario_prob__b": [0.5, 0.5, 0.5, 0.5],
            "scenario_conditional__a": [0.6, 0.4, 0.6, 0.4],
            "scenario_conditional__b": [0.6, 0.4, 0.6, 0.4],
        }
    )
    rows = generate_scenario_evaluation(scored, tmp_path / "scenario")
    assert all(row["scenario_top_choice_hit_rate"] is None for row in rows)
    assert all(row["evaluation_status"] == "fail_dummy_evaluation" for row in rows)
    assert all(row["dummy_evaluation"] is True for row in rows)


def test_active_market_identity_audit_flags_alias(tmp_path: Path) -> None:
    scored = pd.DataFrame(
        {
            "race_id": ["R1", "R1"],
            "horse_id": ["H1", "H2"],
            "is_winner": [1, 0],
            "probability": [0.7, 0.3],
            "probability_active": [0.7, 0.3],
            "probability_pure_market": [0.7, 0.3],
            "probability_market_integrated": [0.62, 0.38],
            "probability_market": [0.62, 0.38],
            "probability_no_market": [0.55, 0.45],
            "expert_market": [0.7, 0.3],
            "expert_ability": [0.8, 0.2],
        }
    )
    integrator = Integrator().fit(
        scored[["race_id", "horse_id", "is_winner", "expert_market", "expert_ability"]].copy(),
        [
            FeatureManifestEntry(
                feature_name="expert_market",
                domain=FeatureDomain.MARKET,
                source_table="odds_snapshots",
                source_columns=["odds"],
                available_at_rule="available_at <= as_of",
                description="",
            ),
            FeatureManifestEntry(
                feature_name="expert_ability",
                domain=FeatureDomain.FUNDAMENTAL,
                source_table="past_runs",
                source_columns=["finish_position"],
                available_at_rule="available_at <= as_of",
                description="",
            ),
        ],
    )
    rows = generate_active_market_identity_audit(scored, tmp_path / "audit", integrator)
    assert rows[0]["status"] == "hard_fail_identity"


def test_no_market_asof_leakage_audit_reports_nonzero_safe_join(tmp_path: Path) -> None:
    _config, repository = _repository(tmp_path)
    manifest = [
        FeatureManifestEntry(
            feature_name="expert_ability",
            domain=FeatureDomain.FUNDAMENTAL,
            source_table="past_runs",
            source_columns=["finish_position"],
            available_at_rule="available_at <= as_of",
            description="",
        )
    ]

    class _DummyIntegrator:
        feature_names_no_market = ["expert_ability"]

    rows = generate_no_market_asof_leakage_audit(tmp_path / "audit", manifest, _DummyIntegrator(), tables=repository.tables)
    row = next(item for item in rows if item["feature_name"] == "__row_level_past_runs_join__")
    assert row["raw_joined_row_count"] > 0
    assert row["safe_joined_row_count"] > 0
    assert row["safe_source_race_date_ge_target_race_date_count"] == 0
    assert row["safe_available_at_gt_as_of_count"] == 0
    assert row["same_target_race_join_count"] == 0
    assert row["target_result_leak_count"] == 0


def test_run_backtest_writes_probability_active_column(tmp_path: Path) -> None:
    config, repository = _repository(tmp_path)
    scored, _summary, _integrator = run_backtest(config, repository, tmp_path / "bt")
    assert "probability_active" in scored.columns
    assert scored["probability"].equals(scored["probability_active"])
    assert "probability_pure_market" in scored.columns
    assert (pd.to_numeric(scored["probability_active"], errors="coerce").fillna(0.0) - pd.to_numeric(scored["probability_pure_market"], errors="coerce").fillna(0.0)).abs().max() > 0.0


def test_normalize_stage_timing_history_aligns_elapsed(tmp_path: Path) -> None:
    path = tmp_path / "backtest_stage_timings.json"
    path.write_text(
        json.dumps(
            [
                {
                    "stage_name": "x",
                    "started_at": "2026-06-27T15:08:58.354926+00:00",
                    "finished_at": "2026-06-27T15:08:58.354939+00:00",
                    "elapsed_sec": 31.724591,
                    "status": "passed",
                }
            ]
        ),
        encoding="utf-8",
    )
    normalize_stage_timing_history(tmp_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    started = pd.Timestamp(payload[0]["started_at"])
    finished = pd.Timestamp(payload[0]["finished_at"])
    assert abs((finished - started).total_seconds() - payload[0]["elapsed_sec"]) < 1e-6


def test_build_oof_predictions_writes_fold_checkpoints_and_feature_manifest(tmp_path: Path) -> None:
    config, repository = _repository(tmp_path)
    output_root = tmp_path / "bt"
    oof = build_oof_predictions(config, repository, progress_output_root=output_root)
    assert not oof.empty
    assert (output_root / "feature_manifest.json").exists()
    assert (output_root / "oof_checkpoints" / "oof_fold_01.parquet").exists()
    assert (output_root / "oof_checkpoints" / "oof_fold_02.parquet").exists()


def test_write_ablation_artifacts_resumes_from_partial_results(tmp_path: Path, monkeypatch) -> None:
    config, repository = _repository(tmp_path)
    backtest_dir = tmp_path / "bt"
    scored, _summary, _integrator = run_backtest(config, repository, backtest_dir)
    pipeline = KeibaAIPipeline(config, repository)
    pipeline.fit_experts(repository.tables)
    sample_race = repository.tables["races"].sort_values("post_time").iloc[-1]
    feature_manifest = build_feature_manifest(
        pipeline.predict(
            str(sample_race["race_id"]),
            (pd.Timestamp(sample_race["post_time"]) - pd.Timedelta(minutes=1)).to_pydatetime(),
            persist=False,
            oof_mode=True,
        ).expert_outputs
    )
    partial_rows = [
        {
            "ablation_name": "ability",
            "removed_features": "expert_ability",
            "n_races": int(scored["race_id"].nunique()),
            "log_loss_mean": 0.0,
            "brier": 0.0,
            "top1_accuracy": 0.0,
            "top3_recall": 0.0,
            "ece": 0.0,
            "probability_sum_error": 0.0,
            "delta_vs_full_log_loss": 0.0,
            "delta_vs_full_brier": 0.0,
            "warning_if_unstable": "",
        }
    ]
    (backtest_dir / "ablation_results.partial.json").write_text(json.dumps(partial_rows), encoding="utf-8")
    (backtest_dir / "ablation_results.partial.csv").write_text("placeholder\n", encoding="utf-8")

    fit_calls: list[int] = []
    original_fit = Integrator.fit

    def _counting_fit(self: Integrator, training_frame: pd.DataFrame, feature_manifest_arg: list[object]) -> Integrator:
        fit_calls.append(len(feature_manifest_arg))
        return original_fit(self, training_frame, feature_manifest_arg)

    monkeypatch.setattr(Integrator, "fit", _counting_fit)

    rows = write_ablation_artifacts(scored, backtest_dir, feature_manifest=feature_manifest)

    assert rows[0]["ablation_name"] == "ability"
    assert "form_and_trip" in {str(row["ablation_name"]) for row in rows}
    assert len(fit_calls) == 8
    assert not (backtest_dir / "ablation_results.partial.json").exists()


def test_write_ablation_artifacts_handles_non_unique_index(tmp_path: Path) -> None:
    config, repository = _repository(tmp_path)
    backtest_dir = tmp_path / "bt"
    scored, _summary, _integrator = run_backtest(config, repository, backtest_dir)
    pipeline = KeibaAIPipeline(config, repository)
    pipeline.fit_experts(repository.tables)
    sample_race = repository.tables["races"].sort_values("post_time").iloc[-1]
    feature_manifest = build_feature_manifest(
        pipeline.predict(
            str(sample_race["race_id"]),
            (pd.Timestamp(sample_race["post_time"]) - pd.Timedelta(minutes=1)).to_pydatetime(),
            persist=False,
            oof_mode=True,
        ).expert_outputs
    )
    scored.index = [index // 2 for index in range(len(scored))]
    rows = write_ablation_artifacts(scored, backtest_dir, feature_manifest=feature_manifest)
    names = {str(row["ablation_name"]) for row in rows}
    assert "calibration" in names
    assert "simulation" in names


def test_write_ablation_artifacts_supports_parallel_workers(tmp_path: Path) -> None:
    config, repository = _repository(tmp_path)
    backtest_dir = tmp_path / "bt"
    scored, _summary, _integrator = run_backtest(config, repository, backtest_dir)
    pipeline = KeibaAIPipeline(config, repository)
    pipeline.fit_experts(repository.tables)
    sample_race = repository.tables["races"].sort_values("post_time").iloc[-1]
    feature_manifest = build_feature_manifest(
        pipeline.predict(
            str(sample_race["race_id"]),
            (pd.Timestamp(sample_race["post_time"]) - pd.Timedelta(minutes=1)).to_pydatetime(),
            persist=False,
            oof_mode=True,
        ).expert_outputs
    )
    rows = write_ablation_artifacts(scored, backtest_dir, feature_manifest=feature_manifest, parallelism=2)
    names = {str(row["ablation_name"]) for row in rows}
    assert "ability" in names
    assert "calibration" in names


def test_api_healthcheck_succeeds() -> None:
    config = AppConfig()
    response = routes.health(config)
    assert response["status"] == "ok"


def test_demo_command_generates_html_and_json(tmp_path: Path, monkeypatch) -> None:
    runner = CliRunner()
    config_path = tmp_path / "demo.yaml"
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
                "simulation:",
                "  n_simulations: 32",
                "  random_seed: 7",
                "evaluation:",
                "  folds:",
                "    - train_start_year: 2018",
                "      train_end_year: 2020",
                "      test_year: 2021",
            ]
        ),
        encoding="utf-8",
    )
    result = runner.invoke(app, ["demo", "--config-path", str(config_path)])
    assert result.exit_code == 0, result.output
    report_dir = tmp_path / "artifacts" / "reports"
    assert any(path.suffix == ".json" for path in report_dir.iterdir())
    assert any(path.suffix == ".html" for path in report_dir.iterdir())
