from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd
import typer
from rich.console import Console

from keiba_ai.api.app import create_app
from keiba_ai.config import AppConfig, load_config
from keiba_ai.data.adapters import adapt_realdata_input
from keiba_ai.data.contracts import write_csv_examples
from keiba_ai.data.realdata import (
    RealDataAuditReport,
    load_realdata_dataset,
    realdata_readiness,
    write_realdata_audit,
    write_realdata_dataset,
)
from keiba_ai.data.realdata_inventory import build_realdata_inventory, write_realdata_inventory
from keiba_ai.data.repository import DataRepository
from keiba_ai.data.snapshots import stable_hash
from keiba_ai.data.synthetic import generate_synthetic_dataset
from keiba_ai.evaluation.feature_coverage import generate_no_market_feature_coverage
from keiba_ai.evaluation.market_only_gap import generate_market_only_gap_report
from keiba_ai.evaluation.no_market_diagnosis import generate_no_market_diagnosis
from keiba_ai.evaluation.walk_forward import build_oof_predictions, run_backtest
from keiba_ai.experiments.no_market_v3 import compare_no_market_v3, run_no_market_v3_experiments
from keiba_ai.experiments.retest import (
    candidate_adoption_check,
    create_candidate_bundle,
    retest_candidate,
)
from keiba_ai.experiments.runner import (
    adopt_no_market_v2,
    compare_no_market_v2,
    run_experiments,
    run_no_market_v2_experiments,
)
from keiba_ai.experiments.runner import compare_experiments as compare_experiment_results
from keiba_ai.intuition.cli.build_memory import run_build_memory
from keiba_ai.intuition.cli.crawl_sources import run_crawl_sources
from keiba_ai.intuition.cli.ingest_documents import run_ingest_documents
from keiba_ai.intuition.cli.make_preference_tasks import run_make_preference_tasks
from keiba_ai.intuition.cli.score_race import run_score_race
from keiba_ai.models.bundle import (
    LoadedModelBundle,
    ModelRegistry,
    create_bundle_id,
    save_model_bundle,
)
from keiba_ai.orchestration.pipeline import KeibaAIPipeline
from keiba_ai.orchestration.validation import PredictionConsistencyValidator
from keiba_ai.review.candidate_review import (
    all_race_candidate_set_eval,
    all_race_evaluation_summary,
    analyze_candidate_retest,
    analyze_contribution_stability,
    artifact_consistency_check,
    calibration_delta_diagnosis,
    candidate_freeze_check,
    gated_family_diagnostics,
    historical_model_yearly_comparison,
    model_regime_comparison,
    perturbation_test_matrix,
    run_diversity_experiments,
    run_expert_opinion_specialization,
    run_full_quality_gate_review,
    run_next_focus_experiments,
    sync_quality_gate_latest_prediction,
    trace_completeness_report,
    trace_sample_cases,
    update_final_candidate_review_report,
    weak_slice_deep_dive,
    yearly_model_regime_comparison,
)
from keiba_ai.schemas.prediction import PredictionBundle
from keiba_ai.trace.prediction_trace import (
    build_model_structure_report,
    build_perturbation_report,
    build_prediction_trace_report,
    build_trace_dashboard,
    candidate_trace_root,
    counterfactual_ablation,
    latest_prediction_json,
)

app = typer.Typer(help="Research-oriented keiba AI analysis platform")
console = Console()


def _config(path: str) -> AppConfig:
    return load_config(path)


def _repository(config: AppConfig) -> DataRepository:
    return DataRepository.from_dir(str(config.paths.data_dir))


def _repository_from_realdata(
    config: AppConfig,
    data_dir: str,
    output_dir: str | None = None,
    strict: bool = True,
    allow_missing_optional_tables: bool = True,
) -> tuple[DataRepository, dict[str, pd.DataFrame], RealDataAuditReport]:
    normalized_tables, report = load_realdata_dataset(
        data_dir=data_dir,
        config=config,
        strict=strict,
        allow_missing_optional_tables=allow_missing_optional_tables,
    )
    if not report.passed:
        raise typer.BadParameter("; ".join(report.errors))
    normalized_dir = Path(output_dir) if output_dir is not None else config.paths.artifact_dir / "realdata" / "normalized"
    write_realdata_dataset(normalized_tables, normalized_dir)
    repository = DataRepository.from_dir(str(normalized_dir))
    return repository, normalized_tables, report


def _resolve_cutoff(repository: DataRepository, as_of: str | None = None, race_id: str | None = None) -> datetime:
    if as_of is not None:
        return pd.Timestamp(as_of).to_pydatetime()
    if race_id is not None:
        race = repository.tables["races"][repository.tables["races"]["race_id"].astype(str).eq(str(race_id))].iloc[0]
        return (pd.Timestamp(race["post_time"]) - pd.Timedelta(minutes=1)).to_pydatetime()
    latest_race = repository.tables["races"].sort_values("post_time").iloc[-1]
    return (pd.Timestamp(latest_race["post_time"]) - pd.Timedelta(minutes=1)).to_pydatetime()


def _train_bundle(
    config: AppConfig,
    repository: DataRepository,
    cutoff: datetime,
    bundle_id: str | None = None,
) -> tuple[Path, dict[str, float]]:
    training_tables = repository.tables_as_of(cutoff)
    scored, summary, integrator = run_backtest(config, repository, config.paths.artifact_dir / "backtests" / "latest")
    pipeline = KeibaAIPipeline(config, repository, integrator=integrator)
    pipeline.fit_experts(training_tables)
    feature_manifest = integrator.feature_manifest
    races = training_tables["races"].sort_values("post_time")
    if races.empty:
        raise RuntimeError("no races available for bundle training")
    bundle_name = bundle_id or create_bundle_id()
    training_start = races["race_date"].min().to_pydatetime()
    training_end = races["race_date"].max().to_pydatetime()
    available_times = [
        pd.to_datetime(frame["available_at"], utc=True).max()
        for frame in training_tables.values()
        if "available_at" in frame.columns and not frame.empty
    ]
    training_max_available_at = max(available_times).to_pydatetime() if available_times else cutoff
    data_snapshot_hash = stable_hash(
        {
            name: {
                "rows": len(frame),
                "columns": list(frame.columns),
                "max_available_at": None if "available_at" not in frame.columns or frame.empty else str(pd.to_datetime(frame["available_at"], utc=True).max()),
            }
            for name, frame in training_tables.items()
        }
    )
    bundle_path = save_model_bundle(
        root=config.paths.bundle_dir,
        config=config,
        bundle_id=bundle_name,
        experts=pipeline.experts,
        integrator=integrator,
        feature_manifest=feature_manifest,
        training_metrics=summary,
        oof_identifier=str(config.paths.artifact_dir / "backtests" / "latest" / "oof_predictions.parquet"),
        training_start=training_start,
        training_end=training_end,
        training_data_max_available_at=training_max_available_at,
        data_snapshot_hash=data_snapshot_hash,
    )
    return bundle_path, summary


def _load_runtime_bundle(
    config: AppConfig,
    prediction_as_of: datetime,
    bundle_id: str | None = None,
    model_path: str | None = None,
) -> LoadedModelBundle:
    registry = ModelRegistry(config.paths.bundle_dir)
    return registry.load_bundle(prediction_as_of, bundle_id=bundle_id or config.active_bundle_id, model_path=model_path)


def _run_evaluation_suite(config: AppConfig, repository: DataRepository) -> tuple[pd.DataFrame, dict[str, float], Path]:
    scored, summary, _integrator = run_backtest(config, repository, config.paths.artifact_dir / "backtests" / "latest")
    return scored, summary, config.paths.artifact_dir / "backtests" / "latest"


def _copy_with_prefix(output_dir: Path, source_name: str, target_name: str) -> None:
    source = output_dir / source_name
    if source.exists():
        shutil.copyfile(source, output_dir / target_name)


def _prediction_bundle_from_inputs(
    config: AppConfig,
    race_id: str | None = None,
    as_of: str | None = None,
    bundle_id: str | None = None,
    model_path: str | None = None,
    prediction_json: str | None = None,
    data_dir: str | None = None,
) -> PredictionBundle:
    if prediction_json is not None:
        return PredictionBundle.model_validate_json(Path(prediction_json).read_text(encoding="utf-8"))
    repository = _repository(config) if data_dir is None else DataRepository.from_dir(data_dir)
    if race_id is None or as_of is None:
        raise typer.BadParameter("race_id and as_of are required when prediction_json is not supplied")
    prediction_as_of = pd.Timestamp(as_of).to_pydatetime()
    loaded = _load_runtime_bundle(config, prediction_as_of, bundle_id=bundle_id, model_path=model_path)
    pipeline = KeibaAIPipeline(
        config,
        repository,
        integrator=loaded.integrator,
        experts=loaded.experts,
        bundle_id=loaded.manifest.bundle_id,
        model_manifest_hash=stable_hash(loaded.manifest.model_dump(mode="json")),
        training_data_max_available_at=loaded.manifest.training_data_max_available_at,
        feature_manifest=loaded.feature_manifest,
    )
    return pipeline.predict(race_id, prediction_as_of, persist=False)


@app.command("validate-data")
def validate_data(config_path: str = "configs/demo.yaml") -> None:
    config = _config(config_path)
    repository = _repository(config)
    console.print({"tables": {name: len(frame) for name, frame in repository.tables.items()}})


@app.command("generate-demo-data")
def generate_demo_data(config_path: str = "configs/demo.yaml") -> None:
    config = _config(config_path)
    dataset = generate_synthetic_dataset()
    dataset.write(config.paths.data_dir)
    write_csv_examples(config.paths.data_dir / "contract_examples")
    console.print(f"demo data written to {config.paths.data_dir}")


@app.command("ingest")
def ingest(config_path: str = "configs/demo.yaml") -> None:
    validate_data(config_path)


@app.command("build-features")
def build_features(config_path: str = "configs/demo.yaml") -> None:
    config = _config(config_path)
    repository = _repository(config)
    output = config.paths.artifact_dir / "feature_inventory.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({name: list(frame.columns) for name, frame in repository.tables.items()}, indent=2), encoding="utf-8")
    console.print(f"feature inventory written to {output}")


@app.command("train-experts")
def train_experts(config_path: str = "configs/demo.yaml", as_of: str | None = None) -> None:
    config = _config(config_path)
    repository = _repository(config)
    cutoff = _resolve_cutoff(repository, as_of=as_of)
    pipeline = KeibaAIPipeline(config, repository)
    pipeline.fit_experts(repository.tables_as_of(cutoff))
    model_dir = config.paths.model_dir / "experts"
    model_dir.mkdir(parents=True, exist_ok=True)
    for expert in pipeline.experts:
        expert.save(model_dir / f"{expert.name}.joblib")
    console.print(f"saved experts to {model_dir}")


@app.command("build-oof-predictions")
def build_oof(config_path: str = "configs/demo.yaml") -> None:
    config = _config(config_path)
    repository = _repository(config)
    oof = build_oof_predictions(config, repository)
    out = config.paths.artifact_dir / "oof_predictions.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    oof.to_parquet(out, index=False)
    console.print(f"OOF predictions written to {out}")


@app.command("train-integrator")
def train_integrator(config_path: str = "configs/demo.yaml", as_of: str | None = None, bundle_id: str | None = None) -> None:
    config = _config(config_path)
    repository = _repository(config)
    cutoff = _resolve_cutoff(repository, as_of=as_of)
    bundle_path, summary = _train_bundle(config, repository, cutoff=cutoff, bundle_id=bundle_id)
    console.print(summary)
    console.print(f"bundle: {bundle_path}")


@app.command("train-bundle")
def train_bundle(config_path: str = "configs/demo.yaml", as_of: str | None = None, bundle_id: str | None = None) -> None:
    train_integrator(config_path=config_path, as_of=as_of, bundle_id=bundle_id)


@app.command("backtest")
def backtest(config_path: str = "configs/demo.yaml") -> None:
    config = _config(config_path)
    repository = _repository(config)
    _, summary, _ = run_backtest(config, repository, config.paths.artifact_dir / "backtests" / "latest")
    console.print(summary)


@app.command("predict")
def predict(
    race_id: str,
    as_of: str,
    config_path: str = "configs/demo.yaml",
    bundle_id: str | None = None,
    model_path: str | None = None,
    allow_untrained_baseline: bool = False,
) -> None:
    config = _config(config_path)
    repository = _repository(config)
    prediction_as_of = pd.Timestamp(as_of).to_pydatetime()
    if allow_untrained_baseline:
        pipeline = KeibaAIPipeline(config, repository)
        pipeline.fit_experts(repository.tables_as_of(prediction_as_of))
        bundle = pipeline.predict(race_id, prediction_as_of)
        bundle.warnings.append("ALLOW_UNTRAINED_BASELINE_ENABLED")
    else:
        loaded = _load_runtime_bundle(config, prediction_as_of, bundle_id=bundle_id, model_path=model_path)
        pipeline = KeibaAIPipeline(
            config,
            repository,
            integrator=loaded.integrator,
            experts=loaded.experts,
            bundle_id=loaded.manifest.bundle_id,
            model_manifest_hash=stable_hash(loaded.manifest.model_dump(mode="json")),
            training_data_max_available_at=loaded.manifest.training_data_max_available_at,
            feature_manifest=loaded.feature_manifest,
        )
        bundle = pipeline.predict(race_id, prediction_as_of)
    out = config.paths.report_dir / f"{bundle.prediction_id}.json"
    console.print(f"prediction written to {out}")


@app.command("explain")
def explain(prediction_id: str, config_path: str = "configs/demo.yaml") -> None:
    config = _config(config_path)
    path = config.paths.report_dir / f"{prediction_id}.json"
    console.print(path.read_text(encoding="utf-8"))


@app.command("validate-prediction")
def validate_prediction(prediction_json: str = typer.Option(..., "--prediction-json")) -> None:
    bundle = PredictionBundle.model_validate_json(Path(prediction_json).read_text(encoding="utf-8"))
    validator = PredictionConsistencyValidator(strict=True)
    validator.validate(bundle)
    console.print({"prediction_json": prediction_json, "valid": True})


@app.command("audit-report")
def audit_report(prediction_json: str = typer.Option(..., "--prediction-json")) -> None:
    bundle = PredictionBundle.model_validate_json(Path(prediction_json).read_text(encoding="utf-8"))
    console.print(bundle.consistency_checks)
    console.print({"warnings": bundle.warnings, "critic_findings": [item.model_dump(mode="json") for item in bundle.critic_findings]})


@app.command("explain-report")
def explain_report(prediction_json: str = typer.Option(..., "--prediction-json")) -> None:
    bundle = PredictionBundle.model_validate_json(Path(prediction_json).read_text(encoding="utf-8"))
    console.print(bundle.explanation)


@app.command("compare-market")
def compare_market(prediction_json: str = typer.Option(..., "--prediction-json")) -> None:
    bundle = PredictionBundle.model_validate_json(Path(prediction_json).read_text(encoding="utf-8"))
    console.print(
        {
            "market_vs_fundamental": [item.model_dump(mode="json") for item in bundle.market_comparison.market_vs_fundamental],
            "market_vs_active": [item.model_dump(mode="json") for item in bundle.market_comparison.market_vs_active],
            "edge_candidates": bundle.market_comparison.edge_candidate_horse_ids,
        }
    )


@app.command("evaluate")
def evaluate(config_path: str = "configs/demo.yaml", predictions: str | None = None, results: str | None = None) -> None:
    del predictions, results
    backtest(config_path=config_path)


@app.command("evaluate-run")
def evaluate_run(config_path: str = "configs/demo.yaml") -> None:
    config = _config(config_path)
    repository = _repository(config)
    _scored, summary, output_root = _run_evaluation_suite(config, repository)
    console.print(summary)
    console.print(f"dashboard: {output_root / 'evaluation_dashboard.html'}")


@app.command("error-analysis")
def error_analysis(config_path: str = "configs/demo.yaml") -> None:
    config = _config(config_path)
    repository = _repository(config)
    _scored, _summary, output_root = _run_evaluation_suite(config, repository)
    console.print(f"error analysis written to {output_root / 'error_cases.csv'}")


@app.command("expert-contribution")
def expert_contribution(config_path: str = "configs/demo.yaml") -> None:
    config = _config(config_path)
    repository = _repository(config)
    _scored, _summary, output_root = _run_evaluation_suite(config, repository)
    console.print(f"expert contribution written to {output_root / 'expert_contribution.csv'}")


@app.command("calibration-diagnosis")
def calibration_diagnosis(config_path: str = "configs/demo.yaml") -> None:
    config = _config(config_path)
    repository = _repository(config)
    _scored, _summary, output_root = _run_evaluation_suite(config, repository)
    console.print(f"calibration diagnosis written to {output_root / 'calibration_bins.csv'}")


@app.command("ranking-eval")
def ranking_eval(config_path: str = "configs/demo.yaml") -> None:
    config = _config(config_path)
    repository = _repository(config)
    _scored, _summary, output_root = _run_evaluation_suite(config, repository)
    console.print(f"ranking metrics written to {output_root / 'ranking_metrics.csv'}")


@app.command("scenario-eval")
def scenario_eval(config_path: str = "configs/demo.yaml") -> None:
    config = _config(config_path)
    repository = _repository(config)
    _scored, _summary, output_root = _run_evaluation_suite(config, repository)
    console.print(f"scenario evaluation written to {output_root / 'scenario_evaluation.csv'}")


@app.command("improvement-advice")
def improvement_advice(config_path: str = "configs/demo.yaml") -> None:
    config = _config(config_path)
    repository = _repository(config)
    _scored, _summary, output_root = _run_evaluation_suite(config, repository)
    console.print(f"improvement recommendations written to {output_root / 'improvement_recommendations.json'}")


@app.command("ablate")
def ablate(config_path: str = "configs/demo.yaml") -> None:
    config = _config(config_path)
    repository = _repository(config)
    _, _, _ = _run_evaluation_suite(config, repository)
    console.print(f"ablation results written to {config.paths.artifact_dir / 'backtests' / 'latest' / 'ablation_results.csv'}")


@app.command("slice-eval")
def slice_eval(config_path: str = "configs/demo.yaml") -> None:
    config = _config(config_path)
    repository = _repository(config)
    _, _, _ = _run_evaluation_suite(config, repository)
    console.print(f"slice metrics written to {config.paths.artifact_dir / 'backtests' / 'latest' / 'slice_metrics.csv'}")


@app.command("no-market-diagnosis")
def no_market_diagnosis(config_path: str = "configs/demo.yaml") -> None:
    config = _config(config_path)
    repository = _repository(config)
    scored, _summary, output_root = _run_evaluation_suite(config, repository)
    generate_no_market_diagnosis(scored, output_root)
    console.print(f"no-market diagnosis written to {output_root / 'no_market_diagnosis.json'}")


@app.command("market-gap-analysis")
def market_gap_analysis(config_path: str = "configs/demo.yaml") -> None:
    config = _config(config_path)
    repository = _repository(config)
    scored, _summary, output_root = _run_evaluation_suite(config, repository)
    generate_market_only_gap_report(scored, output_root)
    console.print(f"market_only_gap_cases.json written to {output_root / 'market_only_gap_cases.json'}")


@app.command("feature-coverage")
def feature_coverage(config_path: str = "configs/demo.yaml") -> None:
    config = _config(config_path)
    repository = _repository(config)
    output_root = config.paths.artifact_dir / "backtests" / "latest"
    rows = generate_no_market_feature_coverage(repository.tables, output_root)
    console.print({"families": len(rows), "path": str(output_root / "no_market_feature_coverage.json")})


@app.command("no-market-signal-report")
def no_market_signal_report(config_path: str = "configs/demo.yaml") -> None:
    config = _config(config_path)
    repository = _repository(config)
    scored, _summary, output_root = _run_evaluation_suite(config, repository)
    diagnosis = generate_no_market_diagnosis(scored, output_root)
    gap_rows = generate_market_only_gap_report(scored, output_root)
    coverage_rows = generate_no_market_feature_coverage(repository.tables, output_root)
    v2_root = config.paths.artifact_dir / "no_market_v2" / "latest"
    v2_rows = []
    if (v2_root / "no_market_v2_experiment_results.json").exists():
        v2_rows = json.loads((v2_root / "no_market_v2_experiment_results.json").read_text(encoding="utf-8"))
    payload = {
        "diagnosis": diagnosis,
        "market_only_gap_summary": gap_rows[:20],
        "feature_coverage": coverage_rows,
        "no_market_v2_status": v2_rows[:20],
    }
    (output_root / "no_market_signal_improvement.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (output_root / "no_market_signal_improvement.html").write_text(f"<!doctype html><html><body><pre>{json.dumps(payload, indent=2, ensure_ascii=False, default=str)}</pre></body></html>", encoding="utf-8")
    console.print(f"no_market_signal_improvement.json written to {output_root / 'no_market_signal_improvement.json'}")


@app.command("run-no-market-v3-experiments")
def run_no_market_v3_experiments_cli(
    config_path: str = "configs/demo.yaml",
    experiments: str = "ability,pace,suitability,form,ood,all",
    data_dir: str | None = typer.Option(None, "--data-dir"),
) -> None:
    config = _config(config_path)
    repository = _repository(config) if data_dir is None else DataRepository.from_dir(data_dir)
    scored, _summary, _output_root = _run_evaluation_suite(config, repository)
    experiment_names = [item.strip() for item in experiments.split(",") if item.strip()]
    output_root = config.paths.artifact_dir / "no_market_v3" / "latest"
    rows = run_no_market_v3_experiments(scored, config, output_root, experiment_names=experiment_names)
    _run_evaluation_suite(config, repository)
    console.print({"experiments": len(rows), "path": str(output_root / "no_market_v3_experiment_results.csv")})


@app.command("compare-no-market-v3")
def compare_no_market_v3_cli(experiment_dir: str = "artifacts/keiba_ai/no_market_v3/latest") -> None:
    rows = compare_no_market_v3(experiment_dir)
    console.print(rows[:10])


@app.command("no-market-v3-report")
def no_market_v3_report(config_path: str = "configs/demo.yaml") -> None:
    config = _config(config_path)
    backtest_root = config.paths.artifact_dir / "backtests" / "latest"
    v3_root = config.paths.artifact_dir / "no_market_v3" / "latest"
    v3_root.mkdir(parents=True, exist_ok=True)
    payload = {
        "no_market_diagnosis": json.loads((backtest_root / "no_market_diagnosis.json").read_text(encoding="utf-8")) if (backtest_root / "no_market_diagnosis.json").exists() else {},
        "market_only_gap_breakdown": json.loads((backtest_root / "market_only_gap_breakdown.json").read_text(encoding="utf-8")) if (backtest_root / "market_only_gap_breakdown.json").exists() else [],
        "feature_coverage": json.loads((backtest_root / "no_market_feature_coverage.json").read_text(encoding="utf-8")) if (backtest_root / "no_market_feature_coverage.json").exists() else [],
        "required_realdata_additions": json.loads((backtest_root / "required_realdata_additions.json").read_text(encoding="utf-8")) if (backtest_root / "required_realdata_additions.json").exists() else [],
        "no_market_v3_experiments": json.loads((v3_root / "no_market_v3_experiment_results.json").read_text(encoding="utf-8")) if (v3_root / "no_market_v3_experiment_results.json").exists() else [],
    }
    (v3_root / "no_market_v3_report.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (v3_root / "no_market_v3_report.html").write_text(f"<!doctype html><html><body><pre>{json.dumps(payload, indent=2, ensure_ascii=False, default=str)}</pre></body></html>", encoding="utf-8")
    console.print({"path": str(v3_root / "no_market_v3_report.json")})


@app.command("run-experiments")
def run_experiments_cli(
    config_path: str = "configs/demo.yaml",
    experiments: str = ",".join(["ability", "pace", "suitability", "race_archetype", "historical_trend", "ood", "calibration"]),
) -> None:
    config = _config(config_path)
    repository = _repository(config)
    scored, _summary, _output_root = _run_evaluation_suite(config, repository)
    experiment_names = [item.strip() for item in experiments.split(",") if item.strip()]
    experiment_root = config.paths.artifact_dir / "experiments" / "latest"
    result_rows = run_experiments(scored, config, experiment_root, experiment_names=experiment_names)
    for name in ["experiment_registry.json", "experiment_results.csv", "experiment_results.md", "experiment_results.html", "experiment_comparison.json", "experiment_comparison.md", "experiment_comparison.html"]:
        source = experiment_root / name
        if source.exists():
            shutil.copyfile(source, config.paths.artifact_dir / "backtests" / "latest" / name)
    _run_evaluation_suite(config, repository)
    console.print({"experiments": len(result_rows), "path": str(config.paths.artifact_dir / "experiments" / "latest" / "experiment_results.csv")})


@app.command("compare-experiments")
def compare_experiments_cli(experiment_dir: str = "artifacts/keiba_ai/experiments/latest") -> None:
    rows = compare_experiment_results(experiment_dir)
    console.print(rows[:10])


@app.command("run-no-market-v2-experiments")
def run_no_market_v2_experiments_cli(
    config_path: str = "configs/demo.yaml",
    experiments: str = "ability,pace,suitability,form,track,archetype,historical,ood,all",
) -> None:
    config = _config(config_path)
    repository = _repository(config)
    scored, _summary, _output_root = _run_evaluation_suite(config, repository)
    experiment_names = [item.strip() for item in experiments.split(",") if item.strip()]
    output_root = config.paths.artifact_dir / "no_market_v2" / "latest"
    rows = run_no_market_v2_experiments(scored, config, output_root, experiment_names=experiment_names)
    _run_evaluation_suite(config, repository)
    console.print({"experiments": len(rows), "path": str(output_root / "no_market_v2_experiment_results.csv")})


@app.command("compare-no-market-v2")
def compare_no_market_v2_cli(experiment_dir: str = "artifacts/keiba_ai/no_market_v2/latest") -> None:
    rows = compare_no_market_v2(experiment_dir)
    console.print(rows[:10])


@app.command("adopt-no-market-v2")
def adopt_no_market_v2_cli(
    experiment_dir: str = "artifacts/keiba_ai/no_market_v2/latest",
    experiment_id: str = typer.Option(..., "--experiment-id"),
    dry_run: bool = typer.Option(True, "--dry-run/--apply"),
) -> None:
    payload = adopt_no_market_v2(experiment_dir, experiment_id=experiment_id, dry_run=dry_run)
    console.print(payload)


@app.command("validate-real-data")
def validate_real_data(
    data_dir: str = typer.Option(..., "--data-dir"),
    config_path: str = "configs/default.yaml",
    strict: bool = True,
    allow_missing_optional_tables: bool = True,
) -> None:
    config = _config(config_path)
    _tables, report = load_realdata_dataset(
        data_dir=data_dir,
        config=config,
        strict=strict,
        allow_missing_optional_tables=allow_missing_optional_tables,
    )
    console.print(report.as_dict())
    if not report.passed:
        raise typer.Exit(code=1)


@app.command("ingest-real-data")
def ingest_real_data(
    data_dir: str = typer.Option(..., "--data-dir"),
    output_dir: str = typer.Option("artifacts/keiba_ai/realdata", "--output-dir"),
    config_path: str = "configs/default.yaml",
    strict: bool = True,
    allow_missing_optional_tables: bool = True,
) -> None:
    config = _config(config_path)
    tables, report = load_realdata_dataset(
        data_dir=data_dir,
        config=config,
        strict=strict,
        allow_missing_optional_tables=allow_missing_optional_tables,
    )
    if not report.passed:
        console.print(report.as_dict())
        raise typer.Exit(code=1)
    write_realdata_dataset(tables, output_dir)
    write_realdata_audit(report, output_dir, "realdata_ingest_audit")
    console.print(f"normalized real data written to {output_dir}")


@app.command("audit-real-data")
def audit_real_data(
    data_dir: str = typer.Option(..., "--data-dir"),
    config_path: str = "configs/default.yaml",
    strict: bool = True,
    allow_missing_optional_tables: bool = True,
) -> None:
    config = _config(config_path)
    tables, report = load_realdata_dataset(
        data_dir=data_dir,
        config=config,
        strict=strict,
        allow_missing_optional_tables=allow_missing_optional_tables,
    )
    output_dir = config.paths.artifact_dir / "realdata_audit"
    write_realdata_audit(report, output_dir, "realdata_data_audit")
    readiness = realdata_readiness(tables, report)
    (output_dir / "realdata_readiness.json").write_text(json.dumps(readiness, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    console.print({"audit_dir": str(output_dir), "passed": report.passed})
    if not report.passed:
        raise typer.Exit(code=1)


@app.command("realdata-smoke")
def realdata_smoke(
    data_dir: str = typer.Option(..., "--data-dir"),
    config_path: str = "configs/default.yaml",
    as_of: str | None = None,
    strict: bool = True,
    allow_missing_optional_tables: bool = True,
) -> None:
    config = _config(config_path)
    repository, _tables, report = _repository_from_realdata(
        config=config,
        data_dir=data_dir,
        strict=strict,
        allow_missing_optional_tables=allow_missing_optional_tables,
    )
    races = repository.tables["races"].sort_values("post_time")
    if races.empty:
        raise typer.BadParameter("no races available after normalization")
    if "is_prediction_target" in races.columns:
        target_races = races[races["is_prediction_target"].fillna(False).astype(bool)]
        if not target_races.empty:
            races = target_races
    race = races.iloc[-1]
    cutoff = _resolve_cutoff(repository, as_of=as_of, race_id=str(race["race_id"]))
    snapshot = repository.build_snapshot(str(race["race_id"]), cutoff)
    console.print(
        {
            "audit_passed": report.passed,
            "race_id": snapshot.race.race_id,
            "entries": len(snapshot.entries),
            "past_runs": len(snapshot.past_runs),
            "odds_snapshots": len(snapshot.odds_snapshots),
        }
    )


@app.command("realdata-readiness")
def realdata_readiness_cli(
    data_dir: str = typer.Option(..., "--data-dir"),
    config_path: str = "configs/default.yaml",
    strict: bool = True,
    allow_missing_optional_tables: bool = True,
) -> None:
    config = _config(config_path)
    tables, report = load_realdata_dataset(
        data_dir=data_dir,
        config=config,
        strict=strict,
        allow_missing_optional_tables=allow_missing_optional_tables,
    )
    readiness = realdata_readiness(tables, report)
    output_dir = config.paths.artifact_dir / "realdata_readiness"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "realdata_readiness.json").write_text(json.dumps(readiness, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (output_dir / "realdata_readiness.md").write_text("# realdata_readiness\n\n" + json.dumps(readiness, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    (output_dir / "realdata_readiness.html").write_text(f"<!doctype html><html><body><pre>{json.dumps(readiness, ensure_ascii=False, indent=2, default=str)}</pre></body></html>", encoding="utf-8")
    console.print(readiness)
    if strict and report.errors:
        raise typer.Exit(code=1)


@app.command("realdata-backtest")
def realdata_backtest(
    data_dir: str | None = typer.Option(None, "--data-dir"),
    config_path: str = "configs/default.yaml",
    output_dir: str = "artifacts/keiba_ai/realdata_backtests",
    demo_synthetic: bool = typer.Option(False, "--demo-synthetic"),
    strict: bool = True,
    allow_missing_optional_tables: bool = True,
) -> None:
    config = _config(config_path)
    if data_dir is None and not demo_synthetic:
        raise typer.BadParameter("real data is required unless --demo-synthetic is explicitly set")
    if demo_synthetic:
        dataset = generate_synthetic_dataset()
        synthetic_dir = Path(output_dir) / "_synthetic_input"
        dataset.write(synthetic_dir)
        repository = DataRepository.from_dir(str(synthetic_dir))
    else:
        repository, tables, report = _repository_from_realdata(
            config=config,
            data_dir=str(data_dir),
            output_dir=str(Path(output_dir) / "normalized"),
            strict=strict,
            allow_missing_optional_tables=allow_missing_optional_tables,
        )
        audit_dir = Path(output_dir)
        audit_dir.mkdir(parents=True, exist_ok=True)
        write_realdata_audit(report, audit_dir, "realdata_data_audit")
        (audit_dir / "realdata_data_audit.json").write_text(json.dumps(report.as_dict(), indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        (audit_dir / "realdata_readiness.json").write_text(json.dumps(realdata_readiness(tables, report), indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    scored, summary, _integrator = run_backtest(config, repository, Path(output_dir))
    generate_no_market_diagnosis(scored, Path(output_dir))
    prefix_pairs = {
        "backtest_summary.md": "realdata_backtest_summary.md",
        "evaluation_dashboard.html": "realdata_evaluation_dashboard.html",
        "evaluation_dashboard.json": "realdata_evaluation_dashboard.json",
        "slice_metrics.csv": "realdata_slice_metrics.csv",
        "slice_metrics.json": "realdata_slice_metrics.json",
        "ablation_results.csv": "realdata_ablation_results.csv",
        "ablation_results.json": "realdata_ablation_results.json",
        "error_cases.csv": "realdata_error_cases.csv",
        "error_cases.json": "realdata_error_cases.json",
        "error_analysis.md": "realdata_error_analysis.md",
        "error_analysis.html": "realdata_error_analysis.html",
        "expert_contribution.csv": "realdata_expert_contribution.csv",
        "expert_contribution.json": "realdata_expert_contribution.json",
        "expert_contribution.md": "realdata_expert_contribution.md",
        "expert_contribution.html": "realdata_expert_contribution.html",
        "calibration_bins.csv": "realdata_calibration_bins.csv",
        "calibration_bins.json": "realdata_calibration_bins.json",
        "ranking_metrics.csv": "realdata_ranking_metrics.csv",
        "ranking_metrics.json": "realdata_ranking_metrics.json",
        "scenario_evaluation.csv": "realdata_scenario_evaluation.csv",
        "scenario_evaluation.json": "realdata_scenario_evaluation.json",
        "improvement_recommendations.json": "realdata_improvement_recommendations.json",
        "improvement_recommendations.md": "realdata_improvement_recommendations.md",
        "improvement_recommendations.html": "realdata_improvement_recommendations.html",
        "no_market_diagnosis.json": "realdata_no_market_diagnosis.json",
        "market_only_gap_breakdown.json": "realdata_market_gap_breakdown.json",
        "required_realdata_additions.json": "realdata_required_realdata_additions.json",
    }
    for source_name, target_name in prefix_pairs.items():
        _copy_with_prefix(Path(output_dir), source_name, target_name)
    console.print(summary)
    console.print(f"dashboard: {Path(output_dir) / 'evaluation_dashboard.html'}")


@app.command("realdata-predict")
def realdata_predict(
    race_id: str = typer.Option(..., "--race-id"),
    as_of: str = typer.Option(..., "--as-of"),
    data_dir: str = typer.Option(..., "--data-dir"),
    config_path: str = "configs/default.yaml",
    bundle_id: str | None = typer.Option(None, "--bundle-id"),
    model_path: str | None = typer.Option(None, "--model-path"),
    output_dir: str = typer.Option("artifacts/keiba_ai/realdata_predictions", "--output-dir"),
    strict: bool = True,
    allow_missing_optional_tables: bool = True,
) -> None:
    config = _config(config_path)
    repository, _tables, _report = _repository_from_realdata(
        config=config,
        data_dir=data_dir,
        output_dir=str(Path(output_dir) / "normalized"),
        strict=strict,
        allow_missing_optional_tables=allow_missing_optional_tables,
    )
    prediction_as_of = pd.Timestamp(as_of).to_pydatetime()
    loaded = _load_runtime_bundle(config, prediction_as_of, bundle_id=bundle_id, model_path=model_path)
    pipeline = KeibaAIPipeline(
        config,
        repository,
        integrator=loaded.integrator,
        experts=loaded.experts,
        bundle_id=loaded.manifest.bundle_id,
        model_manifest_hash=stable_hash(loaded.manifest.model_dump(mode="json")),
        training_data_max_available_at=loaded.manifest.training_data_max_available_at,
        feature_manifest=loaded.feature_manifest,
    )
    bundle = pipeline.predict(race_id, prediction_as_of, persist=True)
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    json_src = config.paths.report_dir / f"{bundle.prediction_id}.json"
    html_src = config.paths.report_dir / f"{bundle.prediction_id}.html"
    (target_dir / json_src.name).write_text(json_src.read_text(encoding="utf-8"), encoding="utf-8")
    (target_dir / html_src.name).write_text(html_src.read_text(encoding="utf-8"), encoding="utf-8")
    console.print({"json": str(target_dir / json_src.name), "html": str(target_dir / html_src.name)})


@app.command("realdata-inventory")
def realdata_inventory(
    root: str = typer.Option(".", "--root"),
    output_dir: str = typer.Option("artifacts/keiba_ai/realdata_inventory", "--output-dir"),
) -> None:
    inventory = build_realdata_inventory(root)
    write_realdata_inventory(inventory, output_dir)
    console.print(
        {
            "usable_assets": len(inventory.get("usable_assets", [])),
            "database_url_detected": inventory.get("database_url_detected"),
            "path": str(Path(output_dir) / "realdata_inventory.json"),
        }
    )


@app.command("adapt-real-data")
def adapt_real_data(
    input: str = typer.Option(..., "--input"),
    adapter: str = typer.Option("auto", "--adapter"),
    output_dir: str = typer.Option("artifacts/keiba_ai/realdata/adapted", "--output-dir"),
    config_path: str = "configs/default.yaml",
) -> None:
    config = _config(config_path)
    report = adapt_realdata_input(input_path=input, adapter=adapter, output_dir=output_dir, config=config)
    console.print(report)


@app.command("retest-candidate")
def retest_candidate_cli(
    candidate_id: str = typer.Option("all_nonmarket_candidate", "--candidate-id"),
    config_path: str = "configs/demo.yaml",
    data_dir: str | None = typer.Option(None, "--data-dir"),
) -> None:
    config = _config(config_path)
    repository = _repository(config) if data_dir is None else DataRepository.from_dir(data_dir)
    scored, _summary, _ = _run_evaluation_suite(config, repository)
    create_candidate_bundle(config, candidate_id=candidate_id)
    rows = retest_candidate(scored, config, candidate_id=candidate_id)
    console.print(
        {
            "candidate_id": candidate_id,
            "folds": len(rows),
            "path": str(config.paths.artifact_dir / "candidate_retest" / candidate_id / "candidate_retest_results.json"),
        }
    )


@app.command("candidate-adoption-check")
def candidate_adoption_check_cli(
    candidate_id: str = typer.Option("all_nonmarket_candidate", "--candidate-id"),
    config_path: str = "configs/demo.yaml",
    data_dir: str | None = typer.Option(None, "--data-dir"),
) -> None:
    config = _config(config_path)
    if data_dir is not None:
        repository = DataRepository.from_dir(data_dir)
        scored, _summary, _ = _run_evaluation_suite(config, repository)
        retest_candidate(scored, config, candidate_id=candidate_id)
    create_candidate_bundle(config, candidate_id=candidate_id)
    payload = candidate_adoption_check(config, candidate_id=candidate_id)
    console.print(payload)


@app.command("full-quality-gate-review")
def full_quality_gate_review_cli(
    candidate_id: str = typer.Option("all_nonmarket_candidate", "--candidate-id"),
    config_path: str = "configs/demo.yaml",
    mode: str = typer.Option("lightweight", "--mode"),
) -> None:
    payload = run_full_quality_gate_review(config_path=config_path, candidate_id=candidate_id, mode=mode)
    console.print(payload)


@app.command("sync-quality-gate-latest-prediction")
def sync_quality_gate_latest_prediction_cli(
    candidate_id: str = typer.Option("all_nonmarket_candidate", "--candidate-id"),
    config_path: str = "configs/demo.yaml",
) -> None:
    config = _config(config_path)
    payload = sync_quality_gate_latest_prediction(config, candidate_id=candidate_id)
    console.print({"latest_prediction_json": payload.get("latest_prediction_json")})


@app.command("candidate-freeze-check")
def candidate_freeze_check_cli(
    candidate_id: str = typer.Option("all_nonmarket_candidate", "--candidate-id"),
    config_path: str = "configs/demo.yaml",
) -> None:
    config = _config(config_path)
    payload = candidate_freeze_check(config, candidate_id=candidate_id)
    console.print(payload)


@app.command("analyze-candidate-retest")
def analyze_candidate_retest_cli(
    candidate_id: str = typer.Option("all_nonmarket_candidate", "--candidate-id"),
    config_path: str = "configs/demo.yaml",
    data_dir: str | None = typer.Option(None, "--data-dir"),
    force_rebuild: bool = typer.Option(False, "--force-rebuild"),
) -> None:
    config = _config(config_path)
    repository = _repository(config) if data_dir is None else DataRepository.from_dir(data_dir)
    payload = analyze_candidate_retest(config, repository, candidate_id=candidate_id, force_rebuild=force_rebuild)
    console.print({"deep_dive_rows": len(payload["deep_dive"]), "slice_rows": len(payload["slice_stability"])})


@app.command("analyze-contribution-stability")
def analyze_contribution_stability_cli(
    candidate_id: str = typer.Option("all_nonmarket_candidate", "--candidate-id"),
    config_path: str = "configs/demo.yaml",
    data_dir: str | None = typer.Option(None, "--data-dir"),
    force_rebuild: bool = typer.Option(False, "--force-rebuild"),
) -> None:
    config = _config(config_path)
    repository = _repository(config) if data_dir is None else DataRepository.from_dir(data_dir)
    rows = analyze_contribution_stability(config, repository, candidate_id=candidate_id, force_rebuild=force_rebuild)
    console.print({"rows": len(rows), "path": str(config.paths.artifact_dir / "final_review" / candidate_id / "contribution_stability.json")})


@app.command("all-race-evaluation-summary")
def all_race_evaluation_summary_cli(
    candidate_id: str = typer.Option("all_nonmarket_candidate", "--candidate-id"),
    config_path: str = "configs/demo.yaml",
    data_dir: str | None = typer.Option(None, "--data-dir"),
    force_rebuild: bool = typer.Option(False, "--force-rebuild"),
) -> None:
    config = _config(config_path)
    repository = _repository(config) if data_dir is None else DataRepository.from_dir(data_dir)
    payload = all_race_evaluation_summary(config, repository, candidate_id=candidate_id, force_rebuild=force_rebuild)
    console.print(payload)


@app.command("all-race-candidate-set-eval")
def all_race_candidate_set_eval_cli(
    candidate_id: str = typer.Option("all_nonmarket_candidate", "--candidate-id"),
    config_path: str = "configs/demo.yaml",
    data_dir: str | None = typer.Option(None, "--data-dir"),
    force_rebuild: bool = typer.Option(False, "--force-rebuild"),
) -> None:
    config = _config(config_path)
    repository = _repository(config) if data_dir is None else DataRepository.from_dir(data_dir)
    payload = all_race_candidate_set_eval(config, repository, candidate_id=candidate_id, force_rebuild=force_rebuild)
    console.print({"n_races": payload["n_races"], "path": str(config.paths.artifact_dir / "final_review" / candidate_id / "all_race_candidate_set_eval.json")})


@app.command("calibration-delta-diagnosis")
def calibration_delta_diagnosis_cli(
    config_path: str = "configs/demo.yaml",
    prediction_json: str | None = typer.Option(None, "--prediction-json"),
    candidate_id: str = typer.Option("all_nonmarket_candidate", "--candidate-id"),
    data_dir: str | None = typer.Option(None, "--data-dir"),
    force_rebuild: bool = typer.Option(False, "--force-rebuild"),
) -> None:
    config = _config(config_path)
    repository = _repository(config) if data_dir is None else DataRepository.from_dir(data_dir)
    payload = calibration_delta_diagnosis(config, repository, prediction_json=prediction_json, candidate_id=candidate_id, force_rebuild=force_rebuild)
    console.print({"diagnosis_rows": len(payload["diagnosis"]), "dry_run_rows": len(payload["dry_run"])})


@app.command("gated-family-diagnostics")
def gated_family_diagnostics_cli(
    candidate_id: str = typer.Option("all_nonmarket_candidate", "--candidate-id"),
    config_path: str = "configs/demo.yaml",
    data_dir: str | None = typer.Option(None, "--data-dir"),
    force_rebuild: bool = typer.Option(False, "--force-rebuild"),
) -> None:
    config = _config(config_path)
    repository = _repository(config) if data_dir is None else DataRepository.from_dir(data_dir)
    rows = gated_family_diagnostics(config, repository, candidate_id=candidate_id, force_rebuild=force_rebuild)
    console.print({"rows": len(rows), "path": str(config.paths.artifact_dir / "final_review" / candidate_id / "gated_family_diagnostics.json")})


@app.command("trace-sample-cases")
def trace_sample_cases_cli(
    config_path: str = "configs/demo.yaml",
    candidate_id: str = typer.Option("all_nonmarket_candidate", "--candidate-id"),
    prediction_json: str | None = typer.Option(None, "--prediction-json"),
    data_dir: str | None = typer.Option(None, "--data-dir"),
    force_rebuild: bool = typer.Option(False, "--force-rebuild"),
) -> None:
    config = _config(config_path)
    repository = _repository(config) if data_dir is None else DataRepository.from_dir(data_dir)
    rows = trace_sample_cases(config, repository, prediction_json=prediction_json, candidate_id=candidate_id, force_rebuild=force_rebuild)
    console.print({"rows": len(rows), "path": str(config.paths.artifact_dir / "final_review" / candidate_id / "trace_sample_cases.json")})


@app.command("trace-completeness-report")
def trace_completeness_report_cli(
    config_path: str = "configs/demo.yaml",
    prediction_json: str | None = typer.Option(None, "--prediction-json"),
    candidate_id: str = typer.Option("all_nonmarket_candidate", "--candidate-id"),
) -> None:
    config = _config(config_path)
    payload = trace_completeness_report(config, prediction_json=prediction_json, candidate_id=candidate_id)
    console.print(payload)


@app.command("artifact-consistency-check")
def artifact_consistency_check_cli(
    candidate_id: str = typer.Option("all_nonmarket_candidate", "--candidate-id"),
    config_path: str = "configs/demo.yaml",
) -> None:
    config = _config(config_path)
    payload = artifact_consistency_check(config, candidate_id=candidate_id)
    console.print(payload)


@app.command("weak-slice-deep-dive")
def weak_slice_deep_dive_cli(
    candidate_id: str = typer.Option("all_nonmarket_candidate", "--candidate-id"),
    config_path: str = "configs/demo.yaml",
) -> None:
    config = _config(config_path)
    rows = weak_slice_deep_dive(config, candidate_id=candidate_id)
    console.print({"rows": len(rows), "path": str(config.paths.artifact_dir / "final_review" / candidate_id / "weak_slice_deep_dive.json")})


@app.command("update-final-candidate-review-report")
def update_final_candidate_review_report_cli(
    candidate_id: str = typer.Option("all_nonmarket_candidate", "--candidate-id"),
    config_path: str = "configs/demo.yaml",
) -> None:
    config = _config(config_path)
    path = update_final_candidate_review_report(config, candidate_id=candidate_id)
    console.print({"report": str(path)})


@app.command("diversity-experiments")
def diversity_experiments_cli(
    candidate_id: str = typer.Option("all_nonmarket_candidate", "--candidate-id"),
    config_path: str = "configs/demo.yaml",
    data_dir: str | None = typer.Option(None, "--data-dir"),
    force_rebuild: bool = typer.Option(False, "--force-rebuild"),
) -> None:
    config = _config(config_path)
    repository = _repository(config) if data_dir is None else DataRepository.from_dir(data_dir)
    payload = run_diversity_experiments(config, repository, candidate_id=candidate_id, force_rebuild=force_rebuild)
    console.print(
        {
            "candidate_id": candidate_id,
            "best_variant": payload.get("best_variant", {}).get("variant"),
            "status": payload.get("manifest", {}).get("candidate_status"),
            "path": str(config.paths.artifact_dir / "diversity_experiments" / candidate_id / "DIVERSITY_EXPERIMENT_REVIEW_REPORT.md"),
        }
    )


@app.command("expert-opinion-specialization")
def expert_opinion_specialization_cli(
    candidate_id: str = typer.Option("all_nonmarket_candidate", "--candidate-id"),
    config_path: str = "configs/demo.yaml",
    data_dir: str | None = typer.Option(None, "--data-dir"),
    force_rebuild: bool = typer.Option(False, "--force-rebuild"),
) -> None:
    config = _config(config_path)
    repository = _repository(config) if data_dir is None else DataRepository.from_dir(data_dir)
    payload = run_expert_opinion_specialization(config, repository, candidate_id=candidate_id, force_rebuild=force_rebuild)
    console.print(
        {
            "candidate_id": candidate_id,
            "rows": {
                "input_domain": len(payload.get("expert_input_domain_audit", [])),
                "residualization": len(payload.get("expert_residualization_experiment", [])),
                "specialist_gate": len(payload.get("expert_specialist_gate_results", [])),
                "unique_hits": len(payload.get("expert_unique_hit_report", [])),
                "disagreement": len(payload.get("expert_disagreement_report", [])),
            },
            "path": str(config.paths.artifact_dir / "diversity_experiments" / candidate_id / "expert_opinion_specialization" / "EXPERT_OPINION_SPECIALIZATION_REPORT.md"),
        }
    )


@app.command("model-regime-comparison")
def model_regime_comparison_cli(
    candidate_id: str = typer.Option("all_nonmarket_candidate", "--candidate-id"),
    config_path: str = "configs/demo.yaml",
    data_dir: str | None = typer.Option(None, "--data-dir"),
    force_rebuild: bool = typer.Option(False, "--force-rebuild"),
) -> None:
    config = _config(config_path)
    repository = _repository(config) if data_dir is None else DataRepository.from_dir(data_dir)
    payload = model_regime_comparison(config, repository, candidate_id=candidate_id, force_rebuild=force_rebuild)
    console.print(
        {
            "candidate_id": candidate_id,
            "selected_previous_model": payload.get("manifest", {}).get("selected_previous_model_for_deltas"),
            "same_race_comparable": payload.get("manifest", {}).get("same_race_comparable"),
            "g1_race_count_current_set": payload.get("manifest", {}).get("g1_race_count_current_set"),
            "stayer_race_count_current_set": payload.get("manifest", {}).get("stayer_race_count_current_set"),
            "path": str(config.paths.artifact_dir / "model_regime_comparison" / "MODEL_REGIME_COMPARISON_REPORT.md"),
        }
    )


@app.command("yearly-model-regime-comparison")
def yearly_model_regime_comparison_cli(
    candidate_id: str = typer.Option("all_nonmarket_candidate", "--candidate-id"),
    config_path: str = "configs/demo.yaml",
    data_dir: str | None = typer.Option(None, "--data-dir"),
    force_rebuild: bool = typer.Option(False, "--force-rebuild"),
) -> None:
    config = _config(config_path)
    repository = _repository(config) if data_dir is None else DataRepository.from_dir(data_dir)
    payload = yearly_model_regime_comparison(config, repository, candidate_id=candidate_id, force_rebuild=force_rebuild)
    console.print(
        {
            "candidate_id": candidate_id,
            "requested_years": payload.get("manifest", {}).get("requested_years"),
            "available_years": payload.get("manifest", {}).get("available_years_in_oof"),
            "missing_years": payload.get("manifest", {}).get("missing_years"),
            "path": str(config.paths.artifact_dir / "model_regime_comparison" / "yearly_2022_2025" / "YEARLY_MODEL_REGIME_COMPARISON_REPORT.md"),
        }
    )


@app.command("historical-model-yearly-comparison")
def historical_model_yearly_comparison_cli(
    candidate_id: str = typer.Option("all_nonmarket_candidate", "--candidate-id"),
    config_path: str = "configs/demo.yaml",
    data_dir: str | None = typer.Option(None, "--data-dir"),
    force_rebuild: bool = typer.Option(False, "--force-rebuild"),
) -> None:
    config = _config(config_path)
    repository = _repository(config) if data_dir is None else DataRepository.from_dir(data_dir)
    payload = historical_model_yearly_comparison(config, repository, candidate_id=candidate_id, force_rebuild=force_rebuild)
    console.print(
        {
            "candidate_id": candidate_id,
            "requested_years": payload.get("manifest", {}).get("requested_years"),
            "available_years": payload.get("manifest", {}).get("available_years_in_oof"),
            "missing_years": payload.get("manifest", {}).get("missing_years"),
            "same_race_comparable_models": len(payload.get("manifest", {}).get("same_race_comparable_models", [])),
            "reference_only_model_count": payload.get("manifest", {}).get("reference_only_model_count"),
            "path": str(config.paths.artifact_dir / "model_regime_comparison" / "historical_yearly_2022_2025" / "HISTORICAL_MODEL_YEARLY_COMPARISON_REPORT.md"),
        }
    )


@app.command("next-focus-experiments")
def next_focus_experiments_cli(
    candidate_id: str = typer.Option("all_nonmarket_candidate", "--candidate-id"),
    config_path: str = "configs/demo.yaml",
    data_dir: str | None = typer.Option(None, "--data-dir"),
    force_rebuild: bool = typer.Option(False, "--force-rebuild"),
) -> None:
    config = _config(config_path)
    repository = _repository(config) if data_dir is None else DataRepository.from_dir(data_dir)
    payload = run_next_focus_experiments(config, repository, candidate_id=candidate_id, force_rebuild=force_rebuild)
    console.print(
        {
            "candidate_id": candidate_id,
            "status": payload.get("manifest", {}).get("candidate_status"),
            "best_form": payload.get("next_focus_variant_comparison", {}).get("best_form_risk_gate", {}).get("variant_id"),
            "best_combined": payload.get("next_focus_variant_comparison", {}).get("best_combined_variant", {}).get("variant_id"),
            "path": str(config.paths.artifact_dir / "diversity_experiments" / candidate_id / "next_focus" / "NEXT_FOCUS_EXPERIMENT_REVIEW_REPORT.md"),
        }
    )


@app.command("trace-prediction")
def trace_prediction_cli(
    prediction_json: str | None = typer.Option(None, "--prediction-json"),
    race_id: str | None = typer.Option(None, "--race-id"),
    as_of: str | None = typer.Option(None, "--as-of"),
    bundle_id: str | None = typer.Option(None, "--bundle-id"),
    config_path: str = "configs/demo.yaml",
    data_dir: str | None = typer.Option(None, "--data-dir"),
) -> None:
    config = _config(config_path)
    resolved_prediction = prediction_json
    if resolved_prediction is None and race_id is None and as_of is None:
        resolved_prediction = str(latest_prediction_json(config.paths.report_dir))
    bundle = _prediction_bundle_from_inputs(
        config=config,
        race_id=race_id,
        as_of=as_of,
        bundle_id=bundle_id,
        prediction_json=resolved_prediction,
        data_dir=data_dir,
    )
    output_dir = candidate_trace_root(config, bundle.prediction_id)
    paths = build_prediction_trace_report(bundle, output_dir)
    build_trace_dashboard(output_dir)
    console.print({key: str(value) for key, value in paths.items()})


@app.command("trace-counterfactual")
def trace_counterfactual_cli(
    horse_id: str = typer.Option(..., "--horse-id"),
    prediction_json: str | None = typer.Option(None, "--prediction-json"),
    race_id: str | None = typer.Option(None, "--race-id"),
    as_of: str | None = typer.Option(None, "--as-of"),
    bundle_id: str | None = typer.Option(None, "--bundle-id"),
    config_path: str = "configs/demo.yaml",
    data_dir: str | None = typer.Option(None, "--data-dir"),
) -> None:
    config = _config(config_path)
    resolved_prediction = prediction_json
    if resolved_prediction is None and race_id is None and as_of is None:
        resolved_prediction = str(latest_prediction_json(config.paths.report_dir))
    bundle = _prediction_bundle_from_inputs(
        config=config,
        race_id=race_id,
        as_of=as_of,
        bundle_id=bundle_id,
        prediction_json=resolved_prediction,
        data_dir=data_dir,
    )
    output_dir = candidate_trace_root(config, bundle.prediction_id)
    paths = counterfactual_ablation(bundle, horse_id=horse_id, output_dir=output_dir)
    build_trace_dashboard(output_dir)
    console.print({key: str(value) for key, value in paths.items()})


@app.command("perturbation-test")
def perturbation_test_cli(
    prediction_json: str | None = typer.Option(None, "--prediction-json"),
    race_id: str | None = typer.Option(None, "--race-id"),
    as_of: str | None = typer.Option(None, "--as-of"),
    bundle_id: str | None = typer.Option(None, "--bundle-id"),
    config_path: str = "configs/demo.yaml",
    data_dir: str | None = typer.Option(None, "--data-dir"),
    all_horses: bool = typer.Option(False, "--all-horses"),
    sample_races: int | None = typer.Option(None, "--sample-races"),
    candidate_id: str = typer.Option("all_nonmarket_candidate", "--candidate-id"),
    force_rebuild: bool = typer.Option(False, "--force-rebuild"),
) -> None:
    config = _config(config_path)
    resolved_prediction = prediction_json
    if resolved_prediction is None and race_id is None and as_of is None:
        resolved_prediction = str(latest_prediction_json(config.paths.report_dir))
    bundle = _prediction_bundle_from_inputs(
        config=config,
        race_id=race_id,
        as_of=as_of,
        bundle_id=bundle_id,
        prediction_json=resolved_prediction,
        data_dir=data_dir,
    )
    output_dir = candidate_trace_root(config, bundle.prediction_id)
    paths = build_perturbation_report(bundle, output_dir)
    if all_horses or sample_races is not None:
        repository = _repository(config) if data_dir is None else DataRepository.from_dir(data_dir)
        perturbation_test_matrix(
            config,
            repository,
            prediction_json=resolved_prediction,
            all_horses=all_horses,
            sample_races=sample_races,
            candidate_id=candidate_id,
            force_rebuild=force_rebuild,
        )
    build_trace_dashboard(output_dir)
    console.print({key: str(value) for key, value in paths.items()})


@app.command("model-structure-report")
def model_structure_report_cli(
    candidate_id: str | None = typer.Option(None, "--candidate-id"),
    bundle_id: str | None = typer.Option(None, "--bundle-id"),
    prediction_json: str | None = typer.Option(None, "--prediction-json"),
    config_path: str = "configs/demo.yaml",
) -> None:
    config = _config(config_path)
    resolved_prediction = prediction_json or str(latest_prediction_json(config.paths.report_dir))
    bundle = _prediction_bundle_from_inputs(config=config, prediction_json=resolved_prediction)
    candidate_manifest = None
    if candidate_id is not None:
        manifest_path = config.paths.artifact_dir / "candidates" / candidate_id / "manifest.json"
        if manifest_path.exists():
            candidate_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    elif bundle_id is not None:
        candidate_manifest = {"bundle_id": bundle_id}
    output_dir = candidate_trace_root(config, bundle.prediction_id)
    paths = build_model_structure_report(bundle, output_dir=output_dir, candidate_manifest=candidate_manifest)
    build_trace_dashboard(output_dir)
    console.print({key: str(value) for key, value in paths.items()})


@app.command("demo")
def demo(config_path: str = "configs/demo.yaml") -> None:
    config = _config(config_path)
    dataset = generate_synthetic_dataset()
    dataset.write(config.paths.data_dir)
    repository = _repository(config)
    latest_race = repository.tables["races"].sort_values("post_time").iloc[-1]
    cutoff = (pd.Timestamp(latest_race["post_time"]) - pd.Timedelta(minutes=1)).to_pydatetime()
    bundle_path, summary = _train_bundle(config, repository, cutoff=cutoff)
    loaded = _load_runtime_bundle(config, cutoff, model_path=str(bundle_path))
    pipeline = KeibaAIPipeline(
        config,
        repository,
        integrator=loaded.integrator,
        experts=loaded.experts,
        bundle_id=loaded.manifest.bundle_id,
        model_manifest_hash=stable_hash(loaded.manifest.model_dump(mode="json")),
        training_data_max_available_at=loaded.manifest.training_data_max_available_at,
        feature_manifest=loaded.feature_manifest,
    )
    bundle = pipeline.predict(str(latest_race["race_id"]), cutoff)
    console.print(summary)
    console.print(f"Bundle: {bundle_path}")
    console.print(f"JSON: {config.paths.report_dir / f'{bundle.prediction_id}.json'}")
    console.print(f"HTML: {config.paths.report_dir / f'{bundle.prediction_id}.html'}")


@app.command("serve")
def serve(config_path: str = "configs/demo.yaml", host: str = "127.0.0.1", port: int = 8000) -> None:
    import uvicorn

    uvicorn.run(create_app(config_path=config_path), host=host, port=port)


@app.command("intuition-crawl-sources")
def intuition_crawl_sources_cli(
    source_config_path: str = "configs/intuition_sources.yaml",
    crawler_policy_path: str = "configs/crawler_policy.yaml",
    url_list_path: str = typer.Option(..., "--url-list-path"),
    output_csv: str = typer.Option("artifacts/intuition/crawl_summary.csv", "--output-csv"),
) -> None:
    rows = run_crawl_sources(
        source_config_path=source_config_path,
        crawler_policy_path=crawler_policy_path,
        url_list_path=url_list_path,
        output_csv=output_csv,
    )
    console.print({"rows": rows, "path": output_csv})


@app.command("intuition-ingest-documents")
def intuition_ingest_documents_cli(
    input_jsonl: str = typer.Option(..., "--input-jsonl"),
    memory_path: str = typer.Option("artifacts/intuition/memory/intuition_memory.sqlite", "--memory-path"),
    output_summary: str = typer.Option("artifacts/intuition/document_ingestion_summary.json", "--output-summary"),
) -> None:
    rows = run_ingest_documents(
        input_jsonl=input_jsonl,
        memory_path=memory_path,
        output_summary=output_summary,
    )
    console.print({"rows": rows, "path": output_summary})


@app.command("intuition-build-memory")
def intuition_build_memory_cli(
    horse_context_csv: str = typer.Option(..., "--horse-context-csv"),
    race_context_csv: str = typer.Option(..., "--race-context-csv"),
    memory_path: str = typer.Option("artifacts/intuition/memory/intuition_memory.sqlite", "--memory-path"),
    output_summary: str = typer.Option("artifacts/intuition/embedding_build_summary.json", "--output-summary"),
) -> None:
    counts = run_build_memory(
        horse_context_csv=horse_context_csv,
        race_context_csv=race_context_csv,
        memory_path=memory_path,
        output_summary=output_summary,
    )
    console.print({"counts": counts, "path": output_summary})


@app.command("intuition-make-preference-tasks")
def intuition_make_preference_tasks_cli(
    horse_context_csv: str = typer.Option(..., "--horse-context-csv"),
    output_csv: str = typer.Option("artifacts/intuition/preference_tasks.csv", "--output-csv"),
    question_type: str = typer.Option("hidden_upside", "--question-type"),
) -> None:
    rows = run_make_preference_tasks(
        horse_context_csv=horse_context_csv,
        output_csv=output_csv,
        question_type=question_type,
    )
    console.print({"rows": rows, "path": output_csv})


@app.command("intuition-score-race")
def intuition_score_race_cli(
    race_id: str = typer.Option(..., "--race-id"),
    horse_context_csv: str = typer.Option(..., "--horse-context-csv"),
    race_context_csv: str = typer.Option(..., "--race-context-csv"),
    output_path: str = typer.Option("artifacts/intuition/intuition_scores.csv", "--output-path"),
    memory_path: str | None = typer.Option(None, "--memory-path"),
    top_k: int = typer.Option(10, "--top-k"),
) -> None:
    rows = run_score_race(
        race_id=race_id,
        horse_context_csv=horse_context_csv,
        race_context_csv=race_context_csv,
        output_path=output_path,
        memory_path=memory_path,
        top_k=top_k,
    )
    console.print({"rows": rows, "path": output_path})


def main() -> None:
    app()


if __name__ == "__main__":
    main()
