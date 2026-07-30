from __future__ import annotations

import json


def test_slice_metrics_contains_required_bands(trained_bundle: tuple) -> None:
    config, _repository, _bundle_path = trained_bundle
    content = (config.paths.artifact_dir / "backtests" / "latest" / "slice_metrics.csv").read_text(encoding="utf-8")
    for label in ["ood_band", "upset_risk_band", "market_entropy_band", "scenario_uncertainty_band", "favorite_strength_band"]:
        assert label in content


def test_ablation_results_are_measured_not_just_planned(trained_bundle: tuple) -> None:
    config, _repository, _bundle_path = trained_bundle
    rows = json.loads((config.paths.artifact_dir / "backtests" / "latest" / "ablation_results.json").read_text(encoding="utf-8"))
    assert rows
    assert all("delta_vs_full_log_loss" in row for row in rows)


def test_error_analysis_outputs_failure_modes(trained_bundle: tuple) -> None:
    config, _repository, _bundle_path = trained_bundle
    rows = json.loads((config.paths.artifact_dir / "backtests" / "latest" / "error_cases.json").read_text(encoding="utf-8"))
    assert rows
    assert all("suspected_failure_modes" in row for row in rows)


def test_expert_contribution_outputs_all_experts(trained_bundle: tuple) -> None:
    config, _repository, _bundle_path = trained_bundle
    rows = json.loads((config.paths.artifact_dir / "backtests" / "latest" / "expert_contribution.json").read_text(encoding="utf-8"))
    names = {row["expert_name"] for row in rows}
    for name in ["ability", "pace", "market", "historical_trend"]:
        assert name in names


def test_family_slice_prior_artifact_exists_and_contains_families(trained_bundle: tuple) -> None:
    config, _repository, _bundle_path = trained_bundle
    payload = json.loads((config.paths.artifact_dir / "backtests" / "latest" / "family_slice_prior.json").read_text(encoding="utf-8"))
    assert payload["version"] == 1
    assert "families" in payload
    for name in ["ability", "pace", "market", "historical_trend"]:
        assert name in payload["families"]
        assert "slice_adjustments" in payload["families"][name]


def test_calibration_diagnosis_bins_are_valid(trained_bundle: tuple) -> None:
    config, _repository, _bundle_path = trained_bundle
    rows = json.loads((config.paths.artifact_dir / "backtests" / "latest" / "calibration_bins.json").read_text(encoding="utf-8"))
    assert rows
    assert all(0.0 <= row["average_predicted"] <= 1.0 for row in rows)


def test_ranking_metrics_include_mrr_and_ndcg(trained_bundle: tuple) -> None:
    config, _repository, _bundle_path = trained_bundle
    rows = json.loads((config.paths.artifact_dir / "backtests" / "latest" / "ranking_metrics.json").read_text(encoding="utf-8"))
    assert rows
    assert all("MRR" in row and "NDCG@3" in row for row in rows)


def test_scenario_evaluation_outputs_without_true_labels(trained_bundle: tuple) -> None:
    config, _repository, _bundle_path = trained_bundle
    rows = json.loads((config.paths.artifact_dir / "backtests" / "latest" / "scenario_evaluation.json").read_text(encoding="utf-8"))
    assert rows
    assert all("true_scenario_accuracy" in row for row in rows)


def test_improvement_advisor_outputs_prioritized_recommendations(trained_bundle: tuple) -> None:
    config, _repository, _bundle_path = trained_bundle
    rows = json.loads((config.paths.artifact_dir / "backtests" / "latest" / "improvement_recommendations.json").read_text(encoding="utf-8"))
    assert rows
    assert rows[0]["priority"] in {"critical", "high", "medium", "low"}


def test_evaluation_dashboard_contains_required_sections(trained_bundle: tuple) -> None:
    config, _repository, _bundle_path = trained_bundle
    html = (config.paths.artifact_dir / "backtests" / "latest" / "evaluation_dashboard.html").read_text(encoding="utf-8")
    for label in [
        "Overall Metrics",
        "Baseline Comparison",
        "Slice Metrics",
        "Ablation Results",
        "Error Analysis",
        "Expert Contribution",
        "Calibration Diagnosis",
        "Ranking Quality",
        "Scenario Evaluation",
        "No-market Diagnosis",
        "Market-only Gap Analysis",
        "Market-only Gap Breakdown",
        "No-market Feature Coverage",
        "Experiment Results",
        "No-market V2 Experiments",
        "No-market V3 Experiments",
        "Required Real Data Additions",
        "Improvement Recommendations",
    ]:
        assert label in html
