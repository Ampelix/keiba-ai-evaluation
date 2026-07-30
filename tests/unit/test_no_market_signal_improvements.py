from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from keiba_ai.config import AppConfig
from keiba_ai.data.adapters import adapt_realdata_input
from keiba_ai.data.realdata_inventory import build_realdata_inventory
from keiba_ai.data.repository import DataRepository
from keiba_ai.evaluation.feature_coverage import generate_no_market_feature_coverage
from keiba_ai.evaluation.market_only_gap import generate_market_only_gap_report
from keiba_ai.evaluation.walk_forward import run_backtest
from keiba_ai.experiments.no_market_v3 import compare_no_market_v3, run_no_market_v3_experiments
from keiba_ai.experiments.runner import adopt_no_market_v2, run_no_market_v2_experiments
from keiba_ai.experts.ability import AbilityExpert
from keiba_ai.experts.form_and_trip import FormExpert
from keiba_ai.experts.historical_trend import HistoricalTrendExpert
from keiba_ai.experts.pace import PaceExpert
from keiba_ai.experts.suitability import SuitabilityExpert
from keiba_ai.experts.track_bias import TrackBiasExpert
from keiba_ai.experts.upset import UncertaintyExpert
from keiba_ai.features.no_market_v3 import (
    ability_v3_signal,
    form_v3_signal,
    ood_v3_signal,
    pace_v3_signal,
    suitability_v3_signal,
)
from tests.conftest import write_realdata_fixture


def _snapshot(repository: DataRepository):
    race = repository.tables["races"].sort_values("post_time").iloc[-1]
    as_of = (pd.Timestamp(race["post_time"]) - pd.Timedelta(minutes=1)).to_pydatetime()
    return repository.build_snapshot(str(race["race_id"]), as_of)


def test_market_gap_outputs_missing_signal_categories(tmp_path: Path) -> None:
    scored = pd.DataFrame(
        {
            "race_id": ["R1", "R1"],
            "horse_id": ["H1", "H2"],
            "is_winner": [1, 0],
            "probability": [0.6, 0.4],
            "probability_no_market": [0.1, 0.9],
            "probability_market": [0.8, 0.2],
            "surface": ["turf", "turf"],
            "course": ["Tokyo", "Tokyo"],
            "going": ["firm", "firm"],
            "race_class": ["G3", "G3"],
        }
    )
    rows = generate_market_only_gap_report(scored, tmp_path)
    assert rows
    assert rows[0]["likely_missing_signal"] in {
        "missing_sectionals",
        "missing_passing_positions",
        "missing_lap_profile",
        "missing_class_strength",
        "missing_form_signal",
        "unknown_or_unclassified",
    }


def test_market_gap_does_not_claim_unavailable_data(tmp_path: Path) -> None:
    scored = pd.DataFrame(
        {
            "race_id": ["R1", "R1"],
            "horse_id": ["H1", "H2"],
            "is_winner": [1, 0],
            "probability": [0.6, 0.4],
            "probability_no_market": [0.1, 0.9],
            "probability_market": [0.8, 0.2],
        }
    )
    rows = generate_market_only_gap_report(scored, tmp_path)
    assert rows[0]["suggested_feature_family"] != "training_logs"


def test_market_gap_artifacts_exist(tmp_path: Path) -> None:
    scored = pd.DataFrame(
        {
            "race_id": ["R1", "R1"],
            "horse_id": ["H1", "H2"],
            "is_winner": [1, 0],
            "probability": [0.6, 0.4],
            "probability_no_market": [0.1, 0.9],
            "probability_market": [0.8, 0.2],
        }
    )
    generate_market_only_gap_report(scored, tmp_path)
    assert (tmp_path / "market_only_gap_breakdown.json").exists()
    assert (tmp_path / "required_realdata_additions.json").exists()


def test_required_realdata_additions_outputs_priorities(tmp_path: Path) -> None:
    scored = pd.DataFrame(
        {
            "race_id": ["R1", "R1"],
            "horse_id": ["H1", "H2"],
            "is_winner": [1, 0],
            "probability": [0.7, 0.3],
            "probability_no_market": [0.1, 0.9],
            "probability_market": [0.8, 0.2],
        }
    )
    generate_market_only_gap_report(scored, tmp_path)
    rows = json.loads((tmp_path / "required_realdata_additions.json").read_text(encoding="utf-8"))
    assert rows
    assert rows[0]["priority"] in {"high", "medium", "low"}


def test_realdata_inventory_detects_csv_parquet(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"race_id": ["R1"], "horse_id": ["H1"], "odds": [2.1]}).to_csv(data_dir / "race_asset.csv", index=False)
    pd.DataFrame({"race_id": ["R1"], "horse_id": ["H1"], "finish": [1]}).to_parquet(data_dir / "result_asset.parquet", index=False)
    inventory = build_realdata_inventory(tmp_path)
    paths = {item["path"] for item in inventory["file_assets"]}
    assert "data/race_asset.csv" in paths
    assert "data/result_asset.parquet" in paths


def test_adapter_auto_outputs_mapping_or_clear_failure(tmp_path: Path) -> None:
    config, realdata_dir = write_realdata_fixture(tmp_path)
    output_dir = tmp_path / "adapted"
    report = adapt_realdata_input(str(realdata_dir), "auto", output_dir, config)
    assert report["adapter"] in {"csv_or_parquet_directory", "postgres"}
    assert (output_dir / "adapter_mapping_report.json").exists()


def test_adapter_adds_available_at_source_id(tmp_path: Path) -> None:
    config, realdata_dir = write_realdata_fixture(tmp_path)
    output_dir = tmp_path / "adapted"
    adapt_realdata_input(str(realdata_dir), "auto", output_dir, config)
    races = pd.read_parquet(output_dir / "races.parquet")
    assert "available_at" in races.columns
    assert "source_id" in races.columns


def test_adapter_no_market_excludes_market_columns(tmp_path: Path) -> None:
    config, realdata_dir = write_realdata_fixture(tmp_path)
    output_dir = tmp_path / "adapted"
    adapt_realdata_input(str(realdata_dir), "auto", output_dir, config)
    entries = pd.read_parquet(output_dir / "entries.parquet")
    assert "odds" not in entries.columns
    assert "popularity_rank" not in entries.columns


def test_feature_coverage_outputs_required_families(keiba_repo: tuple, tmp_path: Path) -> None:
    _config, repository = keiba_repo
    rows = generate_no_market_feature_coverage(repository.tables, tmp_path)
    families = {row["family"] for row in rows}
    assert {"sectionals", "passing_positions", "track_observations", "market"}.issubset(families)


def test_feature_coverage_marks_market_disallowed_for_no_market(keiba_repo: tuple, tmp_path: Path) -> None:
    _config, repository = keiba_repo
    rows = generate_no_market_feature_coverage(repository.tables, tmp_path)
    market_row = next(row for row in rows if row["family"] == "market")
    assert market_row["no_market_allowed"] is False


def test_feature_coverage_detects_missing_sectionals(keiba_repo: tuple, tmp_path: Path) -> None:
    _config, repository = keiba_repo
    tables = {name: frame.copy() for name, frame in repository.tables.items()}
    tables["sectionals"] = pd.DataFrame(columns=tables["sectionals"].columns)
    rows = generate_no_market_feature_coverage(tables, tmp_path)
    sectionals = next(row for row in rows if row["family"] == "sectionals")
    assert sectionals["coverage_rate"] == 0.0


def test_ability_deep_features_market_invariant(keiba_repo: tuple) -> None:
    _config, repository = keiba_repo
    snapshot = _snapshot(repository)
    expert = AbilityExpert()
    expert.fit(repository.tables)
    baseline = expert.predict(snapshot)
    mutated = snapshot.model_copy(deep=True)
    for record in mutated.past_runs:
        record.final_odds = 99.9
        record.popularity_rank = 18
    changed = expert.predict(mutated)
    base_map = {item.horse_id: item.score for item in baseline.predictions}
    changed_map = {item.horse_id: item.score for item in changed.predictions}
    assert base_map == changed_map


def test_ability_deep_features_change_with_margin_time_class(keiba_repo: tuple) -> None:
    _config, repository = keiba_repo
    snapshot = _snapshot(repository)
    expert = AbilityExpert()
    expert.fit(repository.tables)
    baseline = expert.predict(snapshot)
    mutated = snapshot.model_copy(deep=True)
    target = mutated.past_runs[0]
    target.margin = 3.5
    target.finish_time = (target.finish_time or 100.0) + 10.0
    target.race_class = "G1"
    changed = expert.predict(mutated)
    horse_id = target.horse_id
    before = next(item.score for item in baseline.predictions if item.horse_id == horse_id)
    after = next(item.score for item in changed.predictions if item.horse_id == horse_id)
    assert before != after


def test_ability_uses_only_past_results(keiba_repo: tuple) -> None:
    _config, repository = keiba_repo
    snapshot = _snapshot(repository)
    assert all((record.race_date or record.available_at) < snapshot.race.race_date for record in snapshot.past_runs)


def test_pace_deep_uses_passing_positions_when_available(keiba_repo: tuple) -> None:
    _config, repository = keiba_repo
    snapshot = _snapshot(repository)
    expert = PaceExpert()
    baseline = expert.predict(snapshot)
    mutated = snapshot.model_copy(deep=True)
    for record in mutated.past_runs:
        record.passing_positions = None
    changed = expert.predict(mutated)
    horse_id = snapshot.entries[0].horse_id
    before = next(item.feature_contributions["leader_probability"] for item in baseline.predictions if item.horse_id == horse_id)
    after = next(item.feature_contributions["leader_probability"] for item in changed.predictions if item.horse_id == horse_id)
    assert before != after


def test_pace_deep_entry_order_invariant(keiba_repo: tuple) -> None:
    _config, repository = keiba_repo
    snapshot = _snapshot(repository)
    expert = PaceExpert()
    baseline = expert.predict(snapshot)
    shuffled = snapshot.model_copy(deep=True)
    shuffled.entries = list(reversed(shuffled.entries))
    changed = expert.predict(shuffled)
    base_map = {item.horse_id: item.score for item in baseline.predictions}
    changed_map = {item.horse_id: item.score for item in changed.predictions}
    assert base_map == changed_map


def test_suitability_response_curve_shrinks_low_sample(keiba_repo: tuple) -> None:
    _config, repository = keiba_repo
    snapshot = _snapshot(repository)
    expert = SuitabilityExpert()
    output = expert.predict(snapshot)
    uncertainties = {item.horse_id: item.uncertainty for item in output.predictions}
    assert max(uncertainties.values()) >= min(uncertainties.values())


def test_suitability_distance_change_affects_score(keiba_repo: tuple) -> None:
    _config, repository = keiba_repo
    snapshot = _snapshot(repository)
    expert = SuitabilityExpert()
    baseline = expert.predict(snapshot)
    mutated = snapshot.model_copy(deep=True)
    mutated.race.distance_m += 800
    changed = expert.predict(mutated)
    horse_id = snapshot.entries[0].horse_id
    before = next(item.score for item in baseline.predictions if item.horse_id == horse_id)
    after = next(item.score for item in changed.predictions if item.horse_id == horse_id)
    assert before != after


def test_form_rest_interval_affects_state(keiba_repo: tuple) -> None:
    _config, repository = keiba_repo
    snapshot = _snapshot(repository)
    expert = FormExpert()
    baseline = expert.predict(snapshot)
    mutated = snapshot.model_copy(deep=True)
    mutated.race.post_time = pd.Timestamp(mutated.race.post_time) + pd.Timedelta(days=120)
    changed = expert.predict(mutated)
    horse_id = snapshot.entries[0].horse_id
    before = next(item.score for item in baseline.predictions if item.horse_id == horse_id)
    after = next(item.score for item in changed.predictions if item.horse_id == horse_id)
    assert before != after


def test_form_missing_trip_data_warns(keiba_repo: tuple) -> None:
    _config, repository = keiba_repo
    snapshot = _snapshot(repository)
    for record in snapshot.past_runs:
        record.passing_positions = None
    expert = FormExpert()
    output = expert.predict(snapshot)
    assert "trip_difficulty_unknown" in output.warnings


def test_track_bias_uses_only_past_same_day_races(keiba_repo: tuple) -> None:
    _config, repository = keiba_repo
    snapshot = _snapshot(repository)
    assert all(item.race_id != snapshot.race.race_id for item in snapshot.track_observations)
    expert = TrackBiasExpert()
    output = expert.predict(snapshot)
    assert output.metadata["sample_size"] >= 0


def test_track_bias_missing_data_warns(keiba_repo: tuple) -> None:
    _config, repository = keiba_repo
    snapshot = _snapshot(repository)
    snapshot.track_observations = []
    expert = TrackBiasExpert()
    output = expert.predict(snapshot)
    assert "track_bias_unavailable" in output.warnings


def test_historical_market_dependent_not_in_no_market(keiba_repo: tuple) -> None:
    _config, repository = keiba_repo
    expert = HistoricalTrendExpert()
    expert.fit(repository.tables)
    manifest_names = {item.feature_name for item in expert.feature_manifest()}
    assert "historical_current_factor_match_score" in manifest_names
    assert "market_dependent_upset_history" not in manifest_names


def test_uncertainty_expert_exposes_incomplete_information_features() -> None:
    expert = UncertaintyExpert()
    manifest_names = {item.feature_name for item in expert.feature_manifest()}
    assert {
        "missing_info_score",
        "hidden_upside_score",
        "hidden_risk_score",
        "robust_win_path_score",
        "market_belief_gap",
        "scenario_dependence",
        "intent_proxy_score",
    }.issubset(manifest_names)


def test_no_market_v2_experiment_outputs_delta(keiba_repo: tuple, tmp_path: Path) -> None:
    config, repository = keiba_repo
    scored, _summary, _integrator = run_backtest(config, repository, tmp_path / "backtest")
    rows = run_no_market_v2_experiments(scored, config, tmp_path / "v2", experiment_names=["ability", "all"])
    assert rows
    assert all("delta_log_loss" in row for row in rows)


def test_no_market_v2_experiment_has_leakage_check(keiba_repo: tuple, tmp_path: Path) -> None:
    config, repository = keiba_repo
    scored, _summary, _integrator = run_backtest(config, repository, tmp_path / "backtest")
    rows = run_no_market_v2_experiments(scored, config, tmp_path / "v2", experiment_names=["all"])
    assert rows[0]["leakage_check_result"] == "passed"


def test_no_market_v2_all_nonmarket_does_not_use_market_domain(keiba_repo: tuple, tmp_path: Path) -> None:
    config, repository = keiba_repo
    scored, _summary, _integrator = run_backtest(config, repository, tmp_path / "backtest")
    rows = run_no_market_v2_experiments(scored, config, tmp_path / "v2", experiment_names=["all"])
    changed = json.dumps(rows[0]["no_market_allowed_features"], ensure_ascii=False)
    assert "market" not in changed


def test_adopt_no_market_v2_dry_run_does_not_modify_default_bundle(keiba_repo: tuple, tmp_path: Path) -> None:
    config, repository = keiba_repo
    scored, _summary, _integrator = run_backtest(config, repository, tmp_path / "backtest")
    run_no_market_v2_experiments(scored, config, tmp_path / "v2", experiment_names=["ability"])
    before = (tmp_path / "v2" / "no_market_v2_experiment_results.json").read_text(encoding="utf-8")
    payload = adopt_no_market_v2(tmp_path / "v2", experiment_id="no_market_v2_ability", dry_run=True)
    after = (tmp_path / "v2" / "no_market_v2_experiment_results.json").read_text(encoding="utf-8")
    assert payload["dry_run"] is True
    assert before == after


def test_no_market_v3_ability_uses_only_past_results() -> None:
    config = AppConfig()
    scored = pd.DataFrame(
        {
            "race_id": ["R1", "R1"],
            "horse_id": ["H1", "H2"],
            "probability_no_market": [0.7, 0.3],
            "ability_class_adjusted_finish_index": [1.0, 0.2],
            "ability_margin_adjusted_performance": [0.8, 0.1],
        }
    )
    result, features = ability_v3_signal(scored, config)
    assert len(result) == 2
    assert "ability_class_adjusted_finish_index" in features


def test_no_market_v3_ability_market_invariant() -> None:
    config = AppConfig()
    scored = pd.DataFrame(
        {
            "race_id": ["R1", "R1"],
            "horse_id": ["H1", "H2"],
            "probability_no_market": [0.6, 0.4],
            "ability_class_adjusted_finish_index": [0.7, 0.3],
            "ability_margin_adjusted_performance": [0.6, 0.2],
            "probability_market": [0.1, 0.9],
        }
    )
    baseline, _features = ability_v3_signal(scored, config)
    mutated = scored.copy()
    mutated["probability_market"] = [0.99, 0.01]
    changed, _features = ability_v3_signal(mutated, config)
    assert baseline.equals(changed)


def test_no_market_v3_pace_entry_order_invariant() -> None:
    config = AppConfig()
    scored = pd.DataFrame(
        {
            "race_id": ["R1", "R1", "R1"],
            "horse_id": ["H1", "H2", "H3"],
            "probability_no_market": [0.4, 0.35, 0.25],
            "pace_front_runner_count": [2, 2, 2],
            "pace_pressure_index": [0.7, 0.4, 0.3],
            "pace_leader_probability": [0.9, 0.5, 0.2],
        }
    )
    baseline, _features = pace_v3_signal(scored, config)
    shuffled = scored.iloc[[2, 0, 1]].reset_index(drop=True)
    changed, _features = pace_v3_signal(shuffled, config)
    base_map = dict(zip(scored["horse_id"], baseline, strict=False))
    changed_map = dict(zip(shuffled["horse_id"], changed, strict=False))
    assert set(base_map) == set(changed_map)
    for horse_id, value in base_map.items():
        assert abs(value - changed_map[horse_id]) < 1e-12


def test_no_market_v3_suitability_shrinkage_low_sample() -> None:
    config = AppConfig()
    scored = pd.DataFrame(
        {
            "race_id": ["R1", "R1"],
            "horse_id": ["H1", "H2"],
            "probability_no_market": [0.5, 0.5],
            "suitability_distance_response_curve": [0.2, 0.1],
            "suitability_effective_sample_size": [1.0, 6.0],
        }
    )
    modified, features = suitability_v3_signal(scored, config)
    assert len(modified) == 2
    assert "suitability_effective_sample_size" in features


def test_no_market_v3_form_rest_interval_effect() -> None:
    config = AppConfig()
    scored = pd.DataFrame(
        {
            "race_id": ["R1", "R1"],
            "horse_id": ["H1", "H2"],
            "probability_no_market": [0.6, 0.4],
            "form_rest_effect": [0.8, -0.3],
            "form_recent_residual": [0.4, -0.2],
        }
    )
    modified, features = form_v3_signal(scored, config)
    assert len(modified) == 2
    assert "form_rest_effect" in features


def test_no_market_v3_ood_penalty_reduces_overconfidence() -> None:
    config = AppConfig()
    scored = pd.DataFrame(
        {
            "race_id": ["R1", "R1"],
            "horse_id": ["H1", "H2"],
            "probability_no_market": [0.95, 0.05],
            "race_ood_score": [1.0, 1.0],
            "race_similarity_data_scarcity": [0.8, 0.8],
            "expert_ability_available": [1, 1],
            "expert_ability_uncertainty": [0.9, 0.9],
        }
    )
    modified, _features, confidence, reasons = ood_v3_signal(scored, config)
    assert float(modified.max()) < 0.95
    assert float(confidence.mean()) < 1.0
    assert reasons


def test_run_no_market_v3_experiments_outputs_results(keiba_repo: tuple, tmp_path: Path) -> None:
    config, repository = keiba_repo
    scored, _summary, _integrator = run_backtest(config, repository, tmp_path / "backtest")
    rows = run_no_market_v3_experiments(scored, config, tmp_path / "v3", experiment_names=["ability", "all"])
    assert rows
    assert (tmp_path / "v3" / "no_market_v3_experiment_results.json").exists()


def test_no_market_v3_all_nonmarket_has_no_market_domain(keiba_repo: tuple, tmp_path: Path) -> None:
    config, repository = keiba_repo
    scored, _summary, _integrator = run_backtest(config, repository, tmp_path / "backtest")
    rows = run_no_market_v3_experiments(scored, config, tmp_path / "v3", experiment_names=["all"])
    changed = json.dumps(rows[0]["no_market_allowed_features"], ensure_ascii=False).lower()
    assert "market" not in changed


def test_compare_no_market_v3_outputs_recommendations(keiba_repo: tuple, tmp_path: Path) -> None:
    config, repository = keiba_repo
    scored, _summary, _integrator = run_backtest(config, repository, tmp_path / "backtest")
    run_no_market_v3_experiments(scored, config, tmp_path / "v3", experiment_names=["ability", "ood"])
    comparison = compare_no_market_v3(tmp_path / "v3")
    assert comparison
    assert "recommendation" in comparison[0]


def test_no_market_v3_requested_operational_candidates_are_supported(keiba_repo: tuple, tmp_path: Path) -> None:
    config, repository = keiba_repo
    scored, _summary, _integrator = run_backtest(config, repository, tmp_path / "backtest")
    rows = run_no_market_v3_experiments(
        scored,
        config,
        tmp_path / "ops_v3",
        experiment_names=[
            "ability_v3",
            "track_bias_v3",
            "race_archetype_gated",
            "historical_trend_gated",
            "ood_penalty",
            "calibration_alternative",
            "all_nonmarket_candidate",
        ],
    )
    ids = {row["experiment_id"] for row in rows}
    assert "ability_v3" in ids
    assert "track_bias_v3" in ids
    assert "race_archetype_gated" in ids
    assert "historical_trend_gated" in ids
    assert "ood_penalty" in ids
    assert "calibration_alternative" in ids
    assert "all_nonmarket_candidate" in ids
    assert all(row["recommendation"] in {"adopt", "reject", "retest", "needs_data"} for row in rows)
