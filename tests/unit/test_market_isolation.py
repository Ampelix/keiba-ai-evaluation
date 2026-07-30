from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from keiba_ai.data.repository import DataRepository
from keiba_ai.models.bundle import load_model_bundle
from keiba_ai.orchestration.pipeline import KeibaAIPipeline
from keiba_ai.schemas.feature import FeatureDomain


def test_no_market_path_is_invariant_to_market_mutation(trained_bundle: tuple) -> None:
    config, repository, bundle_path = trained_bundle
    loaded = load_model_bundle(bundle_path, prediction_as_of=pd.Timestamp("2024-11-07T06:34:00Z").to_pydatetime())
    race = repository.tables["races"].sort_values("post_time").iloc[-1]
    race_id = str(race["race_id"])
    as_of = (pd.Timestamp(race["post_time"]) - pd.Timedelta(minutes=1)).to_pydatetime()

    base_pipeline = KeibaAIPipeline(
        config,
        repository,
        integrator=loaded.integrator,
        experts=loaded.experts,
        bundle_id=loaded.bundle_id,
        training_data_max_available_at=loaded.manifest.training_data_max_available_at,
        feature_manifest=loaded.feature_manifest,
    )
    base_bundle = base_pipeline.predict(race_id, as_of, persist=False)

    mutated_tables = {name: frame.copy() for name, frame in repository.tables.items()}
    odds_numeric = pd.to_numeric(mutated_tables["odds_snapshots"]["odds"], errors="coerce").fillna(10.0)
    mutated_tables["odds_snapshots"].loc[:, "odds"] = odds_numeric * (1.5 + (mutated_tables["odds_snapshots"].groupby("race_id").cumcount() % 5))
    mutated_tables["past_runs"].loc[:, "final_odds"] = 99.9
    mutated_tables["past_runs"].loc[:, "popularity_rank"] = 18
    mutated_repo = DataRepository(tables=mutated_tables)
    mutated_pipeline = KeibaAIPipeline(
        config,
        mutated_repo,
        integrator=loaded.integrator,
        experts=loaded.experts,
        bundle_id=loaded.bundle_id,
        training_data_max_available_at=loaded.manifest.training_data_max_available_at,
        feature_manifest=loaded.feature_manifest,
    )
    mutated_bundle = mutated_pipeline.predict(race_id, as_of, persist=False)

    base_no_market = {row.horse_id: row.probability_no_market_calibrated for row in base_bundle.final_win_probabilities}
    mutated_no_market = {row.horse_id: row.probability_no_market_calibrated for row in mutated_bundle.final_win_probabilities}
    assert base_no_market == mutated_no_market
    assert base_bundle.metadata["candidate_union_horse_ids_no_market"] == mutated_bundle.metadata["candidate_union_horse_ids_no_market"]
    assert base_bundle.metadata["candidate_gate_factors"]["no_market"] == mutated_bundle.metadata["candidate_gate_factors"]["no_market"]
    assert base_bundle.metadata["family_mixture_weights"]["no_market"] == mutated_bundle.metadata["family_mixture_weights"]["no_market"]
    assert "market_entropy_band" not in base_bundle.metadata["family_mixture_race_context"]["no_market"]
    assert "favorite_strength_band" not in base_bundle.metadata["family_mixture_race_context"]["no_market"]
    assert "market_entropy_band" in base_bundle.metadata["family_mixture_race_context"]["with_market"]

    base_market = {row.horse_id: row.probability_market_calibrated for row in base_bundle.final_win_probabilities}
    mutated_market = {row.horse_id: row.probability_market_calibrated for row in mutated_bundle.final_win_probabilities}
    assert base_market != mutated_market

    base_ability = next(item for item in base_bundle.expert_outputs if item.expert_name == "ability")
    mutated_ability = next(item for item in mutated_bundle.expert_outputs if item.expert_name == "ability")
    assert {
        row.horse_id: row.feature_contributions for row in base_ability.predictions
    } == {
        row.horse_id: row.feature_contributions for row in mutated_ability.predictions
    }

    assert base_bundle.uncertainty_summary.no_market_entropy == mutated_bundle.uncertainty_summary.no_market_entropy


def test_no_market_manifest_contains_no_market_domain_only(trained_bundle: tuple) -> None:
    _config, _repository, bundle_path = trained_bundle
    manifest = json.loads((Path(bundle_path) / "manifest.json").read_text(encoding="utf-8"))
    feature_manifest = json.loads((Path(bundle_path) / "feature_manifest.json").read_text(encoding="utf-8"))
    by_name = {item["feature_name"]: item for item in feature_manifest}
    for feature_name in manifest["feature_names_no_market"]:
        assert by_name[feature_name]["domain"] != FeatureDomain.MARKET.value
