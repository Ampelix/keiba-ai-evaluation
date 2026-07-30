from __future__ import annotations

import math

import pandas as pd

from keiba_ai.experts.base import Expert, build_prediction, make_evidence
from keiba_ai.features.manifest import manifest_entry
from keiba_ai.features.market import normalize_implied_probabilities
from keiba_ai.schemas.expert import ExpertOutput, Hypothesis
from keiba_ai.schemas.feature import FeatureDomain
from keiba_ai.schemas.race import OddsSnapshotRecord, RaceSnapshot


class MarketExpert(Expert):
    name = "market"
    uses_market = True

    def feature_manifest(self) -> list:
        return [
            manifest_entry(
                feature_name="expert_market",
                domain=FeatureDomain.MARKET,
                source_table="odds_snapshots",
                source_columns=["odds", "observed_at", "odds_type"],
                description="Market-implied win probability from pre-race odds snapshots.",
            )
        ]

    def predict(self, race_snapshot: RaceSnapshot) -> ExpertOutput:
        latest: dict[str, OddsSnapshotRecord] = {}
        previous: dict[str, OddsSnapshotRecord] = {}
        for snapshot in sorted(race_snapshot.odds_snapshots, key=lambda item: item.observed_at):
            if snapshot.odds_type != "win":
                continue
            if snapshot.horse_id in latest:
                previous[snapshot.horse_id] = latest[snapshot.horse_id]
            latest[snapshot.horse_id] = snapshot
        if not latest:
            predictions = [build_prediction(entry.horse_id, None, 1.0, warnings=["market_unavailable"]) for entry in race_snapshot.entries]
            return ExpertOutput(
                expert_name=self.name,
                expert_version=self.version,
                race_id=race_snapshot.race.race_id,
                as_of=race_snapshot.as_of,
                status="warning",
                trained=self.trained,
                predictions=predictions,
                warnings=["market_unavailable"],
                feature_manifest=self.feature_manifest(),
            )
        raw = {
            horse_id: (1.0 / max(float(record.odds or 999.0), 1.01))
            for horse_id, record in latest.items()
        }
        probs = normalize_implied_probabilities(raw)
        predictions = []
        evidence = []
        odds_values = pd.Series([record.odds for record in latest.values()], dtype="float64")
        uncertainty = float(min(1.0, odds_values.std(skipna=True) / max(1.0, odds_values.mean(skipna=True))))
        market_entropy = None
        if probs:
            prob_series = pd.Series(list(probs.values()), dtype="float64")
            market_entropy = float(-(prob_series[prob_series > 0] * prob_series[prob_series > 0].map(math.log)).sum())
        favorite_strength = float(max(probs.values())) if probs else None
        market_concentration = float(sum(sorted(probs.values(), reverse=True)[:3])) if probs else None
        overround = float(sum(raw.values()))
        for entry in race_snapshot.entries:
            probability = probs.get(entry.horse_id)
            score = math.log(probability / max(1e-8, 1.0 - probability)) if probability and probability < 1 else 0.0
            previous_snapshot = previous.get(entry.horse_id)
            previous_probability = None
            odds_movement = None
            if previous_snapshot is not None and previous_snapshot.odds is not None:
                previous_probability = 1.0 / max(float(previous_snapshot.odds), 1.01)
                odds_movement = float((previous_snapshot.odds or 0.0) - (latest[entry.horse_id].odds or 0.0))
            predictions.append(
                build_prediction(
                    entry.horse_id,
                    score,
                    uncertainty,
                    {
                        "implied_probability": probability or 0.0,
                        "normalized_market_probability": probability or 0.0,
                        "previous_implied_probability": previous_probability,
                        "odds_movement": odds_movement,
                        "market_entropy": market_entropy,
                        "favorite_strength": favorite_strength,
                        "market_concentration": market_concentration,
                        "overround": overround,
                        "market_uncertainty": uncertainty,
                    },
                    warnings=["market_single_snapshot_only"] if previous_snapshot is None else [],
                )
            )
            predictions[-1].win_probability = probability
            predictions[-1].top3_probability = None if probability is None else min(0.99, probability * 2.0 + 0.05)
            evidence.append(
                make_evidence(
                    evidence_id=f"market::{entry.horse_id}",
                    evidence_type="odds_snapshot",
                    source_id="market",
                    race_id=race_snapshot.race.race_id,
                    horse_id=entry.horse_id,
                    summary=f"Latest pre-race win odds used for {entry.horse_id}",
                )
            )
        return ExpertOutput(
            expert_name=self.name,
            expert_version=self.version,
            race_id=race_snapshot.race.race_id,
            as_of=race_snapshot.as_of,
            status="ok",
            trained=self.trained,
            predictions=predictions,
            evidence=evidence,
            hypotheses=[
                Hypothesis(
                    hypothesis_id="market_concentration",
                    statement="Market concentration is derived from normalized win odds only",
                    probability=market_concentration,
                    break_conditions=["market_unavailable"],
                )
            ],
            effective_sample_size=float(len(latest)),
            uncertainty=uncertainty,
            feature_manifest=self.feature_manifest(),
            metadata={
                "overround": overround,
                "market_entropy": market_entropy,
                "favorite_strength": favorite_strength,
                "market_concentration": market_concentration,
                "market_uncertainty": uncertainty,
                "snapshot_count": len(latest),
            },
        )
