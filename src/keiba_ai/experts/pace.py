from __future__ import annotations

import numpy as np

from keiba_ai.experts.base import Expert, build_prediction, make_evidence
from keiba_ai.features.base import normalize_probabilities, softmax
from keiba_ai.features.manifest import manifest_entry
from keiba_ai.features.pace import (
    STYLE_BASE,
    gate_style_boost,
    pace_entropy,
    passing_position_prior,
    scenario_distribution,
)
from keiba_ai.schemas.expert import ExpertOutput
from keiba_ai.schemas.feature import FeatureDomain
from keiba_ai.schemas.race import PaceScenario, RaceSnapshot


class PaceExpert(Expert):
    name = "pace"

    def feature_manifest(self) -> list:
        manifest = [
            manifest_entry(
                feature_name="expert_pace",
                domain=FeatureDomain.FUNDAMENTAL,
                source_table="entries",
                source_columns=["declared_running_style", "gate"],
                description="Field interaction score derived from declared running styles and pace-scenario probabilities.",
            )
        ]
        for feature_name, description in [
            ("pace_front_runner_count", "Count of front-running candidates in the field."),
            ("pace_pressure_index", "Aggregate early speed pressure among likely leaders."),
            ("pace_leader_probability", "Per-horse leader probability from style, gate, and prior passing positions."),
            ("pace_pace_duel_risk", "Risk of multi-horse early speed conflict."),
            ("pace_lone_leader_probability", "Probability of an uncontested early leader."),
            ("pace_closing_setup_probability", "Probability that the pace sets up for closers."),
            ("pace_style_conflict_graph_score", "Conflict score between front-end styles in the current field."),
            ("pace_gate_style_interaction", "Gate-style interaction score for early positioning."),
            ("pace_early_speed_competition", "Competition score among early-speed candidates."),
            ("pace_field_pace_entropy", "Entropy of field pace roles."),
            ("pace_expected_position", "Expected in-running position before late stages."),
            ("pace_scenario_sensitivity", "Difference between best and worst scenario impacts."),
        ]:
            manifest.append(
                manifest_entry(
                    feature_name=feature_name,
                    domain=FeatureDomain.FUNDAMENTAL,
                    source_table="entries",
                    source_columns=["declared_running_style", "gate", "available_at"],
                    description=description,
                )
            )
        return manifest

    def predict(self, race_snapshot: RaceSnapshot) -> ExpertOutput:
        style_by_horse = {entry.horse_id: (entry.declared_running_style or "mid") for entry in race_snapshot.entries}
        horse_ids = [entry.horse_id for entry in race_snapshot.entries]
        field_size = len(horse_ids)
        front = [horse_id for horse_id, style in style_by_horse.items() if style == "front"]
        closers = [horse_id for horse_id, style in style_by_horse.items() if style == "closer"]
        leader_probability_raw = {}
        expected_position_by_horse = {}
        passing_prior_by_horse: dict[str, float | None] = {}
        closing_prior_by_horse: dict[str, float | None] = {}
        for entry in race_snapshot.entries:
            style = style_by_horse[entry.horse_id]
            past_positions = [
                record.passing_positions
                for record in race_snapshot.past_runs
                if record.horse_id == entry.horse_id and record.passing_positions
            ]
            early_prior, closing_prior = passing_position_prior(past_positions)
            passing_prior_by_horse[entry.horse_id] = early_prior
            closing_prior_by_horse[entry.horse_id] = closing_prior
            style_score = STYLE_BASE.get(style, 0.5)
            pace_prior = style_score if early_prior is None else float(0.55 * style_score + 0.45 * early_prior)
            gate_component = gate_style_boost(entry.gate, field_size, style)
            leader_probability_raw[entry.horse_id] = max(0.01, pace_prior + gate_component)
            expected_position_by_horse[entry.horse_id] = float(
                max(
                    1.0,
                    min(
                        field_size,
                        field_size * (1.0 - (pace_prior + max(gate_component, -0.10)) * 0.82),
                    ),
                )
            )
        leader_probability = normalize_probabilities(leader_probability_raw)
        front_runner_count = sum(1 for value in leader_probability_raw.values() if value >= 0.70)
        early_speed_competition = float(sum(sorted(leader_probability.values(), reverse=True)[:3]))
        pressure = float(np.mean(list(leader_probability_raw.values()))) if leader_probability_raw else 0.0
        style_conflict_graph_score = float(sum(1.0 for style in style_by_horse.values() if style in {"front", "stalk"}) / max(field_size, 1))
        field_pace_entropy = pace_entropy(leader_probability_raw)
        scenario_probs = scenario_distribution(front_runner_count, pressure, early_speed_competition, field_pace_entropy)
        scenarios = [
            PaceScenario(
                scenario_id=scenario_id,
                label=scenario_id,
                probability=probability,
                favored_horses=front if scenario_id in {"slow_pace", "lone_leader", "slow_sprint"} else closers if scenario_id in {"high_pace", "front_collapse"} else [],
                disadvantaged_horses=closers if scenario_id in {"slow_pace", "lone_leader", "slow_sprint"} else front if scenario_id in {"high_pace", "front_collapse"} else [],
                break_conditions=["unexpected_leader_change", "pace_competition_resolves_differently"],
            )
            for scenario_id, probability in scenario_probs.items()
        ]
        predictions = []
        evidence = []
        scores: list[float] = []
        integrator_features_by_horse: dict[str, dict[str, float | None]] = {}
        for entry in race_snapshot.entries:
            style = style_by_horse[entry.horse_id]
            early_prior = passing_prior_by_horse[entry.horse_id]
            closing_prior = closing_prior_by_horse[entry.horse_id]
            gate_component = gate_style_boost(entry.gate, field_size, style)
            high_score = 0.85 if style == "closer" else 0.25 if closing_prior is not None and closing_prior > 0 else -0.50 if style == "front" else 0.05
            slow_score = 0.78 if style == "front" else 0.22 if style == "stalk" else -0.30 if style == "closer" else 0.05
            normal_score = 0.30 if style == "stalk" else 0.18 if style == "mid" else 0.10
            lone_leader_score = 0.92 if style == "front" else -0.20
            duel_score = -0.60 if style == "front" else 0.32 if style == "closer" else 0.06
            collapse_score = 0.82 if style == "closer" else -0.48 if style == "front" else 0.08
            sprint_score = 0.60 if style in {"front", "stalk"} else -0.18
            score = (
                scenario_probs["high_pace"] * high_score
                + scenario_probs["normal_pace"] * normal_score
                + scenario_probs["slow_pace"] * slow_score
                + scenario_probs["lone_leader"] * lone_leader_score
                + scenario_probs["pace_duel"] * duel_score
                + scenario_probs["front_collapse"] * collapse_score
                + scenario_probs["slow_sprint"] * sprint_score
            )
            uncertainty = float(0.22 + abs(scenario_probs["high_pace"] - scenario_probs["slow_pace"]) * 0.45 + (0.05 if early_prior is None else 0.0))
            scenario_map = {
                "high_pace": high_score,
                "normal_pace": normal_score,
                "slow_pace": slow_score,
                "lone_leader": lone_leader_score,
                "pace_duel": duel_score,
                "front_collapse": collapse_score,
                "slow_sprint": sprint_score,
            }
            predictions.append(
                build_prediction(
                    entry.horse_id,
                    score,
                    uncertainty,
                    {
                        "pace_pressure": float(pressure),
                        "style_bias": score,
                        "leader_probability": leader_probability[entry.horse_id],
                        "expected_position": expected_position_by_horse[entry.horse_id],
                        "passing_position_prior": early_prior,
                        "closing_prior": closing_prior,
                        "gate_style_interaction": gate_component,
                        "pace_pressure_index": pressure,
                    },
                    scenario_probabilities=scenario_map,
                )
            )
            scores.append(score)
            scenario_sensitivity = float(max(scenario_map.values()) - min(scenario_map.values()))
            integrator_features_by_horse[entry.horse_id] = {
                "pace_front_runner_count": float(front_runner_count),
                "pace_pressure_index": pressure,
                "pace_leader_probability": leader_probability[entry.horse_id],
                "pace_pace_duel_risk": scenario_probs.get("pace_duel"),
                "pace_lone_leader_probability": scenario_probs.get("lone_leader"),
                "pace_closing_setup_probability": scenario_probs.get("front_collapse"),
                "pace_style_conflict_graph_score": style_conflict_graph_score,
                "pace_gate_style_interaction": gate_component,
                "pace_early_speed_competition": early_speed_competition,
                "pace_field_pace_entropy": field_pace_entropy,
                "pace_expected_position": expected_position_by_horse[entry.horse_id],
                "pace_scenario_sensitivity": scenario_sensitivity,
            }
            evidence.append(
                make_evidence(
                    evidence_id=f"pace::{entry.horse_id}",
                    evidence_type="pace_projection",
                    source_id="pace",
                    race_id=race_snapshot.race.race_id,
                    horse_id=entry.horse_id,
                    summary=f"Pace projection for {entry.horse_id} under front pressure {pressure}",
                )
            )
        probs = softmax(scores)
        for prediction, prob in zip(predictions, probs, strict=True):
            prediction.win_probability = float(prob)
            prediction.top3_probability = float(min(0.96, prob * 1.6 + 0.12))
        return ExpertOutput(
            expert_name=self.name,
            expert_version=self.version,
            race_id=race_snapshot.race.race_id,
            as_of=race_snapshot.as_of,
            status="ok",
            trained=self.trained,
            predictions=predictions,
            scenarios=scenarios,
            evidence=evidence,
            applicable_conditions=["declared_running_style", "gate", "field_size"],
            effective_sample_size=float(len(race_snapshot.entries)),
            uncertainty=float(np.mean([prediction.uncertainty or 0.0 for prediction in predictions])) if predictions else None,
            feature_manifest=self.feature_manifest(),
            metadata={
                "pace_pressure": pressure,
                "front_runner_candidates": front,
                "leader_probability_by_horse": leader_probability,
                "expected_position_by_horse": expected_position_by_horse,
                "front_count": len(front),
                "closer_count": len(closers),
                "front_runner_count": front_runner_count,
                "pace_pressure_index": pressure,
                "pace_duel_risk": scenario_probs.get("pace_duel"),
                "lone_leader_probability": scenario_probs.get("lone_leader"),
                "closing_setup_probability": scenario_probs.get("front_collapse"),
                "style_conflict_graph_score": style_conflict_graph_score,
                "gate_style_interaction": {
                    entry.horse_id: gate_style_boost(entry.gate, field_size, style_by_horse[entry.horse_id])
                    for entry in race_snapshot.entries
                },
                "early_speed_competition": early_speed_competition,
                "field_pace_entropy": field_pace_entropy,
                "expected_position_distribution": expected_position_by_horse,
                "passing_position_prior": passing_prior_by_horse,
                "scenario_confidence": float(1.0 - min(field_pace_entropy / max(np.log(max(field_size, 2)), 1e-8), 1.0)),
                "integrator_features_by_horse": integrator_features_by_horse,
            },
        )
