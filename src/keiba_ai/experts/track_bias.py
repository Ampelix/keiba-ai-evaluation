from __future__ import annotations

import numpy as np
import pandas as pd

from keiba_ai.experts.base import Expert, build_prediction, make_evidence
from keiba_ai.features.base import softmax
from keiba_ai.features.manifest import manifest_entry
from keiba_ai.features.track_bias import categorical_bias_score, course_distance_similarity
from keiba_ai.schemas.expert import ExpertOutput
from keiba_ai.schemas.feature import FeatureDomain
from keiba_ai.schemas.race import RaceSnapshot


class TrackBiasExpert(Expert):
    name = "track_bias"

    def feature_manifest(self) -> list:
        manifest = [
            manifest_entry(
                feature_name="expert_track_bias",
                domain=FeatureDomain.FUNDAMENTAL,
                source_table="track_observations",
                source_columns=["surface", "distance_m", "inside_outside_features", "front_closer_features"],
                available_at_rule="available_at <= as_of and same-day source post_time < target as_of",
                description="Same-day track-bias adjustment from nearby pre-race observations.",
            )
        ]
        for feature_name, description in [
            ("track_same_day_clock_level", "Clock level inferred from same-day prior races only."),
            ("track_same_day_front_bias", "Front-running bias from same-day prior races only."),
            ("track_same_day_closer_bias", "Closer bias from same-day prior races only."),
            ("track_inside_bias", "Inside-path bias from same-day prior races only."),
            ("track_outside_bias", "Outside-path bias from same-day prior races only."),
            ("track_gate_bias_component", "Horse-specific gate component from prior same-day track bias only."),
            ("track_style_bias_component", "Horse-specific running-style component from prior same-day track bias only."),
            ("track_course_distance_condition_similarity", "Similarity between target race and observed same-day races."),
            ("track_track_bias_confidence", "Confidence in track bias estimate from sample size and similarity."),
            ("track_sample_size", "Number of same-day observations used."),
        ]:
            manifest.append(
                manifest_entry(
                    feature_name=feature_name,
                    domain=FeatureDomain.FUNDAMENTAL if feature_name != "track_sample_size" else FeatureDomain.RESULT_HISTORY,
                    source_table="track_observations",
                    source_columns=["course", "surface", "distance_m", "inside_outside_features", "front_closer_features", "race_time"],
                    description=description,
                    available_at_rule="available_at <= as_of and same-day source post_time < target as_of",
                )
            )
        return manifest

    def predict(self, race_snapshot: RaceSnapshot) -> ExpertOutput:
        observations = [
            observation
            for observation in race_snapshot.track_observations
            if observation.surface == race_snapshot.race.surface
        ]
        if not observations:
            predictions = [build_prediction(entry.horse_id, None, 1.0, warnings=["track_bias_unavailable"]) for entry in race_snapshot.entries]
            return ExpertOutput(
                expert_name=self.name,
                expert_version=self.version,
                race_id=race_snapshot.race.race_id,
                as_of=race_snapshot.as_of,
                status="warning",
                trained=self.trained,
                predictions=predictions,
                warnings=["track_bias_unavailable"],
                feature_manifest=self.feature_manifest(),
                metadata={"condition_similarity": None, "sample_size": 0, "warnings": ["track_bias_unavailable"]},
            )
        similarity_weights = []
        for observation in observations:
            similarity_weights.append(
                max(
                    0.05,
                    course_distance_similarity(
                        observation.course,
                        race_snapshot.race.course,
                        observation.distance_m,
                        race_snapshot.race.distance_m,
                    ),
                )
            )
        similarity = float(np.mean(similarity_weights))
        observation_frame = pd.DataFrame(
            {
                "inside": [item.inside_outside_features for item in observations],
                "front": [item.front_closer_features for item in observations],
            }
        )
        inside_signals = [
            1.0 if str(item.inside_outside_features or "").startswith("inside") else -1.0 if str(item.inside_outside_features or "").startswith("outside") else 0.0
            for item in observations
        ]
        front_signals = [
            1.0 if str(item.front_closer_features or "").startswith("front") else -1.0 if str(item.front_closer_features or "").startswith("closer") else 0.0
            for item in observations
        ]
        inside_bias = float(np.average(inside_signals, weights=similarity_weights))
        front_bias = float(np.average(front_signals, weights=similarity_weights))
        clock_level = float(np.mean([observation.race_time for observation in observations if observation.race_time is not None])) if any(observation.race_time is not None for observation in observations) else None
        warnings = ["track_bias_distant_conditions"] if similarity < 0.55 else []
        predictions = []
        evidence = []
        scores = []
        integrator_features_by_horse: dict[str, dict[str, float | None]] = {}
        confidence = float(max(0.05, min(1.0, similarity * min(len(observations), 8) / 6.0)))
        for entry in race_snapshot.entries:
            gate_component = inside_bias * (0.8 if (entry.gate or 99) <= 4 else -0.4 if (entry.gate or 0) >= 7 else 0.0)
            style_component = front_bias * (0.8 if (entry.declared_running_style or "") == "front" else -0.6 if (entry.declared_running_style or "") == "closer" else 0.0)
            score = float(gate_component + style_component)
            scores.append(score)
            predictions.append(
                build_prediction(
                    entry.horse_id,
                    score,
                    max(0.2, 0.9 - len(observations) * 0.08),
                    {
                        "gate_bias": float(gate_component),
                        "style_bias": float(style_component),
                        "clock_level": clock_level,
                        "condition_similarity": similarity,
                        "track_bias_confidence": confidence,
                    },
                    warnings=warnings,
                )
            )
            integrator_features_by_horse[entry.horse_id] = {
                "track_same_day_clock_level": clock_level,
                "track_same_day_front_bias": front_bias,
                "track_same_day_closer_bias": float(-front_bias),
                "track_inside_bias": inside_bias,
                "track_outside_bias": float(-inside_bias),
                "track_gate_bias_component": float(gate_component),
                "track_style_bias_component": float(style_component),
                "track_course_distance_condition_similarity": similarity,
                "track_track_bias_confidence": confidence,
                "track_sample_size": float(len(observations)),
            }
            evidence.append(
                make_evidence(
                    evidence_id=f"track::{entry.horse_id}",
                    evidence_type="track_observation",
                    source_id="track_bias",
                    race_id=race_snapshot.race.race_id,
                    horse_id=entry.horse_id,
                    summary=f"Track bias from {len(observations)} prior same-day observations for {entry.horse_id}",
                )
            )
        probs = softmax(scores)
        for prediction, prob in zip(predictions, probs, strict=True):
            prediction.win_probability = float(prob)
            prediction.top3_probability = float(min(0.88, prob * 1.3 + 0.1))
        return ExpertOutput(
            expert_name=self.name,
            expert_version=self.version,
            race_id=race_snapshot.race.race_id,
            as_of=race_snapshot.as_of,
            status="ok",
            trained=self.trained,
            predictions=predictions,
            evidence=evidence,
            applicable_conditions=["same_day_observations", "surface", "distance proximity"],
            effective_sample_size=float(len(observations)),
            uncertainty=float(max(0.15, 1.0 - len(observations) * 0.1)),
            warnings=warnings,
            feature_manifest=self.feature_manifest(),
            metadata={
                "clock_level": clock_level,
                "front_bias": float(front_bias),
                "closer_bias": float(-front_bias),
                "inside_bias": float(inside_bias),
                "outside_bias": float(-inside_bias),
                "condition_similarity": similarity,
                "same_day_clock_level": clock_level,
                "same_day_front_bias": front_bias,
                "same_day_closer_bias": float(-front_bias),
                "track_bias_confidence": confidence,
                "sample_size": len(observations),
                "warnings": warnings,
                "inside_bias_from_tags": categorical_bias_score(observation_frame["inside"], "inside", "outside"),
                "front_bias_from_tags": categorical_bias_score(observation_frame["front"], "front", "closer"),
                "integrator_features_by_horse": integrator_features_by_horse,
            },
        )
