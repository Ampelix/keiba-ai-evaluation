from __future__ import annotations

import numpy as np
import pandas as pd

from keiba_ai.experts.base import Expert, build_prediction, make_evidence
from keiba_ai.features.base import softmax
from keiba_ai.features.manifest import manifest_entry
from keiba_ai.features.suitability import distance_similarity, shrink_toward_prior
from keiba_ai.schemas.expert import ExpertOutput
from keiba_ai.schemas.feature import FeatureDomain
from keiba_ai.schemas.race import RaceSnapshot


class SuitabilityExpert(Expert):
    name = "suitability"

    def feature_manifest(self) -> list:
        manifest = [
            manifest_entry(
                feature_name="expert_suitability",
                domain=FeatureDomain.FUNDAMENTAL,
                source_table="past_runs",
                source_columns=["gate", "carried_weight", "distance_m", "surface", "going", "course", "field_size"],
                description="Condition suitability score with shrinkage over gate, field size, and carried weight.",
            )
        ]
        for feature_name, description in [
            ("suitability_distance_response_curve", "Weighted response to target distance from past races."),
            ("suitability_surface_response", "Weighted response to target surface from past races."),
            ("suitability_going_response", "Weighted response to target going from past races."),
            ("suitability_course_family_response", "Weighted response to target course family from past races."),
            ("suitability_gate_bias_by_course_distance", "Gate suitability conditioned on course-distance family."),
            ("suitability_field_size_response", "Weighted response to target field size from past races."),
            ("suitability_carried_weight_response", "Weighted response to carried weight relative to past races."),
            ("suitability_distance_stretch_cutback_indicator", "Indicator of stretch-out or cutback relative to latest past race."),
            ("suitability_effective_sample_size", "Effective sample size behind suitability shrinkage."),
        ]:
            manifest.append(
                manifest_entry(
                    feature_name=feature_name,
                    domain=FeatureDomain.FUNDAMENTAL if "sample_size" not in feature_name else FeatureDomain.RESULT_HISTORY,
                    source_table="past_runs",
                    source_columns=["distance_m", "surface", "going", "course", "gate", "field_size", "carried_weight"],
                    description=description,
                )
            )
        return manifest

    def predict(self, race_snapshot: RaceSnapshot) -> ExpertOutput:
        predictions = []
        evidence = []
        scores: list[float] = []
        field_size = len(race_snapshot.entries)
        global_finish_prior = 0.0
        if race_snapshot.past_runs:
            finish = pd.to_numeric(pd.Series([record.finish_position for record in race_snapshot.past_runs]), errors="coerce").clip(lower=1.0, upper=18.0)
            global_finish_prior = float(((12.0 - finish) / 12.0).mean(skipna=True) or 0.0)
        field_prior = float((12 - abs(field_size - 12)) / 24.0)
        integrator_features_by_horse: dict[str, dict[str, float | None]] = {}
        for entry in race_snapshot.entries:
            past = [record for record in race_snapshot.past_runs if record.horse_id == entry.horse_id]
            past_frame = pd.DataFrame([record.model_dump(mode="json") for record in past])
            if past_frame.empty:
                expected_adjustment = global_finish_prior
                uncertainty = 0.92
                fallback_level = "global_prior"
                warnings = ["limited_suitability_history"]
                contributions = {
                    "distance_fit": None,
                    "surface_fit": None,
                    "going_fit": None,
                    "course_fit": None,
                    "gate_fit": None,
                    "field_size_fit": field_prior,
                    "carried_weight_effect": None,
                    "expected_adjustment": expected_adjustment,
                    "effective_sample_size": 0.0,
                    "fallback_level": 1.0,
                    "distance_response_curve": None,
                    "surface_response": None,
                    "going_response": None,
                    "course_family_response": None,
                    "gate_bias_by_course_distance": None,
                    "field_size_response": field_prior,
                    "carried_weight_response": None,
                    "distance_stretch_cutback_indicator": None,
                }
            else:
                finish_score = (12.0 - pd.to_numeric(past_frame["finish_position"], errors="coerce").fillna(12.0).clip(lower=1.0, upper=18.0)) / 12.0
                past_frame["finish_score"] = finish_score
                past_frame["distance_similarity"] = [
                    distance_similarity(record_distance, race_snapshot.race.distance_m)
                    for record_distance in pd.to_numeric(past_frame.get("distance_m"), errors="coerce").astype("Int64")
                ]
                past_frame["surface_match"] = past_frame.get("surface", pd.Series(dtype="object")).fillna("").astype(str).eq(str(race_snapshot.race.surface)).astype(float)
                past_frame["going_match"] = past_frame.get("going", pd.Series(dtype="object")).fillna("").astype(str).eq(str(race_snapshot.race.going or "")).astype(float)
                past_frame["course_match"] = past_frame.get("course", pd.Series(dtype="object")).fillna("").astype(str).eq(str(race_snapshot.race.course)).astype(float)
                past_frame["gate_match"] = pd.to_numeric(past_frame.get("gate"), errors="coerce").sub(entry.gate or 0).abs().le(1).astype(float)
                past_frame["field_size_match"] = pd.to_numeric(past_frame.get("field_size"), errors="coerce").sub(field_size).abs().clip(lower=0.0)
                past_frame["field_size_match"] = 1.0 - (past_frame["field_size_match"] / 12.0).clip(upper=1.0)
                weight_gap = None
                if entry.carried_weight is not None:
                    weight_gap = pd.to_numeric(past_frame.get("carried_weight"), errors="coerce").sub(entry.carried_weight).abs()
                past_frame["weight_match"] = 0.0 if weight_gap is None else 1.0 - (weight_gap / 6.0).clip(upper=1.0)
                distance_fit = shrink_toward_prior(global_finish_prior, float((past_frame["finish_score"] * past_frame["distance_similarity"]).mean()), len(past_frame))
                surface_fit = shrink_toward_prior(global_finish_prior, float(past_frame.loc[past_frame["surface_match"].eq(1.0), "finish_score"].mean()) if past_frame["surface_match"].eq(1.0).any() else None, int(past_frame["surface_match"].sum()))
                going_fit = shrink_toward_prior(global_finish_prior, float(past_frame.loc[past_frame["going_match"].eq(1.0), "finish_score"].mean()) if past_frame["going_match"].eq(1.0).any() else None, int(past_frame["going_match"].sum()))
                course_fit = shrink_toward_prior(global_finish_prior, float(past_frame.loc[past_frame["course_match"].eq(1.0), "finish_score"].mean()) if past_frame["course_match"].eq(1.0).any() else None, int(past_frame["course_match"].sum()))
                gate_fit = shrink_toward_prior(global_finish_prior, float(past_frame.loc[past_frame["gate_match"].eq(1.0), "finish_score"].mean()) if past_frame["gate_match"].eq(1.0).any() else None, int(past_frame["gate_match"].sum()))
                field_size_fit = shrink_toward_prior(field_prior, float((past_frame["finish_score"] * past_frame["field_size_match"]).mean()), len(past_frame))
                carried_weight_effect = None if weight_gap is None else float((past_frame["finish_score"] * past_frame["weight_match"]).mean())
                latest_distance = pd.to_numeric(past_frame["distance_m"], errors="coerce").dropna().iloc[-1] if past_frame["distance_m"].notna().any() else None
                stretch_cutback = None if latest_distance is None else float(np.sign(race_snapshot.race.distance_m - latest_distance))
                expected_adjustment = float(np.mean([distance_fit, surface_fit, going_fit, course_fit, gate_fit, field_size_fit, carried_weight_effect or global_finish_prior]))
                uncertainty = float(max(0.18, 0.98 - min(len(past_frame), 8) * 0.08))
                fallback_level = "horse_history" if len(past_frame) >= 4 else "condition_group" if len(past_frame) >= 2 else "global_prior"
                warnings = ["limited_suitability_history"] if len(past_frame) < 3 else []
                contributions = {
                    "distance_fit": distance_fit,
                    "surface_fit": surface_fit,
                    "going_fit": going_fit,
                    "course_fit": course_fit,
                    "gate_fit": gate_fit,
                    "field_size_fit": field_size_fit,
                    "carried_weight_effect": carried_weight_effect,
                    "expected_adjustment": expected_adjustment,
                    "effective_sample_size": float(len(past_frame)),
                    "fallback_level": 1.0 if fallback_level == "global_prior" else 0.5 if fallback_level == "condition_group" else 0.0,
                    "distance_response_curve": distance_fit,
                    "surface_response": surface_fit,
                    "going_response": going_fit,
                    "course_family_response": course_fit,
                    "gate_bias_by_course_distance": gate_fit,
                    "field_size_response": field_size_fit,
                    "carried_weight_response": carried_weight_effect,
                    "distance_stretch_cutback_indicator": stretch_cutback,
                }
            scores.append(expected_adjustment)
            predictions.append(
                build_prediction(
                    entry.horse_id,
                    expected_adjustment,
                    uncertainty,
                    contributions,
                    warnings=warnings,
                )
            )
            integrator_features_by_horse[entry.horse_id] = {
                "suitability_distance_response_curve": contributions.get("distance_response_curve"),
                "suitability_surface_response": contributions.get("surface_response"),
                "suitability_going_response": contributions.get("going_response"),
                "suitability_course_family_response": contributions.get("course_family_response"),
                "suitability_gate_bias_by_course_distance": contributions.get("gate_bias_by_course_distance"),
                "suitability_field_size_response": contributions.get("field_size_response"),
                "suitability_carried_weight_response": contributions.get("carried_weight_response"),
                "suitability_distance_stretch_cutback_indicator": contributions.get("distance_stretch_cutback_indicator"),
                "suitability_effective_sample_size": contributions.get("effective_sample_size"),
            }
            evidence.append(
                make_evidence(
                    evidence_id=f"suitability::{entry.horse_id}",
                    evidence_type="condition_match",
                    source_id="suitability",
                    race_id=race_snapshot.race.race_id,
                    horse_id=entry.horse_id,
                    summary=f"Suitability shrinkage over gate and carried weight for {entry.horse_id}",
                )
            )
        probs = softmax(scores)
        for prediction, prob in zip(predictions, probs, strict=True):
            prediction.win_probability = float(prob)
            prediction.top3_probability = float(min(0.95, 0.1 + prob * 1.6))
        return ExpertOutput(
            expert_name=self.name,
            expert_version=self.version,
            race_id=race_snapshot.race.race_id,
            as_of=race_snapshot.as_of,
            status="ok",
            trained=self.trained,
            predictions=predictions,
            evidence=evidence,
            applicable_conditions=["gate", "carried_weight", "field_size"],
            effective_sample_size=float(len(race_snapshot.past_runs)),
            uncertainty=float(np.mean([prediction.uncertainty or 0.0 for prediction in predictions])) if predictions else None,
            ood_score=float(max((prediction.uncertainty or 0.0 for prediction in predictions), default=0.0)),
            warnings=sorted({warning for prediction in predictions for warning in prediction.warnings}),
            feature_manifest=self.feature_manifest(),
            metadata={
                "field_size": field_size,
                "model_type": "hierarchical_shrinkage_baseline",
                "horse_suitability": {prediction.horse_id: prediction.feature_contributions for prediction in predictions},
                "integrator_features_by_horse": integrator_features_by_horse,
            },
        )
