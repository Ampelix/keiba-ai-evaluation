from __future__ import annotations

import numpy as np
import pandas as pd

from keiba_ai.experts.base import Expert, build_prediction, make_evidence
from keiba_ai.features.ability import AbilityFeatureSet, build_ability_frame, summarize_ability
from keiba_ai.features.base import softmax
from keiba_ai.features.manifest import manifest_entry
from keiba_ai.schemas.expert import ExpertOutput
from keiba_ai.schemas.feature import FeatureDomain
from keiba_ai.schemas.race import RaceSnapshot


class AbilityExpert(Expert):
    name = "ability"

    def __init__(self) -> None:
        self.global_prior = 0.0
        self.sectional_prior = 0.0

    def fit(self, training_data: dict[str, pd.DataFrame], context: dict[str, object] | None = None) -> AbilityExpert:
        super().fit(training_data, context)
        past_runs = training_data.get("past_runs", pd.DataFrame())
        sectionals = training_data.get("sectionals", pd.DataFrame())
        if not past_runs.empty:
            finish = pd.to_numeric(past_runs.get("finish_position"), errors="coerce")
            finish_score = (12.0 - finish.clip(lower=1.0, upper=18.0)) / 12.0
            self.global_prior = float(finish_score.mean(skipna=True)) if finish_score.notna().any() else 0.0
        if not sectionals.empty:
            split_time = pd.to_numeric(sectionals.get("split_time"), errors="coerce")
            self.sectional_prior = float((-split_time).mean(skipna=True)) if split_time.notna().any() else 0.0
        return self

    def feature_manifest(self) -> list:
        manifest = [
            manifest_entry(
                feature_name="expert_ability",
                domain=FeatureDomain.FUNDAMENTAL,
                source_table="past_runs",
                source_columns=["finish_position", "finish_time", "margin", "passing_positions", "race_class", "distance_m", "surface", "going"],
                description="Time-decayed fundamental ability score derived from historical performance and sectionals.",
            )
        ]
        for feature_name, description in [
            ("ability_uncertainty", "Uncertainty on the historical ability estimate from sample size and volatility."),
            ("ability_class_adjusted_finish_index", "Class-adjusted finishing index from past non-market race outcomes."),
            ("ability_margin_adjusted_performance", "Margin-adjusted performance signal from past races only."),
            ("ability_time_decay_performance", "Time-decayed performance aggregate from past races only."),
            ("ability_distance_normalized_time", "Distance-normalized historical time signal."),
            ("ability_field_strength_adjusted_performance", "Field-strength-adjusted performance using class and field size."),
            ("ability_recent_peak_ability", "Recent peak ability estimate from the latest past races."),
            ("ability_consistency_score", "Consistency estimate from variation in past adjusted performances."),
            ("ability_volatility_score", "Volatility estimate from past adjusted performances."),
            ("ability_bad_trip_robust_score", "Performance signal robust to position-change adversity in past races."),
            ("ability_rising_form_indicator", "Slope of recent adjusted ability across time."),
            ("ability_layoff_adjusted_ability", "Ability estimate adjusted for historical layoff spacing."),
            ("ability_surface_adjusted_ability", "Ability estimate conditioned on target surface using past races only."),
            ("ability_going_adjusted_ability", "Ability estimate conditioned on target going using past races only."),
            ("ability_effective_sample_size", "Effective sample size behind historical ability aggregation."),
        ]:
            manifest.append(
                manifest_entry(
                    feature_name=feature_name,
                    domain=FeatureDomain.METADATA if feature_name == "ability_uncertainty" else FeatureDomain.FUNDAMENTAL if "sample_size" not in feature_name else FeatureDomain.RESULT_HISTORY,
                    source_table="past_runs",
                    source_columns=["finish_position", "finish_time", "margin", "race_class", "distance_m", "surface", "going", "field_size", "passing_positions"],
                    description=description,
                )
            )
        return manifest

    def _position_flexibility(self, past: list) -> float | None:
        positions: list[float] = []
        for record in past:
            if not record.passing_positions:
                continue
            tokens = [token for token in str(record.passing_positions).split("-") if token]
            numeric = pd.to_numeric(pd.Series(tokens), errors="coerce").dropna()
            if numeric.empty:
                continue
            positions.append(float(numeric.iloc[0]))
        if len(positions) < 2:
            return None
        return float(pd.Series(positions, dtype="float64").std(skipna=True))

    def _sectional_features(self, race_snapshot: RaceSnapshot, horse_id: str) -> dict[str, float | None]:
        horse_sectionals = [item for item in race_snapshot.sectionals if item.horse_id == horse_id]
        if len(horse_sectionals) < 4:
            return {
                "early_speed": None,
                "acceleration": None,
                "sustained_speed": None,
                "late_speed": None,
                "deceleration_resistance": None,
            }
        frame = pd.DataFrame(
            {
                "split_index": [item.split_index for item in horse_sectionals],
                "split_time": [item.split_time for item in horse_sectionals],
                "position": [item.position for item in horse_sectionals],
            }
        )
        grouped = frame.groupby("split_index", as_index=True)["split_time"].mean()
        early = grouped.get(1)
        middle = grouped.get(2)
        late = grouped.get(frame["split_index"].max())
        if early is None or middle is None or late is None:
            return {
                "early_speed": None,
                "acceleration": None,
                "sustained_speed": None,
                "late_speed": None,
                "deceleration_resistance": None,
            }
        sustained_speed = float(-grouped.mean())
        return {
            "early_speed": float(-early),
            "acceleration": float(-(middle - early)),
            "sustained_speed": sustained_speed,
            "late_speed": float(-late),
            "deceleration_resistance": float(-(late - grouped.min())),
        }

    def _horse_profile(self, race_snapshot: RaceSnapshot, horse_id: str) -> AbilityFeatureSet:
        past = [record for record in race_snapshot.past_runs if record.horse_id == horse_id]
        if not past:
            return summarize_ability(pd.DataFrame(), race_snapshot.race.surface, race_snapshot.race.going, self.global_prior)

        frame = build_ability_frame(
            [record.model_dump(mode="json") for record in past],
            pd.Timestamp(race_snapshot.as_of),
        )
        profile = summarize_ability(frame, race_snapshot.race.surface, race_snapshot.race.going, self.global_prior)
        pos_flex = self._position_flexibility(past)
        sectional = self._sectional_features(race_snapshot, horse_id)
        profile.early_speed = sectional["early_speed"]
        profile.acceleration = sectional["acceleration"]
        profile.sustained_speed = sectional["sustained_speed"] or profile.sustained_speed
        profile.late_speed = sectional["late_speed"]
        profile.deceleration_resistance = sectional["deceleration_resistance"]
        profile.positional_flexibility = pos_flex
        profile.pace_tolerance = None if pos_flex is None else float(max(0.0, min(1.0, 0.35 + pos_flex / 5.0)))
        if sectional["early_speed"] is None:
            profile.warnings.append("sectionals_unavailable")
            profile.ability_uncertainty = float(min(1.0, profile.ability_uncertainty + 0.10))
        if len(frame) < 3:
            profile.warnings.append("ability_low_sample")
        return profile

    def predict(self, race_snapshot: RaceSnapshot) -> ExpertOutput:
        predictions = []
        evidence = []
        scores: list[float] = []
        integrator_features_by_horse: dict[str, dict[str, float | None]] = {}
        for entry in race_snapshot.entries:
            profile = self._horse_profile(race_snapshot, entry.horse_id)
            score = profile.overall_ability
            scores.append(score)
            contributions = {
                "overall_ability": profile.overall_ability,
                "early_speed": profile.early_speed,
                "acceleration": profile.acceleration,
                "sustained_speed": profile.sustained_speed,
                "late_speed": profile.late_speed,
                "deceleration_resistance": profile.deceleration_resistance,
                "pace_tolerance": profile.pace_tolerance,
                "positional_flexibility": profile.positional_flexibility,
                "consistency": profile.consistency,
                "ability_uncertainty": profile.ability_uncertainty,
                **profile.derived_features,
            }
            predictions.append(
                build_prediction(
                    entry.horse_id,
                    score,
                    profile.ability_uncertainty,
                    contributions,
                    warnings=profile.warnings,
                )
            )
            integrator_features_by_horse[entry.horse_id] = {
                "ability_uncertainty": profile.ability_uncertainty,
                "ability_class_adjusted_finish_index": profile.derived_features.get("class_adjusted_finish_index"),
                "ability_margin_adjusted_performance": profile.derived_features.get("margin_adjusted_performance"),
                "ability_time_decay_performance": profile.derived_features.get("time_decay_performance"),
                "ability_distance_normalized_time": profile.derived_features.get("distance_normalized_time"),
                "ability_field_strength_adjusted_performance": profile.derived_features.get("field_strength_adjusted_performance"),
                "ability_recent_peak_ability": profile.derived_features.get("recent_peak_ability"),
                "ability_consistency_score": profile.derived_features.get("consistency_score"),
                "ability_volatility_score": profile.derived_features.get("volatility_score"),
                "ability_bad_trip_robust_score": profile.derived_features.get("bad_trip_robust_score"),
                "ability_rising_form_indicator": profile.derived_features.get("rising_form_indicator"),
                "ability_layoff_adjusted_ability": profile.derived_features.get("layoff_adjusted_ability"),
                "ability_surface_adjusted_ability": profile.derived_features.get("surface_adjusted_ability"),
                "ability_going_adjusted_ability": profile.derived_features.get("going_adjusted_ability"),
                "ability_effective_sample_size": profile.effective_sample_size,
            }
            evidence.append(
                make_evidence(
                    evidence_id=f"ability::{entry.horse_id}",
                    evidence_type="past_runs",
                    source_id="ability",
                    race_id=race_snapshot.race.race_id,
                    horse_id=entry.horse_id,
                    summary=f"Fundamental ability profile from historical finish, time, margin, and optional sectionals for {entry.horse_id}",
                )
            )
        probs = softmax(scores)
        for prediction, prob in zip(predictions, probs, strict=True):
            prediction.win_probability = float(prob)
            prediction.top3_probability = float(min(0.98, 0.18 + prob * 1.75))
        return ExpertOutput(
            expert_name=self.name,
            expert_version=self.version,
            race_id=race_snapshot.race.race_id,
            as_of=race_snapshot.as_of,
            status="ok",
            trained=self.trained,
            predictions=predictions,
            evidence=evidence,
            hypotheses=[],
            applicable_conditions=["historical form available", "sectionals optional"],
            effective_sample_size=float(len(race_snapshot.past_runs)),
            uncertainty=float(np.mean([prediction.uncertainty or 0.0 for prediction in predictions])) if predictions else None,
            ood_score=float(max((prediction.uncertainty or 0.0 for prediction in predictions), default=0.0)),
            warnings=sorted({warning for prediction in predictions for warning in prediction.warnings}),
            feature_manifest=self.feature_manifest(),
            metadata={
                "global_prior": self.global_prior,
                "sectional_prior": self.sectional_prior,
                "horse_profiles": {
                    prediction.horse_id: prediction.feature_contributions for prediction in predictions
                },
                "integrator_features_by_horse": integrator_features_by_horse,
            },
        )
