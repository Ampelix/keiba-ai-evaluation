from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from keiba_ai.config import AppConfig
from keiba_ai.experts.base import Expert, build_prediction, make_evidence
from keiba_ai.features.manifest import manifest_entry
from keiba_ai.features.race_signature import (
    build_race_signature_frame,
    build_snapshot_race_signature,
)
from keiba_ai.schemas.expert import ExpertOutput, Hypothesis
from keiba_ai.schemas.feature import FeatureDomain
from keiba_ai.schemas.race import RaceSnapshot, SimilarRace


@dataclass
class SignatureState:
    features: pd.DataFrame
    matrix: np.ndarray
    encoder: OneHotEncoder
    scaler: StandardScaler
    neighbors: NearestNeighbors
    include_market: bool


def _style_to_percentiles(style: str) -> tuple[float, float, float]:
    if style == "front":
        return 0.95, 0.55, 0.25
    if style == "stalk":
        return 0.70, 0.70, 0.45
    if style == "closer":
        return 0.20, 0.60, 0.95
    return 0.45, 0.65, 0.60


class RaceArchetypeExpert(Expert):
    name = "race_archetype"

    def __init__(self) -> None:
        self.fundamental_state: SignatureState | None = None
        self.market_state: SignatureState | None = None
        self.role_examples = pd.DataFrame()
        self.min_effective_sample_size = 2.0
        self.similarity_threshold = 0.40
        self.role_similarity_weight_cap = 1.5

    def feature_manifest(self) -> list:
        return [
            manifest_entry(
                feature_name="race_archetype_role_win_rate",
                domain=FeatureDomain.FUNDAMENTAL,
                source_table="entries",
                source_columns=["declared_running_style", "gate"],
                description="Weighted win rate of historically similar roles within similar races.",
            ),
            manifest_entry(
                feature_name="race_archetype_role_top3_rate",
                domain=FeatureDomain.FUNDAMENTAL,
                source_table="entries",
                source_columns=["declared_running_style", "gate"],
                description="Weighted top-3 rate of historically similar roles within similar races.",
            ),
            manifest_entry(
                feature_name="race_archetype_role_uncertainty",
                domain=FeatureDomain.METADATA,
                source_table="expert_output",
                source_columns=["race_archetype_role_win_rate"],
                description="Role-similarity uncertainty from sample size and profile distance.",
            ),
            manifest_entry(
                feature_name="race_archetype_role_effective_sample_size",
                domain=FeatureDomain.RESULT_HISTORY,
                source_table="race_results",
                source_columns=["finish_position"],
                description="Effective sample size behind role-similarity aggregation.",
            ),
            manifest_entry(
                feature_name="race_archetype_race_similarity_quality",
                domain=FeatureDomain.METADATA,
                source_table="expert_output",
                source_columns=["fundamental_race_signature"],
                description="Quality indicator for race-level similarity neighborhood.",
            ),
        ]

    def _fit_state(self, training_data: dict[str, pd.DataFrame], include_market: bool) -> SignatureState | None:
        feature_frame = build_race_signature_frame(training_data, include_market=include_market)
        if feature_frame.empty:
            return None
        numeric_cols = [
            "distance_m",
            "field_size",
            "mean_ability",
            "ability_std",
            "top_ability_share",
            "front_count",
            "stalk_count",
            "closer_count",
            "pace_pressure",
            "style_entropy",
            "gate_mean",
            "gate_std",
        ]
        if include_market:
            numeric_cols.extend(["market_concentration", "favorite_probability"])
        categorical_cols = ["course", "surface", "going", "race_class"]
        numeric = feature_frame[numeric_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        categorical = feature_frame[categorical_cols].fillna("unknown")
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        scaler = StandardScaler()
        matrix = np.hstack([scaler.fit_transform(numeric), encoder.fit_transform(categorical)])
        neighbors = NearestNeighbors(n_neighbors=min(8, len(feature_frame)), metric="euclidean")
        neighbors.fit(matrix)
        return SignatureState(feature_frame, matrix, encoder, scaler, neighbors, include_market)

    def _ability_scores(self, race_snapshot: RaceSnapshot) -> dict[str, float]:
        scores: dict[str, float] = {}
        for entry in race_snapshot.entries:
            past = [record for record in race_snapshot.past_runs if record.horse_id == entry.horse_id]
            if not past:
                scores[entry.horse_id] = 0.0
                continue
            finish = pd.Series([record.finish_position for record in past], dtype="float64")
            scores[entry.horse_id] = float(((12.0 - finish.clip(lower=1.0, upper=18.0)) / 12.0).mean(skipna=True) or 0.0)
        return scores

    def _build_role_examples(self, training_data: dict[str, pd.DataFrame]) -> pd.DataFrame:
        races = training_data["races"].copy()
        entries = training_data["entries"].copy()
        results = training_data["race_results"].copy()
        signatures = build_race_signature_frame(training_data, include_market=False)
        if races.empty or entries.empty or results.empty or signatures.empty:
            return pd.DataFrame()
        ability_lookup = signatures.set_index("race_id")["mean_ability"]
        past_runs = training_data.get("past_runs", pd.DataFrame()).copy()
        if not past_runs.empty:
            past_finish = pd.to_numeric(past_runs["finish_position"], errors="coerce").clip(lower=1.0, upper=18.0)
            horse_ability = ((12.0 - past_finish) / 12.0).groupby(past_runs["horse_id"]).mean()
        else:
            horse_ability = pd.Series(dtype="float64")
        frame = entries.merge(
            races[["race_id", "post_time", "course", "surface", "distance_m", "going", "race_class", "field_size"]],
            on="race_id",
            how="left",
        )
        frame = frame.merge(
            signatures[
                [
                    "race_id",
                    "mean_ability",
                    "ability_std",
                    "top_ability_share",
                    "front_count",
                    "pace_pressure",
                    "style_entropy",
                    "gate_std",
                ]
            ],
            on="race_id",
            how="left",
        )
        frame = frame.merge(results[["race_id", "horse_id", "finish_position"]], on=["race_id", "horse_id"], how="left")
        frame["ability_proxy"] = frame["horse_id"].map(horse_ability).fillna(frame["race_id"].map(ability_lookup).fillna(0.0))
        frame["ability_percentile_in_race"] = frame.groupby("race_id")["ability_proxy"].rank(pct=True, method="average").fillna(0.5)
        style_series = frame["declared_running_style"].fillna("mid")
        early, sustained, late = zip(*[_style_to_percentiles(str(style)) for style in style_series], strict=True)
        frame["early_speed_percentile"] = list(early)
        frame["sustained_speed_percentile"] = list(sustained)
        frame["late_speed_percentile"] = list(late)
        frame["running_style"] = style_series
        gate_values = pd.to_numeric(frame["gate"], errors="coerce").astype(float)
        field_size_values = pd.to_numeric(frame["field_size"], errors="coerce").astype(float)
        frame["gate_relative_position"] = gate_values.fillna(field_size_values.div(2.0)) / field_size_values.clip(lower=1.0)
        frame["pace_fit"] = 1.0 - (frame["pace_pressure"].fillna(0.0) - frame["early_speed_percentile"]).abs()
        frame["suitability_score"] = frame["ability_percentile_in_race"]
        frame["scenario_sensitivity"] = (frame["early_speed_percentile"] - frame["late_speed_percentile"]).abs()
        frame["win"] = pd.to_numeric(frame["finish_position"], errors="coerce").eq(1).astype(float)
        frame["top3"] = pd.to_numeric(frame["finish_position"], errors="coerce").le(3).astype(float)
        return frame

    def fit(self, training_data: dict[str, pd.DataFrame], context: dict[str, object] | None = None) -> RaceArchetypeExpert:
        super().fit(training_data, context)
        config = None if context is None else context.get("config")
        app_config = config if isinstance(config, AppConfig) else None
        if app_config is not None:
            self.min_effective_sample_size = float(app_config.experiments.similarity_min_effective_sample_size)
            self.similarity_threshold = float(app_config.experiments.similarity_threshold)
            self.role_similarity_weight_cap = float(app_config.experiments.role_similarity_weight_cap)
        self.fundamental_state = self._fit_state(training_data, include_market=False)
        self.market_state = self._fit_state(training_data, include_market=True)
        self.role_examples = self._build_role_examples(training_data)
        return self

    def _target_matrix(self, state: SignatureState, signature: dict[str, object]) -> np.ndarray:
        numeric_cols = [
            "distance_m",
            "field_size",
            "mean_ability",
            "ability_std",
            "top_ability_share",
            "front_count",
            "stalk_count",
            "closer_count",
            "pace_pressure",
            "style_entropy",
            "gate_mean",
            "gate_std",
        ]
        if state.include_market:
            numeric_cols.extend(["market_concentration", "favorite_probability"])
        categorical_cols = ["course", "surface", "going", "race_class"]
        frame = pd.DataFrame([signature])
        numeric = frame[numeric_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        categorical = frame[categorical_cols].fillna("unknown")
        return np.hstack([state.scaler.transform(numeric), state.encoder.transform(categorical)])

    def _comparison_lists(self, current: pd.Series, target: dict[str, object], include_market: bool) -> tuple[list[str], list[str]]:
        def _as_float(value: object, default: float = 0.0) -> float:
            numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
            return default if pd.isna(numeric) else float(numeric)

        similarities: list[str] = []
        differences: list[str] = []
        exact_fields = ["course", "surface", "going", "race_class"]
        for field in exact_fields:
            current_value = str(current[field])
            target_value = str(target[field])
            if current_value == target_value:
                similarities.append(f"same {field}={target_value}")
            else:
                differences.append(f"different {field}={target_value} vs {current_value}")
        current_distance = _as_float(current["distance_m"])
        target_distance = _as_float(target["distance_m"])
        if current_distance == target_distance:
            similarities.append(f"same distance_m={int(target_distance)}")
        elif abs(current_distance - target_distance) <= 200:
            similarities.append(f"near distance_m={int(current_distance)} vs {int(target_distance)}")
        else:
            differences.append(f"different distance_m={int(target_distance)} vs {int(current_distance)}")
        current_field = _as_float(current["field_size"])
        target_field = _as_float(target["field_size"])
        if abs(current_field - target_field) <= 1:
            similarities.append(f"near field_size={int(current_field)} vs {int(target_field)}")
        else:
            differences.append(f"different field_size={int(target_field)} vs {int(current_field)}")
        current_pressure = _as_float(current["pace_pressure"])
        target_pressure = _as_float(target["pace_pressure"])
        if abs(current_pressure - target_pressure) <= 0.10:
            similarities.append(f"near pace_pressure={target_pressure:.2f}")
        else:
            differences.append(f"different pace_pressure={target_pressure:.2f} vs {current_pressure:.2f}")
        if include_market:
            current_market = _as_float(current.get("market_concentration", 0.0))
            target_market = _as_float(target.get("market_concentration", 0.0))
            if abs(current_market - target_market) <= 0.05:
                similarities.append(f"near market_concentration={target_market:.3f}")
            else:
                differences.append(f"different market_concentration={target_market:.3f} vs {current_market:.3f}")
        return similarities, differences

    def _current_role_signature(
        self,
        race_snapshot: RaceSnapshot,
        ability_scores: dict[str, float],
        pace_pressure: float,
    ) -> dict[str, dict[str, object]]:
        ability_values = pd.Series(list(ability_scores.values()), dtype="float64")
        signatures: dict[str, dict[str, object]] = {}
        for entry in race_snapshot.entries:
            style = entry.declared_running_style or "mid"
            early, sustained, late = _style_to_percentiles(style)
            ability = ability_scores.get(entry.horse_id, 0.0)
            percentile = float((ability_values <= ability).mean()) if not ability_values.empty else 0.5
            gate_relative = float((entry.gate or max(1, len(race_snapshot.entries) // 2)) / max(1, len(race_snapshot.entries)))
            pace_fit = float(1.0 - abs(pace_pressure - early))
            signatures[entry.horse_id] = {
                "ability_percentile_in_race": percentile,
                "early_speed_percentile": early,
                "sustained_speed_percentile": sustained,
                "late_speed_percentile": late,
                "running_style": style,
                "gate_relative_position": gate_relative,
                "pace_fit": pace_fit,
                "suitability_score": percentile,
                "scenario_sensitivity": abs(early - late),
            }
        return signatures

    def predict(self, race_snapshot: RaceSnapshot) -> ExpertOutput:
        if self.fundamental_state is None:
            predictions = [
                build_prediction(
                    entry.horse_id,
                    None,
                    0.95,
                    warnings=["race_archetype_unfitted"],
                )
                for entry in race_snapshot.entries
            ]
            return ExpertOutput(
                expert_name=self.name,
                expert_version=self.version,
                race_id=race_snapshot.race.race_id,
                as_of=race_snapshot.as_of,
                status="warning",
                trained=self.trained,
                predictions=predictions,
                warnings=["similarity_model_unfitted"],
                metadata={"horse_level_feature_enabled": False},
                feature_manifest=self.feature_manifest(),
            )
        ability_scores = self._ability_scores(race_snapshot)
        target_signature = build_snapshot_race_signature(race_snapshot, ability_scores, include_market=False)
        target_market_signature = build_snapshot_race_signature(race_snapshot, ability_scores, include_market=True)
        target_matrix = self._target_matrix(self.fundamental_state, target_signature)
        distances, indices = self.fundamental_state.neighbors.kneighbors(target_matrix)
        similar_races: list[SimilarRace] = []
        race_weights: dict[str, float] = {}
        for distance, idx in zip(distances[0], indices[0], strict=True):
            row = self.fundamental_state.features.iloc[int(idx)]
            if str(row["race_id"]) == race_snapshot.race.race_id:
                continue
            if pd.Timestamp(row["post_time"]) >= pd.Timestamp(race_snapshot.as_of):
                continue
            similarities, differences = self._comparison_lists(row, target_signature, include_market=False)
            weight = float(1.0 / (1.0 + distance))
            race_id = str(row["race_id"])
            race_weights[race_id] = weight
            similar_races.append(
                SimilarRace(
                    race_id=race_id,
                    race_name=str(row["race_name"]),
                    similarity=weight,
                    similarities=similarities,
                    differences=differences,
                    sample_size=int(len(similar_races) + 1),
                    evidence_id=f"similar::{race_id}",
                    used_signature_type="fundamental_race_signature",
                    future_excluded=True,
                    self_excluded=True,
                    effective_weight=weight,
                )
            )
        top_similarity = max((item.similarity for item in similar_races), default=0.0)
        pace_pressure = float(pd.to_numeric(pd.Series([target_signature["pace_pressure"]]), errors="coerce").fillna(0.0).iloc[0])
        role_signatures = self._current_role_signature(race_snapshot, ability_scores, pace_pressure)
        candidate_roles = self.role_examples[self.role_examples["race_id"].astype(str).isin(race_weights)] if not self.role_examples.empty else pd.DataFrame()
        predictions = []
        role_details: list[dict[str, object]] = []
        integrator_features_by_horse: dict[str, dict[str, float | None]] = {}
        warnings: list[str] = []
        for entry in race_snapshot.entries:
            role_signature = role_signatures[entry.horse_id]
            horse_warnings: list[str] = []
            weighted_win_rate = None
            weighted_top3_rate = None
            ess = 0.0
            uncertainty = 0.95
            finish_distribution: dict[str, float] = {}
            similar_examples: list[dict[str, object]] = []
            score = None
            if not candidate_roles.empty:
                candidates = candidate_roles.copy()
                numeric_cols = [
                    "ability_percentile_in_race",
                    "early_speed_percentile",
                    "sustained_speed_percentile",
                    "late_speed_percentile",
                    "gate_relative_position",
                    "pace_fit",
                    "suitability_score",
                    "scenario_sensitivity",
                ]
                current = (
                    pd.to_numeric(pd.Series([role_signature[col] for col in numeric_cols]), errors="coerce")
                    .fillna(0.0)
                    .to_numpy(dtype=float)
                )
                matrix = candidates[numeric_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
                distances = np.sqrt(((matrix - current) ** 2).mean(axis=1))
                style_bonus = np.where(candidates["running_style"].astype(str).eq(str(role_signature["running_style"])), 1.15, 0.8)
                race_weight = candidates["race_id"].astype(str).map(race_weights).fillna(0.0).to_numpy(dtype=float)
                weights = race_weight * style_bonus / (1.0 + distances)
                weights = np.clip(weights, 0.0, self.role_similarity_weight_cap)
                positive = weights > 0
                candidates = candidates.loc[positive].copy()
                weights = weights[positive]
                if len(candidates) >= 2:
                    candidates["weight"] = weights
                    total_weight = float(weights.sum())
                    squared = float((weights**2).sum())
                    ess = 0.0 if squared <= 0 else total_weight**2 / squared
                    weighted_win_rate = float(np.average(candidates["win"], weights=weights))
                    weighted_top3_rate = float(np.average(candidates["top3"], weights=weights))
                    score = weighted_win_rate if ess >= self.min_effective_sample_size else None
                    uncertainty = float(min(1.0, max(0.08, 1.0 - min(ess, 8.0) / 10.0 + max(0.0, self.similarity_threshold + 0.15 - top_similarity))))
                    finish_frame = candidates["finish_position"].fillna(99).astype(int)
                    for rank in range(1, min(len(race_snapshot.entries), 6) + 1):
                        mask = finish_frame.eq(rank).to_numpy(dtype=float)
                        finish_distribution[str(rank)] = float(np.average(mask, weights=weights))
                    finish_distribution["other"] = float(max(0.0, 1.0 - sum(finish_distribution.values())))
                    similar_examples = candidates.nlargest(5, "weight")[["race_id", "horse_id", "finish_position", "weight"]].to_dict(orient="records")
                    if ess < self.min_effective_sample_size + 1.0:
                        horse_warnings.append("role_similarity_low_sample")
                    if top_similarity < self.similarity_threshold:
                        horse_warnings.append("race_similarity_low_confidence")
                else:
                    horse_warnings.append("role_similarity_no_neighbors")
            else:
                horse_warnings.append("role_similarity_no_similar_races")
            predictions.append(
                build_prediction(
                    entry.horse_id,
                    score,
                    uncertainty,
                    {
                        "weighted_win_rate": weighted_win_rate,
                        "weighted_top3_rate": weighted_top3_rate,
                        "effective_sample_size": ess if ess > 0 else None,
                        "race_similarity_quality": top_similarity,
                    },
                    warnings=horse_warnings,
                )
            )
            role_details.append(
                {
                    "horse_id": entry.horse_id,
                    "role_signature": role_signature,
                    "similar_role_examples": similar_examples,
                    "weighted_win_rate": weighted_win_rate,
                    "weighted_top3_rate": weighted_top3_rate,
                    "weighted_finish_distribution": finish_distribution,
                    "effective_sample_size": ess,
                    "uncertainty": uncertainty,
                    "warnings": horse_warnings,
                }
            )
            integrator_features_by_horse[entry.horse_id] = {
                "race_archetype_role_win_rate": weighted_win_rate if ess >= self.min_effective_sample_size else None,
                "race_archetype_role_top3_rate": weighted_top3_rate if ess >= self.min_effective_sample_size else None,
                "race_archetype_role_uncertainty": uncertainty,
                "race_archetype_role_effective_sample_size": ess if ess > 0 else None,
                "race_archetype_race_similarity_quality": top_similarity,
            }
            warnings.extend(horse_warnings)
        evidence = [
            make_evidence(
                evidence_id=f"similar::{race_snapshot.race.race_id}",
                evidence_type="similar_races",
                source_id="race_archetype",
                race_id=race_snapshot.race.race_id,
                summary=f"Race-level similarity lookup returned {len(similar_races)} historical neighbors",
            )
        ]
        if len(similar_races) < 3:
            warnings.append("similar_race_sample_too_small")
        if top_similarity < self.similarity_threshold:
            warnings.append("similarity_low_confidence")
        return ExpertOutput(
            expert_name=self.name,
            expert_version=self.version,
            race_id=race_snapshot.race.race_id,
            as_of=race_snapshot.as_of,
            status="warning" if warnings else "ok",
            trained=self.trained,
            predictions=predictions,
            similar_races=similar_races,
            hypotheses=[
                Hypothesis(
                    hypothesis_id="fundamental_race_signature",
                    statement="Race similarity and role similarity are computed from a market-free race signature and role profile before any market-aware view is added.",
                    probability=top_similarity if top_similarity > 0 else None,
                    break_conditions=["similar_race_sample_too_small", "similarity_low_confidence"],
                )
            ],
            evidence=evidence,
            effective_sample_size=float(len(similar_races)),
            uncertainty=float(max(0.2, 1.0 - len(similar_races) * 0.1)),
            ood_score=float(1.0 - top_similarity),
            warnings=sorted(set(warnings)),
            metadata={
                "horse_level_feature_enabled": True,
                "fundamental_race_signature": target_signature,
                "market_aware_race_signature": target_market_signature,
                "role_similarities": role_details,
                "integrator_features_by_horse": integrator_features_by_horse,
                "race_similarity_quality": top_similarity,
                "min_effective_sample_size": self.min_effective_sample_size,
                "similarity_threshold": self.similarity_threshold,
            },
            feature_manifest=self.feature_manifest(),
        )
