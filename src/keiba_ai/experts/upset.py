from __future__ import annotations

import math

import numpy as np
import pandas as pd

from keiba_ai.experts.base import Expert, build_prediction
from keiba_ai.features.base import softmax
from keiba_ai.features.manifest import manifest_entry
from keiba_ai.schemas.expert import ExpertOutput
from keiba_ai.schemas.feature import FeatureDomain
from keiba_ai.schemas.race import RaceSnapshot


class UncertaintyExpert(Expert):
    name = "uncertainty"

    def feature_manifest(self) -> list:
        return [
            manifest_entry(
                feature_name="expert_uncertainty",
                domain=FeatureDomain.METADATA,
                source_table="entries",
                source_columns=["horse_id"],
                description="Intrinsic uncertainty score from history scarcity, field entropy, and scenario volatility.",
            ),
            manifest_entry(
                feature_name="missing_info_score",
                domain=FeatureDomain.METADATA,
                source_table="expert_output",
                source_columns=["expert_uncertainty"],
                description="Missing-information burden from absent history, sectionals, training, and paddock signals.",
            ),
            manifest_entry(
                feature_name="hidden_upside_score",
                domain=FeatureDomain.FUNDAMENTAL,
                source_table="past_runs",
                source_columns=["finish_position", "race_date", "jockey_id"],
                description="Latent upside proxy from youth, improving recent profile, and positive intent/training cues.",
            ),
            manifest_entry(
                feature_name="hidden_risk_score",
                domain=FeatureDomain.METADATA,
                source_table="expert_output",
                source_columns=["expert_uncertainty"],
                description="Hidden downside proxy from uncertainty, sparse evidence, and scenario fragility.",
            ),
            manifest_entry(
                feature_name="robust_win_path_score",
                domain=FeatureDomain.FUNDAMENTAL,
                source_table="past_runs",
                source_columns=["finish_position", "passing_positions", "margin"],
                description="Robustness of the horse's winning path under differing pace/trip outcomes.",
            ),
            manifest_entry(
                feature_name="market_belief_gap",
                domain=FeatureDomain.MARKET,
                source_table="odds_snapshots",
                source_columns=["odds", "observed_at"],
                description="Gap between current market belief and uncertainty-side latent win support.",
            ),
            manifest_entry(
                feature_name="scenario_dependence",
                domain=FeatureDomain.METADATA,
                source_table="entries",
                source_columns=["declared_running_style"],
                description="Sensitivity of the horse's case to a narrow pace scenario subset.",
            ),
            manifest_entry(
                feature_name="intent_proxy_score",
                domain=FeatureDomain.FUNDAMENTAL,
                source_table="entries",
                source_columns=["jockey_id", "trainer_id", "race_class"],
                description="Proxy v1 for intent from jockey change, campaign stage, and class move context.",
            ),
        ]

    def _recent_runs(self, race_snapshot: RaceSnapshot, horse_id: str) -> list:
        return sorted(
            [record for record in race_snapshot.past_runs if record.horse_id == horse_id],
            key=lambda record: record.race_date or record.available_at,
        )

    def _market_probabilities(self, race_snapshot: RaceSnapshot) -> dict[str, float]:
        latest_odds = sorted(
            [item for item in race_snapshot.odds_snapshots if item.odds_type == "win"],
            key=lambda item: item.observed_at,
        )
        if not latest_odds:
            return {}
        latest_frame = pd.DataFrame(
            {
                "horse_id": [item.horse_id for item in latest_odds],
                "odds": [item.odds for item in latest_odds],
            }
        ).dropna()
        latest_frame = latest_frame.groupby("horse_id", as_index=False).tail(1)
        implied = 1.0 / latest_frame["odds"].clip(lower=1.01)
        if implied.sum() <= 0:
            return {}
        probs = implied / implied.sum()
        return dict(zip(latest_frame["horse_id"].astype(str), probs.astype(float), strict=False))

    def _class_rank(self, race_class: str | None) -> float:
        mapping = {
            "G1": 6.0,
            "G2": 5.0,
            "G3": 4.0,
            "Listed": 3.0,
            "Open": 2.0,
            "Allowance": 1.0,
        }
        return float(mapping.get(str(race_class or ""), 2.0))

    def predict(self, race_snapshot: RaceSnapshot) -> ExpertOutput:
        scores = []
        predictions = []
        front_count = sum(1 for entry in race_snapshot.entries if (entry.declared_running_style or "") == "front")
        base_entropy = min(1.0, math.log(max(2, len(race_snapshot.entries))) / 3.0)
        market_prob_by_horse = self._market_probabilities(race_snapshot)
        market_probs = list(market_prob_by_horse.values())
        favorite_loss_probability = float(min(0.95, 0.18 + 0.08 * max(0, len(race_snapshot.entries) - 8) / 8.0 + 0.05 * max(0, front_count - 1)))
        top_favorites_probability_mass = float(sum(sorted(market_probs, reverse=True)[:3])) if market_probs else None
        longshot_win_probability = None if not market_probs else float(max(0.0, 1.0 - sum(sorted(market_probs, reverse=True)[:4])))
        market_surprise_risk = None if top_favorites_probability_mass is None else float(max(0.0, 1.0 - top_favorites_probability_mass))
        integrator_features_by_horse: dict[str, dict[str, float | None]] = {}
        for entry in race_snapshot.entries:
            recent = self._recent_runs(race_snapshot, entry.horse_id)
            history_count = len(recent)
            ood = 1.0 if history_count == 0 else max(0.0, 0.6 - history_count * 0.08)
            scenario_variance = 0.3 if front_count >= 3 else 0.15
            intrinsic_uncertainty = base_entropy + ood + scenario_variance
            has_sectionals = any(item.horse_id == entry.horse_id for item in race_snapshot.sectionals)
            has_training = any(item.horse_id == entry.horse_id for item in race_snapshot.training_logs)
            has_paddock = any(item.horse_id == entry.horse_id for item in race_snapshot.paddock)
            missing_info_score = float(
                min(
                    1.0,
                    0.35 * (1.0 if history_count == 0 else max(0.0, 1.0 - min(history_count, 5) / 5.0))
                    + 0.20 * (0.0 if has_sectionals else 1.0)
                    + 0.20 * (0.0 if has_training else 1.0)
                    + 0.15 * (0.0 if has_paddock else 1.0)
                    + 0.10 * min(1.0, intrinsic_uncertainty),
                )
            )
            recent_positions = pd.Series([record.finish_position for record in recent[-3:]], dtype="float64").dropna()
            improving = 0.0
            if len(recent_positions) >= 2:
                improving = float(max(0.0, (recent_positions.iloc[0] - recent_positions.iloc[-1]) / 10.0))
            style = (entry.declared_running_style or "").lower()
            scenario_dependence = float(
                min(
                    1.0,
                    0.55 * scenario_variance
                    + 0.25 * (1.0 if style in {"front", "closer"} else 0.45)
                    + 0.20 * max(0.0, base_entropy - 0.25),
                )
            )
            robust_win_path_score = float(
                max(
                    0.0,
                    min(
                        1.0,
                        0.55 * (1.0 - min(1.0, intrinsic_uncertainty))
                        + 0.20 * (1.0 - scenario_dependence)
                        + 0.15 * improving
                        + 0.10 * (0.0 if missing_info_score > 0.6 else 1.0),
                    ),
                )
            )
            last_gap_days = None
            jockey_change = 0.0
            class_move = 0.0
            return_cycle = 0.0
            if recent:
                last_run = recent[-1]
                last_gap_days = float((pd.Timestamp(race_snapshot.race.post_time) - pd.Timestamp(last_run.race_date or last_run.available_at)).days)
                jockey_change = 1.0 if (entry.jockey_id and last_run.jockey_id and entry.jockey_id != last_run.jockey_id) else 0.0
                class_move = max(0.0, (self._class_rank(race_snapshot.race.race_class) - self._class_rank(last_run.race_class)) / 6.0)
                return_cycle = 1.0 if last_gap_days >= 90 else 0.45 if last_gap_days >= 45 else 0.0
            intent_proxy_score = float(min(1.0, 0.40 * jockey_change + 0.35 * return_cycle + 0.25 * class_move))
            hidden_upside_score = float(
                min(
                    1.0,
                    0.35 * improving
                    + 0.20 * intent_proxy_score
                    + 0.15 * (1.0 if (entry.age or 99) <= 4 else 0.25)
                    + 0.15 * (0.0 if missing_info_score > 0.8 else 1.0 - missing_info_score)
                    + 0.15 * max(0.0, 0.75 - ood),
                )
            )
            hidden_risk_score = float(
                min(
                    1.0,
                    0.35 * min(1.0, intrinsic_uncertainty)
                    + 0.25 * missing_info_score
                    + 0.20 * scenario_dependence
                    + 0.20 * ood,
                )
            )
            latent_support = float(
                min(
                    0.95,
                    max(
                        0.01,
                        0.16
                        + 0.24 * hidden_upside_score
                        + 0.16 * robust_win_path_score
                        - 0.14 * hidden_risk_score
                        - 0.12 * missing_info_score,
                    ),
                )
            )
            market_belief_gap = float(latent_support - float(market_prob_by_horse.get(entry.horse_id, 0.0)))
            scores.append(intrinsic_uncertainty)
            predictions.append(
                build_prediction(
                    entry.horse_id,
                    intrinsic_uncertainty,
                    min(1.0, intrinsic_uncertainty),
                    {
                        "favorite_loss_probability": favorite_loss_probability,
                        "longshot_win_probability": longshot_win_probability,
                        "top_favorites_probability_mass": top_favorites_probability_mass,
                        "predictive_entropy": base_entropy,
                        "scenario_variance": scenario_variance,
                        "expert_disagreement": None,
                        "market_fundamental_divergence": None,
                        "similarity_data_scarcity": float(max(0.0, 1.0 - min(history_count, 5) / 5.0)),
                        "ood_score": ood,
                        "intrinsic_uncertainty": intrinsic_uncertainty,
                        "market_surprise_risk": market_surprise_risk,
                        "missing_info_score": missing_info_score,
                        "hidden_upside_score": hidden_upside_score,
                        "hidden_risk_score": hidden_risk_score,
                        "robust_win_path_score": robust_win_path_score,
                        "market_belief_gap": market_belief_gap,
                        "scenario_dependence": scenario_dependence,
                        "intent_proxy_score": intent_proxy_score,
                    },
                    warnings=["newcomer_uncertainty"] if history_count == 0 else [],
                )
            )
            integrator_features_by_horse[entry.horse_id] = {
                "missing_info_score": missing_info_score,
                "hidden_upside_score": hidden_upside_score,
                "hidden_risk_score": hidden_risk_score,
                "robust_win_path_score": robust_win_path_score,
                "market_belief_gap": market_belief_gap,
                "scenario_dependence": scenario_dependence,
                "intent_proxy_score": intent_proxy_score,
            }
        probs = softmax(scores)
        for prediction, prob in zip(predictions, probs, strict=True):
            prediction.win_probability = float(prob)
            prediction.top3_probability = float(min(0.9, prob * 1.1 + 0.1))
        entropy = float(-sum(prob * math.log(max(prob, 1e-8)) for prob in probs))
        return ExpertOutput(
            expert_name=self.name,
            expert_version=self.version,
            race_id=race_snapshot.race.race_id,
            as_of=race_snapshot.as_of,
            status="ok",
            trained=self.trained,
            predictions=predictions,
            applicable_conditions=["history count", "field entropy", "market snapshots optional"],
            effective_sample_size=float(len(race_snapshot.entries)),
            uncertainty=float(np.mean([prediction.uncertainty or 0.0 for prediction in predictions])) if predictions else None,
            warnings=sorted({warning for prediction in predictions for warning in prediction.warnings}),
            feature_manifest=self.feature_manifest(),
            metadata={
                "favorite_loss_probability": favorite_loss_probability,
                "longshot_win_probability": longshot_win_probability,
                "top_favorites_probability_mass": top_favorites_probability_mass,
                "predictive_entropy": entropy,
                "scenario_variance": 0.3 if front_count >= 3 else 0.15,
                "expert_disagreement": None,
                "market_fundamental_divergence": None,
                "similarity_data_scarcity": None,
                "ood_score": max((prediction.feature_contributions.get("ood_score") or 0.0 for prediction in predictions), default=0.0),
                "intrinsic_uncertainty": float(np.mean(scores)) if scores else None,
                "market_surprise_risk": market_surprise_risk,
                "integrator_features_by_horse": integrator_features_by_horse,
            },
        )
