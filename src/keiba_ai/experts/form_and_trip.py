from __future__ import annotations

import numpy as np
import pandas as pd

from keiba_ai.experts.base import Expert, build_prediction, make_evidence
from keiba_ai.features.base import softmax
from keiba_ai.features.form import interval_effect, pace_load_proxy, recent_trend
from keiba_ai.features.manifest import manifest_entry
from keiba_ai.schemas.expert import ExpertOutput
from keiba_ai.schemas.feature import FeatureDomain
from keiba_ai.schemas.race import RaceSnapshot


class StateEstimator:
    def estimate(self, race_snapshot: RaceSnapshot, horse_id: str) -> tuple[float, float, dict[str, float | None], list[str]]:
        raise NotImplementedError


class TimeDecayStateEstimator(StateEstimator):
    def estimate(self, race_snapshot: RaceSnapshot, horse_id: str) -> tuple[float, float, dict[str, float | None], list[str]]:
        past = sorted(
            [record for record in race_snapshot.past_runs if record.horse_id == horse_id],
            key=lambda record: record.race_date or record.available_at,
        )
        if not past:
            uncertainty = 0.95
            return (
                0.0,
                uncertainty,
                {
                    "recent_residual": None,
                    "rest_effect": None,
                    "age_or_development_effect": None,
                    "recent_stability": None,
                    "recent_pace_load": None,
                    "last_trip_difficulty": None,
                    "race_interval_effect": None,
                    "form_trend_slope": None,
                    "overuse_risk": None,
                    "comeback_risk": None,
                    "training_signal": None,
                    "paddock_signal": None,
                    "state_score": 0.0,
                    "state_uncertainty": uncertainty,
                },
                ["state_prior_only"],
            )
        recent = past[-4:]
        positions = pd.Series([record.finish_position for record in recent], dtype="float64")
        finish_times = pd.Series([record.finish_time for record in recent], dtype="float64")
        recent_residual = float(-(positions.iloc[-1] - positions.mean(skipna=True)) / 6.0) if len(positions.dropna()) >= 2 else 0.0
        last_gap_days = float((pd.Timestamp(race_snapshot.race.post_time) - pd.Timestamp(recent[-1].race_date or recent[-1].available_at)).days)
        rest_effect = interval_effect(last_gap_days) or 0.0
        age_or_development = float(0.15 if (next((entry.age for entry in race_snapshot.entries if entry.horse_id == horse_id), 4) or 4) <= 4 else -0.05)
        recent_stability = float(-(positions.std(skipna=True) or 0.0) / 5.0) if len(positions.dropna()) >= 2 else 0.0
        pace_load_values = [pace_load_proxy(record.passing_positions, record.margin) for record in recent]
        recent_pace_load = -float(pd.Series(pace_load_values, dtype="float64").mean(skipna=True) or 0.0)
        last_time = float(finish_times.iloc[-1]) if finish_times.notna().any() else None
        baseline_time = float(finish_times.mean(skipna=True)) if finish_times.notna().any() else None
        time_residual = 0.0 if last_time is None or baseline_time is None else float(-(last_time - baseline_time) / 8.0)
        last_trip_difficulty = None
        tokens = [token for token in str(recent[-1].passing_positions or "").split("-") if token]
        token_values = pd.to_numeric(pd.Series(tokens), errors="coerce").dropna()
        if len(token_values) >= 2:
            last_trip_difficulty = float((token_values.max() - token_values.min()) / max(1.0, len(token_values)))
        race_intervals = pd.Series(pd.to_datetime([record.race_date or record.available_at for record in past], utc=True)).sort_values().diff().dt.days.dropna()
        race_interval_effect = None if race_intervals.empty else float((race_intervals.mean() - 28.0) / 56.0)
        form_trend = recent_trend(pd.Series([record.finish_position for record in recent], dtype="float64"))
        form_trend_slope = None if form_trend is None else float(-form_trend / 6.0)
        overuse_risk = None if last_gap_days >= 14 else float(max(0.0, 1.0 - last_gap_days / 14.0))
        comeback_risk = float(max(0.0, (last_gap_days - 90.0) / 120.0)) if last_gap_days > 90 else 0.0
        training_rows = [item for item in race_snapshot.training_logs if item.horse_id == horse_id]
        training_signal = None
        if training_rows:
            latest_training = sorted(training_rows, key=lambda row: row.log_date or row.available_at)[-3:]
            training_values = pd.Series([row.training_score for row in latest_training], dtype="float64").dropna()
            training_signal = None if training_values.empty else float(training_values.mean() / 10.0)
        paddock_rows = [item for item in race_snapshot.paddock if item.horse_id == horse_id]
        paddock_signal = None
        if paddock_rows:
            paddock_values = pd.Series([row.paddock_score for row in paddock_rows], dtype="float64").dropna()
            paddock_signal = None if paddock_values.empty else float(paddock_values.mean() / 10.0)
        score = (
            0.25 * recent_residual
            + 0.18 * rest_effect
            + 0.10 * age_or_development
            + 0.17 * recent_stability
            + 0.10 * recent_pace_load
            + 0.10 * time_residual
            - 0.10 * (last_trip_difficulty or 0.0)
            + 0.05 * (form_trend_slope or 0.0)
            - 0.06 * (overuse_risk or 0.0)
            - 0.04 * (comeback_risk or 0.0)
            + 0.05 * (training_signal or 0.0)
            + 0.04 * (paddock_signal or 0.0)
        )
        uncertainty = float(max(0.18, 0.92 - min(len(recent), 4) * 0.14 + (0.05 if last_trip_difficulty is None else 0.0) + (0.03 if training_signal is None else 0.0)))
        warnings = ["trip_difficulty_unknown"] if last_trip_difficulty is None else []
        if training_signal is None:
            warnings.append("training_signal_unknown")
        if paddock_signal is None:
            warnings.append("paddock_signal_unknown")
        return (
            score,
            uncertainty,
            {
                "recent_residual": recent_residual,
                "rest_effect": rest_effect,
                "age_or_development_effect": age_or_development,
                "recent_stability": recent_stability,
                "recent_pace_load": recent_pace_load,
                "last_trip_difficulty": last_trip_difficulty,
                "race_interval_effect": race_interval_effect,
                "form_trend_slope": form_trend_slope,
                "overuse_risk": overuse_risk,
                "comeback_risk": comeback_risk,
                "training_signal": training_signal,
                "paddock_signal": paddock_signal,
                "state_score": score,
                "state_uncertainty": uncertainty,
            },
            warnings,
        )


class FormExpert(Expert):
    name = "form"

    def __init__(self) -> None:
        self.estimator: StateEstimator = TimeDecayStateEstimator()

    def feature_manifest(self) -> list:
        manifest = [
            manifest_entry(
                feature_name="expert_form",
                domain=FeatureDomain.FUNDAMENTAL,
                source_table="past_runs",
                source_columns=["finish_position", "finish_time", "margin", "available_at"],
                description="Current-state score from recent residuals, rest effect, stability, and recent pace load.",
            )
        ]
        for feature_name, description in [
            ("form_recent_residual", "Residual of latest run versus recent baseline."),
            ("form_rest_effect", "Rest interval effect relative to a moderate layoff prior."),
            ("form_race_interval_effect", "Race-interval derived state effect."),
            ("form_recent_stability", "Recent stability of finish outcomes."),
            ("form_recent_pace_load", "Recent pace load proxy from margins and passing positions."),
            ("form_form_trend_slope", "Slope of recent form trend."),
            ("form_last_trip_difficulty_proxy", "Proxy for trip difficulty from passing-position swings."),
            ("form_overuse_risk", "Risk from overly short spacing."),
            ("form_comeback_risk", "Risk from very long layoff."),
        ]:
            manifest.append(
                manifest_entry(
                    feature_name=feature_name,
                    domain=FeatureDomain.FUNDAMENTAL,
                    source_table="past_runs",
                    source_columns=["finish_position", "finish_time", "margin", "passing_positions", "race_date"],
                    description=description,
                )
            )
        return manifest

    def predict(self, race_snapshot: RaceSnapshot) -> ExpertOutput:
        predictions = []
        evidence = []
        scores: list[float] = []
        integrator_features_by_horse: dict[str, dict[str, float | None]] = {}
        for entry in race_snapshot.entries:
            score, uncertainty, contributions, warnings = self.estimator.estimate(race_snapshot, entry.horse_id)
            scores.append(score)
            predictions.append(build_prediction(entry.horse_id, score, uncertainty, contributions, warnings=warnings))
            integrator_features_by_horse[entry.horse_id] = {
                "form_recent_residual": contributions.get("recent_residual"),
                "form_rest_effect": contributions.get("rest_effect"),
                "form_race_interval_effect": contributions.get("race_interval_effect"),
                "form_recent_stability": contributions.get("recent_stability"),
                "form_recent_pace_load": contributions.get("recent_pace_load"),
                "form_form_trend_slope": contributions.get("form_trend_slope"),
                "form_last_trip_difficulty_proxy": contributions.get("last_trip_difficulty"),
                "form_overuse_risk": contributions.get("overuse_risk"),
                "form_comeback_risk": contributions.get("comeback_risk"),
            }
            evidence.append(
                make_evidence(
                    evidence_id=f"form::{entry.horse_id}",
                    evidence_type="recent_form",
                    source_id="form",
                    race_id=race_snapshot.race.race_id,
                    horse_id=entry.horse_id,
                    summary=f"Current-state estimate from recent residuals and rest profile for {entry.horse_id}",
                )
            )
        probs = softmax(scores)
        for prediction, prob in zip(predictions, probs, strict=True):
            prediction.win_probability = float(prob)
            prediction.top3_probability = float(min(0.95, 0.10 + prob * 1.7))
        return ExpertOutput(
            expert_name=self.name,
            expert_version=self.version,
            race_id=race_snapshot.race.race_id,
            as_of=race_snapshot.as_of,
            status="ok",
            trained=self.trained,
            predictions=predictions,
            evidence=evidence,
            applicable_conditions=["recent runs available", "trip difficulty optional"],
            effective_sample_size=float(len(race_snapshot.past_runs)),
            uncertainty=float(np.mean([prediction.uncertainty or 0.0 for prediction in predictions])) if predictions else None,
            ood_score=float(max((prediction.uncertainty or 0.0 for prediction in predictions), default=0.0)),
            warnings=sorted({warning for prediction in predictions for warning in prediction.warnings}),
            feature_manifest=self.feature_manifest(),
            metadata={
                "state_estimator": "time_decay_baseline",
                "horse_states": {prediction.horse_id: prediction.feature_contributions for prediction in predictions},
                "integrator_features_by_horse": integrator_features_by_horse,
            },
        )
