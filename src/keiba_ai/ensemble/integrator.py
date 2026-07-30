from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from keiba_ai.ensemble.calibration import TemperatureScaler
from keiba_ai.ensemble.race_softmax import RaceSoftmaxModel, fit_race_softmax
from keiba_ai.features.base import softmax
from keiba_ai.schemas.expert import ExpertOutput
from keiba_ai.schemas.feature import FeatureDomain, FeatureManifestEntry

ALLOWED_NO_MARKET_DOMAINS = {
    FeatureDomain.FUNDAMENTAL,
    FeatureDomain.RESULT_HISTORY,
    FeatureDomain.METADATA,
}

_ACTIVE_BLEND_MIN_NO_MARKET_WEIGHT = 0.12
_ACTIVE_BLEND_MAX_NO_MARKET_WEIGHT = 0.48
DEFAULT_ACTIVE_POLICY_NAME = "active_conservative"


def _has_predictive_scores(output: ExpertOutput) -> bool:
    return any(prediction.score is not None for prediction in output.predictions)


def _normalize_by_race(frame: pd.DataFrame, values: pd.Series) -> pd.Series:
    normalized = pd.to_numeric(values, errors="coerce").fillna(0.0).clip(lower=0.0)
    totals = frame.assign(_value=normalized).groupby("race_id", sort=False)["_value"].transform("sum")
    fallback = frame.groupby("race_id", sort=False)["horse_id"].transform("count").clip(lower=1)
    return (normalized / totals.clip(lower=1e-8)).where(totals > 0, 1.0 / fallback)


def _race_rank(frame: pd.DataFrame, column: str) -> pd.Series:
    return (
        frame.groupby("race_id", sort=False)[column]
        .rank(ascending=False, method="first")
        .astype(float)
    )


def _race_top_margin(frame: pd.DataFrame, column: str) -> pd.Series:
    probs = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)
    work = frame[["race_id"]].copy()
    work["_prob"] = probs
    margins: dict[object, float] = {}
    for race_id, group in work.groupby("race_id", sort=False):
        top = group["_prob"].nlargest(2).tolist()
        if len(top) >= 2:
            margins[race_id] = float(max(top[0] - top[1], 0.0))
        else:
            margins[race_id] = float(top[0]) if top else 0.0
    return frame["race_id"].map(margins).fillna(0.0)


def _optional_feature(frame: pd.DataFrame, columns: list[str], default: float = 0.0) -> pd.Series:
    present = [column for column in columns if column in frame.columns]
    if not present:
        return pd.Series(default, index=frame.index, dtype=float)
    return frame[present].apply(pd.to_numeric, errors="coerce").fillna(default).mean(axis=1)


def _active_policy_context(
    frame: pd.DataFrame,
    *,
    market_integrated_column: str,
    no_market_column: str,
    pure_market_column: str,
) -> dict[str, pd.Series]:
    market_integrated = _normalize_by_race(frame, pd.to_numeric(frame[market_integrated_column], errors="coerce"))
    no_market = _normalize_by_race(frame, pd.to_numeric(frame[no_market_column], errors="coerce"))
    pure_market = _normalize_by_race(frame, pd.to_numeric(frame[pure_market_column], errors="coerce"))
    availability_columns = [
        column for column in frame.columns
        if column.endswith("_available") and "market" not in column and not column.startswith("candidate_")
    ]
    uncertainty_columns = [
        column for column in frame.columns
        if column.endswith("_uncertainty") and "market" not in column
    ]
    support = (
        frame[availability_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0).mean(axis=1)
        if availability_columns
        else pd.Series(0.5, index=frame.index, dtype=float)
    )
    confidence = (
        1.0 - frame[uncertainty_columns].apply(pd.to_numeric, errors="coerce").fillna(0.5).mean(axis=1).clip(lower=0.0, upper=1.0)
        if uncertainty_columns
        else pd.Series(0.5, index=frame.index, dtype=float)
    )
    market_rank = _race_rank(frame.assign(_probability=market_integrated), "_probability")
    no_market_rank = _race_rank(frame.assign(_probability=no_market), "_probability")
    pure_market_rank = _race_rank(frame.assign(_probability=pure_market), "_probability")
    rank_gain = (market_rank - no_market_rank).clip(lower=-20.0, upper=20.0)
    rank_gain_positive = (rank_gain / 10.0).clip(lower=0.0, upper=1.0)
    divergence = (market_integrated - pure_market).abs()
    non_market_edge = (no_market - pure_market).abs()
    prob_gap = (no_market - market_integrated).clip(lower=-1.0, upper=1.0)
    positive_prob_gap = prob_gap.clip(lower=0.0, upper=1.0)
    market_margin = _race_top_margin(frame.assign(_probability=market_integrated), "_probability").clip(lower=0.0, upper=1.0)
    longshot_flag = pure_market_rank.ge(7).astype(float)
    deep_longshot_flag = pure_market_rank.ge(10).astype(float)
    top5_flip = (
        market_rank.gt(5).astype(float)
        * no_market_rank.le(5).astype(float)
    )
    hidden_upside = _optional_feature(frame, ["hidden_upside_score", "robust_win_path_score", "scenario_dependence", "intent_proxy_score"])
    hidden_risk = _optional_feature(frame, ["hidden_risk_score", "ability_uncertainty", "missing_info_score"], default=0.0).clip(lower=0.0, upper=1.0)
    return {
        "market_integrated": market_integrated,
        "no_market": no_market,
        "pure_market": pure_market,
        "support": support.clip(lower=0.0, upper=1.0),
        "confidence": confidence.clip(lower=0.0, upper=1.0),
        "market_rank": market_rank,
        "no_market_rank": no_market_rank,
        "pure_market_rank": pure_market_rank,
        "rank_gain_positive": rank_gain_positive,
        "divergence": divergence.clip(lower=0.0, upper=1.0),
        "non_market_edge": non_market_edge.clip(lower=0.0, upper=1.0),
        "positive_prob_gap": positive_prob_gap,
        "market_margin": market_margin,
        "longshot_flag": longshot_flag,
        "deep_longshot_flag": deep_longshot_flag,
        "top5_flip": top5_flip,
        "hidden_upside": hidden_upside.clip(lower=0.0, upper=1.0),
        "hidden_risk": hidden_risk,
    }


def active_policy_no_market_weight(
    frame: pd.DataFrame,
    *,
    market_integrated_column: str,
    no_market_column: str,
    pure_market_column: str,
    policy_name: str = DEFAULT_ACTIVE_POLICY_NAME,
) -> pd.Series:
    ctx = _active_policy_context(
        frame,
        market_integrated_column=market_integrated_column,
        no_market_column=no_market_column,
        pure_market_column=pure_market_column,
    )
    support = ctx["support"]
    confidence = ctx["confidence"]
    divergence = ctx["divergence"]
    non_market_edge = ctx["non_market_edge"]
    positive_prob_gap = ctx["positive_prob_gap"]
    rank_gain_positive = ctx["rank_gain_positive"]
    longshot_flag = ctx["longshot_flag"]
    deep_longshot_flag = ctx["deep_longshot_flag"]
    top5_flip = ctx["top5_flip"]
    hidden_upside = ctx["hidden_upside"]
    hidden_risk = ctx["hidden_risk"]
    market_margin = ctx["market_margin"]

    balanced_raw = (
        _ACTIVE_BLEND_MIN_NO_MARKET_WEIGHT
        + 0.18 * support
        + 0.12 * confidence
        + 0.40 * divergence
        + 0.18 * non_market_edge
    )
    balanced = balanced_raw.clip(lower=_ACTIVE_BLEND_MIN_NO_MARKET_WEIGHT, upper=_ACTIVE_BLEND_MAX_NO_MARKET_WEIGHT)

    if policy_name == "active_balanced":
        return balanced
    if policy_name == "active_conservative":
        gate = (
            ((positive_prob_gap >= 0.015) & rank_gain_positive.ge(0.10) & confidence.ge(0.52))
            | ((longshot_flag > 0.0) & positive_prob_gap.ge(0.005) & rank_gain_positive.ge(0.05) & confidence.ge(0.54))
        ).astype(float)
        conservative_base = (
            0.50 * positive_prob_gap
            + 0.30 * rank_gain_positive
            + 0.10 * support
            + 0.10 * confidence
            + 0.05 * hidden_upside
            - 0.05 * hidden_risk
            - 0.10 * market_margin
        ).clip(lower=0.0, upper=1.0)
        return (0.08 * conservative_base * gate).clip(lower=0.0, upper=0.12)
    if policy_name == "active_longshot":
        raw = (
            0.08
            + 0.14 * support
            + 0.10 * confidence
            + 0.18 * divergence
            + 0.16 * positive_prob_gap
            + 0.16 * rank_gain_positive
            + 0.12 * longshot_flag
            + 0.10 * deep_longshot_flag
            + 0.10 * hidden_upside
            - 0.06 * hidden_risk
            - 0.05 * market_margin
        )
        return raw.clip(lower=0.08, upper=0.58)
    if policy_name == "active_top5":
        raw = (
            0.06
            + 0.12 * support
            + 0.08 * confidence
            + 0.12 * divergence
            + 0.10 * positive_prob_gap
            + 0.10 * rank_gain_positive
            + 0.18 * top5_flip
            + 0.08 * hidden_upside
            - 0.10 * hidden_risk
            - 0.08 * market_margin
        )
        return raw.clip(lower=0.05, upper=0.36)
    raise ValueError(f"unknown active policy: {policy_name}")


def derive_pure_market_probabilities(frame: pd.DataFrame) -> pd.Series:
    if "probability_pure_market" in frame.columns:
        return _normalize_by_race(frame, pd.to_numeric(frame["probability_pure_market"], errors="coerce"))
    if "expert_market" in frame.columns:
        logits = pd.to_numeric(frame["expert_market"], errors="coerce").fillna(0.0)
        # MarketExpert stores logit(p / (1-p)); invert to recover the original market win probability.
        recovered = 1.0 / (1.0 + np.exp(-logits.clip(lower=-30.0, upper=30.0)))
        return _normalize_by_race(frame, recovered)
    if "probability_market_raw" in frame.columns:
        return _normalize_by_race(frame, pd.to_numeric(frame["probability_market_raw"], errors="coerce"))
    return _normalize_by_race(frame, pd.Series(0.0, index=frame.index, dtype=float))


def blend_active_probabilities(
    frame: pd.DataFrame,
    *,
    market_integrated_column: str,
    no_market_column: str,
    pure_market_column: str,
    policy_name: str = DEFAULT_ACTIVE_POLICY_NAME,
) -> tuple[pd.Series, pd.Series]:
    market_integrated = _normalize_by_race(frame, pd.to_numeric(frame[market_integrated_column], errors="coerce"))
    no_market = _normalize_by_race(frame, pd.to_numeric(frame[no_market_column], errors="coerce"))
    no_market_weight = active_policy_no_market_weight(
        frame,
        market_integrated_column=market_integrated_column,
        no_market_column=no_market_column,
        pure_market_column=pure_market_column,
        policy_name=policy_name,
    )
    blended = ((1.0 - no_market_weight) * market_integrated) + (no_market_weight * no_market)
    return _normalize_by_race(frame, blended), no_market_weight


class Integrator:
    def __init__(self) -> None:
        self.market_model: RaceSoftmaxModel | None = None
        self.no_market_model: RaceSoftmaxModel | None = None
        self.market_scaler = TemperatureScaler()
        self.no_market_scaler = TemperatureScaler()
        self.feature_names_with_market: list[str] = []
        self.feature_names_no_market: list[str] = []
        self.feature_manifest: list[FeatureManifestEntry] = []
        self.filtered_feature_reasons: dict[str, str] = {}
        self.no_market_availability_gate_weight = 0.15
        self.no_market_uncertainty_penalty_weight = 0.20
        self.no_market_low_sample_penalty_weight = 0.15

    @classmethod
    def from_components(
        cls,
        market_model: RaceSoftmaxModel,
        no_market_model: RaceSoftmaxModel,
        market_scaler: TemperatureScaler,
        no_market_scaler: TemperatureScaler,
        feature_names_with_market: list[str],
        feature_names_no_market: list[str],
        feature_manifest: list[FeatureManifestEntry],
    ) -> Integrator:
        instance = cls()
        instance.market_model = market_model
        instance.no_market_model = no_market_model
        instance.market_scaler = market_scaler
        instance.no_market_scaler = no_market_scaler
        instance.feature_names_with_market = feature_names_with_market
        instance.feature_names_no_market = feature_names_no_market
        instance.feature_manifest = feature_manifest
        return instance

    def fit(self, training_frame: pd.DataFrame, feature_manifest: list[FeatureManifestEntry]) -> Integrator:
        self.feature_manifest = feature_manifest
        score_features = {item.feature_name: item.domain for item in feature_manifest}
        all_features = [column for column in training_frame.columns if column in score_features]
        filtered_features: list[str] = []
        self.filtered_feature_reasons = {}
        for column in all_features:
            series = training_frame[column]
            numeric = pd.to_numeric(series, errors="coerce")
            non_null_rate = float(series.notna().mean())
            unique_count = int(series.nunique(dropna=True))
            variance = None if numeric.notna().sum() == 0 else float(numeric.var(ddof=0))
            if non_null_rate == 0.0:
                self.filtered_feature_reasons[column] = "all_null"
                continue
            if unique_count <= 1:
                self.filtered_feature_reasons[column] = "constant"
                continue
            if variance is not None and variance == 0.0:
                self.filtered_feature_reasons[column] = "zero_variance"
                continue
            filtered_features.append(column)
        self.feature_names_no_market = [
            column for column in filtered_features
            if score_features[column] in ALLOWED_NO_MARKET_DOMAINS
        ]
        self.feature_names_with_market = filtered_features
        self.no_market_model = fit_race_softmax(training_frame, self.feature_names_no_market)
        self.market_model = fit_race_softmax(training_frame, self.feature_names_with_market)
        no_market_logits = pd.Series(self.no_market_model.predict_logits(training_frame), index=training_frame.index)
        market_logits = pd.Series(self.market_model.predict_logits(training_frame), index=training_frame.index)
        timestamps = training_frame["race_post_time"] if "race_post_time" in training_frame.columns else None
        self.no_market_scaler.fit(no_market_logits, training_frame["is_winner"], training_frame["race_id"], timestamps=timestamps)
        self.market_scaler.fit(market_logits, training_frame["is_winner"], training_frame["race_id"], timestamps=timestamps)
        return self

    def _no_market_penalty(self, frame: pd.DataFrame) -> pd.Series:
        availability_columns = [column for column in frame.columns if column.endswith("_available") and "market" not in column]
        uncertainty_columns = [column for column in frame.columns if column.endswith("_uncertainty") and "market" not in column]
        sample_columns = [column for column in frame.columns if column.endswith("_effective_sample_size") or column in {"historical_sample_size", "track_sample_size", "ability_effective_sample_size", "suitability_effective_sample_size"}]
        ood_columns = [column for column in frame.columns if column.endswith("_ood") and "market" not in column]
        penalty = pd.Series(1.0, index=frame.index, dtype=float)
        if availability_columns:
            availability = frame[availability_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0).mean(axis=1)
            penalty *= 1.0 - self.no_market_availability_gate_weight * (1.0 - availability.clip(lower=0.0, upper=1.0))
        if uncertainty_columns:
            uncertainty = frame[uncertainty_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0).mean(axis=1).clip(lower=0.0, upper=1.0)
            penalty *= 1.0 - self.no_market_uncertainty_penalty_weight * uncertainty
        if sample_columns:
            sample_size = frame[sample_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0).max(axis=1)
            low_sample = (sample_size < 2.0).astype(float)
            penalty *= 1.0 - self.no_market_low_sample_penalty_weight * low_sample
        if ood_columns:
            ood_score = frame[ood_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0).max(axis=1).clip(lower=0.0, upper=1.0)
            penalty *= 1.0 - self.no_market_uncertainty_penalty_weight * 0.5 * ood_score
        return penalty.clip(lower=0.5, upper=1.05)

    def compute_no_market_penalty(self, frame: pd.DataFrame) -> pd.Series:
        return self._no_market_penalty(frame)

    def _softmax_from_logits(self, logits: pd.Series, race_ids: pd.Series) -> pd.Series:
        frame = pd.DataFrame({"logit": logits, "race_id": race_ids}).reset_index(drop=True)
        outputs = np.zeros(len(frame), dtype=float)
        logits_array = frame["logit"].to_numpy(dtype=float)
        for positions in frame.groupby("race_id", sort=False).indices.values():
            position_array = np.asarray(positions, dtype=int)
            outputs[position_array] = softmax(logits_array[position_array])
        return pd.Series(outputs, index=logits.index, dtype=float)

    def predict_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        if self.market_model is None or self.no_market_model is None:
            raise RuntimeError("integrator is not fitted")
        out = frame.copy()
        no_market_logits = pd.Series(self.no_market_model.predict_logits(out), index=out.index)
        market_logits = pd.Series(self.market_model.predict_logits(out), index=out.index)
        penalty = self._no_market_penalty(out)
        adjusted_no_market_logits = no_market_logits + penalty.map(lambda value: 0.0 if value <= 0 else float(np.log(value)))
        out["probability_no_market_raw"] = self._softmax_from_logits(adjusted_no_market_logits, out["race_id"])
        out["probability_market_raw"] = self.market_model.predict_race_probabilities(out)
        out["probability_no_market"] = self.no_market_scaler.transform(adjusted_no_market_logits, out["race_id"])
        out["probability_market"] = self.market_scaler.transform(market_logits, out["race_id"])
        out["probability_pure_market"] = derive_pure_market_probabilities(out)
        out["probability_market_integrated_raw"] = _normalize_by_race(out, pd.to_numeric(out["probability_market_raw"], errors="coerce"))
        out["probability_market_integrated"] = _normalize_by_race(out, pd.to_numeric(out["probability_market"], errors="coerce"))
        out["probability_active"], out["active_blend_no_market_weight"] = blend_active_probabilities(
            out,
            market_integrated_column="probability_market_integrated",
            no_market_column="probability_no_market",
            pure_market_column="probability_pure_market",
            policy_name=DEFAULT_ACTIVE_POLICY_NAME,
        )
        out["active_blend_market_weight"] = 1.0 - out["active_blend_no_market_weight"]
        out["active_policy_name"] = DEFAULT_ACTIVE_POLICY_NAME
        return out

    def save(self, path: str | Path) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> Integrator:
        return joblib.load(path)


def build_feature_manifest(expert_outputs: list[ExpertOutput]) -> list[FeatureManifestEntry]:
    manifest: list[FeatureManifestEntry] = []
    seen: set[str] = set()
    for output in expert_outputs:
        if not _has_predictive_scores(output):
            continue
        score_domain = next((item.domain for item in output.feature_manifest if item.feature_name == f"expert_{output.expert_name}"), FeatureDomain.METADATA)
        metadata_domain = FeatureDomain.MARKET if output.expert_name == "market" or output.expert_name.endswith("_market") else FeatureDomain.METADATA
        for item in output.feature_manifest:
            if item.feature_name not in seen:
                manifest.append(item)
                seen.add(item.feature_name)
        prefix = f"expert_{output.expert_name}"
        derived = [
            FeatureManifestEntry(
                feature_name=f"{prefix}_available",
                domain=metadata_domain,
                source_table="expert_output",
                source_columns=[prefix],
                available_at_rule="derived from expert output at prediction time",
                description=f"Availability flag for {output.expert_name}",
            ),
            FeatureManifestEntry(
                feature_name=f"{prefix}_uncertainty",
                domain=metadata_domain if score_domain == FeatureDomain.MARKET else FeatureDomain.METADATA,
                source_table="expert_output",
                source_columns=[prefix],
                available_at_rule="derived from expert output at prediction time",
                description=f"Per-horse uncertainty from {output.expert_name}",
            ),
            FeatureManifestEntry(
                feature_name=f"{prefix}_ood",
                domain=metadata_domain if score_domain == FeatureDomain.MARKET else FeatureDomain.METADATA,
                source_table="expert_output",
                source_columns=[prefix],
                available_at_rule="derived from expert output at prediction time",
                description=f"Out-of-distribution indicator from {output.expert_name}",
            ),
        ]
        for item in derived:
            if item.feature_name not in seen:
                manifest.append(item)
                seen.add(item.feature_name)
    return manifest


def flatten_expert_outputs(
    race_id: str,
    horse_ids: list[str],
    expert_outputs: list[ExpertOutput],
    labels: dict[str, int] | None = None,
) -> pd.DataFrame:
    label_map = labels or {}
    frame = pd.DataFrame(
        {
            "race_id": race_id,
            "horse_id": horse_ids,
            "is_winner": [int(label_map.get(horse_id, 0)) for horse_id in horse_ids],
        }
    )
    extra_columns: dict[str, pd.Series] = {}
    for output in expert_outputs:
        if not _has_predictive_scores(output):
            continue
        predictions = {prediction.horse_id: prediction for prediction in output.predictions}
        race_scores = pd.Series(
            [None if predictions.get(horse_id) is None else predictions[horse_id].score for horse_id in horse_ids],
            index=frame.index,
        )
        numeric_scores = pd.to_numeric(race_scores, errors="coerce").dropna()
        if not numeric_scores.empty and numeric_scores.nunique() <= 1:
            race_scores = pd.Series([None] * len(frame), index=frame.index, dtype="object")
        score_feature_name = next((item.feature_name for item in output.feature_manifest if item.feature_name == f"expert_{output.expert_name}"), f"expert_{output.expert_name}")
        extra_columns[score_feature_name] = race_scores
        extra_columns[f"expert_{output.expert_name}_available"] = pd.Series(
            [int(value is not None and not pd.isna(value)) for value in race_scores.tolist()],
            index=frame.index,
        )
        extra_columns[f"expert_{output.expert_name}_uncertainty"] = pd.Series(
            [None if predictions.get(horse_id) is None else predictions[horse_id].uncertainty for horse_id in horse_ids],
            index=frame.index,
        )
        extra_columns[f"expert_{output.expert_name}_ood"] = pd.Series(output.ood_score, index=frame.index)
        by_horse = output.metadata.get("integrator_features_by_horse", {})
        if isinstance(by_horse, dict):
            feature_maps: dict[str, dict[str, object]] = {}
            for horse_id, features in by_horse.items():
                if horse_id not in horse_ids or not isinstance(features, dict):
                    continue
                for feature_name, value in features.items():
                    feature_maps.setdefault(feature_name, {})[horse_id] = value
            for feature_name, values_by_horse in feature_maps.items():
                extra_columns[feature_name] = frame["horse_id"].map(values_by_horse)
    if extra_columns:
        frame = pd.concat([frame, pd.DataFrame(extra_columns, index=frame.index)], axis=1)
    return frame.copy()
