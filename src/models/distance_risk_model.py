from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features.distance_features import compute_distance_history_features


DISTANCE_MODEL_FEATURES = [
    "stamina_score",
    "distance_gap_to_past_max_distance",
    "distance_gap_to_past_good_distance",
    "best_score_1600_or_less",
    "best_score_1800_or_more",
    "best_score_2000_or_more",
    "distance_extension_count",
    "distance_extension_success_rate",
    "distance_shortening_count",
    "distance_shortening_success_rate",
    "distance_extension_avg_finish",
    "distance_shortening_avg_finish",
    "distance_extension_avg_score_change",
    "distance_shortening_avg_score_change",
    "last_run_distance",
    "last_run_finish",
    "last_run_score",
    "last_run_last_3f",
    "last_run_first_corner_pos",
    "last_run_last_corner_pos",
    "avg_first_corner_pos",
    "avg_last_corner_pos",
    "avg_last_3f",
    "avg_time_sec",
    "avg_finish",
    "corner_gain",
    "front_position_bias",
    "sustained_speed_proxy",
    "settling_proxy",
    "course_distance_factor",
    "distance_extension_score",
    "distance_shortening_score",
    "market_overvaluation_score",
    "base_ability_rating",
    "distance_endurance_score",
    "distance_fade_score",
    "distance_speed_limit_score",
]


def _to_float(value: object, default: float = np.nan) -> float:
    try:
        if value is None or pd.isna(value):
            return float(default)
        return float(value)
    except Exception:
        return float(default)


def _clip01(value: float) -> float:
    if pd.isna(value):
        return np.nan
    return float(np.clip(value, 0.0, 1.0))


def _ensure_frame(df: pd.DataFrame | None) -> pd.DataFrame:
    if df is None:
        return pd.DataFrame()
    return df.copy()


@dataclass
class DistanceRiskModel:
    min_train_rows: int = 60
    random_state: int = 42
    classifier: object | None = None
    feature_names_: list[str] = field(default_factory=list)
    feature_medians_: pd.Series | None = None
    fitted_: bool = False
    learned_columns_: list[str] = field(default_factory=list)

    def _prepare(self, frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.copy()
        if out.columns.duplicated().any():
            out = out.loc[:, ~out.columns.duplicated()].copy()
        for col in DISTANCE_MODEL_FEATURES:
            if col not in out.columns:
                out[col] = np.nan
            out[col] = pd.to_numeric(out[col], errors="coerce")
        if "actual_finish_position" in out.columns:
            out["actual_finish_position"] = pd.to_numeric(out["actual_finish_position"], errors="coerce")
        else:
            out["actual_finish_position"] = np.nan
        if "distance_success_flag" not in out.columns:
            out["distance_success_flag"] = out["actual_finish_position"].le(3)
        out["distance_success_flag"] = out["distance_success_flag"].fillna(False).astype(int)
        return out

    def fit(self, history_df: pd.DataFrame) -> "DistanceRiskModel":
        annotated = compute_distance_history_features(history_df)
        annotated = self._prepare(annotated)
        usable = annotated[annotated["actual_finish_position"].notna()].copy()
        usable = usable[usable["actual_finish_position"].gt(0)]
        usable = usable[usable["distance"].notna()] if "distance" in usable.columns else usable
        if len(usable) < self.min_train_rows or usable["distance_success_flag"].nunique() < 2:
            self.classifier = None
            self.feature_names_ = [c for c in DISTANCE_MODEL_FEATURES if c in usable.columns]
            self.feature_medians_ = usable[self.feature_names_].median(numeric_only=True) if self.feature_names_ else pd.Series(dtype=float)
            self.fitted_ = False
            return self

        self.feature_names_ = [c for c in DISTANCE_MODEL_FEATURES if c in usable.columns]
        X = usable[self.feature_names_]
        self.feature_medians_ = X.median(numeric_only=True).fillna(0.0)
        clf = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(
                max_iter=2000,
                solver="lbfgs",
                random_state=self.random_state,
            ),
        )
        clf.fit(X, usable["distance_success_flag"].astype(int))
        self.classifier = clf
        self.fitted_ = True
        self.learned_columns_ = list(self.feature_names_)
        return self

    def _rule_retention(self, frame: pd.DataFrame) -> pd.Series:
        out = frame.copy()
        if "stamina_score" not in out.columns:
            out["stamina_score"] = np.nan
        if "distance_extension_success_rate" not in out.columns:
            out["distance_extension_success_rate"] = np.nan
        if "distance_shortening_success_rate" not in out.columns:
            out["distance_shortening_success_rate"] = np.nan
        if "settling_proxy" not in out.columns:
            out["settling_proxy"] = np.nan
        if "sustained_speed_proxy" not in out.columns:
            out["sustained_speed_proxy"] = np.nan
        if "distance_gap_to_past_good_distance" not in out.columns:
            out["distance_gap_to_past_good_distance"] = np.nan

        stamina = pd.to_numeric(out["stamina_score"], errors="coerce").fillna(50.0)
        ext = pd.to_numeric(out["distance_extension_success_rate"], errors="coerce").fillna(0.35)
        sh = pd.to_numeric(out["distance_shortening_success_rate"], errors="coerce").fillna(0.35)
        settling = pd.to_numeric(out["settling_proxy"], errors="coerce").fillna(0.50)
        sustain = pd.to_numeric(out["sustained_speed_proxy"], errors="coerce").fillna(0.50)
        gap = pd.to_numeric(out["distance_gap_to_past_good_distance"], errors="coerce").fillna(0.0)

        retention = (
            0.22
            + 0.33 * (stamina / 100.0)
            + 0.16 * ext
            + 0.09 * sh
            + 0.12 * settling
            + 0.08 * sustain
            - 0.12 * np.clip(gap / 1200.0, 0.0, 1.0)
        )
        return retention.clip(0.05, 0.98)

    def _predict_learned_retention(self, frame: pd.DataFrame) -> pd.Series:
        if not self.fitted_ or self.classifier is None:
            return self._rule_retention(frame)
        X = frame[self.feature_names_].copy()
        probs = self.classifier.predict_proba(X)[:, 1]
        learned = pd.Series(probs, index=frame.index, dtype=float)
        rule = self._rule_retention(frame)
        return (0.68 * learned + 0.32 * rule).clip(0.05, 0.98)

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        annotated = compute_distance_history_features(frame)
        annotated = self._prepare(annotated)
        if not self.feature_names_:
            self.feature_names_ = [c for c in DISTANCE_MODEL_FEATURES if c in annotated.columns]
        if self.feature_medians_ is not None and not self.feature_medians_.empty:
            medians = self.feature_medians_.reindex(self.feature_names_).fillna(0.0)
        else:
            medians = annotated[self.feature_names_].median(numeric_only=True).fillna(0.0)
        for col in self.feature_names_:
            annotated[col] = pd.to_numeric(annotated[col], errors="coerce").fillna(medians.get(col, 0.0))

        retention = self._predict_learned_retention(annotated)
        base_ability = pd.to_numeric(annotated.get("base_ability_rating"), errors="coerce").fillna(50.0)
        settling = pd.to_numeric(annotated.get("settling_proxy"), errors="coerce").fillna(0.55).clip(0.20, 1.0)
        sustained = pd.to_numeric(annotated.get("sustained_speed_proxy"), errors="coerce").fillna(0.55).clip(0.20, 1.0)
        course = pd.to_numeric(annotated.get("course_distance_factor"), errors="coerce").fillna(0.70).clip(0.20, 1.0)
        endurance = pd.to_numeric(annotated.get("distance_endurance_score"), errors="coerce").fillna(0.50).clip(0.0, 1.0)
        fade = pd.to_numeric(annotated.get("distance_fade_score"), errors="coerce").fillna(0.50).clip(0.0, 1.0)
        speed_limit = pd.to_numeric(annotated.get("distance_speed_limit_score"), errors="coerce").fillna(0.50).clip(0.0, 1.0)
        projected = (
            0.42 * base_ability
            + 32.0 * retention
            + 12.0 * settling
            + 10.0 * sustained
            + 8.0 * course
            + 8.0 * endurance
            - 6.0 * fade
            - 5.0 * speed_limit
        ).clip(0.0, 100.0)
        annotated["distance_retention_rate"] = retention.clip(0.0, 1.0)
        annotated["projected_distance_rating"] = projected
        annotated["distance_risk_score"] = (100.0 - projected).clip(0.0, 100.0)
        annotated["distance_warning"] = annotated.get("distance_warning", "").fillna("").astype(str)
        annotated["distance_cut_flag"] = np.nan
        annotated["distance_cut_reason"] = ""
        annotated["distance_cut_reason"] = annotated["distance_cut_reason"].astype(str)
        return annotated

    def predict_one(self, row: pd.Series) -> dict[str, object]:
        frame = pd.DataFrame([row.to_dict()])
        pred = self.predict(frame).iloc[0].to_dict()
        return pred


def apply_distance_model(
    frame: pd.DataFrame,
    model: DistanceRiskModel | None = None,
    fit_frame: pd.DataFrame | None = None,
) -> pd.DataFrame:
    out = frame.copy()
    model = model or DistanceRiskModel()
    if fit_frame is not None and not fit_frame.empty:
        model.fit(fit_frame)
    pred = model.predict(out)
    for col in pred.columns:
        if col not in out.columns:
            out[col] = pred[col]
        else:
            out[col] = pred[col]
    return out
