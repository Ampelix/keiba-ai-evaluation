from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd


TARGET_COLUMNS = [
    "horse_win_label",
    "conditional_rescue_label",
    "day_rescue_label",
    "marginal_profit_positive",
    "capped_marginal_profit_500k_positive",
    "marginal_profit",
    "capped_marginal_profit_1M",
]

FORBIDDEN_FEATURE_COLUMNS = {
    "horse_win_label",
    "race_base_missed",
    "other4_base_hit",
    "conditional_rescue_label",
    "day_rescue_label",
    "marginal_payout_gain",
    "marginal_profit",
    "marginal_roi",
    "capped_marginal_profit_500k",
    "capped_marginal_profit_1M",
    "capped_marginal_profit_2M",
    "capped_marginal_profit_5M",
    "marginal_profit_positive",
    "capped_marginal_profit_500k_positive",
    "is_winner",
    "win5_payout",
    "win5_payout_yen",
    "payout_yen",
    "return_yen",
    "hit",
    "base_hit",
    "base_hit_all",
}

KEY_COLUMNS = {"date", "race_id", "race_year", "horse_id", "horse_name"}


@dataclass(frozen=True)
class ModelSpec:
    name: str
    target: str
    kind: Literal["classification", "regression"]
    algorithm: str


def add_target_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["marginal_profit_positive"] = pd.to_numeric(out["marginal_profit"], errors="coerce").fillna(0).gt(0)
    out["capped_marginal_profit_500k_positive"] = (
        pd.to_numeric(out["capped_marginal_profit_500k"], errors="coerce").fillna(0).gt(0)
    )
    return out


def add_field_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    role = out["primary_running_role"].astype(str)
    rank = pd.to_numeric(out["horse_power_rank"], errors="coerce")
    out["_front_role"] = role.str.contains("front|cruise", case=False, regex=True)
    out["_closer_role"] = role.str.contains("closer|burst", case=False, regex=True)
    out["_sustain_role"] = role.str.contains("sustain|stamina|cruise", case=False, regex=True)
    out["_top5"] = rank.le(5)
    out["_rank1_2"] = rank.le(2)
    out["_rank4_10"] = rank.between(4, 10, inclusive="both")
    race_agg = (
        out.groupby("race_id", as_index=False)
        .agg(
            front_count=("_front_role", "sum"),
            closer_count=("_closer_role", "sum"),
            sustain_count=("_sustain_role", "sum"),
            field_candidate_count=("horse_id", "count"),
            top5_front_count=("_front_role", lambda s: int(s[out.loc[s.index, "_top5"]].sum())),
            rank1_2_front_count=("_front_role", lambda s: int(s[out.loc[s.index, "_rank1_2"]].sum())),
            rank4_10_source_diversity=("candidate_source_flags", lambda s: int(s.astype(str).nunique())),
        )
    )
    race_agg["front_pressure"] = race_agg["front_count"] / race_agg["field_candidate_count"].replace(0, np.nan)
    race_agg["closer_pressure"] = race_agg["closer_count"] / race_agg["field_candidate_count"].replace(0, np.nan)
    out = out.drop(columns=["_front_role", "_closer_role", "_sustain_role", "_top5", "_rank1_2", "_rank4_10"]).merge(
        race_agg, on="race_id", how="left"
    )
    return out


def feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    for col in df.columns:
        if col in KEY_COLUMNS or col in FORBIDDEN_FEATURE_COLUMNS:
            continue
        if col.startswith("capped_marginal_profit_") or col.startswith("marginal_"):
            continue
        if pd.api.types.is_bool_dtype(df[col]) or pd.api.types.is_numeric_dtype(df[col]):
            numeric_cols.append(col)
        elif col in {
            "candidate_source_flags",
            "candidate_type",
            "rank_band",
            "race_shape_fit",
            "primary_running_role",
            "flow_win_path_type",
            "projected_pace_type",
            "surface",
            "distance_group",
            "race_precover_proxy",
        }:
            categorical_cols.append(col)
    return numeric_cols, categorical_cols


def make_feature_matrix(
    train: pd.DataFrame,
    valid: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    train = add_field_interaction_features(train)
    valid = add_field_interaction_features(valid)
    numeric_cols, categorical_cols = feature_columns(train)
    x_train_num = train[numeric_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
    x_valid_num = valid[numeric_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
    x_train_cat = pd.get_dummies(train[categorical_cols].astype(str), prefix=categorical_cols, dummy_na=True)
    x_valid_cat = pd.get_dummies(valid[categorical_cols].astype(str), prefix=categorical_cols, dummy_na=True)
    x_train = pd.concat([x_train_num, x_train_cat], axis=1)
    x_valid = pd.concat([x_valid_num, x_valid_cat], axis=1)
    x_train, x_valid = x_train.align(x_valid, join="left", axis=1, fill_value=0)
    return x_train, x_valid, x_train.columns.tolist()


def fit_predict(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    spec: ModelSpec,
    *,
    random_state: int = 20260610,
) -> pd.Series:
    x_train, x_valid, _ = make_feature_matrix(train, valid)
    y = train[spec.target]
    if spec.kind == "classification":
        y = y.astype(int)
        if y.nunique() < 2:
            return pd.Series(float(y.mean()) if len(y) else 0.0, index=valid.index)
        if spec.algorithm == "lightgbm":
            try:
                from lightgbm import LGBMClassifier

                model = LGBMClassifier(
                    n_estimators=120,
                    learning_rate=0.035,
                    num_leaves=15,
                    min_child_samples=25,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    random_state=random_state,
                    verbose=-1,
                )
                model.fit(x_train, y)
                return pd.Series(model.predict_proba(x_valid)[:, 1], index=valid.index)
            except Exception:
                pass
        if spec.algorithm == "random_forest":
            from sklearn.ensemble import ExtraTreesClassifier

            model = ExtraTreesClassifier(
                n_estimators=80,
                min_samples_leaf=8,
                max_features="sqrt",
                random_state=random_state,
                n_jobs=-1,
            )
            model.fit(x_train, y)
            return pd.Series(model.predict_proba(x_valid)[:, 1], index=valid.index)
        if spec.algorithm == "hist_gb":
            from sklearn.ensemble import HistGradientBoostingClassifier

            model = HistGradientBoostingClassifier(max_iter=60, learning_rate=0.05, max_leaf_nodes=15, random_state=random_state)
            model.fit(x_train, y)
            return pd.Series(model.predict_proba(x_valid)[:, 1], index=valid.index)
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        model = make_pipeline(StandardScaler(with_mean=False), LogisticRegression(max_iter=250, class_weight="balanced", solver="liblinear"))
        model.fit(x_train, y)
        return pd.Series(model.predict_proba(x_valid)[:, 1], index=valid.index)

    y = pd.to_numeric(y, errors="coerce").fillna(0.0)
    if y.nunique() < 2:
        return pd.Series(float(y.mean()) if len(y) else 0.0, index=valid.index)
    if spec.algorithm == "lightgbm":
        try:
            from lightgbm import LGBMRegressor

            model = LGBMRegressor(
                n_estimators=120,
                learning_rate=0.035,
                num_leaves=15,
                min_child_samples=25,
                subsample=0.85,
                colsample_bytree=0.85,
                random_state=random_state,
                verbose=-1,
            )
            model.fit(x_train, y)
            return pd.Series(model.predict(x_valid), index=valid.index)
        except Exception:
            pass
    if spec.algorithm == "random_forest":
        from sklearn.ensemble import ExtraTreesRegressor

        model = ExtraTreesRegressor(
            n_estimators=80,
            min_samples_leaf=8,
            max_features="sqrt",
            random_state=random_state,
            n_jobs=-1,
        )
        model.fit(x_train, y)
        return pd.Series(model.predict(x_valid), index=valid.index)
    from sklearn.ensemble import HistGradientBoostingRegressor

    model = HistGradientBoostingRegressor(max_iter=60, learning_rate=0.05, max_leaf_nodes=15, random_state=random_state)
    model.fit(x_train, y)
    return pd.Series(model.predict(x_valid), index=valid.index)


def default_model_specs() -> list[ModelSpec]:
    return [
        ModelSpec("rf_horse_win", "horse_win_label", "classification", "random_forest"),
        ModelSpec("rf_conditional_rescue", "conditional_rescue_label", "classification", "random_forest"),
        ModelSpec("rf_capped_profit_pos", "capped_marginal_profit_500k_positive", "classification", "random_forest"),
        ModelSpec("rf_marginal_profit", "marginal_profit", "regression", "random_forest"),
    ]
