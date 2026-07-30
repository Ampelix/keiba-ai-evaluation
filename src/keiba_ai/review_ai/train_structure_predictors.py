from __future__ import annotations

import argparse
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, SGDClassifier
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from keiba_ai.review_ai.common import (
    dump_json,
    load_artifact_frame,
    review_root,
    save_artifact_frame,
)

CLASSIFICATION_TARGETS = [
    "race_archetype_posthoc",
    "winner_win_path_label",
    "is_market_gap_case",
    "gap_case_reason",
    "winner_gap_severity",
    "no_market_under_ranked_winner",
    "market_helped_winner",
    "market_gap_reason",
    "no_market_failure_mode",
    "previsible_level",
]
REGRESSION_TARGETS = [
    "horse_condition_match_score",
    "horse_unseen_condition_score",
    "review_confidence",
]
EXCLUDED_FEATURES = {
    "race_id",
    "horse_id",
    "race_date",
    "as_of",
    "finish_position",
    "is_winner",
    "popularity",
    "odds",
    "market_rank",
    "market_probability",
    "no_market_rank",
    "no_market_probability",
    "active_rank",
    "active_probability",
    "market_no_market_rank_gap",
    "market_no_market_prob_gap",
    *CLASSIFICATION_TARGETS,
    *REGRESSION_TARGETS,
    "label_source",
    "uses_postrace_info",
    "allowed_as_training_label",
    "allowed_as_prerace_feature",
}
FORBIDDEN_SUBSTRINGS = [
    "probability",
    "probability_market",
    "probability_no_market",
    "market_rank",
    "no_market_rank",
    "active_rank",
    "expert_market",
    "odds",
    "popularity",
    "finish_position",
    "is_winner",
    "posthoc",
]

LOW_VARIANCE_THRESHOLD = 1e-10
MAX_TRAIN_ROWS = 12000


def compute_rmse(y_true: pd.Series, y_pred: pd.Series) -> float:
    mse = mean_squared_error(y_true, y_pred)
    return float(mse ** 0.5)


def _class_distribution(series: pd.Series) -> dict[str, int]:
    counts = series.astype(str).value_counts(dropna=False)
    return {str(key): int(value) for key, value in counts.items()}


def _feature_reason(column: str) -> str:
    if column in {"race_id", "horse_id"}:
        return "id_or_key"
    if column in EXCLUDED_FEATURES:
        return "target_label" if column in set(CLASSIFICATION_TARGETS) | set(REGRESSION_TARGETS) else "id_or_key"
    if any(pattern in column for pattern in FORBIDDEN_SUBSTRINGS):
        if any(pattern in column for pattern in ["probability_market", "market_rank", "expert_market", "odds", "popularity"]):
            return "market_feature_excluded_for_no_market"
        return "leakage_banned"
    return "used"


def _maybe_sample_train(train: pd.DataFrame, target: str) -> pd.DataFrame:
    if len(train) <= MAX_TRAIN_ROWS:
        return train
    if target in train.columns and train[target].nunique(dropna=True) > 1:
        sampled_parts = []
        for _, group in train.groupby(target, dropna=False):
            take = max(1, int(round(MAX_TRAIN_ROWS * len(group) / len(train))))
            sampled_parts.append(group.sample(n=min(take, len(group)), random_state=42, replace=False))
        sampled = pd.concat(sampled_parts, ignore_index=True)
        if len(sampled) > MAX_TRAIN_ROWS:
            sampled = sampled.sample(n=MAX_TRAIN_ROWS, random_state=42)
        return sampled
    return train.sample(n=MAX_TRAIN_ROWS, random_state=42)


def build_feature_frame(output_dir: str | Path) -> tuple[pd.DataFrame, list[str], pd.DataFrame]:
    root = review_root(output_dir)
    review = load_artifact_frame(root, "review_dataset_v1", low_memory=False)
    labels = load_artifact_frame(root, "review_labels_v1", low_memory=False)
    profile = load_artifact_frame(root, "horse_profile_features_v1", low_memory=False)
    frame = review.merge(profile, on=["race_id", "horse_id"], how="left")
    requested_label_columns = [
        "race_id",
        "horse_id",
        *CLASSIFICATION_TARGETS,
        "review_confidence",
        "label_source",
        "uses_postrace_info",
        "allowed_as_training_label",
        "allowed_as_prerace_feature",
    ]
    label_columns = [column for column in requested_label_columns if column in labels.columns]
    frame = frame.merge(
        labels[label_columns],
        on=["race_id", "horse_id"],
        how="left",
    )
    for column in requested_label_columns:
        if column not in frame.columns:
            frame[column] = np.nan
    manifest_rows: list[dict[str, object]] = []
    feature_columns: list[str] = []
    for column in frame.columns:
        observed_count = int(frame[column].notna().sum())
        observed_rate = float(frame[column].notna().mean())
        nunique = int(frame[column].nunique(dropna=True))
        variance = None
        reason = _feature_reason(column)
        if pd.api.types.is_datetime64_any_dtype(frame[column]):
            reason = "unsupported_dtype"
        elif reason == "used" and not pd.api.types.is_numeric_dtype(frame[column]):
            frame[column] = frame[column].astype("string").fillna("missing").astype(str)
        if pd.api.types.is_numeric_dtype(frame[column]):
            numeric = pd.to_numeric(frame[column], errors="coerce")
            variance = float(numeric.var()) if numeric.notna().any() else None
        if reason == "used":
            if observed_count == 0:
                reason = "all_null"
            elif pd.api.types.is_numeric_dtype(frame[column]) and variance is not None and (variance <= LOW_VARIANCE_THRESHOLD or nunique <= 1):
                reason = "low_variance"
            elif not pd.api.types.is_numeric_dtype(frame[column]) and nunique <= 1:
                reason = "low_variance"
        if reason == "used":
            feature_columns.append(column)
        manifest_rows.append(
            {
                "feature_name": column,
                "source": "review_dataset_v1_or_horse_profile",
                "dtype": str(frame[column].dtype),
                "observed_count": observed_count,
                "observed_rate": observed_rate,
                "nunique": nunique,
                "variance": variance,
                "selection_reason": reason,
                "allowed_as_prerace_feature": reason == "used",
            }
        )
    manifest = pd.DataFrame(manifest_rows).sort_values(["selection_reason", "feature_name"]).reset_index(drop=True)
    return frame, feature_columns, manifest


def _preprocessor(frame: pd.DataFrame, feature_columns: list[str]) -> ColumnTransformer:
    numeric = [column for column in feature_columns if pd.api.types.is_numeric_dtype(frame[column])]
    categorical = [column for column in feature_columns if column not in numeric]
    return ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
                        ("scaler", StandardScaler(with_mean=False)),
                    ]
                ),
                numeric,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            ),
        ]
    )


def _select_fold_features(train: pd.DataFrame, feature_columns: list[str]) -> list[str]:
    selected: list[str] = []
    for column in feature_columns:
        observed_count = int(train[column].notna().sum())
        if observed_count == 0:
            continue
        if pd.api.types.is_numeric_dtype(train[column]):
            variance = float(pd.to_numeric(train[column], errors="coerce").var()) if observed_count else 0.0
            if variance <= LOW_VARIANCE_THRESHOLD or train[column].nunique(dropna=True) <= 1:
                continue
        elif train[column].nunique(dropna=True) <= 1:
            continue
        selected.append(column)
    return selected


def _majority_share(train: pd.DataFrame, target: str) -> float:
    counts = train[target].value_counts(dropna=False)
    return float(counts.iloc[0] / max(len(train), 1)) if not counts.empty else 1.0


def _choose_classifier(train: pd.DataFrame, feature_columns: list[str], target: str) -> tuple[Any, str, bool]:
    if not feature_columns:
        return DummyClassifier(strategy="prior"), "DummyClassifier(prior_no_features)", True
    class_counts = train[target].value_counts(dropna=False)
    n_classes = int(class_counts.shape[0])
    if n_classes < 2:
        return DummyClassifier(strategy="most_frequent"), "DummyClassifier(most_frequent)", True
    if len(train) < 50:
        return DummyClassifier(strategy="prior"), "DummyClassifier(prior_small_sample)", True
    model = Pipeline(
        [
            ("prep", _preprocessor(train, feature_columns)),
            (
                "clf",
                SGDClassifier(
                    loss="log_loss",
                    penalty="l2",
                    alpha=1e-4,
                    max_iter=1200,
                    tol=1e-3,
                    early_stopping=True,
                    n_iter_no_change=5,
                    random_state=42,
                    class_weight="balanced" if _majority_share(train, target) >= 0.80 else None,
                ),
            ),
        ]
    )
    return model, "SGDClassifier(log_loss)", False


def _choose_regressor(train: pd.DataFrame, feature_columns: list[str]) -> tuple[Any, str, bool]:
    if not feature_columns:
        return DummyRegressor(strategy="mean"), "DummyRegressor(mean_no_features)", True
    if len(train) < 50:
        return DummyRegressor(strategy="mean"), "DummyRegressor(mean_small_sample)", True
    model = Pipeline(
        [
            ("prep", _preprocessor(train, feature_columns)),
            ("reg", Ridge(alpha=1.0, random_state=42)),
        ]
    )
    return model, "Ridge", False


def _safe_predict_proba(model: Any, test: pd.DataFrame, feature_columns: list[str], train_target: pd.Series) -> tuple[np.ndarray, list[object]]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        proba = model.predict_proba(test[feature_columns])
    classes = list(model.classes_)
    prior = train_target.value_counts(normalize=True, dropna=False)
    fallback = np.array([float(prior.get(class_name, 0.0)) for class_name in classes], dtype=float)
    if fallback.sum() <= 0:
        fallback = np.full(len(classes), 1.0 / max(len(classes), 1), dtype=float)
    else:
        fallback = fallback / fallback.sum()
    proba = np.asarray(proba, dtype=float)
    invalid_row = ~np.isfinite(proba).all(axis=1) | (proba.sum(axis=1) <= 0)
    if invalid_row.any():
        proba[invalid_row] = fallback
    return proba, classes


def train_structure_predictors(output_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    root = review_root(output_dir)
    frame, feature_columns, feature_manifest = build_feature_frame(root)
    save_artifact_frame(feature_manifest, root, "review_ai_feature_manifest_v1")
    used_features = feature_manifest.loc[feature_manifest["selection_reason"].eq("used")].copy()
    excluded_features = feature_manifest.loc[feature_manifest["selection_reason"].ne("used")].copy()
    suspicious_audit = feature_manifest.copy()
    suspicious_audit["status"] = np.where(
        suspicious_audit["selection_reason"].isin(["leakage_banned", "market_feature_excluded_for_no_market"]),
        "critical",
        np.where(suspicious_audit["selection_reason"].isin(["all_null", "low_variance", "unsupported_dtype"]), "warning", "passed"),
    )
    suspicious_audit["reason"] = suspicious_audit["selection_reason"]
    suspicious_audit["allowed_for_structure_predictor"] = suspicious_audit["selection_reason"].eq("used")
    suspicious_audit["allowed_for_final_no_market_augmented_model"] = False
    save_artifact_frame(used_features, root, "used_features_v1")
    save_artifact_frame(excluded_features, root, "excluded_features_v1")
    save_artifact_frame(suspicious_audit, root, "suspicious_feature_audit_v1")
    all_null_features = feature_manifest.loc[feature_manifest["selection_reason"].eq("all_null")].copy()
    save_artifact_frame(all_null_features, root, "all_null_features_v1")
    oof = frame[["race_id", "horse_id", "fold_test_year"]].copy()
    metrics_rows: list[dict[str, object]] = []
    years = sorted(pd.to_numeric(frame["fold_test_year"], errors="coerce").dropna().astype(int).unique().tolist())
    used_features_count = int((feature_manifest["selection_reason"] == "used").sum())
    dropped_features_count = int((feature_manifest["selection_reason"] != "used").sum())
    all_null_features_count = int((feature_manifest["selection_reason"] == "all_null").sum())
    for target in CLASSIFICATION_TARGETS:
        print(f"[review_ai_v2] training classification target={target}", flush=True)
        oof_target = pd.Series(index=frame.index, dtype="object")
        model_name = ""
        fallback_used = False
        convergence_warning = False
        n_train_total = 0
        n_valid_total = 0
        original_train_total = 0
        n_classes = int(frame[target].dropna().nunique())
        class_dist = _class_distribution(frame[target].dropna())
        majority_share = _majority_share(frame.loc[frame[target].notna()], target) if frame[target].notna().any() else 1.0
        status = "passed"
        is_dummy_model = False
        for year in years:
            print(f"[review_ai_v2]  fold={year} target={target}", flush=True)
            train_mask = pd.to_numeric(frame["fold_test_year"], errors="coerce") < year
            test_mask = pd.to_numeric(frame["fold_test_year"], errors="coerce") == year
            train = frame.loc[train_mask & frame[target].notna()].copy()
            test = frame.loc[test_mask].copy()
            if test.empty:
                continue
            if train.empty:
                continue
            original_train_rows = len(train)
            original_train_total += original_train_rows
            train = _maybe_sample_train(train, target)
            train_feature_columns = _select_fold_features(train, feature_columns)
            n_train_total += int(len(train))
            n_valid_total += int(len(test))
            model, model_name, is_dummy_model = _choose_classifier(train, train_feature_columns, target)
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", category=ConvergenceWarning)
                    model.fit(train[train_feature_columns], train[target])
                convergence_warning = convergence_warning or any(issubclass(item.category, ConvergenceWarning) for item in caught)
                pred = model.predict(test[train_feature_columns])
            except Exception:
                fallback_used = True
                model = DummyClassifier(strategy="prior")
                model_name = "DummyClassifier(prior_fallback)"
                model.fit(train[train_feature_columns], train[target])
                pred = model.predict(test[train_feature_columns])
            oof_target.loc[test.index] = pred
            if hasattr(model, "predict_proba"):
                proba, classes = _safe_predict_proba(model, test, train_feature_columns, train[target])
                for class_index, class_name in enumerate(classes):
                    column = f"{target}__{class_name}"
                    if column not in oof.columns:
                        oof[column] = np.nan
                    oof.loc[test.index, column] = proba[:, class_index]
        oof[f"{target}__pred"] = oof_target
        valid = frame[target].notna() & oof_target.notna()
        if frame.loc[frame[target].notna()].shape[0] > 0 and not valid.any():
            status = "critical_fail_all_nan"
        metrics_rows.append(
            {
                "target_name": target,
                "task_type": "classification",
                "model_name": model_name,
                "actual_model_family": model_name.split("(")[0],
                "degenerate_model": bool(is_dummy_model or (fallback_used and model_name.startswith("DummyClassifier"))),
                "is_dummy_model": bool(is_dummy_model or model_name.startswith("DummyClassifier")),
                "original_train_rows": original_train_total,
                "sampled_train_rows": n_train_total,
                "target_majority_share": majority_share,
                "n_train": n_train_total,
                "n_valid": n_valid_total,
                "n_classes": n_classes,
                "class_distribution": class_dist,
                "metric_primary": float(accuracy_score(frame.loc[valid, target].astype(str), oof_target.loc[valid].astype(str))) if valid.any() else None,
                "metric_secondary": float(valid.mean()),
                "used_features_count": used_features_count,
                "dropped_features_count": dropped_features_count,
                "all_null_features_count": all_null_features_count,
                "convergence_warning": convergence_warning,
                "fallback_used": fallback_used,
                "status": status,
            }
        )
    for target in REGRESSION_TARGETS:
        print(f"[review_ai_v2] training regression target={target}", flush=True)
        oof_target = pd.Series(index=frame.index, dtype="float64")
        model_name = ""
        fallback_used = False
        n_train_total = 0
        n_valid_total = 0
        original_train_total = 0
        status = "passed"
        is_dummy_model = False
        regression_majority_share: float | None = None
        for year in years:
            print(f"[review_ai_v2]  fold={year} target={target}", flush=True)
            train_mask = pd.to_numeric(frame["fold_test_year"], errors="coerce") < year
            test_mask = pd.to_numeric(frame["fold_test_year"], errors="coerce") == year
            train = frame.loc[train_mask & frame[target].notna()].copy()
            test = frame.loc[test_mask].copy()
            if test.empty:
                continue
            if train.empty:
                continue
            original_train_rows = len(train)
            original_train_total += original_train_rows
            train = _maybe_sample_train(train, target)
            train_feature_columns = _select_fold_features(train, feature_columns)
            n_train_total += int(len(train))
            n_valid_total += int(len(test))
            model, model_name, is_dummy_model = _choose_regressor(train, train_feature_columns)
            try:
                model.fit(train[train_feature_columns], train[target])
                oof_target.loc[test.index] = model.predict(test[train_feature_columns])
            except Exception:
                fallback_used = True
                model = DummyRegressor(strategy="mean")
                model_name = "DummyRegressor(mean_fallback)"
                model.fit(train[train_feature_columns], train[target])
                oof_target.loc[test.index] = model.predict(test[train_feature_columns])
        oof[f"{target}__pred"] = oof_target
        valid = frame[target].notna() & oof_target.notna()
        if frame.loc[frame[target].notna()].shape[0] > 0 and not valid.any():
            status = "critical_fail_all_nan"
        metrics_rows.append(
            {
                "target_name": target,
                "task_type": "regression",
                "model_name": model_name,
                "actual_model_family": model_name.split("(")[0],
                "degenerate_model": bool(is_dummy_model or (fallback_used and model_name.startswith("DummyRegressor"))),
                "is_dummy_model": bool(is_dummy_model or model_name.startswith("DummyRegressor")),
                "original_train_rows": original_train_total,
                "sampled_train_rows": n_train_total,
                "target_majority_share": regression_majority_share,
                "n_train": n_train_total,
                "n_valid": n_valid_total,
                "n_classes": None,
                "class_distribution": None,
                "metric_primary": compute_rmse(frame.loc[valid, target], oof_target.loc[valid]) if valid.any() else None,
                "metric_secondary": float(valid.mean()),
                "used_features_count": used_features_count,
                "dropped_features_count": dropped_features_count,
                "all_null_features_count": all_null_features_count,
                "convergence_warning": False,
                "fallback_used": fallback_used,
                "status": status,
            }
        )
    metrics = pd.DataFrame(metrics_rows)
    if metrics["status"].eq("critical_fail_all_nan").any():
        raise RuntimeError("structure predictor produced all-NaN predictions for at least one target")
    save_artifact_frame(metrics, root, "structure_predictor_metrics_v1")
    save_artifact_frame(oof, root, "structure_predictor_oof_v1")
    dump_json(root / "structure_predictor_metrics_v1.json", metrics.to_dict(orient="records"))
    return metrics, oof


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="artifacts/review_ai_v1")
    args = parser.parse_args()
    metrics, oof = train_structure_predictors(args.output_dir)
    print({"predictor_targets": int(len(metrics)), "oof_rows": int(len(oof))})


if __name__ == "__main__":
    main()
