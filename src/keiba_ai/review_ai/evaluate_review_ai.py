from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from keiba_ai.review_ai.common import (
    dump_json,
    load_artifact_frame,
    load_oof_predictions,
    review_root,
    save_artifact_frame,
    summary_metrics,
)
from keiba_ai.review_ai.race_class_normalization import build_race_class_map


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - np.nanmax(values)
    exp = np.exp(shifted)
    denom = exp.sum()
    if denom <= 0:
        return np.full_like(values, 1.0 / max(len(values), 1), dtype=float)
    return exp / denom


def _ece(frame: pd.DataFrame, probability_column: str, bins: int = 10) -> float:
    winners = frame.loc[frame["is_winner"].eq(1), ["race_id", probability_column]].copy()
    if winners.empty:
        return 0.0
    winners["bucket"] = pd.cut(winners[probability_column], bins=bins, labels=False, include_lowest=True)
    rows = []
    for _, group in winners.groupby("bucket", dropna=False):
        conf = float(group[probability_column].mean())
        acc = 1.0
        rows.append(abs(conf - acc) * len(group) / len(winners))
    return float(sum(rows))


def _normalize_racewise(frame: pd.DataFrame, score_column: str, probability_column: str, rank_column: str) -> pd.DataFrame:
    out = frame.copy()
    probs = pd.Series(index=out.index, dtype=float)
    for _, idx in out.groupby("race_id").groups.items():
        logits = pd.to_numeric(out.loc[idx, score_column], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        probs.loc[idx] = _softmax(logits)
    out[probability_column] = probs
    out[rank_column] = out.groupby("race_id")[probability_column].rank(method="first", ascending=False).astype("Int64")
    return out


def _train_augmented_oof(
    frame: pd.DataFrame,
    feature_columns: list[str],
    variant_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    scored = frame.copy()
    scored[f"{variant_name}_score"] = np.nan
    years = sorted(pd.to_numeric(scored["fold_test_year"], errors="coerce").dropna().astype(int).unique().tolist())
    diagnostics_rows: list[dict[str, object]] = []
    importance_rows: list[dict[str, object]] = []
    for year in years:
        train = scored.loc[pd.to_numeric(scored["fold_test_year"], errors="coerce") < year].copy()
        test = scored.loc[pd.to_numeric(scored["fold_test_year"], errors="coerce") == year].copy()
        if train.empty or test.empty:
            continue
        x_train = train[feature_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        x_test = test[feature_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(solver="lbfgs", max_iter=400, random_state=42)),
            ]
        )
        model.fit(x_train, pd.to_numeric(train["is_winner"], errors="coerce").fillna(0).astype(int))
        score = model.predict_proba(x_test)[:, 1]
        scored.loc[test.index, f"{variant_name}_score"] = score
        fold_scored = _normalize_racewise(test.assign(_score=score), "_score", "_probability", "_rank")
        race_sum_error = (
            fold_scored.groupby("race_id")["_probability"].sum().sub(1.0).abs().mean()
            if not fold_scored.empty
            else 0.0
        )
        diagnostics_rows.append(
            {
                "variant": variant_name,
                "fold_test_year": year,
                "model_name": "LogisticRegression(lbfgs)",
                "original_train_rows": int(len(train)),
                "sampled_train_rows": int(len(train)),
                "feature_count": int(len(feature_columns)),
                "race_probability_sum_error": float(race_sum_error),
            }
        )
        coef = model.named_steps["clf"].coef_[0]
        for feature_name, value in zip(feature_columns, coef, strict=False):
            importance_rows.append({"variant": variant_name, "fold_test_year": year, "feature_name": feature_name, "coefficient": float(value)})
    scored = _normalize_racewise(scored, f"{variant_name}_score", f"{variant_name}_probability", f"{variant_name}_rank")
    return scored, pd.DataFrame(diagnostics_rows), pd.DataFrame(importance_rows)


def evaluate_review_ai(output_dir: str | Path, source_backtest_dir: str | Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    root = review_root(output_dir)
    base = load_oof_predictions(source_backtest_dir).copy()
    review_features = load_artifact_frame(root, "structure_features_oof_v1", low_memory=False)
    base["race_id"] = base["race_id"].astype(str)
    base["horse_id"] = base["horse_id"].astype(str)
    review_features["race_id"] = review_features["race_id"].astype(str)
    review_features["horse_id"] = review_features["horse_id"].astype(str)
    race_class_map = build_race_class_map(root)
    scored = base.merge(review_features, on=["race_id", "horse_id"], how="left")
    scored["baseline_no_market_logit"] = np.log(pd.to_numeric(scored["probability_no_market"], errors="coerce").clip(lower=1e-8))
    scored["market_rank"] = scored.groupby("race_id")["probability_market"].rank(method="first", ascending=False).astype("Int64")
    scored["no_market_rank"] = scored.groupby("race_id")["probability_no_market"].rank(method="first", ascending=False).astype("Int64")
    scored["active_rank"] = scored.groupby("race_id")["probability"].rank(method="first", ascending=False).astype("Int64")

    feature_manifest = load_artifact_frame(root, "review_ai_feature_manifest_final_v1", low_memory=False)
    review_columns = feature_manifest["feature_name"].astype(str).tolist()
    review_columns = [column for column in review_columns if column in scored.columns]
    augmented_columns = ["baseline_no_market_logit", *review_columns]

    scored, diagnostics_augmented, importance_augmented = _train_augmented_oof(scored, augmented_columns, "review_augmented_v2")
    scored, diagnostics_review_only, importance_review_only = _train_augmented_oof(scored, review_columns, "review_only_v2")

    metrics_rows: list[dict[str, object]] = []
    variants = [
        ("current_active", "probability", "active_rank"),
        ("current_market", "probability_market", "market_rank"),
        ("current_no_market", "probability_no_market", "no_market_rank"),
        ("no_market_plus_review_ai_v2", "review_augmented_v2_probability", "review_augmented_v2_rank"),
        ("review_ai_only_reference_v2", "review_only_v2_probability", "review_only_v2_rank"),
    ]
    v1_metrics_path = Path("artifacts/review_ai_v1/no_market_with_review_ai_metrics_v1.csv")
    if v1_metrics_path.exists():
        v1_metrics = pd.read_csv(v1_metrics_path)
        row = v1_metrics.loc[v1_metrics["variant"].eq("no_market_plus_review_ai")]
        if not row.empty:
            item: dict[str, object] = row.iloc[0].to_dict()
            item["variant"] = "no_market_plus_review_ai_v1"
            metrics_rows.append(item)
    for name, prob_col, rank_col in variants:
        metric_values = summary_metrics(scored, prob_col, rank_col)
        metric_row: dict[str, object] = dict(metric_values)
        metric_row["variant"] = name
        metric_row["ECE"] = _ece(scored, prob_col)
        metric_row["race_probability_sum_error"] = float(scored.groupby("race_id")[prob_col].sum().sub(1.0).abs().mean())
        metrics_rows.append(metric_row)
    metrics = pd.DataFrame(metrics_rows)
    current_market_log_loss = float(metrics.loc[metrics["variant"].eq("current_market"), "winner_log_loss_mean"].iloc[0])
    current_no_market_log_loss = float(metrics.loc[metrics["variant"].eq("current_no_market"), "winner_log_loss_mean"].iloc[0])
    metrics["no_market_vs_market_gap"] = np.nan
    metrics.loc[metrics["variant"].eq("current_no_market"), "no_market_vs_market_gap"] = current_no_market_log_loss - current_market_log_loss
    metrics.loc[metrics["variant"].eq("no_market_plus_review_ai_v2"), "no_market_vs_market_gap"] = (
        float(metrics.loc[metrics["variant"].eq("no_market_plus_review_ai_v2"), "winner_log_loss_mean"].iloc[0]) - current_market_log_loss
    )
    save_artifact_frame(metrics, root, "no_market_with_review_ai_metrics_v1")

    review_dataset = load_artifact_frame(root, "review_dataset_v1", low_memory=False)
    review_dataset["race_id"] = review_dataset["race_id"].astype(str)
    review_dataset["horse_id"] = review_dataset["horse_id"].astype(str)
    scored = scored.merge(
        review_dataset[["race_id", "horse_id", "surface", "distance_band", "field_size_band", "going", "course", "popularity_band", "race_class"]],
        on=["race_id", "horse_id"],
        how="left",
        suffixes=("", "_review"),
    )
    scored = scored.merge(race_class_map[["race_id", "race_class_normalized"]], on="race_id", how="left")
    for column in ["surface", "distance_band", "field_size_band", "going", "course", "popularity_band", "race_class"]:
        review_column = f"{column}_review"
        if column not in scored.columns and review_column in scored.columns:
            scored[column] = scored[review_column]
    slice_rows: list[dict[str, object]] = []
    for slice_name in ["surface", "distance_band", "field_size_band", "going", "course", "popularity_band", "race_class", "race_class_normalized"]:
        for slice_value, group in scored.groupby(slice_name, dropna=False):
            current_metrics = summary_metrics(group, "probability_no_market", "no_market_rank")
            review_metrics = summary_metrics(group, "review_augmented_v2_probability", "review_augmented_v2_rank")
            slice_rows.append(
                {
                    "slice_name": slice_name,
                    "slice_value": "unknown" if pd.isna(slice_value) else str(slice_value),
                    "n_races": int(group["race_id"].nunique()),
                    "current_no_market_top3": current_metrics["top3_recall"],
                    "review_ai_top3": review_metrics["top3_recall"],
                    "current_no_market_top5": current_metrics["top5_recall"],
                    "review_ai_top5": review_metrics["top5_recall"],
                    "delta_log_loss": review_metrics["winner_log_loss_mean"] - current_metrics["winner_log_loss_mean"],
                    "warning": "low_sample" if group["race_id"].nunique() < 10 else "",
                }
            )
    slice_metrics = pd.DataFrame(slice_rows)
    save_artifact_frame(slice_metrics, root, "review_ai_slice_metrics_v1")

    diagnostics = pd.concat([diagnostics_augmented, diagnostics_review_only], ignore_index=True)
    importance = (
        pd.concat([importance_augmented, importance_review_only], ignore_index=True)
        .groupby(["variant", "feature_name"], dropna=False)["coefficient"]
        .mean()
        .reset_index()
        .sort_values(["variant", "coefficient"], ascending=[True, False])
    )
    probability_audit = (
        scored.groupby("race_id")[["review_augmented_v2_probability", "review_only_v2_probability"]]
        .sum()
        .reset_index()
        .assign(
            review_augmented_sum_error=lambda df: (df["review_augmented_v2_probability"] - 1.0).abs(),
            review_only_sum_error=lambda df: (df["review_only_v2_probability"] - 1.0).abs(),
        )
    )
    save_artifact_frame(diagnostics, root, "review_augmented_model_diagnostics_v2")
    save_artifact_frame(importance, root, "review_augmented_feature_importance_v2")
    save_artifact_frame(probability_audit, root, "review_augmented_probability_audit_v2")
    dump_json(root / "no_market_with_review_ai_metrics_v1.json", metrics.to_dict(orient="records"))
    return metrics, slice_metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="artifacts/review_ai_v1")
    parser.add_argument("--source-backtest-dir", default="artifacts/keiba_ai_realdata_full_all_races/backtests/latest")
    args = parser.parse_args()
    metrics, slice_metrics = evaluate_review_ai(args.output_dir, args.source_backtest_dir)
    print(
        {
            "current_no_market_log_loss": float(metrics.loc[metrics["variant"].eq("current_no_market"), "winner_log_loss_mean"].iloc[0]),
            "review_ai_log_loss": float(metrics.loc[metrics["variant"].eq("no_market_plus_review_ai_v2"), "winner_log_loss_mean"].iloc[0]),
            "slice_count": int(len(slice_metrics)),
        }
    )


if __name__ == "__main__":
    main()
