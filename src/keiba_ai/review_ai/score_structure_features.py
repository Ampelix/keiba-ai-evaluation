from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from keiba_ai.review_ai.common import (
    dump_json,
    load_artifact_frame,
    review_root,
    save_artifact_frame,
)


def score_structure_features(output_dir: str | Path) -> pd.DataFrame:
    root = review_root(output_dir)
    predictor = load_artifact_frame(root, "structure_predictor_oof_v1", low_memory=False)
    profile = load_artifact_frame(root, "horse_profile_features_v1", low_memory=False)
    frame = predictor.merge(profile, on=["race_id", "horse_id"], how="left")
    output = frame[["race_id", "horse_id"]].copy()
    for column in frame.columns:
        if column.startswith("race_archetype_posthoc__"):
            output[f"review_pred_race_archetype_{column.split('__', 1)[1]}"] = frame[column]
        elif column.startswith("winner_win_path_label__"):
            output[f"review_pred_win_path_{column.split('__', 1)[1]}"] = frame[column]
        elif column.startswith("market_gap_reason__"):
            output[f"review_pred_gap_reason_{column.split('__', 1)[1]}"] = frame[column]
        elif column.startswith("gap_case_reason__"):
            output[f"review_pred_gap_case_reason_{column.split('__', 1)[1]}"] = frame[column]
        elif column.startswith("winner_gap_severity__"):
            output[f"review_pred_winner_gap_severity_{column.split('__', 1)[1]}"] = frame[column]
        elif column.startswith("is_market_gap_case__"):
            output[f"review_pred_is_market_gap_case_{column.split('__', 1)[1]}"] = frame[column]
        elif column.startswith("previsible_level__"):
            output[f"review_pred_previsible_level_{column.split('__', 1)[1]}"] = frame[column]
    review_prob_cols = [column for column in output.columns if column.startswith("review_pred_")]
    for column in review_prob_cols:
        output[column] = pd.to_numeric(output[column], errors="coerce")
    output["review_condition_match_score"] = pd.to_numeric(
        frame.get("horse_condition_match_score__pred", frame.get("horse_condition_match_score")),
        errors="coerce",
    )
    output["review_unseen_condition_score"] = pd.to_numeric(
        frame.get("horse_unseen_condition_score__pred", frame.get("horse_unseen_condition_score")),
        errors="coerce",
    )
    output["review_confidence"] = pd.to_numeric(
        frame.get("review_confidence__pred", frame.get("horse_profile_uncertainty")),
        errors="coerce",
    )
    output["review_market_gap_risk_score"] = output.filter(regex=r"review_pred_gap_reason_(training_missing|sectionals_missing|track_bias_missing|current_form_missing|no_market_structural_underfit)").sum(axis=1)
    output["review_gap_case_probability"] = output.filter(regex=r"review_pred_is_market_gap_case_(True|1|true)").sum(axis=1)
    output["review_training_missing_risk"] = output.filter(regex=r"review_pred_gap_reason_training_missing").sum(axis=1)
    output["review_sectionals_missing_risk"] = output.filter(regex=r"review_pred_gap_reason_sectionals_missing").sum(axis=1)
    output["review_track_bias_missing_risk"] = output.filter(regex=r"review_pred_gap_reason_track_bias_missing").sum(axis=1)
    output["review_data_missing_risk"] = output[["review_training_missing_risk", "review_sectionals_missing_risk", "review_track_bias_missing_risk"]].max(axis=1)
    output["review_archetype_fit_score"] = (
        output.filter(regex=r"review_pred_race_archetype_(no_market_opportunity|favorite_stable|upset)").sum(axis=1) * 0.5
        + pd.to_numeric(output["review_condition_match_score"], errors="coerce").fillna(0.0) * 0.5
    )
    output["review_uncertainty"] = (
        1.0
        - output.filter(regex=r"review_pred_(race_archetype|win_path|gap_reason|gap_case_reason|winner_gap_severity|previsible_level|is_market_gap_case)_").max(axis=1).fillna(0.0)
    ).clip(lower=0.0, upper=1.0)
    review_feature_columns = [column for column in output.columns if column.startswith("review_")]
    distribution_rows: list[dict[str, object]] = []
    variance_rows: list[dict[str, object]] = []
    keep_columns = ["race_id", "horse_id"]
    for column in review_feature_columns:
        series = pd.to_numeric(output[column], errors="coerce")
        racewise_std = output.assign(_value=series).groupby("race_id")["_value"].std(ddof=0)
        nunique = int(series.nunique(dropna=True))
        std_value = float(series.std(ddof=0)) if series.notna().any() else 0.0
        racewise_std_mean = float(racewise_std.fillna(0.0).mean()) if not racewise_std.empty else 0.0
        is_constant = nunique <= 1 or std_value <= 1e-12
        is_almost_constant = racewise_std_mean <= 1e-6 or nunique <= 3
        distribution_rows.append(
            {
                "feature_name": column,
                "nunique": nunique,
                "mean": float(series.mean()) if series.notna().any() else None,
                "std": std_value,
                "min": float(series.min()) if series.notna().any() else None,
                "max": float(series.max()) if series.notna().any() else None,
                "is_constant": is_constant,
                "is_almost_constant": is_almost_constant,
            }
        )
        variance_rows.append(
            {
                "feature_name": column,
                "racewise_std_mean": racewise_std_mean,
                "racewise_std_min": float(racewise_std.fillna(0.0).min()) if not racewise_std.empty else 0.0,
                "racewise_std_max": float(racewise_std.fillna(0.0).max()) if not racewise_std.empty else 0.0,
                "is_constant": is_constant,
                "is_almost_constant": is_almost_constant,
            }
        )
        if not is_constant and not is_almost_constant:
            keep_columns.append(column)
    distribution = pd.DataFrame(distribution_rows).sort_values("feature_name").reset_index(drop=True)
    variance = pd.DataFrame(variance_rows).sort_values("feature_name").reset_index(drop=True)
    save_artifact_frame(distribution, root, "review_feature_distribution_v2")
    save_artifact_frame(variance, root, "review_feature_racewise_variance_v2")
    output = output[keep_columns].copy()
    save_artifact_frame(output, root, "structure_features_oof_v1")
    manifest = pd.DataFrame(
        [
            {
                "feature_name": column,
                "source": "structure_predictor_oof_v1",
                "allowed_as_prerace_feature": column.startswith("review_"),
            }
            for column in output.columns
            if column not in {"race_id", "horse_id"}
        ]
    )
    save_artifact_frame(manifest, root, "review_ai_feature_manifest_final_v1")
    dump_json(root / "structure_features_oof_v1.json", {"columns": output.columns.tolist(), "rows": int(len(output))})
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="artifacts/review_ai_v1")
    args = parser.parse_args()
    frame = score_structure_features(args.output_dir)
    print({"structure_feature_rows": int(len(frame)), "feature_count": int(len(frame.columns))})


if __name__ == "__main__":
    main()
