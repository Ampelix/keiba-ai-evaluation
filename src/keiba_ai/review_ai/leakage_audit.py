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

CRITICAL_PATTERNS = [
    "finish_position",
    "is_winner",
    "payout",
    "refund",
    "odds_final",
    "relative_to_popularity",
    "popularity_outperform",
]
MARKET_ONLY_PATTERNS = [
    "probability_market",
    "market_rank",
    "probability_no_market",
    "no_market_rank",
    "active_rank",
    "probability",
    "expert_market",
    "odds",
    "popularity",
]
POSTRACE_LABEL_NAMES = {
    "race_archetype_posthoc",
    "winner_win_path_label",
    "market_gap_reason",
    "gap_case_reason",
    "winner_gap_severity",
    "previsible_level",
    "no_market_failure_mode",
}


def _audit_feature_names(feature_names: list[str], *, allow_market: bool, stage: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for feature_name in feature_names:
        status = "passed"
        reason = ""
        if feature_name in POSTRACE_LABEL_NAMES:
            status = "critical"
            reason = "raw_postrace_label_used"
        elif any(pattern in feature_name for pattern in CRITICAL_PATTERNS):
            status = "critical"
            reason = "contains_result_signal"
        elif not allow_market and any(pattern in feature_name for pattern in MARKET_ONLY_PATTERNS):
            status = "critical"
            reason = "contains_market_or_model_rank_signal"
        rows.append(
            {
                "stage": stage,
                "feature_name": feature_name,
                "status": status,
                "reason": reason,
            }
        )
    return pd.DataFrame(rows)


def audit_feature_columns(feature_columns: list[str], *, allow_market: bool = False) -> pd.DataFrame:
    return _audit_feature_names(feature_columns, allow_market=allow_market, stage="compat")


def _time_shift_audit(output_dir: str | Path) -> pd.DataFrame:
    root = review_root(output_dir)
    review = load_artifact_frame(root, "review_dataset_v1", low_memory=False)
    profile = load_artifact_frame(root, "horse_profile_features_v1", low_memory=False)
    races = pd.read_parquet("artifacts/keiba_ai/realdata_full/adapted/races.parquet")[["race_id", "race_date"]].copy()
    results = pd.read_parquet("artifacts/keiba_ai/realdata_full/adapted/race_results.parquet")[["race_id", "horse_id"]].copy()
    races["race_id"] = races["race_id"].astype(str)
    results["race_id"] = results["race_id"].astype(str)
    results["horse_id"] = results["horse_id"].astype(str)
    history = results.merge(races, on="race_id", how="left")
    history["race_date"] = pd.to_datetime(history["race_date"], utc=True, errors="coerce")
    history = history.sort_values(["horse_id", "race_date", "race_id"]).reset_index(drop=True)
    history["_one"] = 1
    history["prior_race_count"] = history.groupby("horse_id", dropna=False)["_one"].cumsum() - 1
    history = history.drop(columns="_one")
    profile_check = profile.merge(history[["race_id", "horse_id", "prior_race_count"]], on=["race_id", "horse_id"], how="left")
    review["race_date"] = pd.to_datetime(review["race_date"], utc=True, errors="coerce")
    review["as_of"] = pd.to_datetime(review["as_of"], utc=True, errors="coerce")
    profile_check = profile_check.merge(review[["race_id", "horse_id", "race_date", "as_of"]], on=["race_id", "horse_id"], how="left")
    profile_count = pd.to_numeric(profile_check["horse_profile_sample_size"], errors="coerce")
    prior_count = pd.to_numeric(profile_check["prior_race_count"], errors="coerce")
    rows = [
        {
            "check_name": "horse_profile_prior_count_not_exceeded",
            "status": "critical" if bool((profile_count.fillna(0) > prior_count.fillna(0)).any()) else "passed",
            "detail": int((profile_count.fillna(0) > prior_count.fillna(0)).sum()),
        },
        {
            "check_name": "as_of_before_race_date",
            "status": "critical" if bool((profile_check["as_of"] >= profile_check["race_date"]).fillna(False).any()) else "passed",
            "detail": int((profile_check["as_of"] >= profile_check["race_date"]).fillna(False).sum()),
        },
    ]
    return pd.DataFrame(rows)


def run_leakage_audit_v2(output_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    root = review_root(output_dir)
    structure_manifest = load_artifact_frame(root, "used_features_v1", low_memory=False)
    final_manifest = load_artifact_frame(root, "review_ai_feature_manifest_final_v1", low_memory=False)
    review_labels = load_artifact_frame(root, "review_labels_v1", low_memory=False)

    structure_audit = _audit_feature_names(structure_manifest["feature_name"].astype(str).tolist(), allow_market=False, stage="structure_predictor")
    final_audit = _audit_feature_names(final_manifest["feature_name"].astype(str).tolist(), allow_market=False, stage="final_augmented")
    label_audit = pd.DataFrame(
        [
            {
                "stage": "review_labels",
                "feature_name": column,
                "status": "critical" if bool(review_labels["allowed_as_prerace_feature"].astype(bool).any()) else "passed",
                "reason": "postrace_label_marked_prerace_allowed" if bool(review_labels["allowed_as_prerace_feature"].astype(bool).any()) else "",
            }
            for column in ["allowed_as_prerace_feature"]
        ]
    )
    leakage = pd.concat([structure_audit, final_audit, label_audit], ignore_index=True)
    time_shift = _time_shift_audit(root)
    feature_domain = pd.DataFrame(
        [
            {
                "stage": "structure_predictor",
                "feature_name": row["feature_name"],
                "allowed_for_structure_predictor": row["selection_reason"] == "used",
                "allowed_for_final_no_market_augmented_model": False,
                "reason": row["selection_reason"],
                "status": "critical" if row["selection_reason"] in {"leakage_banned", "market_feature_excluded_for_no_market"} else "passed",
            }
            for row in structure_manifest.to_dict(orient="records")
        ]
        + [
            {
                "stage": "final_augmented",
                "feature_name": feature_name,
                "allowed_for_structure_predictor": False,
                "allowed_for_final_no_market_augmented_model": True,
                "reason": "predicted_review_feature",
                "status": "passed",
            }
            for feature_name in final_manifest["feature_name"].astype(str).tolist()
        ]
    )
    save_artifact_frame(leakage, root, "review_ai_leakage_audit_v2")
    save_artifact_frame(time_shift, root, "review_ai_time_shift_audit_v2")
    save_artifact_frame(feature_domain, root, "review_ai_feature_domain_audit_v2")
    overall_failed = leakage["status"].eq("critical").any() or time_shift["status"].eq("critical").any()
    status = "failed" if overall_failed else "passed"
    dump_json(root / "review_ai_leakage_audit_v2.json", {"status": status})
    return leakage, time_shift, feature_domain, status


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="artifacts/review_ai_v1")
    args = parser.parse_args()
    leakage, time_shift, _domain, status = run_leakage_audit_v2(args.output_dir)
    print(
        {
            "leakage_audit_status": status,
            "critical_count": int(leakage["status"].eq("critical").sum() + time_shift["status"].eq("critical").sum()),
        }
    )


if __name__ == "__main__":
    main()
