from __future__ import annotations

import argparse
import hashlib
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from keiba_ai.review_ai.common import artifact_version, load_artifact_frame, review_root


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _git_head() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).resolve().parents[3], text=True)
            .strip()
        )
    except Exception:
        return "unknown"


def generate_report(output_dir: str | Path) -> Path:
    root = review_root(output_dir)
    version = artifact_version(root)
    gap_breakdown = load_artifact_frame(root, "market_gap_reason_breakdown_v1", low_memory=False)
    predictor_metrics = load_artifact_frame(root, "structure_predictor_metrics_v1", low_memory=False)
    evaluation = load_artifact_frame(root, "no_market_with_review_ai_metrics_v1", low_memory=False)
    slice_metrics = load_artifact_frame(root, "review_ai_slice_metrics_v1", low_memory=False)
    feature_manifest = load_artifact_frame(root, "review_ai_feature_manifest_v1", low_memory=False)
    used_features = load_artifact_frame(root, "used_features_v1", low_memory=False)
    excluded_features = load_artifact_frame(root, "excluded_features_v1", low_memory=False)
    suspicious = load_artifact_frame(root, "suspicious_feature_audit_v1", low_memory=False)
    distribution = load_artifact_frame(root, "review_feature_distribution_v2", low_memory=False)
    racewise_variance = load_artifact_frame(root, "review_feature_racewise_variance_v2", low_memory=False)
    leakage = load_artifact_frame(root, "review_ai_leakage_audit_v2", low_memory=False)
    time_shift = load_artifact_frame(root, "review_ai_time_shift_audit_v2", low_memory=False)
    feature_domain = load_artifact_frame(root, "review_ai_feature_domain_audit_v2", low_memory=False)
    diagnostics = load_artifact_frame(root, "review_augmented_model_diagnostics_v2", low_memory=False)
    importance = load_artifact_frame(root, "review_augmented_feature_importance_v2", low_memory=False)
    probability_audit = load_artifact_frame(root, "review_augmented_probability_audit_v2", low_memory=False)

    current = evaluation.loc[evaluation["variant"].eq("current_no_market")].iloc[0]
    market = evaluation.loc[evaluation["variant"].eq("current_market")].iloc[0]
    v2 = evaluation.loc[evaluation["variant"].eq("no_market_plus_review_ai_v2")].iloc[0]
    v1 = evaluation.loc[evaluation["variant"].eq("no_market_plus_review_ai_v1")]
    v1_row = v1.iloc[0] if not v1.empty else None
    pop_band = slice_metrics.loc[slice_metrics["slice_name"].eq("popularity_band")].copy()
    race_class_norm = slice_metrics.loc[slice_metrics["slice_name"].eq("race_class_normalized")].copy()
    constant_features = distribution.loc[distribution["is_constant"].astype(bool)]
    almost_constant_features = distribution.loc[distribution["is_almost_constant"].astype(bool)]
    upstream_check_needed = excluded_features.loc[excluded_features["selection_reason"].eq("all_null")]
    dummy_targets = predictor_metrics.loc[predictor_metrics["is_dummy_model"].fillna(False)]

    adoption = "recommended" if (
        not leakage["status"].eq("critical").any()
        and not time_shift["status"].eq("critical").any()
        and float(v2["winner_log_loss_mean"]) < float(current["winner_log_loss_mean"])
        and (
            float(v2["MRR"]) > float(current["MRR"])
            or float(v2["top3_recall"]) > float(current["top3_recall"])
            or float(v2["top5_recall"]) > float(current["top5_recall"])
        )
        and constant_features.empty
        and dummy_targets.empty
    ) else "reject_for_now"

    report = f"""# REVIEW_AI_V2_REPORT

## Metadata
- created_at: {datetime.now(UTC).isoformat()}
- output_dir: {root}
- artifact_version: {version}
- git_head: {_git_head()}
- key_code_hashes:
  - train_structure_predictors.py: {_file_sha256(Path('src/keiba_ai/review_ai/train_structure_predictors.py'))}
  - evaluate_review_ai.py: {_file_sha256(Path('src/keiba_ai/review_ai/evaluate_review_ai.py'))}
  - leakage_audit.py: {_file_sha256(Path('src/keiba_ai/review_ai/leakage_audit.py'))}

## 1. v1 でなぜ改善しなかったか
- v1 は fastpath により structure predictor が `DummyClassifier` / `DummyRegressor` に逃げていた。
- review features が実質 prior/mean に近く、ranking をほぼ変えられていなかった。
- v1 metrics:
{v1.to_markdown(index=False) if v1_row is not None else 'not_available'}

## 2. v2 で本物のモデルが使われたか
{predictor_metrics[['target_name','model_name','actual_model_family','degenerate_model','fallback_used','sampled_train_rows','original_train_rows','target_majority_share','status']].to_markdown(index=False)}

## 3. target ごとの dummy / non-dummy 判定
{dummy_targets[['target_name','model_name','degenerate_model','fallback_used','status']].to_markdown(index=False) if not dummy_targets.empty else 'all major targets non-dummy'}

## 4. used / excluded feature 数
- used_features_count: {len(used_features)}
- excluded_features_count: {len(excluded_features)}
- feature_selection_breakdown:
{feature_manifest['selection_reason'].value_counts(dropna=False).rename_axis('selection_reason').reset_index(name='count').to_markdown(index=False)}

## 5. suspicious feature audit 結果
{suspicious[['feature_name','selection_reason','status']].head(40).to_markdown(index=False)}

## 6. leakage audit 結果
{leakage.to_markdown(index=False)}

## 7. time-shift audit 結果
{time_shift.to_markdown(index=False)}

## 8. feature domain audit 結果
{feature_domain.head(40).to_markdown(index=False)}

## 9. review feature の分散
- constant_features:
{constant_features.to_markdown(index=False) if not constant_features.empty else 'none'}
- almost_constant_features:
{almost_constant_features.to_markdown(index=False) if not almost_constant_features.empty else 'none'}
- racewise variance:
{racewise_variance.head(20).to_markdown(index=False)}

## 10. gap case の件数と breakdown
{gap_breakdown.to_markdown(index=False)}

## 11. no_market + review_ai の改善有無
{evaluation.to_markdown(index=False)}

## 12. no_market_vs_market_gap が縮んだか
- before: {float(current['no_market_vs_market_gap']):.6f}
- after_v2: {float(v2['no_market_vs_market_gap']):.6f}

## 13. top1/top3/top5/MRR が改善したか
- current_no_market:
{pd.DataFrame([current]).to_markdown(index=False)}
- no_market_plus_review_ai_v2:
{pd.DataFrame([v2]).to_markdown(index=False)}
- market:
{pd.DataFrame([market]).to_markdown(index=False)}

## 14. 7-9人気 / 10人気以下で改善したか
{pop_band.loc[pop_band['slice_value'].isin(['longshot_7_9', 'longshot_10plus'])].to_markdown(index=False) if not pop_band.empty else 'not_available'}

## 15. G1/G2/G3 で改善したか
{race_class_norm.loc[race_class_norm['slice_value'].isin(['G1','G2','G3'])].to_markdown(index=False) if not race_class_norm.empty else 'not_available'}

## 16. review augmented diagnostics
{diagnostics.to_markdown(index=False)}

## 17. review augmented feature importance
{importance.head(30).to_markdown(index=False)}

## 18. probability normalization audit
{probability_audit.head(20).to_markdown(index=False)}

## 19. next upstream fixes
{upstream_check_needed[['feature_name','selection_reason','observed_rate']].to_markdown(index=False) if not upstream_check_needed.empty else 'none'}

## 20. next data additions
- sectionals / pace structure
- training logs / stable-jockey intent
- track bias same-day observations
- richer class transition metadata

## 21. adoption
- {adoption}
"""
    path = root / f"REVIEW_AI_{version.upper()}_REPORT.md"
    path.write_text(report, encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="artifacts/review_ai_v1")
    args = parser.parse_args()
    path = generate_report(args.output_dir)
    print({"report": str(path)})


if __name__ == "__main__":
    main()
