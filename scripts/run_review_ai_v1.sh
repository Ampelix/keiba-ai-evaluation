#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

OUT_DIR="${1:-artifacts/review_ai_v1}"
BACKTEST_DIR="${2:-artifacts/keiba_ai_realdata_full_all_races/backtests/latest}"

run_if_missing() {
  local target="$1"
  shift
  if [[ -f "$target" ]]; then
    echo "skip: $target"
  else
    "$@"
  fi
}

run_if_missing "$OUT_DIR/review_dataset_v1.parquet" \
  .venv/bin/python -m keiba_ai.review_ai.build_review_dataset --output-dir "$OUT_DIR" --source-backtest-dir "$BACKTEST_DIR"
run_if_missing "$OUT_DIR/race_class_normalization_map_v1.csv" \
  .venv/bin/python -m keiba_ai.review_ai.race_class_normalization --output-dir "$OUT_DIR"
run_if_missing "$OUT_DIR/horse_profile_features_v1.parquet" \
  .venv/bin/python -m keiba_ai.review_ai.horse_profile --output-dir "$OUT_DIR"
run_if_missing "$OUT_DIR/review_labels_v1.parquet" \
  .venv/bin/python -m keiba_ai.review_ai.label_rules --output-dir "$OUT_DIR"
run_if_missing "$OUT_DIR/structure_predictor_oof_v1.parquet" \
  .venv/bin/python -m keiba_ai.review_ai.train_structure_predictors --output-dir "$OUT_DIR"
run_if_missing "$OUT_DIR/structure_features_oof_v1.parquet" \
  .venv/bin/python -m keiba_ai.review_ai.score_structure_features --output-dir "$OUT_DIR"
export REVIEW_AI_OUT_DIR="$OUT_DIR"
.venv/bin/python - <<'PY'
import pandas as pd
import os
from pathlib import Path
from keiba_ai.review_ai.leakage_audit import run_leakage_audit

out = Path(os.environ["REVIEW_AI_OUT_DIR"])
manifest = pd.read_csv(out / "review_ai_feature_manifest_final_v1.csv")
run_leakage_audit(out, manifest)
PY
run_if_missing "$OUT_DIR/no_market_with_review_ai_metrics_v1.parquet" \
  .venv/bin/python -m keiba_ai.review_ai.evaluate_review_ai --output-dir "$OUT_DIR" --source-backtest-dir "$BACKTEST_DIR"
run_if_missing "$OUT_DIR/REVIEW_AI_V1_REPORT.md" \
  .venv/bin/python -m keiba_ai.review_ai.reports --output-dir "$OUT_DIR"

.venv/bin/python - <<'PY'
import pandas as pd
import os
from pathlib import Path
out = Path(os.environ["REVIEW_AI_OUT_DIR"])
meta = pd.read_json(out / "review_dataset_meta_v1.json", typ="series")
coverage = pd.read_csv(out / "review_label_coverage_v1.csv")
leakage = pd.read_csv(out / "review_ai_leakage_audit_v1.csv")
metrics = pd.read_csv(out / "no_market_with_review_ai_metrics_v1.csv")
slices = pd.read_csv(out / "review_ai_slice_metrics_v1.csv")
cur = metrics.loc[metrics["variant"].eq("current_no_market")].iloc[0]
rev = metrics.loc[metrics["variant"].eq("no_market_plus_review_ai")].iloc[0]
market = metrics.loc[metrics["variant"].eq("current_market")].iloc[0]
print({
    "total_races": int(meta["n_races"]),
    "total_horses": int(meta["n_horses"]),
    "review_label_coverage": float(coverage["coverage"].mean()),
    "leakage_audit_status": "failed" if leakage["status"].eq("critical").any() else "passed",
    "current_no_market_metrics": cur.to_dict(),
    "no_market_plus_review_ai_metrics": rev.to_dict(),
    "market_metrics": market.to_dict(),
    "no_market_vs_market_gap_before": float(cur["no_market_vs_market_gap"]),
    "no_market_vs_market_gap_after": float(rev["no_market_vs_market_gap"]),
    "top_improved_slices": slices.sort_values("delta_log_loss").head(5).to_dict(orient="records"),
    "top_worsened_slices": slices.sort_values("delta_log_loss", ascending=False).head(5).to_dict(orient="records"),
    "adoption_recommended": bool(rev["winner_log_loss_mean"] < cur["winner_log_loss_mean"] and not leakage["status"].eq("critical").any()),
})
PY
