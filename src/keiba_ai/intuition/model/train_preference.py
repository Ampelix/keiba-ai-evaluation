from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from keiba_ai.intuition.model.dataset import build_preference_dataset
from keiba_ai.intuition.model.preference_model import PreferenceModel


def train_preference_model(
    pairs: pd.DataFrame,
    horse_context: pd.DataFrame,
    *,
    output_dir: str | Path,
) -> dict[str, float]:
    dataset = build_preference_dataset(pairs, horse_context)
    model = PreferenceModel.create()
    model.fit(dataset)
    probabilities = model.predict_proba(dataset)
    metrics = {
        "rows": float(len(dataset)),
        "auc": float(roc_auc_score(dataset["preferred"], probabilities)) if dataset["preferred"].nunique() > 1 else 0.5,
        "logloss": float(log_loss(dataset["preferred"], probabilities, labels=[0, 1])),
    }
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "preference_train_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
