from __future__ import annotations

from pathlib import Path

from keiba_ai.orchestration.artifacts import render_bundle_html
from keiba_ai.schemas.prediction import PredictionBundle


def render_prediction_report(bundle: PredictionBundle, output_dir: str | Path) -> Path:
    return render_bundle_html(bundle, output_dir)
