from __future__ import annotations

from pathlib import Path

import pandas as pd

from keiba_ai.intuition.reporting import write_intuition_vs_baseline_report


def evaluate_disagreement(scores: pd.DataFrame, output_root: str | Path) -> dict[str, Path]:
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    frame = scores.copy()
    frame["public_rank"] = pd.to_numeric(frame.get("public_rank"), errors="coerce")
    frame["baseline_rank"] = pd.to_numeric(frame.get("baseline_rank"), errors="coerce")
    frame["result_finish_position"] = pd.to_numeric(frame.get("result_finish_position"), errors="coerce")

    if "hidden_upside_vs_public_rank_gap" not in frame.columns:
        frame["hidden_upside_vs_public_rank_gap"] = frame["public_rank"] - frame["baseline_rank"]
    if "danger_vs_public_rank_gap" not in frame.columns:
        frame["danger_vs_public_rank_gap"] = frame["baseline_rank"] - frame["public_rank"]

    hidden = frame[
        frame["hidden_upside_score"].ge(frame["hidden_upside_score"].quantile(0.8) if not frame.empty else 1.0)
        & frame["hidden_upside_vs_public_rank_gap"].fillna(0).ge(0)
    ].copy()
    if not hidden.empty:
        hidden["is_longshot_good_run"] = hidden["public_rank"].ge(6) & hidden["result_finish_position"].le(3)
    danger = frame[
        frame["danger_favorite_score"].ge(frame["danger_favorite_score"].quantile(0.8) if not frame.empty else 1.0)
        & frame["danger_vs_public_rank_gap"].fillna(0).le(0)
    ].copy()
    if not danger.empty:
        danger["is_popular_bust"] = danger["public_rank"].le(4) & danger["result_finish_position"].gt(3)
    disagreement = frame[frame["disagreement_flag"].fillna(False)].copy()

    hidden_path = root / "hidden_upside_report.csv"
    danger_path = root / "danger_favorite_report.csv"
    disagreement_path = root / "model_disagreement_report.csv"
    report_path = root / "intuition_vs_baseline_report.md"
    hidden.to_csv(hidden_path, index=False)
    danger.to_csv(danger_path, index=False)
    disagreement.to_csv(disagreement_path, index=False)
    write_intuition_vs_baseline_report(frame, output_path=report_path)
    return {
        "hidden_upside_report": hidden_path,
        "danger_favorite_report": danger_path,
        "model_disagreement_report": disagreement_path,
        "intuition_vs_baseline_report": report_path,
    }
