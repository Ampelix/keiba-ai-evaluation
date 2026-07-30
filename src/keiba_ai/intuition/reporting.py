from __future__ import annotations

from pathlib import Path

import pandas as pd


def write_intuition_vs_baseline_report(
    scores: pd.DataFrame,
    *,
    output_path: str | Path,
    title: str = "Intuition vs Baseline Report",
) -> Path:
    frame = scores.copy()
    frame["public_rank"] = pd.to_numeric(frame.get("public_rank"), errors="coerce")
    frame["baseline_rank"] = pd.to_numeric(frame.get("baseline_rank"), errors="coerce")
    frame["result_finish_position"] = pd.to_numeric(frame.get("result_finish_position"), errors="coerce")

    disagreement = frame[frame.get("disagreement_flag", False).fillna(False)].copy() if "disagreement_flag" in frame.columns else pd.DataFrame()
    hidden = frame.sort_values("hidden_upside_score", ascending=False).head(10)
    danger = frame.sort_values("danger_favorite_score", ascending=False).head(10)

    lines = [f"# {title}", ""]
    lines.append(f"- rows: {len(frame)}")
    lines.append(f"- disagreement_rows: {len(disagreement)}")
    if not disagreement.empty:
        lines.append(f"- disagreement_good_run_rate: {float(disagreement['result_finish_position'].le(3).mean()):.4f}")
        if "baseline_source_type" in disagreement.columns:
            counts = disagreement["baseline_source_type"].fillna("unknown").value_counts().to_dict()
            lines.append(f"- disagreement_by_baseline: {counts}")
    lines.append("")
    lines.append("## Top Hidden Upside")
    for row in hidden.to_dict(orient="records"):
        lines.append(
            f"- {row['horse_id']}: hidden_upside={row.get('hidden_upside_score', 0):.4f}, public_rank={row.get('public_rank')}, baseline={row.get('baseline_source_type')}, finish={row.get('result_finish_position')}, note={row.get('disagreement_summary', '')}"
        )
    lines.append("")
    lines.append("## Top Danger Favorite")
    for row in danger.to_dict(orient="records"):
        lines.append(
            f"- {row['horse_id']}: danger_favorite={row.get('danger_favorite_score', 0):.4f}, public_rank={row.get('public_rank')}, baseline={row.get('baseline_source_type')}, finish={row.get('result_finish_position')}, note={row.get('disagreement_summary', '')}"
        )
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")
    return output
