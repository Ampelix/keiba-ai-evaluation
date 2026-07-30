from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def variant_columns() -> dict[str, str]:
    return {
        "active": "probability",
        "market": "probability_market",
        "no_market": "probability_no_market",
    }


def softmax_by_race(frame: pd.DataFrame, score_column: str, race_id_col: str = "race_id") -> pd.Series:
    work = frame.reset_index(drop=True).copy()
    scores = pd.to_numeric(work[score_column], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    values = np.zeros(len(work), dtype=float)
    for positions in work.groupby(race_id_col, sort=False).indices.values():
        position_array = np.asarray(positions, dtype=int)
        logits = scores[position_array]
        logits = logits - logits.max(initial=0.0)
        weights = np.exp(logits)
        total = float(weights.sum())
        values[position_array] = weights / max(total, 1e-8)
    return pd.Series(values, index=frame.index, dtype=float)


def race_variant_ranks(frame: pd.DataFrame, probability_column: str) -> pd.Series:
    work = frame.copy()
    work["__rank_probability"] = pd.to_numeric(work[probability_column], errors="coerce").fillna(0.0)
    ranks = work.groupby("race_id")["__rank_probability"].rank(ascending=False, method="first")
    return ranks.astype(int)


def expert_primary_columns(frame: pd.DataFrame) -> list[str]:
    return sorted(
        column
        for column in frame.columns
        if column.startswith("expert_") and not column.endswith(("_available", "_uncertainty", "_ood"))
    )


def family_feature_map(columns: list[str]) -> dict[str, list[str]]:
    mapping: dict[str, list[str]] = {
        "data_audit": [],
        "ability": [],
        "form_and_trip": [],
        "suitability": [],
        "pace": [],
        "race_archetype": [],
        "historical_trend": [],
        "track_bias": [],
        "market": [],
        "uncertainty": [],
    }
    for column in columns:
        if "expert_data_audit" in column:
            mapping["data_audit"].append(column)
        elif column.startswith("ability_") or "expert_ability" in column:
            mapping["ability"].append(column)
        elif column.startswith("form_") or "expert_form" in column:
            mapping["form_and_trip"].append(column)
        elif column.startswith("suitability_") or "expert_suitability" in column:
            mapping["suitability"].append(column)
        elif column.startswith("pace_") or "expert_pace" in column:
            mapping["pace"].append(column)
        elif column.startswith("race_archetype_") or "expert_race_archetype" in column:
            mapping["race_archetype"].append(column)
        elif column.startswith("historical_") or "expert_historical_trend" in column:
            mapping["historical_trend"].append(column)
        elif column.startswith("track_") or "expert_track_bias" in column:
            mapping["track_bias"].append(column)
        elif "expert_market" in column:
            mapping["market"].append(column)
        elif "expert_uncertainty" in column or column.endswith("_uncertainty") or column.endswith("_ood"):
            mapping["uncertainty"].append(column)
    return mapping


def write_structured_outputs(
    rows: list[dict[str, object]],
    root: str | Path,
    stem: str,
    title: str,
    summary_lines: list[str] | None = None,
) -> None:
    output_dir = Path(root)
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_dir / f"{stem}.csv", index=False)
    (output_dir / f"{stem}.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    md_lines = [f"# {title}", ""]
    if summary_lines:
        md_lines.extend(summary_lines)
        md_lines.append("")
    for row in rows[:20]:
        md_lines.append(f"- {json.dumps(row, ensure_ascii=False, default=str)}")
    (output_dir / f"{stem}.md").write_text("\n".join(md_lines), encoding="utf-8")
    html_lines = [f"<!doctype html><html><body><h1>{title}</h1>"]
    if summary_lines:
        html_lines.append("<ul>")
        html_lines.extend(f"<li>{line}</li>" for line in summary_lines)
        html_lines.append("</ul>")
    html_lines.append(pd.DataFrame(rows).to_html(index=False, border=1))
    html_lines.append("</body></html>")
    (output_dir / f"{stem}.html").write_text("".join(html_lines), encoding="utf-8")
