from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

FAMILY_DEFINITIONS: dict[str, dict[str, Any]] = {
    "base_race": {"table": "races", "required_cols": ["course", "surface", "distance_m"], "no_market_allowed": True},
    "entries": {"table": "entries", "required_cols": ["gate", "declared_running_style"], "no_market_allowed": True},
    "horses": {"table": "horses", "required_cols": ["horse_id"], "no_market_allowed": True},
    "past_runs": {"table": "past_runs", "required_cols": ["finish_position", "finish_time", "margin"], "no_market_allowed": True},
    "results_history": {"table": "race_results", "required_cols": ["finish_position"], "no_market_allowed": True},
    "sectionals": {"table": "sectionals", "required_cols": ["split_time"], "no_market_allowed": True},
    "passing_positions": {"table": "past_runs", "required_cols": ["passing_positions"], "no_market_allowed": True},
    "lap_profile": {"table": "sectionals", "required_cols": ["elapsed_time", "split_time"], "no_market_allowed": True},
    "track_observations": {"table": "track_observations", "required_cols": ["inside_outside_features", "front_closer_features"], "no_market_allowed": True},
    "training_logs": {"table": "training_logs", "required_cols": ["training_score"], "no_market_allowed": True},
    "paddock": {"table": "paddock", "required_cols": ["paddock_score"], "no_market_allowed": True},
    "jockey_trainer": {"table": "entries", "required_cols": ["jockey_id", "trainer_id"], "no_market_allowed": True},
    "pedigree": {"table": "horses", "required_cols": ["sire_id", "dam_id", "damsire_id"], "no_market_allowed": True},
    "suitability": {"table": "past_runs", "required_cols": ["distance_m", "surface", "going", "course"], "no_market_allowed": True},
    "pace": {"table": "past_runs", "required_cols": ["passing_positions"], "no_market_allowed": True},
    "race_archetype": {"table": "entries", "required_cols": ["declared_running_style", "gate"], "no_market_allowed": True},
    "historical_trend": {"table": "race_results", "required_cols": ["finish_position"], "no_market_allowed": True},
    "market": {"table": "odds_snapshots", "required_cols": ["odds", "observed_at"], "no_market_allowed": False},
}


def generate_no_market_feature_coverage(
    tables: dict[str, pd.DataFrame],
    output_dir: str | Path,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    races = tables.get("races", pd.DataFrame())
    entries = tables.get("entries", pd.DataFrame())
    for family, spec in FAMILY_DEFINITIONS.items():
        table_name = str(spec["table"])
        frame = tables.get(table_name, pd.DataFrame())
        required_cols = list(spec["required_cols"])
        present_cols = [column for column in required_cols if column in frame.columns]
        populated_cols = [column for column in present_cols if not frame.empty and frame[column].notna().any()]
        coverage_rate = 0.0 if not required_cols else len(populated_cols) / len(required_cols)
        row = {
            "family": family,
            "coverage_rate": float(coverage_rate),
            "n_races_covered": int(races["race_id"].nunique()) if not races.empty else 0,
            "n_horses_covered": int(entries["horse_id"].nunique()) if not entries.empty else 0,
            "missing_rate": float(1.0 - coverage_rate),
            "as_of_safe": bool("available_at" in frame.columns or frame.empty),
            "leakage_risk": "high" if not frame.empty and "available_at" not in frame.columns else "low",
            "no_market_allowed": bool(spec["no_market_allowed"]),
            "priority_for_improvement": "high" if spec["no_market_allowed"] and coverage_rate < 0.4 else "medium" if spec["no_market_allowed"] and coverage_rate < 0.75 else "low",
            "required_columns": required_cols,
            "present_columns": present_cols,
            "populated_columns": populated_cols,
        }
        rows.append(row)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(root / "no_market_feature_coverage.csv", index=False)
    (root / "no_market_feature_coverage.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    md_lines = ["# No-market Feature Coverage", ""]
    md_lines.extend(
        f"- {row['family']}: coverage={row['coverage_rate']:.2f}, priority={row['priority_for_improvement']}, no_market_allowed={row['no_market_allowed']}"
        for row in rows
    )
    (root / "no_market_feature_coverage.md").write_text("\n".join(md_lines), encoding="utf-8")
    html = "<!doctype html><html><body><h1>No-market Feature Coverage</h1>"
    html += pd.DataFrame(rows).to_html(index=False, border=1)
    html += "</body></html>"
    (root / "no_market_feature_coverage.html").write_text(html, encoding="utf-8")
    return rows
