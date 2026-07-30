from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from keiba_ai.evaluation.common import race_variant_ranks

LIKELY_SIGNAL_COLUMNS: dict[str, tuple[list[str], str]] = {
    "missing_sectionals": (["early_speed", "late_speed", "ability_distance_normalized_time"], "sectionals"),
    "missing_passing_positions": (["pace_leader_probability", "pace_expected_position", "form_last_trip_difficulty_proxy"], "passing_positions"),
    "missing_lap_profile": (["pace_field_pace_entropy", "pace_early_speed_competition"], "lap_profile"),
    "missing_class_strength": (["ability_class_adjusted_finish_index", "ability_field_strength_adjusted_performance"], "class_strength"),
    "missing_trip_or_disadvantage": (["ability_bad_trip_robust_score", "form_last_trip_difficulty_proxy"], "trip"),
    "missing_training_signal": (["training_signal"], "training_logs"),
    "missing_paddock_signal": (["paddock_signal"], "paddock"),
    "missing_track_bias_signal": (["track_track_bias_confidence", "track_same_day_front_bias"], "track_observations"),
    "missing_jockey_strategy_signal": (["pace_gate_style_interaction"], "jockey_trainer"),
    "missing_form_signal": (["form_recent_residual", "form_form_trend_slope"], "form"),
    "missing_distance_response": (["suitability_distance_response_curve"], "distance_response"),
    "missing_surface_response": (["suitability_surface_response"], "surface_response"),
    "missing_course_bias": (["suitability_course_family_response", "suitability_gate_bias_by_course_distance"], "course_bias"),
    "missing_weight_effect": (["suitability_carried_weight_response"], "weight_effect"),
}


def _first_missing_signal(row: pd.Series) -> tuple[str, list[str], list[str], str]:
    available: list[str] = []
    missing: list[str] = []
    for label, (columns, family) in LIKELY_SIGNAL_COLUMNS.items():
        present_columns = [column for column in columns if column in row.index]
        if not present_columns:
            missing.extend(columns)
            return label, available, missing, family
        values = pd.to_numeric(row[present_columns], errors="coerce")
        if values.notna().any():
            available.extend(present_columns)
        else:
            missing.extend(present_columns)
            return label, available, missing, family
    return "unknown_or_unclassified", available, missing, "unknown"


def generate_market_only_gap_report(scored: pd.DataFrame, output_dir: str | Path) -> list[dict[str, Any]]:
    work = scored.copy()
    required = {"race_id", "horse_id", "is_winner", "probability_no_market", "probability_market", "probability"}
    missing = required.difference(work.columns)
    if missing:
        raise RuntimeError(f"market gap analysis missing columns: {sorted(missing)}")
    work["probability_no_market"] = pd.to_numeric(work["probability_no_market"], errors="coerce").fillna(0.0)
    work["probability_market"] = pd.to_numeric(work["probability_market"], errors="coerce").fillna(0.0)
    work["probability"] = pd.to_numeric(work["probability"], errors="coerce").fillna(0.0)
    work["is_winner"] = pd.to_numeric(work["is_winner"], errors="coerce").fillna(0).astype(int)
    work["no_market_rank"] = race_variant_ranks(work, "probability_no_market")
    work["market_rank"] = race_variant_ranks(work, "probability_market")
    work["winner_rank_by_no_market"] = work["no_market_rank"]
    winner_rows = work.loc[work["is_winner"].eq(1)].copy()
    market_top_idx = work.groupby("race_id")["probability_market"].idxmax()
    no_market_top_idx = work.groupby("race_id")["probability_no_market"].idxmax()
    market_top = work.loc[market_top_idx, ["race_id", "horse_id"]].rename(columns={"horse_id": "market_top_horse_id"})
    no_market_top = work.loc[no_market_top_idx, ["race_id", "horse_id"]].rename(columns={"horse_id": "no_market_top_horse_id"})
    winner_rows = winner_rows.merge(market_top, on="race_id", how="left").merge(no_market_top, on="race_id", how="left")
    rows: list[dict[str, Any]] = []
    for winner_row in winner_rows.itertuples(index=False):
        if str(winner_row.market_top_horse_id) != str(winner_row.horse_id):
            continue
        if str(winner_row.no_market_top_horse_id) == str(winner_row.horse_id):
            continue
        winner_series = pd.Series(winner_row._asdict())
        likely_missing_signal, evidence_available, evidence_missing, suggested_family = _first_missing_signal(winner_series)
        rows.append(
            {
                "race_id": str(winner_row.race_id),
                "horse_id": str(winner_row.horse_id),
                "is_winner": bool(winner_row.is_winner),
                "market_probability": float(winner_row.probability_market),
                "no_market_probability": float(winner_row.probability_no_market),
                "active_probability": float(winner_row.probability),
                "market_no_market_delta": float(winner_row.probability_market - winner_row.probability_no_market),
                "no_market_rank": int(winner_row.no_market_rank),
                "market_rank": int(winner_row.market_rank),
                "winner_rank_by_no_market": int(winner_row.winner_rank_by_no_market),
                "race_slice": {
                    key: ("missing" if key not in winner_series.index or pd.isna(winner_series[key]) else str(winner_series[key]))
                    for key in ["surface", "course", "going", "race_class"]
                },
                "likely_missing_signal": likely_missing_signal,
                "evidence_columns_available": evidence_available,
                "evidence_columns_missing": evidence_missing,
                "suggested_feature_family": suggested_family,
                "priority": "high" if int(winner_row.no_market_rank) > 3 else "medium",
            }
        )
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(root / "market_only_gap_cases.csv", index=False)
    (root / "market_only_gap_cases.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    breakdown_map: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "case_count": 0,
            "affected_races": set(),
            "affected_horses": set(),
            "average_market_no_market_delta": 0.0,
            "winner_rate": 0.0,
            "available_evidence": set(),
            "missing_evidence": set(),
            "recommended_data_to_add": set(),
            "priority": "medium",
        }
    )
    for row in rows:
        label = str(row["likely_missing_signal"])
        item = breakdown_map[label]
        item["case_count"] += 1
        item["affected_races"].add(str(row["race_id"]))
        item["affected_horses"].add(str(row["horse_id"]))
        item["average_market_no_market_delta"] += float(row["market_no_market_delta"])
        item["winner_rate"] += 1.0 if bool(row["is_winner"]) else 0.0
        item["available_evidence"].update(str(value) for value in row["evidence_columns_available"])
        item["missing_evidence"].update(str(value) for value in row["evidence_columns_missing"])
        item["recommended_data_to_add"].add(str(row["suggested_feature_family"]))
        item["priority"] = "high" if row["priority"] == "high" else item["priority"]
    breakdown_rows: list[dict[str, Any]] = []
    required_rows: list[dict[str, Any]] = []
    for label, item in breakdown_map.items():
        case_count = max(int(item["case_count"]), 1)
        average_delta = float(item["average_market_no_market_delta"]) / case_count
        winner_rate = float(item["winner_rate"]) / case_count
        breakdown_rows.append(
            {
                "likely_missing_signal": label,
                "case_count": case_count,
                "affected_races": sorted(item["affected_races"]),
                "affected_horses": sorted(item["affected_horses"]),
                "average_market_no_market_delta": average_delta,
                "winner_rate": winner_rate,
                "available_evidence": sorted(item["available_evidence"]),
                "missing_evidence": sorted(item["missing_evidence"]),
                "recommended_data_to_add": sorted(item["recommended_data_to_add"]),
                "priority": item["priority"],
            }
        )
        required_rows.append(
            {
                "data_item": label,
                "priority": item["priority"],
                "improves_failure_mode": label,
                "experts": sorted(
                    {
                        "ability" if "ability" in label or "class" in label else None,
                        "pace" if "pace" in label or "passing" in label or "lap" in label else None,
                        "suitability" if "distance" in label or "surface" in label or "course" in label or "weight" in label else None,
                        "form_and_trip" if "trip" in label or "form" in label or "training" in label or "paddock" in label else None,
                        "track_bias" if "track" in label else None,
                    }
                    - {None}
                ),
                "contract_columns": sorted(item["missing_evidence"]),
                "expected_metric": "winner_log_loss_mean",
                "fallback": "uncertainty_up_and_warning",
                "leakage_note": "must satisfy available_at <= as_of and stay outside FeatureDomain.MARKET",
            }
        )
    breakdown_rows = sorted(breakdown_rows, key=lambda row: (-int(row["case_count"]), -float(row["average_market_no_market_delta"])))
    required_rows = sorted(required_rows, key=lambda row: str(row["priority"]))
    pd.DataFrame(breakdown_rows).to_csv(root / "market_only_gap_breakdown.csv", index=False)
    (root / "market_only_gap_breakdown.json").write_text(json.dumps(breakdown_rows, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (root / "required_realdata_additions.json").write_text(json.dumps(required_rows, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    required_md_lines = ["# Required Realdata Additions", ""]
    required_md_lines.extend(
        f"- {row['data_item']}: priority={row['priority']}, experts={', '.join(row['experts']) or 'unknown'}, contract_columns={', '.join(row['contract_columns']) or 'unknown'}"
        for row in required_rows
    )
    (root / "required_realdata_additions.md").write_text("\n".join(required_md_lines), encoding="utf-8")
    md_lines = ["# Market-only Gap Analysis", ""]
    if not rows:
        md_lines.append("- no cases")
    else:
        md_lines.extend(
            f"- {row['race_id']} / {row['horse_id']}: {row['likely_missing_signal']} ({row['suggested_feature_family']})"
            for row in rows[:40]
        )
    (root / "market_only_gap_report.md").write_text("\n".join(md_lines), encoding="utf-8")
    html = "<!doctype html><html><body><h1>Market-only Gap Analysis</h1>"
    html += (frame.to_html(index=False, border=1) if rows else "<p>no cases</p>")
    html += "<h2>Market-only Gap Breakdown</h2>"
    html += (pd.DataFrame(breakdown_rows).to_html(index=False, border=1) if breakdown_rows else "<p>no breakdown</p>")
    html += "<h2>Required Realdata Additions</h2>"
    html += (pd.DataFrame(required_rows).to_html(index=False, border=1) if required_rows else "<p>no additions</p>")
    html += "</body></html>"
    (root / "market_only_gap_report.html").write_text(html, encoding="utf-8")
    return rows
