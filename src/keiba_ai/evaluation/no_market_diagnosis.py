from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from keiba_ai.evaluation.common import race_variant_ranks
from keiba_ai.evaluation.metrics import winner_log_loss_mean


def _to_float(value: object) -> float:
    numeric = pd.to_numeric(pd.Series([value]), errors="coerce").fillna(0.0).iloc[0]
    return float(numeric)


def _winner_rank_distribution(frame: pd.DataFrame) -> dict[str, float]:
    ranks = race_variant_ranks(frame, "probability_no_market")
    winners = ranks.loc[frame["is_winner"].eq(1)]
    counts = winners.astype(int).value_counts(normalize=True).sort_index()
    return {str(rank): float(value) for rank, value in counts.items()}


def generate_no_market_diagnosis(scored: pd.DataFrame, output_dir: str | Path) -> dict[str, Any]:
    work = scored.copy()
    if "probability_no_market" not in work.columns:
        raise RuntimeError("probability_no_market missing from scored frame")
    no_market = work.copy()
    no_market["probability"] = pd.to_numeric(no_market["probability_no_market"], errors="coerce").fillna(0.0)
    market = work.copy()
    market["probability"] = pd.to_numeric(market.get("probability_market", work["probability"]), errors="coerce").fillna(0.0)
    active = work.copy()
    active["probability"] = pd.to_numeric(active["probability"], errors="coerce").fillna(0.0)
    work["winner_rank_by_no_market"] = race_variant_ranks(work, "probability_no_market")
    work["winner_rank_by_market"] = race_variant_ranks(work, "probability_market") if "probability_market" in work.columns else work["winner_rank_by_no_market"]
    race_rows: list[dict[str, object]] = []
    failure_modes: dict[str, int] = {
        "ability_underfit": 0,
        "ability_overfit": 0,
        "pace_missing": 0,
        "suitability_missing": 0,
        "form_missing": 0,
        "track_bias_unavailable": 0,
        "race_archetype_low_sample": 0,
        "historical_trend_low_sample": 0,
        "calibration_issue": 0,
        "data_missing": 0,
        "unseen_condition": 0,
        "market_only_information": 0,
    }
    missing_patterns: dict[str, int] = {}
    for race_id, group in work.groupby("race_id", sort=False):
        ordered_no_market = group.sort_values("probability_no_market", ascending=False)
        ordered_market = group.sort_values("probability_market", ascending=False) if "probability_market" in group.columns else ordered_no_market
        winner_row = group[group["is_winner"].eq(1)].iloc[0]
        winner_rank = int(winner_row["winner_rank_by_no_market"])
        top_horse = str(ordered_no_market.iloc[0]["horse_id"])
        winner_horse = str(winner_row["horse_id"])
        no_market_top_probability = _to_float(ordered_no_market.iloc[0]["probability_no_market"])
        winner_probability = _to_float(winner_row["probability_no_market"])
        market_gap = _to_float(ordered_market.iloc[0]["probability_market"]) - no_market_top_probability if "probability_market" in ordered_market.columns else 0.0
        case_modes: list[str] = []
        if winner_rank > 1 and winner_rank <= 3:
            case_modes.append("ability_underfit")
        if top_horse != winner_horse and no_market_top_probability > 0.28:
            case_modes.append("ability_overfit")
        if "expert_pace_available" in group.columns and pd.to_numeric(group["expert_pace_available"], errors="coerce").fillna(0.0).mean() < 0.5:
            case_modes.append("pace_missing")
        if "expert_suitability_available" in group.columns and pd.to_numeric(group["expert_suitability_available"], errors="coerce").fillna(0.0).mean() < 0.5:
            case_modes.append("suitability_missing")
        if "expert_form_available" in group.columns and pd.to_numeric(group["expert_form_available"], errors="coerce").fillna(0.0).mean() < 0.5:
            case_modes.append("form_missing")
        if "expert_track_bias_available" in group.columns and pd.to_numeric(group["expert_track_bias_available"], errors="coerce").fillna(0.0).mean() < 0.5:
            case_modes.append("track_bias_unavailable")
        if "race_archetype_role_effective_sample_size" in group.columns and pd.to_numeric(group["race_archetype_role_effective_sample_size"], errors="coerce").fillna(0.0).max() < 2.0:
            case_modes.append("race_archetype_low_sample")
        if "historical_sample_size" in group.columns and pd.to_numeric(group["historical_sample_size"], errors="coerce").fillna(0.0).max() < 3.0:
            case_modes.append("historical_trend_low_sample")
        if "probability_no_market_raw" in group.columns and (pd.to_numeric(group["probability_no_market"], errors="coerce").fillna(0.0) - pd.to_numeric(group["probability_no_market_raw"], errors="coerce").fillna(0.0)).abs().max() > 0.10:
            case_modes.append("calibration_issue")
        if "race_ood_score" in group.columns and _to_float(group["race_ood_score"].iloc[0]) > 0.6:
            case_modes.append("unseen_condition")
        missing_experts = [
            name
            for name in ["ability", "pace", "suitability", "form_and_trip", "track_bias"]
            if f"expert_{name}_available" in group.columns and pd.to_numeric(group[f"expert_{name}_available"], errors="coerce").fillna(0.0).mean() < 1.0
        ]
        if missing_experts:
            case_modes.append("data_missing")
            pattern = ",".join(sorted(missing_experts))
            missing_patterns[pattern] = missing_patterns.get(pattern, 0) + 1
        market_top = str(ordered_market.iloc[0]["horse_id"])
        if market_top == winner_horse and top_horse != winner_horse and market_gap > 0.05:
            case_modes.append("market_only_information")
        for mode in set(case_modes):
            failure_modes[mode] = failure_modes.get(mode, 0) + 1
        race_rows.append(
            {
                "race_id": race_id,
                "winner_rank": winner_rank,
                "top_horse": top_horse,
                "winner_horse": winner_horse,
                "winner_probability": winner_probability,
                "top_probability": no_market_top_probability,
                "market_gap": market_gap,
                "failure_modes": ",".join(sorted(set(case_modes))),
            }
        )
    slice_rows: list[dict[str, object]] = []
    for slice_name in ["surface", "course", "going", "race_class"]:
        if slice_name not in work.columns:
            continue
        for value, group in work.groupby(slice_name, dropna=False):
            no_market_group = group.copy()
            no_market_group["probability"] = pd.to_numeric(no_market_group["probability_no_market"], errors="coerce").fillna(0.0)
            market_group = group.copy()
            market_group["probability"] = pd.to_numeric(market_group.get("probability_market", group["probability"]), errors="coerce").fillna(0.0)
            no_market_loss = winner_log_loss_mean(no_market_group)
            market_loss = winner_log_loss_mean(market_group)
            if no_market_loss - market_loss > 0.03:
                slice_rows.append(
                    {
                        "slice_name": slice_name,
                        "slice_value": "missing" if pd.isna(value) else str(value),
                        "no_market_log_loss": no_market_loss,
                        "market_log_loss": market_loss,
                        "gap": no_market_loss - market_loss,
                    }
                )
    summary: dict[str, Any] = {
        "no_market_log_loss": winner_log_loss_mean(no_market),
        "market_log_loss": winner_log_loss_mean(market),
        "active_log_loss": winner_log_loss_mean(active),
        "no_market_vs_market_gap": winner_log_loss_mean(no_market) - winner_log_loss_mean(market),
        "no_market_winner_rank_distribution": _winner_rank_distribution(work),
        "no_market_top1_miss_cases": [str(row["race_id"]) for row in race_rows if _to_float(row["winner_rank"]) > 1.0][:10],
        "no_market_overconfident_cases": [str(row["race_id"]) for row in race_rows if _to_float(row["winner_rank"]) > 1.0 and _to_float(row["top_probability"]) > 0.28][:10],
        "no_market_underconfident_cases": [str(row["race_id"]) for row in race_rows if _to_float(row["winner_probability"]) < 0.08][:10],
        "no_market_slice_weakness": sorted(slice_rows, key=lambda row: _to_float(row["gap"]), reverse=True)[:12],
        "no_market_expert_failure_modes": failure_modes,
        "no_market_missing_feature_patterns": [
            {"pattern": pattern, "count": count}
            for pattern, count in sorted(missing_patterns.items(), key=lambda item: item[1], reverse=True)
        ],
    }
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    json_path = output_root / "no_market_diagnosis.json"
    md_path = output_root / "no_market_diagnosis.md"
    html_path = output_root / "no_market_diagnosis.html"
    csv_path = output_root / "no_market_diagnosis.csv"
    pd.DataFrame(
        [
            {
                "no_market_log_loss": summary["no_market_log_loss"],
                "market_log_loss": summary["market_log_loss"],
                "active_log_loss": summary["active_log_loss"],
                "no_market_vs_market_gap": summary["no_market_vs_market_gap"],
                "no_market_top1_miss_cases": ",".join(summary["no_market_top1_miss_cases"]),
                "no_market_overconfident_cases": ",".join(summary["no_market_overconfident_cases"]),
                "no_market_underconfident_cases": ",".join(summary["no_market_underconfident_cases"]),
                "no_market_expert_failure_modes": json.dumps(summary["no_market_expert_failure_modes"], ensure_ascii=False),
            }
        ]
    ).to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    weak_slice_lines = [
        f"- {row['slice_name']}={row['slice_value']}: gap={float(row['gap']):.6f}"
        for row in summary["no_market_slice_weakness"]
    ] or ["- none"]
    md_lines = [
        "# No-market Diagnosis",
        "",
        f"- no_market_log_loss: {summary['no_market_log_loss']:.6f}",
        f"- market_log_loss: {summary['market_log_loss']:.6f}",
        f"- active_log_loss: {summary['active_log_loss']:.6f}",
        f"- no_market_vs_market_gap: {summary['no_market_vs_market_gap']:.6f}",
        "",
        "## Failure Modes",
        *[f"- {name}: {count}" for name, count in failure_modes.items()],
        "",
        "## Weak Slices",
        *weak_slice_lines,
    ]
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    html_path.write_text(
        "<!doctype html><html><body><h1>No-market Diagnosis</h1>"
        f"<pre>{json.dumps(summary, indent=2, ensure_ascii=False, default=str)}</pre>"
        "</body></html>",
        encoding="utf-8",
    )
    return summary
