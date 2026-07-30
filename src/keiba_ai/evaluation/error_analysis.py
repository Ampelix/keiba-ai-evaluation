from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

from keiba_ai.evaluation.common import (
    expert_primary_columns,
    race_variant_ranks,
    write_structured_outputs,
)
from keiba_ai.evaluation.metrics import racewise_brier


def generate_error_analysis(scored: pd.DataFrame, output_dir: str | Path) -> list[dict[str, object]]:
    work = scored.copy()
    work["winner_rank_by_model"] = race_variant_ranks(work, "probability")
    work["winner_rank_by_no_market"] = race_variant_ranks(work, "probability_no_market") if "probability_no_market" in work.columns else work["winner_rank_by_model"]
    work["winner_rank_by_market"] = race_variant_ranks(work, "probability_market") if "probability_market" in work.columns else work["winner_rank_by_model"]
    expert_columns = expert_primary_columns(work)
    rows: list[dict[str, object]] = []
    for race_id, group in work.groupby("race_id", sort=False):
        ordered = group.sort_values("probability", ascending=False)
        predicted_top = str(ordered.iloc[0]["horse_id"])
        actual_winner_row = group[group["is_winner"].eq(1)].iloc[0]
        actual_winner = str(actual_winner_row["horse_id"])
        winner_probability = float(pd.to_numeric(pd.Series([actual_winner_row["probability"]]), errors="coerce").fillna(0.0).iloc[0])
        winner_rank = int(actual_winner_row["winner_rank_by_model"])
        no_market_rank = int(actual_winner_row["winner_rank_by_no_market"])
        market_rank = int(actual_winner_row["winner_rank_by_market"])
        top1_hit = int(predicted_top == actual_winner)
        top3_hit = int(winner_rank <= 3)
        log_loss = float(-pd.Series([max(winner_probability, 1e-8)]).map(__import__("math").log).iloc[0])
        brier = racewise_brier(group[["race_id", "probability", "is_winner"]].copy())
        upset_risk = float(pd.to_numeric(group.get("upset_risk", pd.Series([0.0])), errors="coerce").fillna(0.0).iloc[0])
        market_disagreement = float((pd.to_numeric(group.get("probability", 0.0), errors="coerce").fillna(0.0) - pd.to_numeric(group.get("probability_no_market", 0.0), errors="coerce").fillna(0.0)).abs().mean())
        scenario_uncertainty = float(pd.to_numeric(group.get("scenario_top_choice_instability", pd.Series([0.0])), errors="coerce").fillna(0.0).iloc[0])
        ood_score = float(pd.to_numeric(group.get("race_ood_score", pd.Series([0.0])), errors="coerce").fillna(0.0).iloc[0])
        failed_experts: list[str] = []
        for column in expert_columns:
            race_ranks = race_variant_ranks(group.assign(probability_proxy=pd.to_numeric(group[column], errors="coerce").fillna(0.0)), "probability_proxy")
            winner_proxy_rank = int(race_ranks.loc[actual_winner_row.name])
            if winner_proxy_rank > max(3, len(group) // 2):
                failed_experts.append(column.replace("expert_", ""))
        failure_modes: list[str] = []
        if winner_rank > 1 and winner_rank <= 3:
            failure_modes.append("top_choice_lost_but_top3_hit")
        if winner_probability < 0.08:
            failure_modes.append("winner_low_probability")
        market_top = str(group.sort_values("probability_market", ascending=False).iloc[0]["horse_id"]) if "probability_market" in group.columns else predicted_top
        if market_top != actual_winner:
            failure_modes.append("market_favorite_failed")
        top_probability = float(pd.to_numeric(pd.Series([ordered.iloc[0]["probability"]]), errors="coerce").fillna(0.0).iloc[0])
        no_market_top_probability = float(pd.to_numeric(group["probability_no_market"], errors="coerce").fillna(0.0).max()) if "probability_no_market" in group.columns else 0.0
        if predicted_top != actual_winner and no_market_top_probability > 0.28:
            failure_modes.append("no_market_overconfident")
        if predicted_top != actual_winner and top_probability > 0.28:
            failure_modes.append("market_overconfident")
        if scenario_uncertainty > 0.20:
            failure_modes.append("scenario_miss")
        if ood_score > 0.6:
            failure_modes.append("high_ood")
        if "race_archetype_role_effective_sample_size" in group.columns and pd.to_numeric(group["race_archetype_role_effective_sample_size"], errors="coerce").fillna(0.0).max() < 2.0:
            failure_modes.append("low_similarity_sample")
        if "probability_market_raw" in group.columns and abs(float(ordered.iloc[0]["probability"]) - float(ordered.iloc[0]["probability_market_raw"])) > 0.10:
            failure_modes.append("calibration_overboost")
        for family, column in [("pace_wrong", "expert_pace"), ("suitability_wrong", "expert_suitability"), ("ability_wrong", "expert_ability"), ("historical_trend_misleading", "historical_current_factor_match_score")]:
            if column in group.columns:
                winner_value = float(pd.to_numeric(pd.Series([actual_winner_row.get(column)]), errors="coerce").fillna(0.0).iloc[0])
                if winner_value < pd.to_numeric(group[column], errors="coerce").fillna(0.0).median():
                    failure_modes.append(family)
        rows.append(
            {
                "race_id": race_id,
                "actual_winner": actual_winner,
                "predicted_top": predicted_top,
                "predicted_probability_of_winner": winner_probability,
                "winner_rank_by_model": winner_rank,
                "winner_rank_by_no_market": no_market_rank,
                "winner_rank_by_market": market_rank,
                "log_loss": log_loss,
                "brier": brier,
                "top1_hit": top1_hit,
                "top3_hit": top3_hit,
                "upset_risk": upset_risk,
                "market_disagreement": market_disagreement,
                "scenario_uncertainty": scenario_uncertainty,
                "ood_score": ood_score,
                "main_failed_experts": ",".join(sorted(set(failed_experts))[:5]),
                "suspected_failure_modes": ",".join(sorted(set(failure_modes))),
            }
        )
    output_root = Path(output_dir)
    write_structured_outputs(rows, output_root, "error_cases", "Error Analysis", summary_lines=["race-level failure modes derived from OOF backtest predictions"])
    shutil.copyfile(output_root / "error_cases.md", output_root / "error_analysis.md")
    shutil.copyfile(output_root / "error_cases.html", output_root / "error_analysis.html")
    return rows
