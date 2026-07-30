from __future__ import annotations

import pandas as pd


def horse_reasons(row: pd.Series) -> list[str]:
    reasons: list[str] = []
    if row.get("pure_rank_in_race", 99) <= 2:
        reasons.append("pure_rankが上位")
    if row.get("probability_block_score", 0) >= 0.58:
        reasons.append("probability_block_scoreが高い")
    if row.get("market_gap_score", 0) >= 0.45:
        reasons.append("モデル評価と市場評価にズレがある")
    if row.get("risk_score", 0) >= 0.55:
        reasons.append("risk_scoreが高い")
    if row.get("distance_risk_score", 0) >= 0.45:
        reasons.append("distance_risk_scoreが高い")
    if str(row.get("distance_cut_flag", "")).lower() in {"true", "1", "yes"}:
        reasons.append("distance_cut_flagあり")
    if row.get("_core_score", 0) >= 0.60:
        reasons.append("core_scoreが高い")
    if row.get("_value_score", 0) >= 0.52:
        reasons.append("value_scoreが高い")
    if not reasons:
        reasons.append("second-stageでは中立寄り")
    return (reasons + ["", "", ""])[:3]


def race_reasons(row: pd.Series) -> list[str]:
    reasons = []
    if row.get("core_candidate_count", 0) in {1, 2} and row.get("race_confidence", 0) >= 0.62:
        reasons.append("core候補が絞れている")
    if row.get("race_value_level", 0) >= 0.55:
        reasons.append("market gap候補が複数いる")
    if row.get("race_chaos_level", 0) >= 0.62:
        reasons.append("混戦・リスク要素が強い")
    if row.get("race_risk_level", 0) >= 0.60:
        reasons.append("レース全体のriskが高い")
    if row.get("core_candidate_count", 0) == 0:
        reasons.append("明確なcore候補がいない")
    if not reasons:
        reasons.append("first-pass構造は中程度に安定")
    return (reasons + ["", "", ""])[:3]
