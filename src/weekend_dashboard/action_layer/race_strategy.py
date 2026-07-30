from __future__ import annotations

import pandas as pd

from . import ACTION_LAYER_VERSION, ACTION_THRESHOLD_VERSION
from .explanations import race_reasons


def _q(series: pd.Series, quantile: float, default: float) -> float:
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return default
    return float(values.quantile(quantile))


def race_strategy(action_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    gap_axis_threshold = max(0.10, _q(action_df["_top_score_gap"], 0.75, 0.12)) if "_top_score_gap" in action_df.columns else 0.12
    gap_chaos_threshold = max(0.04, _q(action_df["_top_score_gap"], 0.25, 0.05)) if "_top_score_gap" in action_df.columns else 0.05
    for race_id, sub in action_df.groupby("race_id", sort=False):
        sub = sub.copy()
        field_size = int(sub["horse_id"].nunique())
        core_count = int(sub["horse_action_label"].eq("core").sum())
        partner_count = int(sub["horse_action_label"].eq("partner").sum())
        thin_count = int(sub["horse_action_label"].eq("thin_pick").sum())
        value_count = int(sub["horse_action_label"].eq("value_watch").sum())
        risk_count = int(sub["horse_action_label"].eq("risk_watch").sum())
        cut_count = int(sub["horse_action_label"].eq("cut").sum())
        top = sub.sort_values("market_adjusted_rank_in_race").head(5)
        race_confidence = float(top["action_confidence"].max()) if not top.empty else 0.0
        race_risk = float(top["action_risk_level"].mean()) if not top.empty else 0.0
        race_value = float(sub["action_value_level"].nlargest(min(5, len(sub))).mean()) if len(sub) else 0.0
        top_gap = float(sub["_top_score_gap"].iloc[0]) if "_top_score_gap" in sub.columns and len(sub) else 0.0
        market_missing_rate = float(sub["_race_market_missing_rate"].iloc[0]) if "_race_market_missing_rate" in sub.columns and len(sub) else 1.0
        pure_adj_gap = (pd.to_numeric(sub["pure_rank_in_race"], errors="coerce") - pd.to_numeric(sub["market_adjusted_rank_in_race"], errors="coerce")).abs()
        crowding = 1.0 - min(1.0, top_gap / max(gap_axis_threshold, 0.001))
        race_chaos = float(min(1.0, race_risk * 0.32 + crowding * 0.34 + (risk_count / max(field_size, 1)) * 0.18 + (pure_adj_gap.mean() / max(field_size, 1)) * 0.16))

        trace = ""
        reject = ""
        if core_count == 0 and value_count == 0 and (race_risk >= 0.55 or (market_missing_rate >= 0.95 and partner_count + value_count + thin_count <= 2)):
            action_type = "no_bet"
            trace = "race_reclassified: core_absent_to_no_bet"
        elif core_count in {1, 2} and race_confidence >= 0.62 and risk_count <= 1 and top_gap >= gap_axis_threshold and race_risk <= 0.42 and race_chaos <= 0.48 and market_missing_rate <= 0.50:
            action_type = "axis_candidate_race"
            trace = f"axis_assigned: top_gap={top_gap:.3f} threshold={gap_axis_threshold:.3f}"
        elif race_chaos >= 0.62 or (core_count == 0 and top_gap <= gap_chaos_threshold and partner_count + thin_count >= 4):
            action_type = "chaos_race"
            trace = "race_reclassified: high_chaos_to_chaos_race"
        elif value_count >= 2 and race_value >= 0.45 and race_risk < 0.58:
            action_type = "value_gap_race"
            trace = "value_gap_assigned: multiple_value_candidates"
        elif core_count == 0 and (partner_count + value_count + thin_count) >= 4:
            action_type = "thin_wide_race"
            trace = "race_reclassified: core_absent_to_thin_wide"
        elif core_count >= 1 and race_chaos < 0.42 and race_value < 0.45 and market_missing_rate <= 0.50:
            action_type = "stable_favorite_race"
            trace = "stable_favorite_assigned: model_market_aligned"
        else:
            action_type = "watch_only"
            if core_count in {1, 2} and market_missing_rate > 0.50:
                trace = "race_reclassified: asof_unknown_to_watch_only"
                reject = "axis_rejected: market_asof_unknown_too_high"
            elif core_count == 0:
                trace = "race_reclassified: core_absent_to_watch_only"
                reject = "axis_rejected: core_absent"
            elif top_gap < gap_axis_threshold:
                trace = "race_reclassified: top_gap_too_small_to_watch_only"
                reject = "axis_rejected: top_gap_too_small"
            else:
                trace = "race_reclassified: moderate_signal_to_watch_only"

        row = {
            "race_id": race_id,
            "race_date": sub["race_date"].iloc[0] if "race_date" in sub.columns else "",
            "race_name": sub["race_name"].iloc[0] if "race_name" in sub.columns else "",
            "field_size": field_size,
            "race_action_type": action_type,
            "race_confidence": race_confidence,
            "race_chaos_level": race_chaos,
            "race_value_level": race_value,
            "race_risk_level": race_risk,
            "top_score_gap": top_gap,
            "market_missing_rate": market_missing_rate,
            "core_candidate_count": core_count,
            "partner_candidate_count": partner_count,
            "thin_pick_count": thin_count,
            "value_candidate_count": value_count,
            "risk_candidate_count": risk_count,
            "cut_candidate_count": cut_count,
            "race_rule_trace": trace,
            "race_reject_reason": reject,
            "action_layer_version": ACTION_LAYER_VERSION,
            "race_threshold_version": ACTION_THRESHOLD_VERSION,
        }
        reasons = race_reasons(pd.Series(row))
        row["race_strategy_reason_1"] = reasons[0]
        row["race_strategy_reason_2"] = reasons[1]
        row["race_strategy_reason_3"] = reasons[2]
        rows.append(row)
    return pd.DataFrame(rows)
