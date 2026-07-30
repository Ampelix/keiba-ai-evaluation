from __future__ import annotations

import pandas as pd

from . import ACTION_LAYER_VERSION, ACTION_THRESHOLD_VERSION
from .explanations import horse_reasons
from .scoring import add_action_scores, bool_flag, numeric


def _q(series: pd.Series, quantile: float, default: float) -> float:
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return default
    return float(values.quantile(quantile))


def classify_horses(df: pd.DataFrame) -> pd.DataFrame:
    out = add_action_scores(df)
    pure_rank = numeric(out, "pure_rank_in_race", 99)
    adj_rank = numeric(out, "market_adjusted_rank_in_race", 99)
    probability = numeric(out, "probability_block_score", 0.0)
    market_gap = numeric(out, "market_gap_score", 0.0)
    market_adjusted = numeric(out, "market_adjusted_score", 0.0)
    risk = numeric(out, "risk_score", 0.0)
    distance_risk = numeric(out, "distance_risk_score", 0.0)
    cut_flag = bool_flag(out, "distance_cut_flag")
    model_vs_market = out["_model_vs_market_gap"]
    market_missing = out["_market_data_missing"].astype(bool)

    gap_core_threshold = max(0.06, _q(out["_top_score_gap"], 0.50, 0.08))
    gap_strong_threshold = max(0.10, _q(out["_top_score_gap"], 0.75, 0.12))
    probability_core_threshold = max(0.50, _q(probability, 0.60, 0.50))
    risk_low_threshold = min(0.36, max(0.24, _q(risk, 0.60, 0.36)))
    risk_watch_abs_threshold = max(0.45, _q(risk, 0.80, 0.55))
    risk_relative_threshold = max(0.80, _q(out["_risk_race_percentile"], 0.80, 0.80))
    value_gap_threshold = max(0.42, _q(market_gap, 0.85, 0.42))

    labels = []
    traces = []
    reject_reasons = []
    core_failure_labels = {
        "rank_top": "rank_not_top",
        "probability_high": "probability_too_low",
        "risk_low": "risk_score_too_high",
        "adjusted_rank_ok": "adjusted_rank_too_low",
        "top_gap_ok": "top_gap_too_small",
        "distance_ok": "distance_cut_flag",
    }
    for idx in out.index:
        has_top_support = pure_rank.loc[idx] <= 5 or adj_rank.loc[idx] <= 5
        core_conditions = {
            "rank_top": pure_rank.loc[idx] <= 2,
            "probability_high": probability.loc[idx] >= probability_core_threshold,
            "risk_low": risk.loc[idx] <= risk_low_threshold,
            "adjusted_rank_ok": adj_rank.loc[idx] <= 3,
            "top_gap_ok": pure_rank.loc[idx] == 1 and out.loc[idx, "_top_score_gap"] >= gap_core_threshold,
            "distance_ok": not cut_flag.loc[idx],
        }
        risk_watch_conditions = (
            has_top_support
            and (risk.loc[idx] >= risk_watch_abs_threshold or out.loc[idx, "_risk_race_percentile"] >= risk_relative_threshold or distance_risk.loc[idx] >= 0.35 or cut_flag.loc[idx])
            and (risk.loc[idx] > risk.median() or distance_risk.loc[idx] > 0 or cut_flag.loc[idx])
        )
        value_conditions = (
            not market_missing.loc[idx]
            and market_gap.loc[idx] >= value_gap_threshold
            and model_vs_market.loc[idx] > 0
            and probability.loc[idx] >= 0.30
            and risk.loc[idx] < max(0.58, risk_watch_abs_threshold)
        )

        if risk_watch_conditions:
            label = "risk_watch"
            trace = "risk_watch_assigned: race_relative_or_absolute_risk_high"
            reject = ""
        elif all(core_conditions.values()) and out.loc[idx, "_core_score"] >= 0.62:
            label = "core"
            trace = f"core_assigned: top_gap={out.loc[idx, '_top_score_gap']:.3f} threshold={gap_core_threshold:.3f}"
            reject = ""
        elif (pure_rank.loc[idx] <= 5 or adj_rank.loc[idx] <= 5) and risk.loc[idx] <= 0.50 and probability.loc[idx] >= 0.38:
            label = "partner"
            if pure_rank.loc[idx] == 1:
                failed = [core_failure_labels[name] for name, ok in core_conditions.items() if not ok]
                trace = "core_rejected: " + ",".join(failed[:3])
                reject = trace
            else:
                trace = "partner_assigned: upper_rank_with_acceptable_risk"
                reject = ""
        elif value_conditions:
            label = "value_watch"
            trace = "value_watch_assigned: market_rank_gap_detected"
            reject = ""
        elif (market_gap.loc[idx] >= 0.30 or market_adjusted.loc[idx] >= 0.36) and risk.loc[idx] < 0.70:
            label = "thin_pick"
            if market_missing.loc[idx] and market_gap.loc[idx] >= value_gap_threshold:
                trace = "value_rejected: market_data_missing"
                reject = trace
            else:
                trace = "thin_pick_assigned: partial_value_or_adjusted_score"
                reject = ""
        else:
            label = "cut"
            if market_missing.loc[idx] and market_gap.loc[idx] >= value_gap_threshold:
                trace = "value_rejected: market_data_missing"
                reject = trace
            elif not has_top_support:
                trace = "cut_assigned: low_rank_support"
                reject = ""
            else:
                trace = "cut_assigned: weak_action_support"
                reject = ""
        labels.append(label)
        traces.append(trace)
        reject_reasons.append(reject)
    out["horse_action_label"] = labels
    out["action_rule_trace"] = traces
    out["action_reject_reason"] = reject_reasons

    out["is_core_candidate"] = out["horse_action_label"].eq("core")
    out["is_partner_candidate"] = out["horse_action_label"].eq("partner")
    out["is_value_candidate"] = out["horse_action_label"].eq("value_watch")
    out["is_risk_candidate"] = out["horse_action_label"].eq("risk_watch")
    out["is_cut_candidate"] = out["horse_action_label"].eq("cut")
    out["action_confidence"] = out[["_core_score", "_value_score", "_action_base_score"]].max(axis=1).clip(0, 1)
    out["action_risk_level"] = out["_risk_action_score"].clip(0, 1)
    out["action_value_level"] = out["_value_score"].clip(0, 1)
    reasons = out.apply(horse_reasons, axis=1)
    out["action_reason_1"] = reasons.map(lambda r: r[0])
    out["action_reason_2"] = reasons.map(lambda r: r[1])
    out["action_reason_3"] = reasons.map(lambda r: r[2])
    out["action_layer_version"] = ACTION_LAYER_VERSION
    out["action_threshold_version"] = ACTION_THRESHOLD_VERSION
    return out
