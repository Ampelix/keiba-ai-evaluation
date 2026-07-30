from __future__ import annotations

from math import prod

import numpy as np
import pandas as pd


def _points(df: pd.DataFrame) -> int:
    counts = df.groupby("race_id")["horse_id"].nunique()
    return int(prod(counts.tolist())) if len(counts) else 0


def add_blend_scores(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in [
        "pred_logit_horse_win",
        "pred_rf_horse_win",
        "pred_lgbm_horse_win",
        "pred_rf_conditional_rescue",
        "pred_hgb_day_rescue",
        "pred_rf_capped_profit_pos",
        "pred_lgbm_capped_profit_pos",
        "pred_rf_marginal_profit",
        "pred_hgb_marginal_profit",
        "pred_lgbm_capped_profit_reg",
    ]:
        if col not in out.columns:
            out[col] = 0.0
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)
    out["scenario_score"] = out["candidate_source_count"].fillna(0).astype(float)
    out["expert_gate_score"] = (
        out.get("source_rescue_6to10_candidates", False).astype(float)
        + out.get("source_chaos_candidates", False).astype(float)
        + out.get("source_slow_front_candidates", False).astype(float)
        + out.get("source_high_pace_closer_candidates", False).astype(float)
    )
    out["value_score_win"] = 0.65 * out["pred_rf_horse_win"] + 0.20 * out["pred_logit_horse_win"] + 0.15 * out["pred_lgbm_horse_win"]
    out["value_score_rescue"] = (
        0.35 * out["pred_rf_conditional_rescue"]
        + 0.30 * out["pred_hgb_day_rescue"]
        + 0.10 * out["pred_rf_capped_profit_pos"]
        + 0.10 * out["pred_lgbm_capped_profit_pos"]
        + 0.10 * out["scenario_score"]
        + 0.05 * out["expert_gate_score"]
    )
    out["value_score_profit"] = (
        0.30 * out["pred_lgbm_capped_profit_pos"]
        + 0.000001 * out["pred_rf_marginal_profit"].clip(lower=-100_000, upper=500_000)
        + 0.000001 * out["pred_hgb_marginal_profit"].clip(lower=-100_000, upper=500_000)
        + 0.000001 * out["pred_lgbm_capped_profit_reg"].clip(lower=-100_000, upper=500_000)
        + 0.20 * out["scenario_score"]
        + 0.10 * out["expert_gate_score"]
        - 0.0005 * out["marginal_cost_points"].fillna(0)
    )
    out["value_score_blend"] = (
        0.20 * out["value_score_win"]
        + 0.45 * out["value_score_rescue"]
        + 0.35 * out["value_score_profit"]
    )
    return out


def optimize_day(
    day: pd.DataFrame,
    *,
    policy: str,
    score_col: str,
    max_points: int | None,
    threshold: float,
    rank_band_thresholds: dict[str, float] | None = None,
    candidate_type_thresholds: dict[str, float] | None = None,
) -> pd.DataFrame:
    base = day[day["in_base_heads"].astype(bool)].copy()
    selected = base.copy()
    selected["policy"] = policy
    selected["candidate_source"] = "base_power_candidates"
    selected["scenario"] = "base_power"
    selected["expert"] = "base_power_expert"
    if max_points is None:
        return selected
    used = set(zip(selected["race_id"].astype(str), selected["horse_id"].astype(str)))
    cand = day[~day.apply(lambda r: (str(r["race_id"]), str(r["horse_id"])) in used, axis=1)].copy()
    cand[score_col] = pd.to_numeric(cand[score_col], errors="coerce").fillna(0.0)
    cand["_threshold"] = threshold
    if rank_band_thresholds:
        cand["_threshold"] = cand.apply(lambda r: max(r["_threshold"], rank_band_thresholds.get(str(r["rank_band"]), r["_threshold"])), axis=1)
    if candidate_type_thresholds:
        cand["_threshold"] = cand.apply(
            lambda r: max(r["_threshold"], candidate_type_thresholds.get(str(r["candidate_type"]), r["_threshold"])),
            axis=1,
        )
    cand = cand[cand[score_col].gt(cand["_threshold"])].copy()
    cand["_eff"] = cand[score_col] / cand["marginal_cost_points"].replace(0, np.nan).fillna(1.0)
    for _, row in cand.sort_values(["_eff", score_col], ascending=[False, False]).iterrows():
        add = day[(day["race_id"].astype(str).eq(str(row["race_id"]))) & (day["horse_id"].astype(str).eq(str(row["horse_id"])))].copy()
        trial = pd.concat([selected, add], ignore_index=True)
        if _points(trial) <= max_points:
            add["policy"] = policy
            add["candidate_source"] = str(add["candidate_source_flags"].iloc[0])
            add["scenario"] = str(add["candidate_type"].iloc[0])
            add["expert"] = "value_model"
            selected = pd.concat([selected, add], ignore_index=True)
    return selected


def build_policy_selections(
    predictions: pd.DataFrame,
    *,
    score_col: str,
    budget: int | None,
    threshold: float,
    policy: str,
    threshold_mode: str = "global",
) -> pd.DataFrame:
    rows = []
    rank_thresholds = None
    type_thresholds = None
    if threshold_mode == "rank_band":
        rank_thresholds = {"rank6_10": threshold * 0.85, "outside10": threshold * 1.2}
    if threshold_mode == "candidate_type":
        type_thresholds = {"rescue": threshold * 0.8, "chaos": threshold * 0.9, "rank_leak": threshold}
    for _, day in predictions.groupby("date", sort=True):
        rows.append(
            optimize_day(
                day,
                policy=policy,
                score_col=score_col,
                max_points=budget,
                threshold=threshold,
                rank_band_thresholds=rank_thresholds,
                candidate_type_thresholds=type_thresholds,
            )
        )
    out = pd.concat(rows, ignore_index=True)
    out["day_id"] = out["date"].astype(str)
    return out[["policy", "day_id", "race_id", "horse_id", "candidate_source", "scenario", "expert"]]
