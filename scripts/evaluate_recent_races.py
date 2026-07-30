#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import html
import os
import sys
from dataclasses import asdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.race_diagnosis_ai import (
    add_market_metrics,
    build_training_matrix,
    classify_race,
    diagnose_race_frame,
    race_level_metrics,
    select_feature_columns,
    simulate_finish_distribution,
    train_ranker,
)
from src.race_simulator.debate import evaluate_race_debate_frame
from src.race_simulator.strength_fallback import fill_strength_fallback


CENTRAL_VENUE_CODES = tuple(f"{i:02d}" for i in range(1, 11))
DEFAULT_PSQL_URL = ""
DEFAULT_SIMULATIONS = 3000


def _claim_strength(result: object) -> float:
    return float(getattr(result, "final_claim_strength", result))


def _safe_int(value: object) -> int | None:
    try:
        if value is None or pd.isna(value):
            return None
        return int(value)
    except Exception:
        return None


def ndcg_at_k(frame: pd.DataFrame, score_col: str, actual_col: str = "actual_finish_position", k: int = 3) -> float:
    rows = frame[[c for c in ["race_id", score_col, actual_col] if c in frame.columns]].copy()
    if rows.empty or score_col not in rows.columns or actual_col not in rows.columns:
        return float("nan")
    rows[score_col] = pd.to_numeric(rows[score_col], errors="coerce")
    rows[actual_col] = pd.to_numeric(rows[actual_col], errors="coerce")
    rows = rows[rows[actual_col].notna() & rows[actual_col].gt(0)].copy()
    if rows.empty:
        return float("nan")
    values: list[float] = []
    for _, sub in rows.groupby("race_id", sort=False):
        if len(sub) < 2:
            continue
        sub = sub.copy()
        sub["relevance"] = (len(sub) + 1 - sub[actual_col]).clip(lower=0)
        ranked = sub.sort_values(score_col, ascending=False)
        ideal = sub.sort_values(actual_col, ascending=True)

        def dcg(block: pd.DataFrame) -> float:
            gains = (2 ** block["relevance"].clip(lower=0).astype(float) - 1.0).to_numpy()
            discounts = np.log2(np.arange(len(block), dtype=float) + 2.0)
            return float((gains / discounts).sum())

        pred_dcg = dcg(ranked.head(k))
        ideal_dcg = dcg(ideal.head(k))
        if ideal_dcg > 0:
            values.append(pred_dcg / ideal_dcg)
    return float(np.mean(values)) if values else float("nan")


def brier_score(frame: pd.DataFrame, prob_col: str, actual_col: str = "actual_finish_position") -> float:
    if prob_col not in frame.columns or actual_col not in frame.columns:
        return float("nan")
    sub = frame[[prob_col, actual_col]].copy()
    sub[prob_col] = pd.to_numeric(sub[prob_col], errors="coerce")
    sub[actual_col] = pd.to_numeric(sub[actual_col], errors="coerce")
    sub = sub[sub[actual_col].notna() & sub[actual_col].gt(0)].copy()
    if sub.empty:
        return float("nan")
    y = sub[actual_col].eq(1).astype(float)
    p = sub[prob_col].fillna(0.0).clip(0.0, 1.0)
    return float(np.mean((p - y) ** 2))


def calibration_curve(frame: pd.DataFrame, prob_col: str, actual_col: str = "actual_finish_position", bins: int = 10) -> pd.DataFrame:
    if prob_col not in frame.columns or actual_col not in frame.columns:
        return pd.DataFrame(columns=["bin", "count", "mean_pred", "mean_obs"])
    sub = frame[[prob_col, actual_col]].copy()
    sub[prob_col] = pd.to_numeric(sub[prob_col], errors="coerce")
    sub[actual_col] = pd.to_numeric(sub[actual_col], errors="coerce")
    sub = sub[sub[actual_col].notna() & sub[actual_col].gt(0)].copy()
    if sub.empty:
        return pd.DataFrame(columns=["bin", "count", "mean_pred", "mean_obs"])
    sub["bin"] = pd.cut(sub[prob_col].fillna(0.0).clip(0.0, 1.0), bins=bins, include_lowest=True)
    out = (
        sub.assign(obs=sub[actual_col].eq(1).astype(float))
        .groupby("bin", observed=True)
        .agg(count=("obs", "size"), mean_pred=(prob_col, "mean"), mean_obs=("obs", "mean"))
        .reset_index()
    )
    out["bin"] = out["bin"].astype(str)
    return out


def parse_date(value: str) -> date:
    return date.fromisoformat(value)


def load_race_frame(engine, end_date: date) -> pd.DataFrame:
    venue_sql = ", ".join(f"'{code}'" for code in CENTRAL_VENUE_CODES)
    sql = text(
        f"""
        select *
        from v_entries
        where race_date <= :end_date
          and substring(race_id from 5 for 2) in ({venue_sql})
        """
    )
    df = pd.read_sql(sql, engine, params={"end_date": end_date})
    if df.empty:
        raise RuntimeError("対象期間のレースデータが見つかりませんでした。")

    df["race_id"] = df["race_id"].astype(str)
    df["horse_id"] = df["horse_id"].astype(str)
    df["race_date"] = pd.to_datetime(df["race_date"], errors="coerce")
    if "finish_num" in df.columns:
        df["finish_num"] = pd.to_numeric(df["finish_num"], errors="coerce")
        df.loc[df["finish_num"].le(0), "finish_num"] = pd.NA
    if "actual_finish_position" in df.columns:
        df["actual_finish_position"] = pd.to_numeric(df["actual_finish_position"], errors="coerce")
        df.loc[df["actual_finish_position"].le(0), "actual_finish_position"] = pd.NA
    return df


def load_strength_frame(engine, race_ids: list[str]) -> pd.DataFrame:
    if not race_ids:
        return pd.DataFrame()
    placeholders = ", ".join(f":race_{i}" for i in range(len(race_ids)))
    params = {f"race_{i}": str(race_id) for i, race_id in enumerate(race_ids)}
    sql = text(
        f"""
        select
            target_race_id as race_id,
            horse_id,
            horse_name,
            strength_score,
            strength_deviation,
            absolute_time_field_score,
            race_absolute_time_field_deviation,
            recent_field_adjusted_score,
            avg_past_field_level_score,
            avg_past_top5_level_score,
            avg_gap_to_winner_sec,
            avg_time_deviation,
            recent_time_deviation,
            general_rank_in_race,
            time_field_rank_in_race,
            combined_score,
            combined_rank_in_race
        from v_target_horse_combined_strength
        where target_race_id in ({placeholders})
        """
    )
    df = pd.read_sql(sql, engine, params=params)
    if not df.empty:
        df["race_id"] = df["race_id"].astype(str)
        df["horse_id"] = df["horse_id"].astype(str)
    return df


def evaluate_race_from_frame(
    df: pd.DataFrame,
    race_id: str,
    feature_cols: list[str],
    n_simulations: int,
    random_state: int,
    debate_weight: float = 0.0,
    strength_df: pd.DataFrame | None = None,
    longshot_normalization: str = "clipped_sum",
) -> tuple[dict[str, object], pd.DataFrame]:
    race_id = str(race_id)
    df = df.copy()
    df["race_date"] = pd.to_datetime(df["race_date"], errors="coerce")
    target = df[df["race_id"].eq(race_id)].copy()
    if target.empty:
        raise ValueError(f"race_id not found: {race_id}")
    target["race_date"] = pd.to_datetime(target["race_date"], errors="coerce")
    if "finish_num" in target.columns:
        target["finish_num"] = pd.to_numeric(target["finish_num"], errors="coerce")
        target.loc[target["finish_num"].le(0), "finish_num"] = pd.NA
    if "actual_finish_position" in target.columns:
        target["actual_finish_position"] = pd.to_numeric(target["actual_finish_position"], errors="coerce")
        target.loc[target["actual_finish_position"].le(0), "actual_finish_position"] = pd.NA

    race_date = target["race_date"].dropna().max()
    if pd.isna(race_date):
        raise ValueError(f"race_date not found for race_id={race_id}")

    train = df[df["race_date"].notna() & df["race_date"].lt(race_date)].copy()
    train["race_date"] = pd.to_datetime(train["race_date"], errors="coerce")
    train["finish_num"] = pd.to_numeric(train["finish_num"], errors="coerce")
    train = train[train["finish_num"].notna() & train["finish_num"].gt(0)].copy()
    train["field_size"] = train.groupby("race_id")["horse_id"].transform("count")
    train = train[train["field_size"].ge(2)].copy()
    train["rank_label"] = (train["field_size"] + 1 - train["finish_num"]).clip(lower=0).astype(int)
    if train["race_id"].nunique() < 2:
        raise ValueError(f"Not enough historical races before {race_id}")

    x_train, y_train, x_target, groups = build_training_matrix(train, target, feature_cols)
    model = train_ranker(x_train, y_train, groups, random_state=random_state)
    scores = model.predict(x_target)
    base_model_rank = pd.Series(scores).rank(method="first", ascending=False).astype(int).to_numpy()
    debate_input = target.copy()
    debate_input["model_score"] = scores
    debate_input["model_rank"] = base_model_rank
    debate_input["combined_score"] = scores
    debate_input["strength_score"] = scores
    debate_input["past_race_count"] = pd.to_numeric(debate_input.get("past_race_count"), errors="coerce")
    debate_input["data_quality_score"] = pd.to_numeric(debate_input.get("data_quality_score"), errors="coerce")
    debate_report = None
    if debate_weight > 0:
        debate_report, horse_debate, race_evidence = evaluate_race_debate_frame(
            debate_input,
            race_id=race_id,
            debate_weight=debate_weight,
        )
        horse_debate_lookup = horse_debate.set_index("horse_id")
        score_adjustment = horse_debate_lookup.reindex(debate_input["horse_id"].astype(str))["debate_adjustment"].fillna(0.0).to_numpy()
    else:
        horse_debate = pd.DataFrame(columns=["horse_id"])
        horse_debate_lookup = pd.DataFrame(index=target["horse_id"].astype(str))
        score_adjustment = None

    keep_cols = [
        c
        for c in [
            "race_id",
            "horse_id",
            "horse_name",
            "frame_no",
            "horse_no",
            "popularity",
            "odds",
            "actual_finish_position",
            "strength_score",
            "absolute_time_field_score",
            "combined_score",
        ]
        if c in target.columns
    ]
    if "actual_finish_position" not in keep_cols:
        target["actual_finish_position"] = pd.to_numeric(target.get("finish_num"), errors="coerce")
        keep_cols.append("actual_finish_position")
    horses = target[keep_cols].copy()

    base_simulated = simulate_finish_distribution(
        horses,
        scores,
        n_simulations=n_simulations,
        random_state=random_state,
    )
    simulated = base_simulated
    if score_adjustment is not None:
        simulated = simulate_finish_distribution(
            horses,
            scores,
            n_simulations=n_simulations,
            score_adjustment=score_adjustment,
            random_state=random_state,
        )
    simulated = add_market_metrics(simulated)
    base_simulated = add_market_metrics(base_simulated)
    simulated["actual_finish_position"] = pd.to_numeric(simulated["actual_finish_position"], errors="coerce")
    base_simulated["actual_finish_position"] = pd.to_numeric(base_simulated["actual_finish_position"], errors="coerce")
    simulated.loc[simulated["actual_finish_position"].le(0), "actual_finish_position"] = pd.NA
    base_simulated.loc[base_simulated["actual_finish_position"].le(0), "actual_finish_position"] = pd.NA
    simulated["predicted_top3"] = simulated["model_rank"].le(3)
    simulated["actual_top3"] = simulated["actual_finish_position"].le(3)
    simulated["finish_gap"] = simulated["actual_finish_position"] - simulated["model_rank"]
    metrics = race_level_metrics(simulated, longshot_normalization=longshot_normalization)
    base_metrics = race_level_metrics(base_simulated, longshot_normalization=longshot_normalization)
    diagnosis = classify_race(metrics)
    base_diagnosis = classify_race(base_metrics)

    actual = simulated[simulated["actual_finish_position"].notna()].sort_values("actual_finish_position", ascending=True).copy()
    actual_winner = actual.iloc[0] if not actual.empty else None
    pred_top = simulated.nsmallest(1, "model_rank").iloc[0]
    top3_overlap = int((simulated["predicted_top3"] & simulated["actual_top3"]).sum())
    top3_overlap_rate = float(top3_overlap / min(3, len(simulated)))
    if simulated["model_rank"].nunique() < 2 or simulated["actual_finish_position"].nunique() < 2:
        spearman = float("nan")
    else:
        spearman = float(simulated["model_rank"].corr(simulated["actual_finish_position"], method="spearman"))
    mae_rank = float((simulated["model_rank"] - simulated["actual_finish_position"]).abs().mean())
    base_top3_overlap = int((base_simulated["model_rank"].le(3) & base_simulated["actual_finish_position"].le(3)).sum())
    base_top3_overlap_rate = float(base_top3_overlap / min(3, len(base_simulated)))
    if base_simulated["model_rank"].nunique() < 2 or base_simulated["actual_finish_position"].nunique() < 2:
        base_spearman = float("nan")
    else:
        base_spearman = float(base_simulated["model_rank"].corr(base_simulated["actual_finish_position"], method="spearman"))
    base_mae_rank = float((base_simulated["model_rank"] - base_simulated["actual_finish_position"]).abs().mean())
    base_pred_top = base_simulated.nsmallest(1, "model_rank").iloc[0]

    summary = {
        "race_date": race_date.date().isoformat(),
        "race_id": race_id,
        "race_name": target["race_name"].iloc[0] if "race_name" in target.columns else "",
        "field_size": int(len(simulated)),
        "race_type": diagnosis.race_type,
        "recommendation": diagnosis.recommendation,
        "certainty": diagnosis.certainty,
        "chaos": diagnosis.chaos,
        "value": diagnosis.value,
        "skip": diagnosis.skip,
        "top1_win_dominance": metrics["top1_win_dominance"],
        "top2_win_dominance": metrics["top2_win_dominance"],
        "top3_place_dominance": metrics["top3_place_dominance"],
        "race_confidence_score": metrics["race_confidence_score"],
        "longshot_top3_sum": metrics.get("longshot_top3_sum"),
        "longshot_intrusion_rate": metrics["longshot_intrusion_rate"],
        "longshot_intrusion_norm_method": metrics.get("longshot_intrusion_norm_method"),
        "model_popularity_gap": metrics["model_popularity_gap"],
        "best_win_expected_value": metrics["best_win_expected_value"],
        "base_race_type": base_diagnosis.race_type,
        "base_recommendation": base_diagnosis.recommendation,
        "base_certainty": base_diagnosis.certainty,
        "base_chaos": base_diagnosis.chaos,
        "base_value": base_diagnosis.value,
        "base_skip": base_diagnosis.skip,
        "base_top1_win_dominance": base_metrics["top1_win_dominance"],
        "base_top2_win_dominance": base_metrics["top2_win_dominance"],
        "base_top3_place_dominance": base_metrics["top3_place_dominance"],
        "base_race_confidence_score": base_metrics["race_confidence_score"],
        "base_longshot_top3_sum": base_metrics.get("longshot_top3_sum"),
        "base_longshot_intrusion_rate": base_metrics["longshot_intrusion_rate"],
        "base_longshot_intrusion_norm_method": base_metrics.get("longshot_intrusion_norm_method"),
        "base_model_popularity_gap": base_metrics["model_popularity_gap"],
        "base_best_win_expected_value": base_metrics["best_win_expected_value"],
        "actual_winner_horse": actual_winner["horse_name"] if actual_winner is not None else "",
        "actual_winner_model_rank": _safe_int(actual_winner["model_rank"]) if actual_winner is not None else None,
        "actual_winner_rank_gap": (_safe_int(actual_winner["model_rank"]) - 1) if actual_winner is not None and _safe_int(actual_winner["model_rank"]) is not None else None,
        "model_top1_horse": pred_top["horse_name"],
        "model_top1_actual_finish": _safe_int(pred_top["actual_finish_position"]),
        "model_top1_finish_gap": (_safe_int(pred_top["actual_finish_position"]) - 1) if _safe_int(pred_top["actual_finish_position"]) is not None else None,
        "top1_hit": bool(_safe_int(pred_top["actual_finish_position"]) == 1) if _safe_int(pred_top["actual_finish_position"]) is not None else False,
        "top3_overlap_count": top3_overlap,
        "top3_overlap_rate": round(top3_overlap_rate, 3),
        "spearman_rank_corr": round(spearman, 3) if pd.notna(spearman) else None,
        "mae_rank": round(mae_rank, 3),
        "confidence_score": round(float(simulated["confidence_score"].mean()), 6) if "confidence_score" in simulated.columns else None,
        "debate_confidence_score": round(float(simulated["confidence_score"].mean()), 6) if "confidence_score" in simulated.columns else None,
        "base_confidence_score": round(float(base_simulated["confidence_score"].mean()), 6) if "confidence_score" in base_simulated.columns else None,
        "base_model_top1_horse": base_pred_top["horse_name"],
        "base_model_top1_actual_finish": _safe_int(base_pred_top["actual_finish_position"]),
        "base_top1_hit": bool(_safe_int(base_pred_top["actual_finish_position"]) == 1) if _safe_int(base_pred_top["actual_finish_position"]) is not None else False,
        "base_top3_overlap_count": base_top3_overlap,
        "base_top3_overlap_rate": round(base_top3_overlap_rate, 3),
        "base_spearman_rank_corr": round(base_spearman, 3) if pd.notna(base_spearman) else None,
        "base_mae_rank": round(base_mae_rank, 3),
        "base_brier_score": round(brier_score(base_simulated, "win_rate"), 6),
        "debate_brier_score": round(brier_score(simulated, "win_rate"), 6),
        "base_ndcg_at_3": round(ndcg_at_k(base_simulated, "model_score", k=3), 6),
        "base_ndcg_at_5": round(ndcg_at_k(base_simulated, "model_score", k=5), 6),
        "debate_ndcg_at_3": round(ndcg_at_k(simulated, "model_score", k=3), 6),
        "debate_ndcg_at_5": round(ndcg_at_k(simulated, "model_score", k=5), 6),
        "brier_score": round(brier_score(simulated, "win_rate"), 6),
        "ndcg_at_3": round(ndcg_at_k(simulated, "model_score", k=3), 6),
        "ndcg_at_5": round(ndcg_at_k(simulated, "model_score", k=5), 6),
    }
    if debate_report is not None:
        summary["debate_race_comment"] = debate_report.debate_comment
        summary["race_predictable_claim_strength"] = _claim_strength(debate_report.claim_results["race_is_predictable"])
        summary["race_chaotic_claim_strength"] = _claim_strength(debate_report.claim_results["race_is_chaotic"])
        summary["front_survival_claim_strength"] = _claim_strength(debate_report.claim_results["race_is_front_survival"])
        summary["front_collapse_claim_strength"] = _claim_strength(debate_report.claim_results["race_is_front_collapse"])
        summary["race_should_skip_claim_strength"] = _claim_strength(debate_report.claim_results["race_should_skip"])
        summary["unresolved_conflict_count"] = int(debate_report.unresolved_conflict_count)
        summary["debate_score_adjustment"] = float(debate_report.effective_score_adjustment)

    detail = simulated.sort_values("model_rank").copy()
    base_lookup = base_simulated.set_index("horse_id")
    base_ids = detail["horse_id"].astype(str)
    detail["base_win_rate"] = base_lookup.loc[base_ids, "win_rate"].to_numpy()
    detail["base_top3_rate"] = base_lookup.loc[base_ids, "top3_rate"].to_numpy()
    detail["base_top5_rate"] = base_lookup.loc[base_ids, "top5_rate"].to_numpy()
    detail["base_top10_rate"] = base_lookup.loc[base_ids, "top10_rate"].to_numpy()
    detail["base_expected_rank"] = base_lookup.loc[base_ids, "expected_rank"].to_numpy()
    detail["base_rank_std"] = base_lookup.loc[base_ids, "rank_std"].to_numpy()
    detail["base_model_score"] = base_lookup.loc[base_ids, "model_score"].to_numpy()
    detail["base_model_rank"] = base_lookup.loc[base_ids, "model_rank"].to_numpy()
    detail["base_confidence_score"] = base_lookup.loc[base_ids, "confidence_score"].to_numpy() if "confidence_score" in base_lookup.columns else np.nan
    detail["race_date"] = race_date.date().isoformat()
    detail["race_type"] = diagnosis.race_type
    detail["recommendation"] = diagnosis.recommendation
    detail["confidence_score"] = detail["confidence_score"] if "confidence_score" in detail.columns else np.nan
    detail["actual_rank_gap"] = detail["actual_finish_position"] - detail["model_rank"]
    detail["abs_actual_rank_gap"] = detail["actual_rank_gap"].abs()
    if strength_df is not None and not strength_df.empty:
        strength_sub = strength_df[strength_df["race_id"].eq(race_id)].copy()
        if not strength_sub.empty:
            strength_sub = strength_sub.drop(columns=["race_id"], errors="ignore")
            detail = detail.merge(strength_sub, on="horse_id", how="left", suffixes=("", "_strength"))
    detail = fill_strength_fallback(detail)
    if debate_report is not None:
        horse_debate_out = horse_debate.copy()
        detail = detail.merge(
            horse_debate_out[
                [
                    "horse_id",
                    "top3_claim_strength",
                    "win_claim_strength",
                    "longshot_claim_strength",
                    "overbet_claim_strength",
                    "data_insufficient_claim_strength",
                    "conclusion_label",
                    "strongest_supporting_evidence",
                    "strongest_opposing_evidence",
                    "required_scenario_for_claim",
                    "debate_comment",
                    "debate_adjustment",
                ]
            ],
            on="horse_id",
            how="left",
        )
    return summary, detail


def _format_cell(value: object) -> tuple[str, str]:
    if pd.isna(value):
        return "", ""
    if isinstance(value, bool):
        text = "True" if value else "False"
        return text, text
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if isinstance(value, float):
            text = f"{value:.4f}".rstrip("0").rstrip(".")
        else:
            text = str(value)
        return text, text
    text = str(value)
    return text, text


def render_sortable_table(df: pd.DataFrame, table_class: str) -> str:
    headers = "".join(f'<th data-col="{i}">{html.escape(str(col))}</th>' for i, col in enumerate(df.columns))
    body_rows = []
    for _, row in df.iterrows():
        cells = []
        row_class = ""
        if "actual_rank_gap" in df.columns and pd.notna(row.get("actual_rank_gap")):
            gap = float(row.get("actual_rank_gap"))
            if gap > 0:
                row_class = ' class="pos-gap"'
            elif gap < 0:
                row_class = ' class="neg-gap"'
        for value in row.tolist():
            display, raw = _format_cell(value)
            cells.append(f'<td data-value="{html.escape(raw, quote=True)}">{html.escape(display)}</td>')
        body_rows.append(f"<tr{row_class}>{''.join(cells)}</tr>")
    return f'<table class="{table_class}"><thead><tr>{headers}</tr></thead><tbody>{"".join(body_rows)}</tbody></table>'


def build_html(summary_df: pd.DataFrame, detail_df: pd.DataFrame, title: str) -> str:
    summary_html = render_sortable_table(summary_df, "summary-table")
    parts = []
    for (race_date, race_id), sub in detail_df.groupby(["race_date", "race_id"], sort=True):
        sub = sub.sort_values("model_rank")
        meta = sub.iloc[0]
        table_html = render_sortable_table(sub, "detail-table")
        parts.append(
            f"""
            <details class="race-block" open>
              <summary>{race_date} {meta.get('race_name', '')} / {race_id} / {meta.get('race_type', '')} / {meta.get('recommendation', '')}</summary>
              <div class="scroll-wrap">
                {table_html}
              </div>
            </details>
            """
        )
    detail_html = "\n".join(parts)
    return f"""<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 24px; color: #111; background: #fff; }}
h1 {{ font-size: 24px; margin: 0 0 12px; }}
h2 {{ font-size: 18px; margin: 28px 0 10px; }}
p.meta {{ color: #444; margin: 0 0 10px; line-height: 1.5; }}
table {{ border-collapse: collapse; font-size: 13px; width: 100%; }}
th, td {{ border: 1px solid #cfcfcf; padding: 6px 8px; white-space: nowrap; }}
th {{ background: #f3f4f6; position: sticky; top: 0; z-index: 1; cursor: pointer; user-select: none; }}
tr:nth-child(even) {{ background: #fafafa; }}
.scroll-wrap {{ overflow-x: auto; border: 1px solid #e5e7eb; border-radius: 6px; background: #fff; }}
.summary-table {{ margin-bottom: 12px; }}
details.race-block {{ margin: 0 0 14px; }}
details.race-block > summary {{ cursor: pointer; font-weight: 600; padding: 8px 0; }}
.neg-gap {{ background: #fff5f5; }}
.pos-gap {{ background: #f0fdf4; }}
</style>
</head>
<body>
<h1>{title}</h1>
<p class="meta">昨日・今日の中央競馬について、モデル順位と実着順の差を比較したレポートです。</p>
<h2>レース別サマリ</h2>
<div class="scroll-wrap">
{summary_html}
</div>
<h2>レース別明細</h2>
{detail_html}
<script>
(function() {{
  function parseValue(v) {{
    if (v === null || v === undefined) return "";
    var s = String(v).trim();
    if (s === "") return "";
    var n = Number(s);
    return Number.isFinite(n) ? n : s.toLowerCase();
  }}
  function compare(a, b) {{
    var na = typeof a === "number";
    var nb = typeof b === "number";
    if (na && nb) return a - b;
    return String(a).localeCompare(String(b), "ja");
  }}
  document.querySelectorAll("table").forEach(function(table) {{
    var headerCells = table.querySelectorAll("thead th");
    headerCells.forEach(function(th, idx) {{
      th.addEventListener("click", function() {{
        var tbody = table.querySelector("tbody");
        if (!tbody) return;
        var rows = Array.from(tbody.querySelectorAll("tr"));
        var currentKey = th.getAttribute("data-sort-key") || "";
        var asc = th.getAttribute("data-sort-dir") !== "asc" || currentKey !== String(idx);
        headerCells.forEach(function(other) {{
          other.removeAttribute("data-sort-key");
          other.removeAttribute("data-sort-dir");
          var text = other.textContent.replace(/[▲▼]\\s*$/, "");
          other.textContent = text;
        }});
        th.setAttribute("data-sort-key", String(idx));
        th.setAttribute("data-sort-dir", asc ? "asc" : "desc");
        th.textContent = th.textContent.replace(/[▲▼]\\s*$/, "") + (asc ? " ▲" : " ▼");
        rows.sort(function(r1, r2) {{
          var c1 = r1.children[idx];
          var c2 = r2.children[idx];
          var v1 = parseValue(c1 ? c1.getAttribute("data-value") : "");
          var v2 = parseValue(c2 ? c2.getAttribute("data-value") : "");
          var cmp = compare(v1, v2);
          return asc ? cmp : -cmp;
        }});
        rows.forEach(function(row) {{ tbody.appendChild(row); }});
      }});
    }});
  }});
}})();
</script>
</body>
</html>
"""


def parse_args() -> argparse.Namespace:
    today = date.today()
    ap = argparse.ArgumentParser(description="Evaluate recent central races with the race diagnosis AI.")
    ap.add_argument("--psql-url", default=os.getenv("PSQL_URL", DEFAULT_PSQL_URL))
    ap.add_argument("--start-date", type=parse_date, default=today - timedelta(days=1))
    ap.add_argument("--end-date", type=parse_date, default=today)
    ap.add_argument("--simulations", type=int, default=DEFAULT_SIMULATIONS)
    ap.add_argument("--random-state", type=int, default=42)
    ap.add_argument("--debate-weight", type=float, default=0.0)
    ap.add_argument(
        "--longshot-normalization",
        choices=["current_sum", "clipped_sum"],
        default="clipped_sum",
        help="Normalize the longshot intrusion input used by race_level_metrics.",
    )
    ap.add_argument("--output-dir", default="reports")
    ap.add_argument("--title", default="最近の中央競馬 レース診断AI検証")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    if args.end_date < args.start_date:
        raise SystemExit("--end-date must be >= --start-date")

    engine = create_engine(args.psql_url)
    df = load_race_frame(engine, args.end_date)
    target_df = df[df["race_date"].between(pd.Timestamp(args.start_date), pd.Timestamp(args.end_date))].copy()
    if target_df.empty:
        raise RuntimeError("指定期間の対象レースが見つかりませんでした。")

    feature_cols = select_feature_columns(df, None)
    summaries: list[dict[str, object]] = []
    details: list[pd.DataFrame] = []
    race_ids = day_group_ids = None

    race_ids = target_df["race_id"].drop_duplicates().astype(str).tolist()
    strength_df = load_strength_frame(engine, race_ids)

    for race_date, day_group in target_df.groupby(target_df["race_date"].dt.date, sort=True):
        print(f"[DAY] {race_date} races={day_group['race_id'].nunique()}")
        for race_id in day_group["race_id"].drop_duplicates().tolist():
            summary, detail = evaluate_race_from_frame(
                df=df,
                race_id=race_id,
                feature_cols=feature_cols,
                n_simulations=args.simulations,
                random_state=args.random_state,
                debate_weight=args.debate_weight,
                strength_df=strength_df,
                longshot_normalization=args.longshot_normalization,
            )
            summaries.append(summary)
            details.append(detail)
        print(
            f"  {race_id} {summary['race_name']} "
            f"type={summary['race_type']} rec={summary['recommendation']} "
            f"actual_winner_model_rank={summary['actual_winner_model_rank']} "
            f"model_top1_actual_finish={summary['model_top1_actual_finish']} "
            f"top1_hit={summary['top1_hit']}"
        )

    summary_df = pd.DataFrame(summaries).sort_values(["race_date", "race_id"]).reset_index(drop=True)
    detail_df = pd.concat(details, ignore_index=True)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"recent_race_diagnosis_{args.start_date.isoformat()}_{args.end_date.isoformat()}"
    summary_csv = out_dir / f"{stem}_summary.csv"
    detail_csv = out_dir / f"{stem}_detail.csv"
    metrics_csv = out_dir / f"{stem}_metrics.csv"
    calibration_csv = out_dir / f"{stem}_calibration.csv"
    race_type_csv = out_dir / f"{stem}_race_type_metrics.csv"
    html_out = out_dir / f"{stem}.html"

    summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")
    detail_df.to_csv(detail_csv, index=False, encoding="utf-8-sig")
    metric_rows = []
    for label, prefix in [("base", "base_"), ("debate", "")]:
        metric_rows.append(
            {
                "model": label,
                "race_count": int(len(summary_df)),
                "top1_hit_rate": float(summary_df[f"{prefix}top1_hit"].mean()),
                "mean_mae_rank": float(summary_df[f"{prefix}mae_rank"].mean()),
                "mean_top3_overlap_rate": float(summary_df[f"{prefix}top3_overlap_rate"].mean()),
                "mean_spearman_rank_corr": float(summary_df[f"{prefix}spearman_rank_corr"].mean()),
                "mean_brier_score": float(summary_df[f"{prefix}brier_score"].mean()),
                "mean_ndcg_at_3": float(summary_df[f"{prefix}ndcg_at_3"].mean()),
                "mean_ndcg_at_5": float(summary_df[f"{prefix}ndcg_at_5"].mean()),
                "mean_confidence_score": float(summary_df[f"{prefix}confidence_score"].mean()) if f"{prefix}confidence_score" in summary_df.columns else float("nan"),
                "mean_race_confidence_score": float(summary_df[f"{prefix}race_confidence_score"].mean()) if f"{prefix}race_confidence_score" in summary_df.columns else float("nan"),
            }
        )
    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(metrics_csv, index=False, encoding="utf-8-sig")

    race_type_rows = []
    for model, prefix in [("base", "base_"), ("debate", "")]:
        for race_type, sub in summary_df.groupby(f"{prefix}race_type" if f"{prefix}race_type" in summary_df.columns else "race_type", dropna=False):
            race_type_rows.append(
                {
                    "model": model,
                    "race_type": race_type,
                    "race_count": int(len(sub)),
                    "top1_hit_rate": float(sub[f"{prefix}top1_hit"].mean()),
                    "mean_mae_rank": float(sub[f"{prefix}mae_rank"].mean()),
                    "mean_brier_score": float(sub[f"{prefix}brier_score"].mean()),
                    "mean_ndcg_at_3": float(sub[f"{prefix}ndcg_at_3"].mean()),
                    "mean_ndcg_at_5": float(sub[f"{prefix}ndcg_at_5"].mean()),
                    "mean_confidence_score": float(sub[f"{prefix}confidence_score"].mean()) if f"{prefix}confidence_score" in sub.columns else float("nan"),
                    "mean_race_confidence_score": float(sub[f"{prefix}race_confidence_score"].mean()) if f"{prefix}race_confidence_score" in sub.columns else float("nan"),
                    "mean_skip": float(sub[f"{prefix}skip"].mean()),
                }
            )
    race_type_df = pd.DataFrame(race_type_rows).sort_values(["model", "race_type"]).reset_index(drop=True)
    race_type_df.to_csv(race_type_csv, index=False, encoding="utf-8-sig")

    calib_rows = []
    for model, prob_col in [("base", "base_win_rate"), ("debate", "win_rate")]:
        calib = calibration_curve(detail_df, prob_col)
        if not calib.empty:
            calib.insert(0, "model", model)
            calib_rows.append(calib)
    calibration_df = pd.concat(calib_rows, ignore_index=True) if calib_rows else pd.DataFrame()
    if not calibration_df.empty:
        calibration_df.to_csv(calibration_csv, index=False, encoding="utf-8-sig")
    html_out.write_text(build_html(summary_df, detail_df, args.title), encoding="utf-8")

    top1_hit_rate = float(summary_df["top1_hit"].mean())
    mean_mae = float(summary_df["mae_rank"].mean())
    base_top1_hit_rate = float(summary_df["base_top1_hit"].mean())
    base_mean_mae = float(summary_df["base_mae_rank"].mean())
    print(f"summary_csv: {summary_csv}")
    print(f"detail_csv: {detail_csv}")
    print(f"metrics_csv: {metrics_csv}")
    print(f"calibration_csv: {calibration_csv}")
    print(f"race_type_csv: {race_type_csv}")
    print(f"html: {html_out}")
    print(f"debate_top1_hit_rate={top1_hit_rate:.3f} debate_mean_mae_rank={mean_mae:.3f}")
    print(f"base_top1_hit_rate={base_top1_hit_rate:.3f} base_mean_mae_rank={base_mean_mae:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
