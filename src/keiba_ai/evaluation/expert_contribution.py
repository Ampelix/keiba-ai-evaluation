from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from keiba_ai.ensemble.integrator import Integrator
from keiba_ai.evaluation.common import family_feature_map, softmax_by_race, write_structured_outputs
from keiba_ai.evaluation.metrics import (
    racewise_brier,
    top1_accuracy,
    top3_recall,
    winner_log_loss_mean,
)


def _safe_corr(left: pd.Series, right: pd.Series) -> float:
    if left.nunique(dropna=True) <= 1 or right.nunique(dropna=True) <= 1:
        return 0.0
    value = left.corr(right)
    return 0.0 if value is None or pd.isna(value) else float(value)


def _to_float(value: object) -> float | None:
    numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    return None if pd.isna(numeric) else float(numeric)


def _probability_frame(frame: pd.DataFrame, score_column: str) -> pd.DataFrame:
    work = frame.copy()
    work["probability"] = softmax_by_race(work, score_column)
    return work


def _distance_band(series: pd.Series) -> pd.Series:
    return pd.cut(
        pd.to_numeric(series, errors="coerce"),
        bins=[0, 1400, 1800, 2200, 10000],
        labels=["sprint", "mile", "intermediate", "stayer"],
        include_lowest=True,
    ).astype("string")


def _field_size_band(series: pd.Series) -> pd.Series:
    return pd.cut(
        pd.to_numeric(series, errors="coerce"),
        bins=[0, 8, 12, 18, 99],
        labels=["small", "medium", "large", "max"],
        include_lowest=True,
    ).astype("string")


def _market_entropy_by_race(frame: pd.DataFrame, probability_column: str) -> pd.Series:
    def _entropy(series: pd.Series) -> float:
        values = pd.to_numeric(series, errors="coerce").fillna(0.0).clip(lower=1e-8)
        return float(-(values * np.log(values)).sum())

    if probability_column not in frame.columns:
        return pd.Series(0.0, index=frame.index, dtype=float)
    entropy = frame.groupby("race_id", sort=False)[probability_column].apply(_entropy)
    return pd.to_numeric(frame["race_id"].map(entropy), errors="coerce").fillna(0.0)


def _market_entropy_band(frame: pd.DataFrame, probability_column: str) -> pd.Series:
    return pd.cut(
        _market_entropy_by_race(frame, probability_column),
        bins=[-1, 1.2, 1.6, 2.0, 99],
        labels=["low", "mid", "high", "very_high"],
        include_lowest=True,
    ).astype("string")


def _favorite_strength_band(frame: pd.DataFrame, probability_column: str) -> pd.Series:
    if probability_column not in frame.columns:
        return pd.Series("unknown", index=frame.index, dtype="string")
    favorite = frame["race_id"].map(
        frame.groupby("race_id", sort=False)[probability_column].max()
    )
    return pd.cut(
        pd.to_numeric(favorite, errors="coerce").fillna(0.0),
        bins=[0, 0.2, 0.35, 0.5, 1.0],
        labels=["weak", "moderate", "strong", "dominant"],
        include_lowest=True,
    ).astype("string")


def _pace_pressure_band(frame: pd.DataFrame) -> pd.Series:
    source = (
        pd.to_numeric(frame.get("pace_pressure_index"), errors="coerce").fillna(0.0)
        if "pace_pressure_index" in frame.columns
        else pd.Series(0.0, index=frame.index, dtype=float)
    )
    return pd.cut(
        source,
        bins=[-1, 0.25, 0.45, 0.65, 1.0],
        labels=["low", "medium", "high", "extreme"],
        include_lowest=True,
    ).astype("string")


def _family_slice_frame(frame: pd.DataFrame) -> pd.DataFrame:
    race_level = frame.drop_duplicates("race_id").copy()
    race_level["surface"] = race_level.get("surface", pd.Series("unknown", index=race_level.index)).astype("string").fillna("unknown")
    race_level["course"] = race_level.get("course", pd.Series("unknown", index=race_level.index)).astype("string").fillna("unknown")
    race_level["going"] = race_level.get("going", pd.Series("unknown", index=race_level.index)).astype("string").fillna("unknown")
    race_level["distance_band"] = _distance_band(race_level.get("distance_m", pd.Series(np.nan, index=race_level.index))).fillna("unknown")
    race_level["field_size_band"] = _field_size_band(race_level.get("field_size", pd.Series(np.nan, index=race_level.index))).fillna("unknown")
    race_level["market_entropy_band"] = _market_entropy_band(frame, "probability").groupby(frame["race_id"]).first().reindex(race_level["race_id"]).reset_index(drop=True).fillna("unknown")
    race_level["favorite_strength_band"] = _favorite_strength_band(frame, "probability").groupby(frame["race_id"]).first().reindex(race_level["race_id"]).reset_index(drop=True).fillna("unknown")
    race_level["pace_pressure_band"] = _pace_pressure_band(frame).groupby(frame["race_id"]).first().reindex(race_level["race_id"]).reset_index(drop=True).fillna("unknown")
    return race_level[
        [
            "race_id",
            "surface",
            "course",
            "going",
            "distance_band",
            "field_size_band",
            "market_entropy_band",
            "favorite_strength_band",
            "pace_pressure_band",
        ]
    ].copy()


def _slice_signal(frame: pd.DataFrame, score_column: str) -> tuple[list[str], list[str]]:
    if "surface" not in frame.columns:
        return [], []
    rows: list[tuple[str, float]] = []
    for value, group in frame.groupby("surface", dropna=False):
        if len(group["race_id"].unique()) < 2:
            continue
        metric = winner_log_loss_mean(_probability_frame(group, score_column))
        rows.append((f"surface={value}", metric))
    if not rows:
        return [], []
    ordered = sorted(rows, key=lambda item: item[1])
    useful = [label for label, _ in ordered[:2]]
    harmful = [label for label, _ in ordered[-2:]]
    return useful, harmful


def _family_slice_adjustments(frame: pd.DataFrame, score_column: str) -> dict[str, float]:
    if score_column not in frame.columns:
        return {}
    standalone = _probability_frame(frame[["race_id", "horse_id", "is_winner", score_column]].copy(), score_column)
    overall = winner_log_loss_mean(standalone)
    slice_frame = _family_slice_frame(frame)
    merged = standalone.merge(slice_frame, on="race_id", how="left")
    slice_columns = [
        "surface",
        "course",
        "going",
        "distance_band",
        "field_size_band",
        "market_entropy_band",
        "favorite_strength_band",
        "pace_pressure_band",
    ]
    adjustments: dict[str, float] = {}
    for column in slice_columns:
        for slice_value, group in merged.groupby(column, dropna=False):
            if len(group["race_id"].unique()) < 3:
                continue
            label = str(slice_value) if slice_value is not None else "unknown"
            if not label or label == "nan":
                continue
            metric = winner_log_loss_mean(group)
            delta = overall - metric
            factor = float(np.clip(1.0 + delta * 0.30, 0.70, 1.30))
            if abs(factor - 1.0) < 0.03:
                continue
            adjustments[f"{column}={label}"] = factor
    return dict(sorted(adjustments.items(), key=lambda item: abs(item[1] - 1.0), reverse=True)[:8])


def _family_slice_prior_payload(rows: list[dict[str, object]]) -> dict[str, object]:
    priors: dict[str, dict[str, object]] = {}
    for row in rows:
        expert_name = str(row.get("expert_name", "")).strip()
        if not expert_name:
            continue
        top1 = _to_float(row.get("standalone_top1")) or 0.0
        top3 = _to_float(row.get("standalone_top3")) or 0.0
        corr = _to_float(row.get("correlation_with_final")) or 0.0
        avg_weight = _to_float(row.get("average_feature_weight")) or 0.0
        missing_rate = _to_float(row.get("missing_rate")) or 0.0
        base_score = max(0.05, 0.45 * top1 + 0.25 * top3 + 0.20 * max(0.0, corr) + 0.10 * max(0.0, avg_weight) - 0.20 * missing_rate)
        raw_slice_adjustments = row.get("slice_adjustments")
        slice_adjustments = raw_slice_adjustments if isinstance(raw_slice_adjustments, dict) else {}
        normalized_slice_adjustments: dict[str, float] = {}
        for key, value in slice_adjustments.items():
            numeric_value = _to_float(value)
            if numeric_value is None:
                continue
            normalized_slice_adjustments[str(key)] = float(numeric_value)
        priors[expert_name] = {
            "base_score": float(base_score),
            "useful_slices": [token for token in str(row.get("useful_slices") or "").split(",") if token],
            "harmful_slices": [token for token in str(row.get("harmful_slices") or "").split(",") if token],
            "slice_adjustments": normalized_slice_adjustments,
            "source_metrics": {
                "standalone_top1": top1,
                "standalone_top3": top3,
                "correlation_with_final": corr,
                "average_feature_weight": avg_weight,
                "missing_rate": missing_rate,
            },
        }
    total = sum(_to_float(payload.get("base_score")) or 0.0 for payload in priors.values())
    for payload in priors.values():
        base_score = _to_float(payload.get("base_score")) or 0.0
        payload["normalized_prior"] = 0.0 if total <= 0 else float(base_score / total)
    return {
        "version": 1,
        "source": "expert_contribution.csv",
        "families": priors,
    }


def _write_family_slice_prior(rows: list[dict[str, object]], output_dir: str | Path) -> None:
    root = Path(output_dir)
    payload = _family_slice_prior_payload(rows)
    (root / "family_slice_prior.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    raw_families = payload.get("families", {})
    families = raw_families if isinstance(raw_families, dict) else {}
    export_rows = [
        {
            "expert_name": expert_name,
            "base_score": values["base_score"],
            "normalized_prior": values["normalized_prior"],
            "useful_slices": ",".join(values["useful_slices"]),
            "harmful_slices": ",".join(values["harmful_slices"]),
            "slice_adjustments": json.dumps(values["slice_adjustments"], ensure_ascii=False, sort_keys=True),
        }
        for expert_name, values in sorted(families.items())
        if isinstance(values, dict)
    ]
    pd.DataFrame(export_rows).to_csv(root / "family_slice_prior.csv", index=False)


def generate_expert_contribution(
    scored: pd.DataFrame,
    output_dir: str | Path,
    integrator: Integrator,
    ablation_rows: list[dict[str, object]],
) -> list[dict[str, object]]:
    work = scored.copy()
    mapping = family_feature_map(list(work.columns))
    market_coefficients = {
        name: float(value)
        for name, value in zip(integrator.feature_names_with_market, integrator.market_model.coefficients, strict=True)
    } if integrator.market_model is not None else {}
    no_market_coefficients = {
        name: float(value)
        for name, value in zip(integrator.feature_names_no_market, integrator.no_market_model.coefficients, strict=True)
    } if integrator.no_market_model is not None else {}
    ablation_by_name = {str(row["ablation_name"]): row for row in ablation_rows}
    rows: list[dict[str, object]] = []
    for expert_name, features in mapping.items():
        primary = next((feature for feature in features if feature.startswith("expert_")), features[0] if features else None)
        if primary is None or primary not in work.columns:
            continue
        standalone = _probability_frame(work[["race_id", "horse_id", "is_winner", primary]].copy(), primary)
        standalone_log_loss = winner_log_loss_mean(standalone)
        standalone_brier = racewise_brier(standalone)
        standalone_top1 = top1_accuracy(standalone)
        standalone_top3 = top3_recall(standalone)
        correlation_with_final = _safe_corr(
            pd.to_numeric(work[primary], errors="coerce").fillna(0.0),
            pd.to_numeric(work["probability"], errors="coerce").fillna(0.0),
        )
        final_error = (pd.to_numeric(work["probability"], errors="coerce").fillna(0.0) - pd.to_numeric(work["is_winner"], errors="coerce").fillna(0.0)).abs()
        expert_error = (pd.to_numeric(standalone["probability"], errors="coerce").fillna(0.0) - pd.to_numeric(work["is_winner"], errors="coerce").fillna(0.0)).abs()
        error_correlation = _safe_corr(expert_error, final_error)
        weights = [
            abs(market_coefficients.get(feature, 0.0)) + abs(no_market_coefficients.get(feature, 0.0))
            for feature in features
        ]
        average_feature_weight = float(np.mean(weights)) if weights else 0.0
        ablation = ablation_by_name.get(expert_name)
        availability_column = f"expert_{expert_name}_available" if f"expert_{expert_name}_available" in work.columns else None
        missing_rate = 1.0 - float(pd.to_numeric(work[availability_column], errors="coerce").fillna(0.0).mean()) if availability_column else 0.0
        ood_column = f"expert_{expert_name}_ood" if f"expert_{expert_name}_ood" in work.columns else None
        ood_sensitivity = _safe_corr(pd.to_numeric(work[ood_column], errors="coerce").fillna(0.0), final_error) if ood_column else 0.0
        useful_slices, harmful_slices = _slice_signal(work, primary)
        slice_adjustments = _family_slice_adjustments(work, primary)
        delta_log_loss = None if ablation is None else _to_float(ablation.get("delta_vs_full_log_loss"))
        delta_brier = None if ablation is None else _to_float(ablation.get("delta_vs_full_brier"))
        recommendation = "improve"
        if delta_log_loss is not None and delta_log_loss > 0.01:
            recommendation = "keep"
        elif delta_log_loss is not None and delta_log_loss < -0.01:
            recommendation = "remove_candidate"
        elif missing_rate > 0.25 or ood_sensitivity > 0.15:
            recommendation = "improve"
        elif average_feature_weight < 0.01:
            recommendation = "weaken"
        rows.append(
            {
                "expert_name": expert_name,
                "standalone_log_loss": standalone_log_loss,
                "standalone_brier": standalone_brier,
                "standalone_top1": standalone_top1,
                "standalone_top3": standalone_top3,
                "correlation_with_final": correlation_with_final,
                "error_correlation_with_final": error_correlation,
                "average_feature_weight": average_feature_weight,
                "ablation_delta_log_loss": delta_log_loss,
                "ablation_delta_brier": delta_brier,
                "useful_slices": ",".join(useful_slices),
                "harmful_slices": ",".join(harmful_slices),
                "slice_adjustments": slice_adjustments,
                "missing_rate": missing_rate,
                "ood_sensitivity": ood_sensitivity,
                "recommendation": recommendation,
            }
        )
    write_structured_outputs(rows, output_dir, "expert_contribution", "Expert Contribution", summary_lines=["standalone metrics, ablation deltas, coefficients, and slice diagnostics"])
    _write_family_slice_prior(rows, output_dir)
    return rows
