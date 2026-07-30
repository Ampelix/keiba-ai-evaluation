from __future__ import annotations

import json
import math
import multiprocessing
from collections.abc import Callable
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from keiba_ai.ensemble.integrator import Integrator
from keiba_ai.evaluation.calibration import expected_calibration_error
from keiba_ai.evaluation.calibration_diagnosis import generate_calibration_diagnosis
from keiba_ai.evaluation.common import family_feature_map, softmax_by_race, variant_columns
from keiba_ai.evaluation.error_analysis import generate_error_analysis
from keiba_ai.evaluation.expert_contribution import generate_expert_contribution
from keiba_ai.evaluation.feature_coverage import generate_no_market_feature_coverage
from keiba_ai.evaluation.improvement_advisor import generate_improvement_recommendations
from keiba_ai.evaluation.market_only_gap import generate_market_only_gap_report
from keiba_ai.evaluation.metrics import (
    race_probability_sum_error,
    racewise_brier,
    top1_accuracy,
    top3_recall,
    winner_log_loss_mean,
)
from keiba_ai.evaluation.no_market_diagnosis import generate_no_market_diagnosis
from keiba_ai.evaluation.ranking import generate_ranking_metrics
from keiba_ai.evaluation.scenario_evaluation import (
    derive_scenario_conditional_probabilities,
    generate_scenario_evaluation,
)
from keiba_ai.evaluation.strict_audits import (
    generate_active_market_identity_audit,
    generate_expert_ablation_strict,
    generate_expert_feature_distribution,
    generate_expert_implementation_audit,
    generate_no_market_asof_leakage_audit,
    generate_revised_evaluation_report,
    generate_scenario_dummy_audit,
    normalize_stage_timing_history,
)
from keiba_ai.schemas.feature import FeatureManifestEntry

_ABLATION_WORKER_SCORED: pd.DataFrame | None = None
_ABLATION_WORKER_MANIFEST: list[FeatureManifestEntry] | None = None
_ABLATION_WORKER_FULL: dict[str, float] | None = None


def write_backtest_report(summary: dict[str, float], output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Backtest Summary", ""]
    for key, value in summary.items():
        lines.append(f"- {key}: {value:.6f}")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _load_json_rows(path: Path) -> list[dict[str, object]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise RuntimeError(f"expected list payload in {path}")
    return [dict(item) for item in payload]


def _load_json_dict(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"expected object payload in {path}")
    return dict(payload)


def _write_ablation_rows(root: Path, rows: list[dict[str, object]], stem: str) -> None:
    pd.DataFrame(rows).to_csv(root / f"{stem}.csv", index=False)
    (root / f"{stem}.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")


def _ablation_worker_input_path(root: Path) -> Path:
    return root / "ablation_worker_input.parquet"


def _ablation_family_order() -> list[str]:
    return [
        "ability",
        "form_and_trip",
        "suitability",
        "pace",
        "race_archetype",
        "historical_trend",
        "track_bias",
        "market",
        "uncertainty",
        "calibration",
        "simulation",
    ]


def _ablation_family_matches(family: str, feature_name: str) -> bool:
    return feature_name in family_feature_map([feature_name]).get(family, [])


def _sort_ablation_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    order = {name: idx for idx, name in enumerate(_ablation_family_order())}
    return sorted(rows, key=lambda row: order.get(str(row.get("ablation_name")), 999))


def _run_family_ablation_task(
    scored: pd.DataFrame,
    feature_manifest: list[FeatureManifestEntry],
    family: str,
    full: dict[str, float],
) -> dict[str, object]:
    removed = [item.feature_name for item in feature_manifest if _ablation_family_matches(family, item.feature_name)]
    reduced_manifest = [item for item in feature_manifest if not _ablation_family_matches(family, item.feature_name)]
    if not removed:
        return {
            "ablation_name": family,
            "removed_features": "",
            "removed_feature_count": 0,
            "n_races": int(scored["race_id"].nunique()),
            **full,
            "delta_vs_full_log_loss": 0.0,
            "delta_vs_full_brier": 0.0,
            "warning_if_unstable": "no_removed_features",
            "status": "fail",
        }
    if not reduced_manifest:
        return {
            "ablation_name": family,
            "removed_features": ",".join(sorted(removed)),
            "removed_feature_count": len(removed),
            "n_races": int(scored["race_id"].nunique()),
            **full,
            "delta_vs_full_log_loss": 0.0,
            "delta_vs_full_brier": 0.0,
            "warning_if_unstable": "no_manifest_features",
            "status": "fail",
        }
    training_frame = scored.reset_index(drop=True).copy()
    ablated = Integrator().fit(training_frame, reduced_manifest).predict_frame(training_frame)
    ablated["probability_active"] = pd.to_numeric(
        ablated.get("probability_market_integrated", ablated.get("probability_market", ablated.get("probability_no_market", 0.0))),
        errors="coerce",
    ).fillna(0.0)
    ablated["probability"] = ablated["probability_active"]
    metrics = _metric_row(ablated)
    return {
        "ablation_name": family,
        "removed_features": ",".join(sorted(removed)),
        "removed_feature_count": len(removed),
        "n_races": int(scored["race_id"].nunique()),
        **metrics,
        "delta_vs_full_log_loss": metrics["log_loss_mean"] - full["log_loss_mean"],
        "delta_vs_full_brier": metrics["brier"] - full["brier"],
        "warning_if_unstable": "changed" if abs(metrics["log_loss_mean"] - full["log_loss_mean"]) > 0.1 else "",
        "status": "passed",
    }


def _init_ablation_worker(
    scored_path: str,
    feature_manifest: list[FeatureManifestEntry],
    full: dict[str, float],
) -> None:
    global _ABLATION_WORKER_SCORED, _ABLATION_WORKER_MANIFEST, _ABLATION_WORKER_FULL
    _ABLATION_WORKER_SCORED = pd.read_parquet(scored_path)
    _ABLATION_WORKER_MANIFEST = feature_manifest
    _ABLATION_WORKER_FULL = full


def _run_family_ablation_task_from_worker_state(family: str) -> dict[str, object]:
    if _ABLATION_WORKER_SCORED is None or _ABLATION_WORKER_MANIFEST is None or _ABLATION_WORKER_FULL is None:
        raise RuntimeError("ablation worker state is not initialized")
    return _run_family_ablation_task(
        _ABLATION_WORKER_SCORED,
        _ABLATION_WORKER_MANIFEST,
        family,
        _ABLATION_WORKER_FULL,
    )


def _entropy(values: pd.Series) -> float:
    probs = pd.to_numeric(values, errors="coerce").fillna(0.0)
    probs = probs[probs > 0]
    if probs.empty:
        return 0.0
    return float(-(probs * probs.map(math.log)).sum())


def _per_race_series(
    frame: pd.DataFrame,
    value_column: str,
    reducer: Callable[[pd.Series], float],
    *,
    default: float = 0.0,
) -> pd.Series:
    if value_column not in frame.columns:
        return pd.Series(default, index=frame.index, dtype=float)
    if frame.empty:
        return pd.Series(dtype=float, index=frame.index)
    grouped = frame.groupby("race_id", sort=False)[value_column].apply(reducer)
    mapped = frame["race_id"].map(grouped)
    return pd.to_numeric(mapped, errors="coerce").fillna(default)


def _per_race_max(frame: pd.DataFrame, value_column: str) -> pd.Series:
    return _per_race_series(
        frame,
        value_column,
        lambda series: float(pd.to_numeric(series, errors="coerce").fillna(0.0).max()),
    )


def _normalize_probability_by_race(frame: pd.DataFrame, probability_column: str) -> pd.Series:
    work = pd.to_numeric(frame[probability_column], errors="coerce").fillna(0.0)
    totals = frame.assign(_probability=work).groupby("race_id", sort=False)["_probability"].sum()
    normalized = work / frame["race_id"].map(totals).fillna(0.0).clip(lower=1e-8)
    return pd.to_numeric(normalized, errors="coerce").fillna(0.0)


def _with_race_bands(scored: pd.DataFrame) -> pd.DataFrame:
    work = scored.reset_index(drop=True).copy()
    if "distance_m" in work.columns:
        work["distance_band"] = pd.cut(
            pd.to_numeric(work["distance_m"], errors="coerce"),
            bins=[0, 1400, 1800, 2200, 4000],
            labels=["short", "mile", "intermediate", "long"],
            include_lowest=True,
        ).astype("string")
    if "field_size" in work.columns:
        work["field_size_band"] = pd.cut(
            pd.to_numeric(work["field_size"], errors="coerce"),
            bins=[0, 10, 14, 18],
            labels=["small", "medium", "large"],
            include_lowest=True,
        ).astype("string")
    ood_columns = [column for column in work.columns if column.endswith("_ood")]
    if ood_columns:
        race_ood = work.groupby("race_id", sort=False)[ood_columns].max().max(axis=1)
        work["race_ood_score"] = pd.to_numeric(work["race_id"].map(race_ood), errors="coerce").fillna(0.0)
    else:
        work["race_ood_score"] = 0.0
    if "probability_pure_market" in work.columns:
        market_entropy = _per_race_series(work, "probability_pure_market", _entropy)
        favorite_strength = _per_race_max(work, "probability_pure_market")
    elif "probability_market_raw" in work.columns:
        market_entropy = _per_race_series(work, "probability_market_raw", _entropy)
        favorite_strength = _per_race_max(work, "probability_market_raw")
    else:
        market_entropy = _per_race_series(work, "probability", _entropy)
        favorite_strength = _per_race_max(work, "probability")
    work["market_entropy"] = market_entropy
    work["favorite_strength"] = favorite_strength
    scenario_prob_cols = sorted(column for column in work.columns if column.startswith("scenario_prob__"))
    if scenario_prob_cols:
        race_uncertainty: dict[object, float] = {}
        race_upset: dict[object, float] = {}
        derived_conditionals = {
            scenario_name: derive_scenario_conditional_probabilities(work, scenario_name)
            for scenario_name in [column.replace("scenario_prob__", "") for column in scenario_prob_cols]
        }
        for race_id, group in work.groupby("race_id", sort=False):
            probability_weights = {
                column.replace("scenario_prob__", ""): float(pd.to_numeric(group[column], errors="coerce").fillna(0.0).iloc[0])
                for column in scenario_prob_cols
            }
            conditional_frame = pd.DataFrame(
                {
                    scenario_name: pd.to_numeric(series.loc[group.index], errors="coerce").fillna(0.0).to_numpy(dtype=float)
                    for scenario_name, series in derived_conditionals.items()
                }
            )
            if conditional_frame.empty:
                race_uncertainty[race_id] = 0.0
                race_upset[race_id] = float(1.0 - favorite_strength.loc[group.index].max())
                continue
            scenario_matrix = conditional_frame.to_numpy(dtype=float)
            horsewise_range = float(np.mean(np.ptp(scenario_matrix, axis=1))) if len(scenario_matrix) else 0.0
            weighted_top = 0.0
            for scenario_name in conditional_frame.columns:
                weighted_top += probability_weights.get(scenario_name, 0.0) * float(conditional_frame[scenario_name].max())
            race_uncertainty[race_id] = max(0.0, min(1.0, horsewise_range))
            race_upset[race_id] = max(0.0, min(1.0, (1.0 - float(favorite_strength.loc[group.index].max())) * 0.7 + (1.0 - weighted_top) * 0.3))
        work["scenario_uncertainty"] = pd.to_numeric(work["race_id"].map(race_uncertainty), errors="coerce").fillna(0.0)
        work["upset_risk"] = pd.to_numeric(work["race_id"].map(race_upset), errors="coerce").fillna(0.0)
    else:
        uncertainty_cols = [column for column in work.columns if column.endswith("_uncertainty")]
        if uncertainty_cols:
            race_uncertainty = (
                work.groupby("race_id", sort=False)[uncertainty_cols]
                .mean()
                .mean(axis=1)
            )
            work["scenario_uncertainty"] = pd.to_numeric(work["race_id"].map(race_uncertainty), errors="coerce").fillna(0.0)
        else:
            work["scenario_uncertainty"] = 0.0
        work["upset_risk"] = 1.0 - work["favorite_strength"].fillna(0.0)
    for source, target in [
        ("race_ood_score", "ood_band"),
        ("upset_risk", "upset_risk_band"),
        ("market_entropy", "market_entropy_band"),
        ("scenario_uncertainty", "scenario_uncertainty_band"),
        ("favorite_strength", "favorite_strength_band"),
    ]:
        work[target] = pd.cut(
            pd.to_numeric(work[source], errors="coerce").fillna(0.0),
            bins=[-0.01, 0.2, 0.4, 0.6, 1.01, 10.0],
            labels=["very_low", "low", "medium", "high", "very_high"],
            include_lowest=True,
        ).astype("string")
    return work


def _metric_row(group: pd.DataFrame, probability_column: str = "probability") -> dict[str, float]:
    work = group.reset_index(drop=True).copy()
    work["probability"] = pd.to_numeric(work[probability_column], errors="coerce").fillna(0.0)
    return {
        "log_loss_mean": winner_log_loss_mean(work),
        "brier": racewise_brier(work),
        "top1_accuracy": top1_accuracy(work),
        "top3_recall": top3_recall(work),
        "ece": expected_calibration_error(work),
        "probability_sum_error": race_probability_sum_error(work),
    }


def write_evaluation_artifacts(scored: pd.DataFrame, output_dir: str | Path) -> None:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    work = _with_race_bands(scored)
    rows = _slice_rows(work)
    pd.DataFrame(rows).to_csv(root / "slice_metrics.csv", index=False)
    (root / "slice_metrics.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_expert_diagnostics(work, root)
    _write_evaluation_report(root, rows)


def _slice_rows(work: pd.DataFrame) -> list[dict[str, object]]:
    slice_specs = {
        "surface": "surface",
        "course": "course",
        "going": "going",
        "race_class": "race_class",
        "distance_band": "distance_band",
        "field_size_band": "field_size_band",
        "ood_band": "ood_band",
        "upset_risk_band": "upset_risk_band",
        "market_entropy_band": "market_entropy_band",
        "scenario_uncertainty_band": "scenario_uncertainty_band",
        "favorite_strength_band": "favorite_strength_band",
    }
    rows: list[dict[str, object]] = []
    for slice_name, column in slice_specs.items():
        if column not in work.columns:
            continue
        for value, group in work.groupby(column, dropna=False):
            metrics = _metric_row(group)
            market_metrics = _metric_row(group, "probability_market_raw") if "probability_market_raw" in group.columns else metrics
            no_market_metrics = _metric_row(group, "probability_no_market") if "probability_no_market" in group.columns else metrics
            n_races = int(group["race_id"].nunique())
            rows.append(
                {
                    "slice_name": slice_name,
                    "slice_value": "missing" if pd.isna(value) else str(value),
                    "n_races": n_races,
                    "n_horses": int(len(group)),
                    **metrics,
                    "market_baseline_log_loss": market_metrics["log_loss_mean"],
                    "no_market_log_loss": no_market_metrics["log_loss_mean"],
                    "active_log_loss": metrics["log_loss_mean"],
                    "warning_if_low_sample": "low_sample" if n_races < 3 else "",
                }
            )
    return rows


def _write_expert_diagnostics(scored: pd.DataFrame, output_dir: Path) -> None:
    expert_score_columns = sorted(
        column
        for column in scored.columns
        if column.startswith("expert_") and not column.endswith(("_available", "_uncertainty", "_ood"))
    )
    if expert_score_columns:
        scored[expert_score_columns].corr().to_csv(output_dir / "expert_prediction_correlation.csv")
    availability_columns = sorted(column for column in scored.columns if column.endswith("_available"))
    if availability_columns:
        missingness = pd.DataFrame(
            {
                "feature": availability_columns,
                "availability_rate": [float(pd.to_numeric(scored[column], errors="coerce").fillna(0.0).mean()) for column in availability_columns],
            }
        )
        missingness.to_csv(output_dir / "expert_missingness.csv", index=False)


def write_ablation_artifacts(
    scored: pd.DataFrame,
    output_dir: str | Path,
    feature_manifest: list[FeatureManifestEntry],
    progress_callback: Callable[[str], None] | None = None,
    parallelism: int = 1,
) -> list[dict[str, object]]:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    full = _metric_row(scored)
    partial_path = root / "ablation_results.partial.json"
    rows = _sort_ablation_rows(_load_json_rows(partial_path)) if partial_path.exists() else []
    completed = {
        str(row.get("ablation_name"))
        for row in rows
        if isinstance(row, dict) and row.get("ablation_name") is not None
    }
    family_names = [family for family in _ablation_family_order() if family not in {"calibration", "simulation"}]
    pending_families = [family for family in family_names if family not in completed]
    effective_parallelism = max(1, min(int(parallelism), len(pending_families))) if pending_families else 1

    if pending_families and effective_parallelism == 1:
        for family in pending_families:
            if progress_callback is not None:
                progress_callback(f"ablation:{family}")
            rows.append(_run_family_ablation_task(scored, feature_manifest, family, full))
            rows = _sort_ablation_rows(rows)
            _write_ablation_rows(root, rows, "ablation_results.partial")
    elif pending_families:
        mp_context = multiprocessing.get_context("spawn")
        worker_input_path = _ablation_worker_input_path(root)
        if not worker_input_path.exists():
            scored.to_parquet(worker_input_path, index=False)
        futures: dict[Future[dict[str, object]], str] = {}
        if progress_callback is not None:
            progress_callback(f"ablation_parallel:0/{len(pending_families)}")
        with ProcessPoolExecutor(
            max_workers=effective_parallelism,
            mp_context=mp_context,
            initializer=_init_ablation_worker,
            initargs=(str(worker_input_path), feature_manifest, full),
        ) as executor:
            for family in pending_families:
                futures[executor.submit(_run_family_ablation_task_from_worker_state, family)] = family
            completed_count = 0
            for future in as_completed(futures):
                family = futures[future]
                rows.append(future.result())
                rows = _sort_ablation_rows(rows)
                _write_ablation_rows(root, rows, "ablation_results.partial")
                completed_count += 1
                if progress_callback is not None:
                    progress_callback(f"ablation:{family}:done:{completed_count}/{len(pending_families)}")
    if "probability_market_raw" in scored.columns and "calibration" not in completed:
        raw = scored.copy()
        raw["probability"] = raw["probability_market_raw"]
        metrics = _metric_row(raw)
        rows.append(
            {
                "ablation_name": "calibration",
                "removed_features": "temperature_scaling",
                "removed_feature_count": 1,
                "n_races": int(scored["race_id"].nunique()),
                **metrics,
                "delta_vs_full_log_loss": metrics["log_loss_mean"] - full["log_loss_mean"],
                "delta_vs_full_brier": metrics["brier"] - full["brier"],
                "warning_if_unstable": "",
                "status": "passed",
            }
        )
        rows = _sort_ablation_rows(rows)
        _write_ablation_rows(root, rows, "ablation_results.partial")
    if "expert_pace" in scored.columns and "simulation" not in completed:
        scenario = scored.copy()
        scenario["probability"] = pd.to_numeric(scenario["expert_pace"], errors="coerce").fillna(0.0)
        scenario["probability"] = _normalize_probability_by_race(scenario, "probability")
        metrics = _metric_row(scenario)
        rows.append(
            {
                "ablation_name": "simulation",
                "removed_features": "integrated_model",
                "removed_feature_count": 1,
                "n_races": int(scored["race_id"].nunique()),
                **metrics,
                "delta_vs_full_log_loss": metrics["log_loss_mean"] - full["log_loss_mean"],
                "delta_vs_full_brier": metrics["brier"] - full["brier"],
                "warning_if_unstable": "",
                "status": "passed",
            }
        )
        rows = _sort_ablation_rows(rows)
        _write_ablation_rows(root, rows, "ablation_results.partial")
    rows = _sort_ablation_rows(rows)
    _write_ablation_rows(root, rows, "ablation_results")
    partial_path.unlink(missing_ok=True)
    (root / "ablation_results.partial.csv").unlink(missing_ok=True)
    _ablation_worker_input_path(root).unlink(missing_ok=True)
    return rows


def _write_evaluation_report(output_dir: Path, slice_rows: list[dict[str, object]]) -> None:
    md_lines = [
        "# Evaluation Report",
        "",
        f"- slice_metrics.csv: {output_dir / 'slice_metrics.csv'}",
        f"- slice_metrics.json: {output_dir / 'slice_metrics.json'}",
        f"- ablation_results.csv: {output_dir / 'ablation_results.csv'}",
        f"- ablation_results.json: {output_dir / 'ablation_results.json'}",
        f"- error_cases.csv: {output_dir / 'error_cases.csv'}",
        f"- expert_contribution.csv: {output_dir / 'expert_contribution.csv'}",
        f"- family_slice_prior.json: {output_dir / 'family_slice_prior.json'}",
        f"- calibration_bins.csv: {output_dir / 'calibration_bins.csv'}",
        f"- ranking_metrics.csv: {output_dir / 'ranking_metrics.csv'}",
        f"- scenario_evaluation.csv: {output_dir / 'scenario_evaluation.csv'}",
        f"- no_market_diagnosis.json: {output_dir / 'no_market_diagnosis.json'}",
        f"- market_only_gap_cases.json: {output_dir / 'market_only_gap_cases.json'}",
        f"- no_market_feature_coverage.json: {output_dir / 'no_market_feature_coverage.json'}",
        f"- active_market_identity_audit.csv: {output_dir / 'active_market_identity_audit.csv'}",
        f"- expert_feature_distribution.csv: {output_dir / 'expert_feature_distribution.csv'}",
        f"- expert_ablation_strict.csv: {output_dir / 'expert_ablation_strict.csv'}",
        f"- expert_implementation_audit.csv: {output_dir / 'expert_implementation_audit.csv'}",
        f"- no_market_asof_leakage_audit.csv: {output_dir / 'no_market_asof_leakage_audit.csv'}",
        f"- scenario_dummy_audit.csv: {output_dir / 'scenario_dummy_audit.csv'}",
        f"- revised_evaluation_report.md: {output_dir / 'revised_evaluation_report.md'}",
        f"- experiment_results.csv: {output_dir / 'experiment_results.csv'}",
        f"- improvement_recommendations.json: {output_dir / 'improvement_recommendations.json'}",
        f"- evaluation_dashboard.html: {output_dir / 'evaluation_dashboard.html'}",
        "",
        "## Slice Summary",
    ]
    for row in slice_rows[:12]:
        md_lines.append(
            f"- {row['slice_name']}={row['slice_value']}: n_races={row['n_races']}, log_loss_mean={row['log_loss_mean']:.6f}, warning={row['warning_if_low_sample'] or 'none'}"
        )
    (output_dir / "evaluation_report.md").write_text("\n".join(md_lines), encoding="utf-8")
    html = [
        "<!doctype html><html><body><h1>Evaluation Report</h1>",
        "<ul>",
        f"<li>slice_metrics.csv: {output_dir / 'slice_metrics.csv'}</li>",
        f"<li>slice_metrics.json: {output_dir / 'slice_metrics.json'}</li>",
        f"<li>ablation_results.csv: {output_dir / 'ablation_results.csv'}</li>",
        f"<li>ablation_results.json: {output_dir / 'ablation_results.json'}</li>",
        f"<li>error_cases.csv: {output_dir / 'error_cases.csv'}</li>",
        f"<li>expert_contribution.csv: {output_dir / 'expert_contribution.csv'}</li>",
        f"<li>family_slice_prior.json: {output_dir / 'family_slice_prior.json'}</li>",
        f"<li>calibration_bins.csv: {output_dir / 'calibration_bins.csv'}</li>",
        f"<li>ranking_metrics.csv: {output_dir / 'ranking_metrics.csv'}</li>",
        f"<li>scenario_evaluation.csv: {output_dir / 'scenario_evaluation.csv'}</li>",
        f"<li>no_market_diagnosis.json: {output_dir / 'no_market_diagnosis.json'}</li>",
        f"<li>market_only_gap_cases.json: {output_dir / 'market_only_gap_cases.json'}</li>",
        f"<li>no_market_feature_coverage.json: {output_dir / 'no_market_feature_coverage.json'}</li>",
        f"<li>active_market_identity_audit.csv: {output_dir / 'active_market_identity_audit.csv'}</li>",
        f"<li>expert_feature_distribution.csv: {output_dir / 'expert_feature_distribution.csv'}</li>",
        f"<li>expert_ablation_strict.csv: {output_dir / 'expert_ablation_strict.csv'}</li>",
        f"<li>expert_implementation_audit.csv: {output_dir / 'expert_implementation_audit.csv'}</li>",
        f"<li>no_market_asof_leakage_audit.csv: {output_dir / 'no_market_asof_leakage_audit.csv'}</li>",
        f"<li>scenario_dummy_audit.csv: {output_dir / 'scenario_dummy_audit.csv'}</li>",
        f"<li>revised_evaluation_report.md: {output_dir / 'revised_evaluation_report.md'}</li>",
        f"<li>experiment_results.csv: {output_dir / 'experiment_results.csv'}</li>",
        f"<li>improvement_recommendations.json: {output_dir / 'improvement_recommendations.json'}</li>",
        f"<li>evaluation_dashboard.html: {output_dir / 'evaluation_dashboard.html'}</li>",
        "</ul><table border='1'><tr><th>slice</th><th>value</th><th>n_races</th><th>log_loss</th><th>warning</th></tr>",
    ]
    for row in slice_rows[:20]:
        html.append(
            f"<tr><td>{row['slice_name']}</td><td>{row['slice_value']}</td><td>{row['n_races']}</td><td>{row['log_loss_mean']:.6f}</td><td>{row['warning_if_low_sample']}</td></tr>"
        )
    html.append("</table></body></html>")
    (output_dir / "evaluation_report.html").write_text("".join(html), encoding="utf-8")


def build_baseline_summary(scored: pd.DataFrame) -> list[dict[str, object]]:
    baselines: list[dict[str, object]] = []
    work = scored.reset_index(drop=True).copy()
    horse_counts = pd.to_numeric(work["race_id"].map(work.groupby("race_id", sort=False)["horse_id"].count()), errors="coerce").fillna(1.0)
    uniform = work.copy()
    uniform["probability"] = 1.0 / horse_counts.clip(lower=1)
    baselines.append({"variant": "uniform", **_metric_row(uniform)})
    for variant, column in variant_columns().items():
        if column not in work.columns:
            continue
        variant_frame = work.copy()
        variant_frame["probability"] = pd.to_numeric(variant_frame[column], errors="coerce").fillna(0.0)
        baselines.append({"variant": variant, **_metric_row(variant_frame)})
    if "expert_ability" in work.columns:
        ability = work.copy()
        ability["probability"] = softmax_by_race(ability, "expert_ability")
        baselines.append({"variant": "ability_only", **_metric_row(ability)})
    return baselines


def write_full_evaluation_suite(
    scored: pd.DataFrame,
    output_dir: str | Path,
    feature_manifest: list[FeatureManifestEntry],
    integrator: Integrator,
    summary: dict[str, float],
    tables: dict[str, pd.DataFrame] | None = None,
    progress_callback: Callable[[str], None] | None = None,
    ablation_parallelism: int = 1,
) -> dict[str, list[dict[str, object]]]:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    if progress_callback is not None:
        progress_callback("slice_metrics")
    slice_metrics_path = root / "slice_metrics.json"
    if slice_metrics_path.exists():
        slice_rows = _load_json_rows(slice_metrics_path)
    else:
        write_evaluation_artifacts(scored, root)
        slice_rows = _load_json_rows(slice_metrics_path)

    if progress_callback is not None:
        progress_callback("ablation")
    ablation_path = root / "ablation_results.json"
    if ablation_path.exists():
        ablation_rows = _load_json_rows(ablation_path)
    else:
        ablation_rows = write_ablation_artifacts(
            scored,
            root,
            feature_manifest=feature_manifest,
            progress_callback=progress_callback,
            parallelism=ablation_parallelism,
        )

    if progress_callback is not None:
        progress_callback("error_analysis")
    error_path = root / "error_cases.json"
    error_rows = _load_json_rows(error_path) if error_path.exists() else generate_error_analysis(scored, root)

    if progress_callback is not None:
        progress_callback("expert_contribution")
    contribution_path = root / "expert_contribution.json"
    contribution_rows = (
        _load_json_rows(contribution_path)
        if contribution_path.exists()
        else generate_expert_contribution(scored, root, integrator=integrator, ablation_rows=ablation_rows)
    )

    if progress_callback is not None:
        progress_callback("calibration")
    calibration_path = root / "calibration_bins.json"
    calibration_rows = _load_json_rows(calibration_path) if calibration_path.exists() else generate_calibration_diagnosis(scored, root)

    if progress_callback is not None:
        progress_callback("ranking")
    ranking_path = root / "ranking_metrics.json"
    ranking_rows = _load_json_rows(ranking_path) if ranking_path.exists() else generate_ranking_metrics(scored, root)

    if progress_callback is not None:
        progress_callback("scenario")
    scenario_path = root / "scenario_evaluation.json"
    scenario_rows = _load_json_rows(scenario_path) if scenario_path.exists() else generate_scenario_evaluation(scored, root)

    if progress_callback is not None:
        progress_callback("no_market_diagnosis")
    no_market_path = root / "no_market_diagnosis.json"
    no_market_summary = _load_json_dict(no_market_path) if no_market_path.exists() else generate_no_market_diagnosis(scored, root)

    if progress_callback is not None:
        progress_callback("market_gap")
    market_gap_path = root / "market_only_gap_cases.json"
    market_gap_rows = _load_json_rows(market_gap_path) if market_gap_path.exists() else generate_market_only_gap_report(scored, root)

    if progress_callback is not None:
        progress_callback("feature_coverage")
    feature_coverage_path = root / "no_market_feature_coverage.json"
    feature_coverage_rows = (
        _load_json_rows(feature_coverage_path)
        if feature_coverage_path.exists()
        else generate_no_market_feature_coverage(tables or {}, root)
    )
    if progress_callback is not None:
        progress_callback("strict_audits")
    active_market_identity_rows = generate_active_market_identity_audit(scored, root, integrator=integrator)
    feature_distribution_rows = generate_expert_feature_distribution(scored, root, integrator=integrator)
    expert_ablation_strict_rows = generate_expert_ablation_strict(scored, root, ablation_rows=ablation_rows)
    expert_implementation_rows = generate_expert_implementation_audit(
        scored,
        root,
        integrator=integrator,
        ablation_rows=ablation_rows,
        feature_distribution_rows=feature_distribution_rows,
    )
    no_market_asof_leakage_rows = generate_no_market_asof_leakage_audit(
        root,
        feature_manifest=feature_manifest,
        integrator=integrator,
        tables=tables,
    )
    scenario_dummy_rows = generate_scenario_dummy_audit(scored, root, scenario_rows=scenario_rows)
    normalize_stage_timing_history(root)
    generate_revised_evaluation_report(
        root,
        active_market_rows=active_market_identity_rows,
        implementation_rows=expert_implementation_rows,
        ablation_rows=expert_ablation_strict_rows,
        leakage_rows=no_market_asof_leakage_rows,
        scenario_audit_rows=scenario_dummy_rows,
    )
    market_gap_breakdown_rows: list[dict[str, object]] = []
    required_additions_rows: list[dict[str, object]] = []
    if (root / "market_only_gap_breakdown.json").exists():
        market_gap_breakdown_rows = json.loads((root / "market_only_gap_breakdown.json").read_text(encoding="utf-8"))
    if (root / "required_realdata_additions.json").exists():
        required_additions_rows = json.loads((root / "required_realdata_additions.json").read_text(encoding="utf-8"))
    experiment_rows: list[dict[str, object]] = []
    experiment_json_path = root / "experiment_registry.json"
    if not experiment_json_path.exists():
        experiment_json_path = root.parent.parent / "experiments" / "latest" / "experiment_registry.json"
    if experiment_json_path.exists():
        experiment_rows = json.loads(experiment_json_path.read_text(encoding="utf-8"))
    no_market_v2_rows: list[dict[str, object]] = []
    no_market_v2_path = root.parent.parent / "no_market_v2" / "latest" / "no_market_v2_experiment_results.json"
    if no_market_v2_path.exists():
        no_market_v2_rows = json.loads(no_market_v2_path.read_text(encoding="utf-8"))
    no_market_v3_rows: list[dict[str, object]] = []
    no_market_v3_path = root.parent.parent / "no_market_v3" / "latest" / "no_market_v3_experiment_results.json"
    if no_market_v3_path.exists():
        no_market_v3_rows = json.loads(no_market_v3_path.read_text(encoding="utf-8"))
    if progress_callback is not None:
        progress_callback("improvement_recommendations")
    recommendations_path = root / "improvement_recommendations.json"
    recommendations = (
        _load_json_rows(recommendations_path)
        if recommendations_path.exists()
        else generate_improvement_recommendations(
            summary=summary,
            slice_rows=slice_rows,
            ablation_rows=ablation_rows,
            error_rows=error_rows,
            contribution_rows=contribution_rows,
            calibration_rows=calibration_rows,
            ranking_rows=ranking_rows,
            scenario_rows=scenario_rows,
            output_dir=root,
        )
    )
    dashboard = {
        "overall_metrics": summary,
        "baseline_comparison": build_baseline_summary(scored),
        "slice_metrics": slice_rows,
        "ablation_results": ablation_rows,
        "error_analysis": error_rows,
        "expert_contribution": contribution_rows,
        "calibration_diagnosis": calibration_rows,
        "ranking_quality": ranking_rows,
        "scenario_evaluation": scenario_rows,
        "scenario_dummy_audit": scenario_dummy_rows,
        "no_market_diagnosis": no_market_summary,
        "no_market_asof_leakage_audit": no_market_asof_leakage_rows,
        "market_only_gap_analysis": market_gap_rows,
        "market_only_gap_breakdown": market_gap_breakdown_rows,
        "no_market_feature_coverage": feature_coverage_rows,
        "active_market_identity_audit": active_market_identity_rows,
        "expert_feature_distribution": feature_distribution_rows,
        "expert_ablation_strict": expert_ablation_strict_rows,
        "expert_implementation_audit": expert_implementation_rows,
        "experiment_results": experiment_rows,
        "no_market_v2_experiments": no_market_v2_rows,
        "no_market_v3_experiments": no_market_v3_rows,
        "required_realdata_additions": required_additions_rows,
        "improvement_recommendations": recommendations,
        "data_coverage": {
            "n_races": int(scored["race_id"].nunique()),
            "n_horses": int(len(scored)),
        },
        "known_limits": [
            "real-world performance is unverified",
            "synthetic-data metrics are for pipeline validation only",
            "true scenario labels may be unavailable",
        ],
    }
    if progress_callback is not None:
        progress_callback("evaluation_dashboard_json")
    (root / "evaluation_dashboard.json").write_text(json.dumps(dashboard, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    if progress_callback is not None:
        progress_callback("evaluation_dashboard_html")
    html = [
        "<!doctype html><html><body><h1>Evaluation Dashboard</h1>",
        "<h2>Overall Metrics</h2>",
        pd.DataFrame([summary]).to_html(index=False, border=1),
        "<h2>Baseline Comparison</h2>",
        pd.DataFrame(dashboard["baseline_comparison"]).to_html(index=False, border=1),
        "<h2>Slice Metrics</h2>",
        pd.DataFrame(slice_rows).head(40).to_html(index=False, border=1),
        "<h2>Ablation Results</h2>",
        pd.DataFrame(ablation_rows).to_html(index=False, border=1),
        "<h2>Error Analysis</h2>",
        pd.DataFrame(error_rows).head(40).to_html(index=False, border=1),
        "<h2>Expert Contribution</h2>",
        pd.DataFrame(contribution_rows).to_html(index=False, border=1),
        "<h2>Calibration Diagnosis</h2>",
        pd.DataFrame(calibration_rows).to_html(index=False, border=1),
        "<h2>Ranking Quality</h2>",
        pd.DataFrame(ranking_rows).to_html(index=False, border=1),
        "<h2>Scenario Evaluation</h2>",
        pd.DataFrame(scenario_rows).to_html(index=False, border=1),
        "<h2>Scenario Dummy Audit</h2>",
        pd.DataFrame(scenario_dummy_rows).to_html(index=False, border=1),
        "<h2>No-market Diagnosis</h2>",
        pd.DataFrame([no_market_summary]).to_html(index=False, border=1),
        "<h2>No-market As-Of Leakage Audit</h2>",
        pd.DataFrame(no_market_asof_leakage_rows).to_html(index=False, border=1),
        "<h2>Market-only Gap Analysis</h2>",
        pd.DataFrame(market_gap_rows).head(40).to_html(index=False, border=1),
        "<h2>Market-only Gap Breakdown</h2>",
        pd.DataFrame(market_gap_breakdown_rows).head(40).to_html(index=False, border=1) if market_gap_breakdown_rows else "<p>Not yet generated.</p>",
        "<h2>No-market Feature Coverage</h2>",
        pd.DataFrame(feature_coverage_rows).to_html(index=False, border=1),
        "<h2>Active Market Identity Audit</h2>",
        pd.DataFrame(active_market_identity_rows).head(40).to_html(index=False, border=1),
        "<h2>Expert Feature Distribution</h2>",
        pd.DataFrame(feature_distribution_rows).head(80).to_html(index=False, border=1),
        "<h2>Expert Ablation Strict</h2>",
        pd.DataFrame(expert_ablation_strict_rows).to_html(index=False, border=1),
        "<h2>Expert Implementation Audit</h2>",
        pd.DataFrame(expert_implementation_rows).to_html(index=False, border=1),
        "<h2>Experiment Results</h2>",
        pd.DataFrame(experiment_rows).to_html(index=False, border=1) if experiment_rows else "<p>Not yet generated.</p>",
        "<h2>No-market V2 Experiments</h2>",
        pd.DataFrame(no_market_v2_rows).to_html(index=False, border=1) if no_market_v2_rows else "<p>Not yet generated.</p>",
        "<h2>No-market V3 Experiments</h2>",
        pd.DataFrame(no_market_v3_rows).to_html(index=False, border=1) if no_market_v3_rows else "<p>Not yet generated.</p>",
        "<h2>Required Real Data Additions</h2>",
        pd.DataFrame(required_additions_rows).to_html(index=False, border=1) if required_additions_rows else "<p>Not yet generated.</p>",
        "<h2>Improvement Recommendations</h2>",
        pd.DataFrame(recommendations).to_html(index=False, border=1),
        "<h2>Data Coverage / Missingness</h2>",
        pd.DataFrame([dashboard["data_coverage"]]).to_html(index=False, border=1),
        "<h2>Known Limits</h2><ul>",
        *[f"<li>{item}</li>" for item in dashboard["known_limits"]],
        "</ul></body></html>",
    ]
    (root / "evaluation_dashboard.html").write_text("".join(html), encoding="utf-8")
    return {
        "slice_metrics": slice_rows,
        "ablation_results": ablation_rows,
        "error_analysis": error_rows,
        "expert_contribution": contribution_rows,
        "calibration_diagnosis": calibration_rows,
        "ranking_quality": ranking_rows,
        "scenario_evaluation": scenario_rows,
        "scenario_dummy_audit": scenario_dummy_rows,
        "no_market_diagnosis": no_market_summary,
        "no_market_asof_leakage_audit": no_market_asof_leakage_rows,
        "market_only_gap_analysis": market_gap_rows,
        "market_only_gap_breakdown": market_gap_breakdown_rows,
        "no_market_feature_coverage": feature_coverage_rows,
        "active_market_identity_audit": active_market_identity_rows,
        "expert_feature_distribution": feature_distribution_rows,
        "expert_ablation_strict": expert_ablation_strict_rows,
        "expert_implementation_audit": expert_implementation_rows,
        "experiment_results": experiment_rows,
        "no_market_v2_experiments": no_market_v2_rows,
        "no_market_v3_experiments": no_market_v3_rows,
        "required_realdata_additions": required_additions_rows,
        "improvement_recommendations": recommendations,
    }
