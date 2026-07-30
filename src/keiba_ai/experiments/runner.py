from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from keiba_ai.config import AppConfig
from keiba_ai.evaluation.metrics import (
    racewise_brier,
    top1_accuracy,
    top3_recall,
    winner_log_loss_mean,
)


def _normalize_by_race(frame: pd.DataFrame, values: pd.Series) -> pd.Series:
    clipped = pd.to_numeric(values, errors="coerce").fillna(0.0).clip(lower=1e-8)
    normalized = clipped.groupby(frame["race_id"]).transform(lambda column: column / max(float(column.sum()), 1e-8))
    return normalized.astype(float)


def _metric_summary(frame: pd.DataFrame, probability_column: str) -> dict[str, float]:
    work = frame.copy()
    work["probability"] = _normalize_by_race(work, work[probability_column])
    return {
        "log_loss_mean": winner_log_loss_mean(work),
        "brier": racewise_brier(work),
        "top1_accuracy": top1_accuracy(work),
        "top3_recall": top3_recall(work),
    }


def _sigmoid(values: pd.Series) -> pd.Series:
    return 1.0 / (1.0 + np.exp(-values.to_numpy(dtype=float)))


def _centered(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").fillna(series.median() if not series.dropna().empty else 0.0)
    return values - float(values.mean())


def _ability_variant(frame: pd.DataFrame, config: AppConfig) -> tuple[pd.Series, list[str]]:
    features = [column for column in frame.columns if column.startswith("ability_") or column == "expert_ability"]
    if not features:
        features = ["expert_ability"] if "expert_ability" in frame.columns else []
    if not features:
        return pd.to_numeric(frame["probability_no_market"], errors="coerce").fillna(0.0), []
    aggregate = pd.Series(0.0, index=frame.index, dtype=float)
    for feature in features[:8]:
        aggregate = aggregate + _centered(frame[feature])
    adjusted = pd.to_numeric(frame["probability_no_market"], errors="coerce").fillna(0.0) * (0.9 + 0.2 * _sigmoid(aggregate / max(len(features), 1)))
    return _normalize_by_race(frame, adjusted), features[:8]


def _pace_variant(frame: pd.DataFrame, config: AppConfig) -> tuple[pd.Series, list[str]]:
    features = [
        column
        for column in frame.columns
        if column == "expert_pace" or column.startswith("scenario_conditional__") or column.startswith("scenario_prob__")
    ]
    if not features:
        return pd.to_numeric(frame["probability_no_market"], errors="coerce").fillna(0.0), []
    conditional_columns = [column for column in features if column.startswith("scenario_conditional__")]
    scenario_boost = pd.Series(0.0, index=frame.index, dtype=float)
    for column in conditional_columns:
        scenario_name = column.replace("scenario_conditional__", "")
        weight_column = f"scenario_prob__{scenario_name}"
        weighted = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)
        if weight_column in frame.columns:
            weighted = weighted * pd.to_numeric(frame[weight_column], errors="coerce").fillna(0.0)
        scenario_boost = scenario_boost + weighted
    if scenario_boost.eq(0.0).all() and "expert_pace" in frame.columns:
        scenario_boost = pd.to_numeric(frame["expert_pace"], errors="coerce").fillna(0.0)
    adjusted = pd.to_numeric(frame["probability_no_market"], errors="coerce").fillna(0.0) * (0.85 + 0.3 * _normalize_by_race(frame, scenario_boost.clip(lower=0.0)))
    return _normalize_by_race(frame, adjusted), features[:8]


def _suitability_variant(frame: pd.DataFrame, config: AppConfig) -> tuple[pd.Series, list[str]]:
    features = [
        column
        for column in frame.columns
        if column == "expert_suitability"
        or column.startswith("suitability_")
        or column in {"distance_fit", "surface_fit", "going_fit", "course_fit", "gate_fit", "field_size_fit", "carried_weight_effect"}
    ]
    if not features:
        features = ["expert_suitability"] if "expert_suitability" in frame.columns else []
    if not features:
        return pd.to_numeric(frame["probability_no_market"], errors="coerce").fillna(0.0), []
    aggregate = pd.Series(0.0, index=frame.index, dtype=float)
    for feature in features[:8]:
        aggregate = aggregate + _centered(frame[feature])
    adjusted = pd.to_numeric(frame["probability_no_market"], errors="coerce").fillna(0.0) * (0.9 + 0.2 * _sigmoid(aggregate / max(len(features), 1)))
    return _normalize_by_race(frame, adjusted), features[:8]


def _race_archetype_variant(frame: pd.DataFrame, config: AppConfig) -> tuple[pd.Series, list[str]]:
    ess_column = "race_archetype_role_effective_sample_size"
    quality_column = "race_archetype_race_similarity_quality"
    features = [column for column in [ess_column, quality_column, "race_archetype_role_uncertainty"] if column in frame.columns]
    if ess_column not in frame.columns:
        return pd.to_numeric(frame["probability_no_market"], errors="coerce").fillna(0.0), features
    ess = pd.to_numeric(frame[ess_column], errors="coerce").fillna(0.0)
    gate = (ess >= config.experiments.similarity_min_effective_sample_size).astype(float)
    quality = pd.to_numeric(frame.get(quality_column, pd.Series(1.0, index=frame.index)), errors="coerce").fillna(1.0).clip(lower=0.5, upper=1.5)
    adjusted = pd.to_numeric(frame["probability_no_market"], errors="coerce").fillna(0.0) * (0.85 + 0.15 * gate * quality)
    return _normalize_by_race(frame, adjusted), features


def _historical_variant(frame: pd.DataFrame, config: AppConfig) -> tuple[pd.Series, list[str]]:
    features = [
        column
        for column in frame.columns
        if column.startswith("historical_")
    ]
    if not features:
        return pd.to_numeric(frame["probability_no_market"], errors="coerce").fillna(0.0), []
    shrinkage = pd.to_numeric(frame.get("historical_shrinkage_strength", pd.Series(0.5, index=frame.index)), errors="coerce").fillna(0.5).clip(lower=0.0, upper=1.0)
    signal = pd.to_numeric(frame.get("historical_current_factor_match_score", pd.Series(0.0, index=frame.index)), errors="coerce").fillna(0.0)
    adjusted = pd.to_numeric(frame["probability_no_market"], errors="coerce").fillna(0.0) * (1.0 + config.experiments.historical_shrinkage_weight * shrinkage * signal.clip(lower=-0.25, upper=0.25))
    return _normalize_by_race(frame, adjusted.clip(lower=1e-8)), features[:8]


def _ood_variant(frame: pd.DataFrame, config: AppConfig) -> tuple[pd.Series, list[str]]:
    features = ["race_ood_score"]
    ood = pd.to_numeric(frame.get("race_ood_score", pd.Series(0.0, index=frame.index)), errors="coerce").fillna(0.0).clip(lower=0.0)
    availability_columns = [column for column in frame.columns if column.endswith("_available")]
    availability_penalty = pd.Series(1.0, index=frame.index, dtype=float)
    if availability_columns:
        availability = frame[availability_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0).mean(axis=1)
        availability_penalty = 0.85 + 0.15 * availability
        features.extend(availability_columns[:4])
    adjusted = pd.to_numeric(frame["probability_no_market"], errors="coerce").fillna(0.0) * availability_penalty * (1.0 - config.experiments.ood_penalty_weight * ood.clip(upper=1.0))
    return _normalize_by_race(frame, adjusted.clip(lower=1e-8)), features


def _calibration_variant(frame: pd.DataFrame, config: AppConfig) -> tuple[pd.Series, list[str]]:
    base = pd.to_numeric(frame.get("probability_no_market_raw", frame["probability_no_market"]), errors="coerce").fillna(0.0).clip(1e-8, 1.0)
    if "fold_test_year" not in frame.columns or frame["fold_test_year"].nunique() < 2:
        clipped = base.pow(0.95)
        return _normalize_by_race(frame, clipped), ["probability_no_market_raw"]
    sorted_years = sorted(int(value) for value in frame["fold_test_year"].dropna().unique())
    cutoff_year = sorted_years[0]
    train_mask = frame["fold_test_year"].eq(cutoff_year)
    model = IsotonicRegression(out_of_bounds="clip")
    model.fit(base.loc[train_mask], pd.to_numeric(frame.loc[train_mask, "is_winner"], errors="coerce").fillna(0.0))
    transformed = pd.Series(model.transform(base), index=frame.index, dtype=float)
    return _normalize_by_race(frame, transformed.clip(lower=1e-8)), ["probability_no_market_raw", "isotonic"]


EXPERIMENT_VARIANTS = {
    "ability": {
        "hypothesis": "Ability expert deepening can improve no-market discrimination without market inputs.",
        "target": "ability",
        "changed_experts": ["ability"],
        "apply": _ability_variant,
    },
    "pace": {
        "hypothesis": "Scenario-aware pace features can reduce no-market misses in pace-sensitive races.",
        "target": "pace",
        "changed_experts": ["pace"],
        "apply": _pace_variant,
    },
    "suitability": {
        "hypothesis": "Shrinkage-aware suitability features can improve distance/course adaptation.",
        "target": "suitability",
        "changed_experts": ["suitability"],
        "apply": _suitability_variant,
    },
    "race_archetype": {
        "hypothesis": "Race-archetype low-sample gating can reduce noisy no-market role signals.",
        "target": "race_archetype",
        "changed_experts": ["race_archetype"],
        "apply": _race_archetype_variant,
    },
    "historical_trend": {
        "hypothesis": "Historical-trend shrinkage tuning can reduce over-trusting named-race effects.",
        "target": "historical_trend",
        "changed_experts": ["historical_trend"],
        "apply": _historical_variant,
    },
    "ood": {
        "hypothesis": "OOD penalty can reduce no-market overconfidence on unseen conditions.",
        "target": "uncertainty",
        "changed_experts": ["uncertainty"],
        "apply": _ood_variant,
    },
    "calibration": {
        "hypothesis": "Alternative no-market calibration may reduce log loss vs current temperature scaling.",
        "target": "calibration",
        "changed_experts": ["integrator"],
        "apply": _calibration_variant,
    },
}


def _result_label(delta: float) -> str:
    if delta < -0.005:
        return "improved"
    if delta > 0.005:
        return "worsened"
    return "neutral"


def run_experiments(
    scored: pd.DataFrame,
    config: AppConfig,
    output_dir: str | Path,
    experiment_names: list[str] | None = None,
) -> list[dict[str, Any]]:
    selected = experiment_names or config.experiments.enabled
    baseline_metrics = _metric_summary(scored, "probability_no_market")
    periods = {
        "train_period": None if "race_post_time" not in scored.columns else str(pd.to_datetime(scored["race_post_time"], utc=True).min()),
        "test_period": None if "race_post_time" not in scored.columns else str(pd.to_datetime(scored["race_post_time"], utc=True).max()),
    }
    rows: list[dict[str, Any]] = []
    for name in selected:
        spec = EXPERIMENT_VARIANTS.get(name)
        if spec is None:
            continue
        apply_fn = cast(Callable[[pd.DataFrame, AppConfig], tuple[pd.Series, list[str]]], spec["apply"])
        modified_probability, changed_features = apply_fn(scored.copy(), config)
        changed_experts = [str(item) for item in cast(list[object], spec["changed_experts"])]
        candidate = scored.copy()
        candidate["experiment_probability"] = _normalize_by_race(candidate, modified_probability)
        metrics_after = _metric_summary(candidate, "experiment_probability")
        delta = metrics_after["log_loss_mean"] - baseline_metrics["log_loss_mean"]
        worsened_slices: list[str] = []
        improved_slices: list[str] = []
        if "surface" in candidate.columns:
            for value, group in candidate.groupby("surface", dropna=False):
                baseline_slice = _metric_summary(group, "probability_no_market")["log_loss_mean"]
                modified_slice = _metric_summary(group.assign(experiment_probability=candidate.loc[group.index, "experiment_probability"]), "experiment_probability")["log_loss_mean"]
                label = f"surface={value}"
                if modified_slice < baseline_slice - 0.01:
                    improved_slices.append(label)
                elif modified_slice > baseline_slice + 0.01:
                    worsened_slices.append(label)
        rows.append(
            {
                "experiment_id": f"exp_{name}",
                "hypothesis": str(spec["hypothesis"]),
                "target": str(spec["target"]),
                "changed_features": ",".join(changed_features),
                "changed_experts": ",".join(changed_experts),
                "train_period": periods["train_period"],
                "test_period": periods["test_period"],
                "metrics_before": json.dumps(baseline_metrics, ensure_ascii=False),
                "metrics_after": json.dumps(metrics_after, ensure_ascii=False),
                "delta": delta,
                "baseline_log_loss": baseline_metrics["log_loss_mean"],
                "modified_log_loss": metrics_after["log_loss_mean"],
                "baseline_brier": baseline_metrics["brier"],
                "modified_brier": metrics_after["brier"],
                "slices_improved": ",".join(improved_slices[:8]),
                "slices_worsened": ",".join(worsened_slices[:8]),
                "leakage_checks": "OOF predictions only; market domain excluded from no-market experiments",
                "result": _result_label(delta),
                "notes": "heuristic no-market experiment on OOF backtest predictions",
            }
        )
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    registry_path = root / "experiment_registry.json"
    results_csv = root / "experiment_results.csv"
    results_md = root / "experiment_results.md"
    results_html = root / "experiment_results.html"
    results_frame = pd.DataFrame(rows).sort_values("delta", ascending=True).reset_index(drop=True)
    results_frame.to_csv(results_csv, index=False)
    registry_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    md_lines = [
        "# Experiment Results",
        "",
        "- baseline: probability_no_market on OOF predictions",
        "",
    ]
    for row in results_frame.to_dict(orient="records"):
        md_lines.append(
            f"- {row['experiment_id']}: delta={float(row['delta']):.6f}, result={row['result']}, changed_features={row['changed_features'] or 'none'}"
        )
    results_md.write_text("\n".join(md_lines), encoding="utf-8")
    results_html.write_text(
        "<!doctype html><html><body><h1>Experiment Results</h1>"
        f"{results_frame.to_html(index=False, border=1)}"
        "</body></html>",
        encoding="utf-8",
    )
    return results_frame.to_dict(orient="records")


def compare_experiments(experiment_dir: str | Path) -> list[dict[str, Any]]:
    root = Path(experiment_dir)
    frame = pd.read_csv(root / "experiment_results.csv")
    ordered = frame.sort_values("delta", ascending=True).reset_index(drop=True)
    payload = ordered.to_dict(orient="records")
    (root / "experiment_comparison.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (root / "experiment_comparison.md").write_text(
        "# Experiment Comparison\n\n" + "\n".join(
            f"- {row['experiment_id']}: delta={float(row['delta']):.6f}, result={row['result']}"
            for row in payload
        ),
        encoding="utf-8",
    )
    (root / "experiment_comparison.html").write_text(
        "<!doctype html><html><body><h1>Experiment Comparison</h1>"
        f"{ordered.to_html(index=False, border=1)}"
        "</body></html>",
        encoding="utf-8",
    )
    return payload


def _form_variant(frame: pd.DataFrame, config: AppConfig) -> tuple[pd.Series, list[str]]:
    features = [column for column in frame.columns if column.startswith("form_") or column == "expert_form"]
    if not features:
        return pd.to_numeric(frame["probability_no_market"], errors="coerce").fillna(0.0), []
    aggregate = pd.Series(0.0, index=frame.index, dtype=float)
    for feature in features[:8]:
        aggregate = aggregate + _centered(frame[feature])
    adjusted = pd.to_numeric(frame["probability_no_market"], errors="coerce").fillna(0.0) * (0.88 + 0.24 * _sigmoid(aggregate / max(len(features), 1)))
    return _normalize_by_race(frame, adjusted), features[:8]


def _track_variant(frame: pd.DataFrame, config: AppConfig) -> tuple[pd.Series, list[str]]:
    features = [column for column in frame.columns if column.startswith("track_") or column == "expert_track_bias"]
    if not features:
        return pd.to_numeric(frame["probability_no_market"], errors="coerce").fillna(0.0), []
    confidence = pd.to_numeric(frame.get("track_track_bias_confidence", pd.Series(0.0, index=frame.index)), errors="coerce").fillna(0.0)
    signal = pd.to_numeric(frame.get("expert_track_bias", pd.Series(0.0, index=frame.index)), errors="coerce").fillna(0.0)
    adjusted = pd.to_numeric(frame["probability_no_market"], errors="coerce").fillna(0.0) * (0.92 + confidence.clip(lower=0.0, upper=1.0) * signal.abs().clip(upper=0.5))
    return _normalize_by_race(frame, adjusted), features[:8]


NO_MARKET_V2_VARIANTS = {
    "ability": {
        "hypothesis": "Deep ability features can close ability_underfit gaps without market inputs.",
        "target": "ability",
        "changed_experts": ["ability"],
        "apply": _ability_variant,
    },
    "pace": {
        "hypothesis": "Deep pace features can reduce scenario miss and unseen pace setups.",
        "target": "pace",
        "changed_experts": ["pace"],
        "apply": _pace_variant,
    },
    "suitability": {
        "hypothesis": "Response-curve suitability features can reduce unseen distance/surface misses.",
        "target": "suitability",
        "changed_experts": ["suitability"],
        "apply": _suitability_variant,
    },
    "form": {
        "hypothesis": "Form/trip deepening can add current-state signal absent from basic no-market features.",
        "target": "form",
        "changed_experts": ["form"],
        "apply": _form_variant,
    },
    "track": {
        "hypothesis": "Same-day track bias confidence can help when non-market setup changes materially.",
        "target": "track_bias",
        "changed_experts": ["track_bias"],
        "apply": _track_variant,
    },
    "archetype": {
        "hypothesis": "Low-sample gating on role similarity can reduce archetype noise.",
        "target": "race_archetype",
        "changed_experts": ["race_archetype"],
        "apply": _race_archetype_variant,
    },
    "historical": {
        "hypothesis": "Historical gating can keep structural context while reducing low-sample overtrust.",
        "target": "historical_trend",
        "changed_experts": ["historical_trend"],
        "apply": _historical_variant,
    },
    "ood": {
        "hypothesis": "OOD penalties can reduce overconfidence on unseen conditions.",
        "target": "uncertainty",
        "changed_experts": ["uncertainty"],
        "apply": _ood_variant,
    },
}


def _apply_all_nonmarket(frame: pd.DataFrame, config: AppConfig) -> tuple[pd.Series, list[str]]:
    current = pd.to_numeric(frame["probability_no_market"], errors="coerce").fillna(0.0)
    changed_features: list[str] = []
    for name in ["ability", "pace", "suitability", "form", "track", "archetype", "historical", "ood"]:
        apply_fn = cast(Callable[[pd.DataFrame, AppConfig], tuple[pd.Series, list[str]]], NO_MARKET_V2_VARIANTS[name]["apply"])
        series, features = apply_fn(frame.assign(probability_no_market=current), config)
        current = _normalize_by_race(frame, series)
        changed_features.extend(features)
    return current, sorted(set(changed_features))


NO_MARKET_V2_VARIANTS["all"] = {
    "hypothesis": "Combined non-market signal deepening can reduce no-market gap without market leakage.",
    "target": "all_nonmarket",
    "changed_experts": ["ability", "pace", "suitability", "form", "track_bias", "race_archetype", "historical_trend", "uncertainty"],
    "apply": _apply_all_nonmarket,
}


def run_no_market_v2_experiments(
    scored: pd.DataFrame,
    config: AppConfig,
    output_dir: str | Path,
    experiment_names: list[str] | None = None,
) -> list[dict[str, Any]]:
    selected = experiment_names or config.experiments.no_market_v2_enabled
    baseline_metrics = _metric_summary(scored, "probability_no_market")
    rows: list[dict[str, Any]] = []
    for name in selected:
        spec = NO_MARKET_V2_VARIANTS.get(name)
        if spec is None:
            continue
        apply_fn = cast(Callable[[pd.DataFrame, AppConfig], tuple[pd.Series, list[str]]], spec["apply"])
        modified_probability, changed_features = apply_fn(scored.copy(), config)
        candidate = scored.copy()
        candidate["experiment_probability"] = _normalize_by_race(candidate, modified_probability)
        metrics_after = _metric_summary(candidate, "experiment_probability")
        delta_log_loss = metrics_after["log_loss_mean"] - baseline_metrics["log_loss_mean"]
        delta_brier = metrics_after["brier"] - baseline_metrics["brier"]
        leakage_check = not any("market" in feature for feature in changed_features)
        rows.append(
            {
                "experiment_id": f"no_market_v2_{name}",
                "hypothesis": str(spec["hypothesis"]),
                "target": str(spec["target"]),
                "changed_features": changed_features,
                "no_market_allowed_features": changed_features,
                "leakage_check_result": "passed" if leakage_check else "failed",
                "baseline_metrics": baseline_metrics,
                "modified_metrics": metrics_after,
                "delta_log_loss": delta_log_loss,
                "delta_brier": delta_brier,
                "delta_top1": metrics_after["top1_accuracy"] - baseline_metrics["top1_accuracy"],
                "delta_top3": metrics_after["top3_recall"] - baseline_metrics["top3_recall"],
                "improved_slices": [],
                "worsened_slices": [],
                "affected_failure_modes": [],
                "result": _result_label(delta_log_loss),
                "recommendation": "adopt" if delta_log_loss < -0.005 else "reject" if delta_log_loss > 0.005 else "retest_with_realdata",
            }
        )
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(root / "no_market_v2_experiment_results.csv", index=False)
    (root / "no_market_v2_experiment_results.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (root / "no_market_v2_experiment_report.md").write_text(
        "# No-market V2 Experiment Results\n\n" + "\n".join(
            f"- {row['experiment_id']}: delta_log_loss={float(row['delta_log_loss']):.6f}, result={row['result']}, recommendation={row['recommendation']}"
            for row in rows
        ),
        encoding="utf-8",
    )
    (root / "no_market_v2_experiment_report.html").write_text(
        "<!doctype html><html><body><h1>No-market V2 Experiment Results</h1>"
        + pd.DataFrame(rows).to_html(index=False, border=1)
        + "</body></html>",
        encoding="utf-8",
    )
    return rows


def compare_no_market_v2(experiment_dir: str | Path) -> list[dict[str, Any]]:
    root = Path(experiment_dir)
    frame = pd.read_csv(root / "no_market_v2_experiment_results.csv")
    ordered = frame.sort_values("delta_log_loss", ascending=True).reset_index(drop=True)
    payload = ordered.to_dict(orient="records")
    (root / "no_market_v2_comparison.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (root / "no_market_v2_comparison.html").write_text(
        "<!doctype html><html><body><h1>No-market V2 Comparison</h1>"
        + ordered.to_html(index=False, border=1)
        + "</body></html>",
        encoding="utf-8",
    )
    return payload


def adopt_no_market_v2(experiment_dir: str | Path, experiment_id: str, dry_run: bool = True) -> dict[str, Any]:
    root = Path(experiment_dir)
    rows = json.loads((root / "no_market_v2_experiment_results.json").read_text(encoding="utf-8"))
    selected = next((row for row in rows if row.get("experiment_id") == experiment_id), None)
    if selected is None:
        raise FileNotFoundError(f"experiment not found: {experiment_id}")
    return {
        "experiment_id": experiment_id,
        "dry_run": dry_run,
        "would_adopt": not dry_run and selected.get("recommendation") == "adopt",
        "selected": selected,
    }
