from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pandas as pd

from keiba_ai.config import AppConfig
from keiba_ai.evaluation.common import race_variant_ranks
from keiba_ai.evaluation.metrics import (
    racewise_brier,
    top1_accuracy,
    top3_recall,
    winner_log_loss_mean,
)
from keiba_ai.features.no_market_v3 import (
    ability_v3_signal,
    all_nonmarket_v3_signal,
    form_v3_signal,
    ood_v3_signal,
    pace_v3_signal,
    suitability_v3_signal,
)


def _normalize_by_race(frame: pd.DataFrame, values: pd.Series) -> pd.Series:
    clipped = pd.to_numeric(values, errors="coerce").fillna(0.0).clip(lower=1e-8)
    totals = clipped.groupby(frame["race_id"]).transform("sum").clip(lower=1e-8)
    return (clipped / totals).astype(float)


def _summary(frame: pd.DataFrame, probability_column: str) -> dict[str, float]:
    probabilities = _normalize_by_race(frame, frame[probability_column])
    work = pd.DataFrame(
        {
            "race_id": frame["race_id"],
            "probability": probabilities,
            "is_winner": pd.to_numeric(frame["is_winner"], errors="coerce").fillna(0.0),
        },
        index=frame.index,
    )
    ranks = race_variant_ranks(work, "probability")
    winner_rank = ranks.loc[work["is_winner"].eq(1)]
    return {
        "log_loss_mean": winner_log_loss_mean(work),
        "brier": racewise_brier(work),
        "top1_accuracy": top1_accuracy(work),
        "top3_recall": top3_recall(work),
        "winner_rank_mean": float(pd.to_numeric(winner_rank, errors="coerce").mean()),
    }


def _track_bias_v3_signal(frame: pd.DataFrame, config: AppConfig) -> tuple[pd.Series, list[str]]:
    del config
    feature_names = [
        column
        for column in frame.columns
        if (column.startswith("track_") or column == "expert_track_bias")
        and "market" not in column.lower()
    ]
    if not feature_names:
        return pd.to_numeric(frame["probability_no_market"], errors="coerce").fillna(0.0), []
    confidence = pd.to_numeric(
        frame.get("track_track_bias_confidence", pd.Series(0.0, index=frame.index)),
        errors="coerce",
    ).fillna(0.0)
    signal = pd.to_numeric(
        frame.get("expert_track_bias", pd.Series(0.0, index=frame.index)),
        errors="coerce",
    ).fillna(0.0)
    base = pd.to_numeric(frame["probability_no_market"], errors="coerce").fillna(0.0)
    adjusted = base * (0.92 + confidence.clip(lower=0.0, upper=1.0) * signal.abs().clip(upper=0.5))
    return _normalize_by_race(frame, adjusted), feature_names[:8]


def _race_archetype_gated_signal(frame: pd.DataFrame, config: AppConfig) -> tuple[pd.Series, list[str]]:
    ess_column = "race_archetype_role_effective_sample_size"
    quality_column = "race_archetype_race_similarity_quality"
    features = [
        column
        for column in [ess_column, quality_column, "race_archetype_role_uncertainty"]
        if column in frame.columns and "market" not in column.lower()
    ]
    if ess_column not in frame.columns:
        return pd.to_numeric(frame["probability_no_market"], errors="coerce").fillna(0.0), features
    ess = pd.to_numeric(frame[ess_column], errors="coerce").fillna(0.0)
    quality = pd.to_numeric(
        frame.get(quality_column, pd.Series(1.0, index=frame.index)),
        errors="coerce",
    ).fillna(1.0).clip(lower=0.5, upper=1.5)
    gate = (ess >= config.experiments.similarity_min_effective_sample_size).astype(float)
    base = pd.to_numeric(frame["probability_no_market"], errors="coerce").fillna(0.0)
    adjusted = base * (0.85 + 0.15 * gate * quality)
    return _normalize_by_race(frame, adjusted), features


def _historical_trend_gated_signal(frame: pd.DataFrame, config: AppConfig) -> tuple[pd.Series, list[str]]:
    feature_names = [
        column
        for column in frame.columns
        if column.startswith("historical_") and "market" not in column.lower()
    ]
    if not feature_names:
        return pd.to_numeric(frame["probability_no_market"], errors="coerce").fillna(0.0), []
    shrinkage = pd.to_numeric(
        frame.get("historical_shrinkage_strength", pd.Series(0.5, index=frame.index)),
        errors="coerce",
    ).fillna(0.5).clip(lower=0.0, upper=1.0)
    signal = pd.to_numeric(
        frame.get("historical_current_factor_match_score", pd.Series(0.0, index=frame.index)),
        errors="coerce",
    ).fillna(0.0)
    base = pd.to_numeric(frame["probability_no_market"], errors="coerce").fillna(0.0)
    adjusted = base * (
        1.0
        + config.experiments.historical_shrinkage_weight
        * shrinkage
        * signal.clip(lower=-0.25, upper=0.25)
    )
    return _normalize_by_race(frame, adjusted.clip(lower=1e-8)), feature_names[:8]


def _calibration_alternative_signal(frame: pd.DataFrame, config: AppConfig) -> tuple[pd.Series, list[str]]:
    del config
    raw = pd.to_numeric(
        frame.get("probability_no_market_raw", frame["probability_no_market"]),
        errors="coerce",
    ).fillna(0.0).clip(lower=1e-8, upper=1.0)
    transformed = raw.pow(0.97)
    return _normalize_by_race(frame, transformed), ["probability_no_market_raw", "power_calibration_0p97"]


def _slice_change_summary(
    baseline_frame: pd.DataFrame,
    modified_frame: pd.DataFrame,
    baseline_column: str,
    modified_column: str,
) -> tuple[list[str], list[str]]:
    improved: list[str] = []
    worsened: list[str] = []

    slice_specs: list[tuple[str, pd.Series]] = []
    if "surface" in baseline_frame.columns:
        slice_specs.append(("surface", baseline_frame["surface"].astype("string")))
    if "race_class" in baseline_frame.columns:
        slice_specs.append(("race_class", baseline_frame["race_class"].astype("string")))
    if "distance_m" in baseline_frame.columns:
        distances = pd.to_numeric(baseline_frame["distance_m"], errors="coerce")
        bins = pd.cut(
            distances,
            bins=[0, 1400, 1800, 2200, 10000],
            labels=["sprint", "mile", "intermediate", "stayer"],
            include_lowest=True,
        ).astype("string")
        slice_specs.append(("distance_bucket", bins))

    for label, values in slice_specs:
        work = baseline_frame.copy()
        work["_slice_value"] = values.fillna("unknown")
        for slice_value, group in work.groupby("_slice_value", dropna=False):
            if group["race_id"].nunique() < 5:
                continue
            baseline_slice = _summary(group, baseline_column)["log_loss_mean"]
            modified_group = modified_frame.loc[group.index]
            modified_slice = _summary(modified_group, modified_column)["log_loss_mean"]
            slice_label = f"{label}={slice_value}"
            if modified_slice < baseline_slice - 0.01:
                improved.append(slice_label)
            elif modified_slice > baseline_slice + 0.01:
                worsened.append(slice_label)
    return improved[:8], worsened[:8]


def _recommendation(delta_log_loss: float, changed_features: list[str]) -> str:
    if not changed_features:
        return "needs_data"
    if delta_log_loss < -0.005:
        return "adopt"
    if delta_log_loss > 0.005:
        return "reject"
    return "retest"


def _uses_market_domain(feature_names: list[str]) -> bool:
    for feature in feature_names:
        lowered = feature.lower()
        if "no_market" in lowered:
            continue
        if lowered.startswith("market_") or lowered == "probability_market" or "_market_" in lowered:
            return True
    return False


V3_VARIANTS = {
    "ability": {
        "experiment_id": "ability_v3",
        "hypothesis": "Ability V3 deep non-market signals improve ranking without market inputs.",
        "changed_experts": ["ability"],
        "apply": ability_v3_signal,
    },
    "ability_v3": {
        "experiment_id": "ability_v3",
        "hypothesis": "Ability V3 deep non-market signals improve ranking without market inputs.",
        "changed_experts": ["ability"],
        "apply": ability_v3_signal,
    },
    "pace": {
        "experiment_id": "pace_v3",
        "hypothesis": "Pace V3 features reduce scenario misses on real race structures.",
        "changed_experts": ["pace"],
        "apply": pace_v3_signal,
    },
    "pace_v3": {
        "experiment_id": "pace_v3",
        "hypothesis": "Pace V3 features reduce scenario misses on real race structures.",
        "changed_experts": ["pace"],
        "apply": pace_v3_signal,
    },
    "suitability": {
        "experiment_id": "suitability_v3",
        "hypothesis": "Suitability V3 response curves improve distance / surface adaptation.",
        "changed_experts": ["suitability"],
        "apply": suitability_v3_signal,
    },
    "suitability_v3": {
        "experiment_id": "suitability_v3",
        "hypothesis": "Suitability V3 response curves improve distance / surface adaptation.",
        "changed_experts": ["suitability"],
        "apply": suitability_v3_signal,
    },
    "form": {
        "experiment_id": "form_v3",
        "hypothesis": "Form V3 state features improve recent-condition ranking.",
        "changed_experts": ["form"],
        "apply": form_v3_signal,
    },
    "form_v3": {
        "experiment_id": "form_v3",
        "hypothesis": "Form V3 state features improve recent-condition ranking.",
        "changed_experts": ["form"],
        "apply": form_v3_signal,
    },
    "track_bias_v3": {
        "experiment_id": "track_bias_v3",
        "hypothesis": "Track-bias confidence gating can add pre-race non-market signal without market inputs.",
        "changed_experts": ["track_bias"],
        "apply": _track_bias_v3_signal,
    },
    "race_archetype_gated": {
        "experiment_id": "race_archetype_gated",
        "hypothesis": "Race-archetype gating can suppress low-sample similarity noise.",
        "changed_experts": ["race_archetype"],
        "apply": _race_archetype_gated_signal,
    },
    "historical_trend_gated": {
        "experiment_id": "historical_trend_gated",
        "hypothesis": "Historical trend gating can keep structural context while reducing low-sample overtrust.",
        "changed_experts": ["historical_trend"],
        "apply": _historical_trend_gated_signal,
    },
    "ood": {
        "experiment_id": "ood_penalty",
        "hypothesis": "OOD / low-sample penalty V3 reduces no-market overconfidence.",
        "changed_experts": ["uncertainty"],
        "apply": ood_v3_signal,
    },
    "ood_penalty": {
        "experiment_id": "ood_penalty",
        "hypothesis": "OOD / low-sample penalty V3 reduces no-market overconfidence.",
        "changed_experts": ["uncertainty"],
        "apply": ood_v3_signal,
    },
    "calibration_alternative": {
        "experiment_id": "calibration_alternative",
        "hypothesis": "A label-free alternative calibration transform may improve no-market ranking stability.",
        "changed_experts": ["integrator"],
        "apply": _calibration_alternative_signal,
    },
    "all": {
        "experiment_id": "all_nonmarket_candidate",
        "hypothesis": "Combined non-market V3 stack can close part of the market gap.",
        "changed_experts": ["ability", "pace", "suitability", "form", "uncertainty"],
        "apply": all_nonmarket_v3_signal,
    },
    "all_nonmarket_candidate": {
        "experiment_id": "all_nonmarket_candidate",
        "hypothesis": "Combined non-market V3 stack can close part of the market gap.",
        "changed_experts": ["ability", "pace", "suitability", "form", "uncertainty"],
        "apply": all_nonmarket_v3_signal,
    },
}


def run_no_market_v3_experiments(
    scored: pd.DataFrame,
    config: AppConfig,
    output_dir: str | Path,
    experiment_names: list[str] | None = None,
) -> list[dict[str, Any]]:
    selected = experiment_names or config.experiments.no_market_v3_enabled
    baseline = _summary(scored, "probability_no_market")
    market = _summary(scored, "probability_market") if "probability_market" in scored.columns else baseline
    active = _summary(scored, "probability") if "probability" in scored.columns else baseline
    if "expert_ability" in scored.columns:
        ability_only_frame = scored.copy()
        ability_only_frame["ability_only"] = _normalize_by_race(
            ability_only_frame,
            pd.to_numeric(ability_only_frame["expert_ability"], errors="coerce").fillna(0.0).clip(lower=1e-8),
        )
        ability_only = _summary(ability_only_frame, "ability_only")
    else:
        ability_only = baseline
    uniform = scored.copy()
    counts = uniform.groupby("race_id")["horse_id"].transform("count").clip(lower=1)
    uniform["uniform_probability"] = 1.0 / counts
    uniform_metrics = _summary(uniform, "uniform_probability")

    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for name in selected:
        variant = V3_VARIANTS.get(name)
        if variant is None:
            continue
        canonical_id = str(variant["experiment_id"])
        if canonical_id in seen_ids:
            continue
        seen_ids.add(canonical_id)
        metadata: dict[str, Any] = {}
        if canonical_id == "ood_penalty":
            ood_apply = cast(
                Callable[[pd.DataFrame, AppConfig], tuple[pd.Series, list[str], pd.Series, list[str]]],
                variant["apply"],
            )
            modified_probability, feature_names, confidence, reasons = ood_apply(scored.copy(), config)
            metadata = {
                "confidence_mean": float(confidence.mean()),
                "do_not_overtrust_reasons": reasons,
            }
        elif canonical_id == "all_nonmarket_candidate":
            all_apply = cast(
                Callable[[pd.DataFrame, AppConfig], tuple[pd.Series, list[str], dict[str, Any]]],
                variant["apply"],
            )
            modified_probability, feature_names, metadata = all_apply(scored.copy(), config)
        else:
            simple_apply = cast(
                Callable[[pd.DataFrame, AppConfig], tuple[pd.Series, list[str]]],
                variant["apply"],
            )
            modified_probability, feature_names = simple_apply(scored.copy(), config)
        leakage_failed = _uses_market_domain(feature_names)
        modified = scored.copy()
        modified["probability_no_market_candidate"] = _normalize_by_race(modified, modified_probability)
        metrics = _summary(modified, "probability_no_market_candidate")
        delta_log_loss = metrics["log_loss_mean"] - baseline["log_loss_mean"]
        delta_brier = metrics["brier"] - baseline["brier"]
        delta_top1 = metrics["top1_accuracy"] - baseline["top1_accuracy"]
        delta_top3 = metrics["top3_recall"] - baseline["top3_recall"]
        winner_rank_delta = metrics["winner_rank_mean"] - baseline["winner_rank_mean"]
        improved_slices, worsened_slices = _slice_change_summary(
            scored.assign(probability_no_market_baseline=scored["probability_no_market"]),
            modified,
            "probability_no_market_baseline",
            "probability_no_market_candidate",
        )
        recommendation = _recommendation(delta_log_loss, feature_names)
        rows.append(
            {
                "experiment_id": canonical_id,
                "hypothesis": str(variant["hypothesis"]),
                "baseline_metrics": baseline,
                "modified_metrics": metrics,
                "market_baseline": market,
                "active_baseline": active,
                "uniform_baseline": uniform_metrics,
                "ability_only_baseline": ability_only,
                "delta_log_loss": delta_log_loss,
                "delta_brier": delta_brier,
                "delta_top1": delta_top1,
                "delta_top3": delta_top3,
                "winner_rank_delta": winner_rank_delta,
                "improved_slices": improved_slices,
                "worsened_slices": worsened_slices,
                "changed_features": feature_names,
                "no_market_allowed_features": feature_names,
                "changed_experts": [str(item) for item in cast(list[object], variant["changed_experts"])],
                "leakage_check_result": "failed" if leakage_failed else "passed",
                "market_domain_used": False,
                "recommendation": recommendation,
                "result": (
                    "needs_data"
                    if recommendation == "needs_data"
                    else "improved"
                    if recommendation == "adopt"
                    else "worsened"
                    if recommendation == "reject"
                    else "neutral"
                ),
                "calibration_delta": 0.0,
                "metadata": metadata,
            }
        )
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(root / "no_market_v3_experiment_results.csv", index=False)
    (root / "no_market_v3_experiment_results.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    (root / "no_market_v3_experiment_report.md").write_text(
        "# No-market V3 Experiment Report\n\n"
        + "\n".join(
            f"- {row['experiment_id']}: delta_log_loss={row['delta_log_loss']:.6f}, recommendation={row['recommendation']}, leakage={row['leakage_check_result']}"
            for row in rows
        ),
        encoding="utf-8",
    )
    (root / "no_market_v3_experiment_report.html").write_text(
        "<!doctype html><html><body><h1>No-market V3 Experiment Report</h1>"
        + frame.to_html(index=False, border=1)
        + "</body></html>",
        encoding="utf-8",
    )
    return rows


def compare_no_market_v3(experiment_dir: str | Path) -> list[dict[str, Any]]:
    root = Path(experiment_dir)
    rows = json.loads((root / "no_market_v3_experiment_results.json").read_text(encoding="utf-8"))
    ordered = sorted(rows, key=lambda row: float(row.get("delta_log_loss", 0.0)))
    (root / "no_market_v3_comparison.json").write_text(
        json.dumps(ordered, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    (root / "no_market_v3_comparison.md").write_text(
        "# No-market V3 Comparison\n\n"
        + "\n".join(
            f"- {row['experiment_id']}: delta_log_loss={float(row.get('delta_log_loss', 0.0)):.6f}, recommendation={row.get('recommendation')}"
            for row in ordered
        ),
        encoding="utf-8",
    )
    (root / "no_market_v3_comparison.html").write_text(
        "<!doctype html><html><body><h1>No-market V3 Comparison</h1>"
        + pd.DataFrame(ordered).to_html(index=False, border=1)
        + "</body></html>",
        encoding="utf-8",
    )
    return ordered
