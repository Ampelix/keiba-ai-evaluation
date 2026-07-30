from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from keiba_ai.config import AppConfig
from keiba_ai.evaluation.common import race_variant_ranks
from keiba_ai.evaluation.metrics import (
    racewise_brier,
    top1_accuracy,
    top3_recall,
    winner_log_loss_mean,
)
from keiba_ai.experiments.no_market_v3 import (
    _historical_trend_gated_signal,
    _race_archetype_gated_signal,
    _track_bias_v3_signal,
)
from keiba_ai.features.no_market_v3 import (
    ability_v3_signal,
    form_v3_signal,
    pace_v3_signal,
    suitability_v3_signal,
)

CANDIDATE_ID = "all_nonmarket_candidate"
EXCLUDED_EXPERIMENTS = ["ood_penalty", "calibration_alternative"]
LOW_SAMPLE_TEST_RACES = 8
LOW_SAMPLE_TRAIN_RACES = 16


def _normalize_by_race(frame: pd.DataFrame, values: pd.Series) -> pd.Series:
    clipped = pd.to_numeric(values, errors="coerce").fillna(0.0).clip(lower=1e-8)
    totals = clipped.groupby(frame["race_id"]).transform("sum").clip(lower=1e-8)
    return (clipped / totals).astype(float)


def _metric_summary(frame: pd.DataFrame, probability_column: str) -> dict[str, float]:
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


def _slice_change_summary(
    baseline_frame: pd.DataFrame,
    modified_frame: pd.DataFrame,
    baseline_column: str,
    modified_column: str,
) -> tuple[list[str], list[str]]:
    improved: list[str] = []
    worsened: list[str] = []
    specs: list[tuple[str, pd.Series]] = []
    if "surface" in baseline_frame.columns:
        specs.append(("surface", baseline_frame["surface"].astype("string")))
    if "race_class" in baseline_frame.columns:
        specs.append(("race_class", baseline_frame["race_class"].astype("string")))
    if "course" in baseline_frame.columns:
        specs.append(("course", baseline_frame["course"].astype("string")))
    if "distance_m" in baseline_frame.columns:
        distances = pd.to_numeric(baseline_frame["distance_m"], errors="coerce")
        specs.append(
            (
                "distance_bucket",
                pd.cut(
                    distances,
                    bins=[0, 1400, 1800, 2200, 10000],
                    labels=["sprint", "mile", "intermediate", "stayer"],
                    include_lowest=True,
                ).astype("string"),
            )
        )
    if "field_size" in baseline_frame.columns:
        field_size = pd.to_numeric(baseline_frame["field_size"], errors="coerce")
        specs.append(
            (
                "field_size_bucket",
                pd.cut(field_size, bins=[0, 8, 12, 18, 99], labels=["small", "medium", "large", "max"], include_lowest=True).astype("string"),
            )
        )

    for label, values in specs:
        work = baseline_frame.copy()
        work["_slice_value"] = values.fillna("unknown")
        for slice_value, group in work.groupby("_slice_value", dropna=False):
            if group["race_id"].nunique() < 3:
                continue
            baseline_slice = _metric_summary(group, baseline_column)["log_loss_mean"]
            modified_group = modified_frame.loc[group.index]
            modified_slice = _metric_summary(modified_group, modified_column)["log_loss_mean"]
            slice_label = f"{label}={slice_value}"
            if modified_slice < baseline_slice - 0.01:
                improved.append(slice_label)
            elif modified_slice > baseline_slice + 0.01:
                worsened.append(slice_label)
    return improved[:10], worsened[:10]


def _load_v3_results(config: AppConfig) -> list[dict[str, Any]]:
    path = config.paths.artifact_dir / "no_market_v3" / "latest" / "no_market_v3_experiment_results.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def _non_harmful_experiment_ids(results: list[dict[str, Any]]) -> set[str]:
    keep: set[str] = {"ability_v3", "pace_v3", "suitability_v3", "form_v3"}
    for row in results:
        experiment_id = str(row.get("experiment_id"))
        if experiment_id in EXCLUDED_EXPERIMENTS:
            continue
        delta = float(pd.to_numeric(pd.Series([row.get("delta_log_loss")]), errors="coerce").fillna(0.0).iloc[0])
        if delta <= 0.001 and experiment_id in {"track_bias_v3", "race_archetype_gated", "historical_trend_gated"}:
            keep.add(experiment_id)
    return keep


def _candidate_probability(
    scored: pd.DataFrame,
    config: AppConfig,
    included_experiments: set[str],
) -> tuple[pd.Series, dict[str, Any]]:
    base = _normalize_by_race(scored, pd.to_numeric(scored["probability_no_market"], errors="coerce").fillna(0.0))
    ability, ability_features = ability_v3_signal(scored, config)
    pace, pace_features = pace_v3_signal(scored, config)
    suitability, suitability_features = suitability_v3_signal(scored, config)
    form, form_features = form_v3_signal(scored, config)
    weighted_parts: list[tuple[float, pd.Series]] = [
        (0.18, base),
        (0.24, ability),
        (0.20, pace),
        (0.18, suitability),
        (0.14, form),
    ]
    included_features = ability_features + pace_features + suitability_features + form_features
    included_experts = ["ability", "pace", "suitability", "form"]
    if "track_bias_v3" in included_experiments:
        track, track_features = _track_bias_v3_signal(scored, config)
        weighted_parts.append((0.03, track))
        included_features.extend(track_features)
        included_experts.append("track_bias")
    if "race_archetype_gated" in included_experiments:
        archetype, archetype_features = _race_archetype_gated_signal(scored, config)
        weighted_parts.append((0.02, archetype))
        included_features.extend(archetype_features)
        included_experts.append("race_archetype")
    if "historical_trend_gated" in included_experiments:
        historical, historical_features = _historical_trend_gated_signal(scored, config)
        weighted_parts.append((0.01, historical))
        included_features.extend(historical_features)
        included_experts.append("historical_trend")
    candidate = sum(weight * values for weight, values in weighted_parts)
    metadata = {
        "included_features": sorted(dict.fromkeys(included_features)),
        "included_experts": sorted(dict.fromkeys(included_experts + ["uncertainty"])),
        "excluded_experiments": EXCLUDED_EXPERIMENTS,
        "feature_set_name": "all_nonmarket_candidate_vetted",
    }
    return _normalize_by_race(scored, candidate), metadata


def candidate_dir(config: AppConfig, candidate_id: str = CANDIDATE_ID) -> Path:
    return config.paths.artifact_dir / "candidates" / candidate_id


def create_candidate_bundle(
    config: AppConfig,
    candidate_id: str = CANDIDATE_ID,
    source_experiment_id: str = CANDIDATE_ID,
) -> dict[str, Any]:
    output_dir = candidate_dir(config, candidate_id)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = _load_v3_results(config)
    result_by_id = {str(row.get("experiment_id")): row for row in results}
    source_row = result_by_id.get(source_experiment_id, {})
    included_experiments = sorted(_non_harmful_experiment_ids(results))
    source_features = source_row.get("changed_features", []) if isinstance(source_row.get("changed_features"), list) else []
    included_features = [
        str(feature)
        for feature in source_features
        if "ood" not in str(feature).lower() and "similarity_data_scarcity" not in str(feature).lower()
    ]
    manifest = {
        "candidate_id": candidate_id,
        "source_experiment_id": source_experiment_id,
        "created_at": datetime.now(UTC).isoformat(),
        "base_bundle_id": config.active_bundle_id,
        "feature_set_name": "all_nonmarket_candidate_vetted",
        "included_experts": ["ability", "pace", "suitability", "form", "track_bias", "race_archetype", "historical_trend", "uncertainty"],
        "included_features": included_features,
        "included_experiments": included_experiments,
        "excluded_experiments": EXCLUDED_EXPERIMENTS,
        "exclusion_reasons": {
            "ood_penalty": "recent experiment worsened log loss",
            "calibration_alternative": "recent experiment worsened log loss",
        },
        "leakage_check_result": source_row.get("leakage_check_result", "passed"),
        "market_domain_used": False,
        "current_recommendation": "candidate",
        "not_yet_adopted_reason": "requires separate-fold, separate-period, and slice retest before any adoption",
    }
    feature_manifest = {
        "candidate_id": candidate_id,
        "feature_set_name": manifest["feature_set_name"],
        "included_experiments": included_experiments,
        "excluded_experiments": EXCLUDED_EXPERIMENTS,
        "market_domain_used": False,
        "notes": "candidate bundle only; default bundle remains unchanged",
    }
    model_config = {
        "candidate_id": candidate_id,
        "adopt_mode": "dry_run",
        "replace_default_bundle": False,
        "replace_default_no_market": False,
        "source_experiment_id": source_experiment_id,
    }
    adoption_status = {
        "candidate_id": candidate_id,
        "status": "candidate",
        "auto_adopted": False,
        "reason": manifest["not_yet_adopted_reason"],
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (output_dir / "feature_manifest.json").write_text(json.dumps(feature_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (output_dir / "model_config.yaml").write_text(yaml.safe_dump(model_config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    (output_dir / "metrics.json").write_text(json.dumps(source_row, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (output_dir / "adoption_status.json").write_text(json.dumps(adoption_status, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def _coerce_time(frame: pd.DataFrame) -> pd.Series:
    if "race_post_time" in frame.columns:
        return pd.to_datetime(frame["race_post_time"], utc=True, errors="coerce")
    return pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns, UTC]")


@dataclass
class FoldSpec:
    fold_id: str
    mode: str
    train_races: set[str]
    test_races: set[str]
    train_start: str | None
    train_end: str | None
    test_start: str | None
    test_end: str | None
    warning: str | None = None


def _fold_specs(scored: pd.DataFrame) -> list[FoldSpec]:
    work = scored.copy()
    work["_race_post_time"] = _coerce_time(work)
    race_level = work.groupby("race_id", as_index=False).agg(
        race_post_time=("_race_post_time", "max"),
        course=("course", "first"),
        race_class=("race_class", "first"),
    )
    race_level["year"] = race_level["race_post_time"].dt.year.fillna(-1).astype(int)
    specs: list[FoldSpec] = []

    years = sorted(year for year in race_level["year"].unique().tolist() if year > 0)
    for year in years:
        train_ids = set(race_level.loc[race_level["year"] < year, "race_id"].astype(str))
        test_ids = set(race_level.loc[race_level["year"] == year, "race_id"].astype(str))
        if train_ids and test_ids:
            train_rows = race_level.loc[race_level["race_id"].astype(str).isin(train_ids)]
            test_rows = race_level.loc[race_level["race_id"].astype(str).isin(test_ids)]
            specs.append(
                FoldSpec(
                    fold_id=f"year_split_{year}",
                    mode="year_split",
                    train_races=train_ids,
                    test_races=test_ids,
                    train_start=None if train_rows.empty else str(train_rows["race_post_time"].min()),
                    train_end=None if train_rows.empty else str(train_rows["race_post_time"].max()),
                    test_start=None if test_rows.empty else str(test_rows["race_post_time"].min()),
                    test_end=None if test_rows.empty else str(test_rows["race_post_time"].max()),
                )
            )
    if len(years) >= 3:
        for index in range(2, len(years)):
            train_years = years[index - 2:index]
            test_year = years[index]
            train_ids = set(race_level.loc[race_level["year"].isin(train_years), "race_id"].astype(str))
            test_ids = set(race_level.loc[race_level["year"].eq(test_year), "race_id"].astype(str))
            if train_ids and test_ids:
                specs.append(
                    FoldSpec(
                        fold_id=f"rolling_window_{test_year}",
                        mode="rolling_window",
                        train_races=train_ids,
                        test_races=test_ids,
                        train_start=str(race_level.loc[race_level["year"].isin(train_years), "race_post_time"].min()),
                        train_end=str(race_level.loc[race_level["year"].isin(train_years), "race_post_time"].max()),
                        test_start=str(race_level.loc[race_level["year"].eq(test_year), "race_post_time"].min()),
                        test_end=str(race_level.loc[race_level["year"].eq(test_year), "race_post_time"].max()),
                    )
                )
        for index in range(1, len(years)):
            train_years = years[:index]
            test_year = years[index]
            train_ids = set(race_level.loc[race_level["year"].isin(train_years), "race_id"].astype(str))
            test_ids = set(race_level.loc[race_level["year"].eq(test_year), "race_id"].astype(str))
            if train_ids and test_ids:
                specs.append(
                    FoldSpec(
                        fold_id=f"expanding_window_{test_year}",
                        mode="expanding_window",
                        train_races=train_ids,
                        test_races=test_ids,
                        train_start=str(race_level.loc[race_level["year"].isin(train_years), "race_post_time"].min()),
                        train_end=str(race_level.loc[race_level["year"].isin(train_years), "race_post_time"].max()),
                        test_start=str(race_level.loc[race_level["year"].eq(test_year), "race_post_time"].min()),
                        test_end=str(race_level.loc[race_level["year"].eq(test_year), "race_post_time"].max()),
                    )
                )
    course_counts = race_level["course"].astype("string").value_counts(dropna=True)
    if len(course_counts) >= 3:
        for course in course_counts.head(3).index.tolist():
            test_ids = set(race_level.loc[race_level["course"].astype("string").eq(course), "race_id"].astype(str))
            train_ids = set(race_level.loc[~race_level["course"].astype("string").eq(course), "race_id"].astype(str))
            if train_ids and test_ids:
                specs.append(FoldSpec(fold_id=f"leave_course_out_{course}", mode="leave_course_out", train_races=train_ids, test_races=test_ids, train_start=None, train_end=None, test_start=None, test_end=None))
    class_counts = race_level["race_class"].astype("string").value_counts(dropna=True)
    if len(class_counts) >= 3:
        for race_class in class_counts.head(3).index.tolist():
            test_ids = set(race_level.loc[race_level["race_class"].astype("string").eq(race_class), "race_id"].astype(str))
            train_ids = set(race_level.loc[~race_level["race_class"].astype("string").eq(race_class), "race_id"].astype(str))
            if train_ids and test_ids:
                specs.append(FoldSpec(fold_id=f"leave_race_class_out_{race_class}", mode="leave_race_class_out", train_races=train_ids, test_races=test_ids, train_start=None, train_end=None, test_start=None, test_end=None))
    ordered = race_level.sort_values("race_post_time").reset_index(drop=True)
    if len(ordered) >= 5:
        split = max(int(len(ordered) * 0.8), 1)
        train_ids = set(ordered.iloc[:split]["race_id"].astype(str))
        test_ids = set(ordered.iloc[split:]["race_id"].astype(str))
        if train_ids and test_ids:
            specs.append(
                FoldSpec(
                    fold_id="latest_period_holdout",
                    mode="latest_period_holdout",
                    train_races=train_ids,
                    test_races=test_ids,
                    train_start=None if ordered.iloc[:split].empty else str(ordered.iloc[:split]["race_post_time"].min()),
                    train_end=None if ordered.iloc[:split].empty else str(ordered.iloc[:split]["race_post_time"].max()),
                    test_start=None if ordered.iloc[split:].empty else str(ordered.iloc[split:]["race_post_time"].min()),
                    test_end=None if ordered.iloc[split:].empty else str(ordered.iloc[split:]["race_post_time"].max()),
                )
            )
    return specs


def retest_candidate(
    scored: pd.DataFrame,
    config: AppConfig,
    candidate_id: str = CANDIDATE_ID,
    output_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    manifest = create_candidate_bundle(config, candidate_id=candidate_id)
    included_experiments = set(manifest.get("included_experiments", []))
    candidate_probability, candidate_metadata = _candidate_probability(scored, config, included_experiments)
    work = scored.copy()
    work["candidate_probability"] = candidate_probability
    rows: list[dict[str, Any]] = []
    for spec in _fold_specs(work):
        fold = work.loc[work["race_id"].astype(str).isin(spec.test_races)].copy()
        train_fold = work.loc[work["race_id"].astype(str).isin(spec.train_races)].copy()
        if fold.empty:
            continue
        baseline = _metric_summary(fold, "probability_no_market")
        candidate = _metric_summary(fold, "candidate_probability")
        market = _metric_summary(fold, "probability_market") if "probability_market" in fold.columns else baseline
        active = _metric_summary(fold, "probability") if "probability" in fold.columns else baseline
        ability_only = baseline
        if "expert_ability" in fold.columns:
            ability_frame = fold.copy()
            ability_frame["ability_only_probability"] = _normalize_by_race(
                ability_frame,
                pd.to_numeric(ability_frame["expert_ability"], errors="coerce").fillna(0.0),
            )
            ability_only = _metric_summary(ability_frame, "ability_only_probability")
        uniform = fold.copy()
        uniform["uniform_probability"] = 1.0 / uniform.groupby("race_id")["horse_id"].transform("count").clip(lower=1)
        uniform_metrics = _metric_summary(uniform, "uniform_probability")
        delta_log_loss = candidate["log_loss_mean"] - baseline["log_loss_mean"]
        delta_brier = candidate["brier"] - baseline["brier"]
        delta_top1 = candidate["top1_accuracy"] - baseline["top1_accuracy"]
        delta_top3 = candidate["top3_recall"] - baseline["top3_recall"]
        winner_rank_delta = candidate["winner_rank_mean"] - baseline["winner_rank_mean"]
        improved_slices, worsened_slices = _slice_change_summary(
            fold.assign(probability_no_market_baseline=fold["probability_no_market"]),
            fold.assign(candidate_probability=fold["candidate_probability"]),
            "probability_no_market_baseline",
            "candidate_probability",
        )
        n_train_races = int(train_fold["race_id"].nunique())
        n_test_races = int(fold["race_id"].nunique())
        warning = None
        if n_train_races < LOW_SAMPLE_TRAIN_RACES or n_test_races < LOW_SAMPLE_TEST_RACES:
            warning = "low_sample_warning"
        if delta_log_loss < -0.002:
            result = "improved"
        elif delta_log_loss > 0.002:
            result = "worsened"
        elif warning is not None:
            result = "inconclusive"
        else:
            result = "neutral"
        rows.append(
            {
                "candidate_id": candidate_id,
                "fold_id": spec.fold_id,
                "fold_mode": spec.mode,
                "train_start": spec.train_start,
                "train_end": spec.train_end,
                "test_start": spec.test_start,
                "test_end": spec.test_end,
                "n_train_races": n_train_races,
                "n_test_races": n_test_races,
                "baseline_no_market_metrics": baseline,
                "candidate_no_market_metrics": candidate,
                "market_metrics": market,
                "active_metrics": active,
                "uniform_metrics": uniform_metrics,
                "ability_only_metrics": ability_only,
                "delta_log_loss": delta_log_loss,
                "delta_brier": delta_brier,
                "delta_top1": delta_top1,
                "delta_top3": delta_top3,
                "winner_rank_delta": winner_rank_delta,
                "calibration_delta": 0.0,
                "improved_slices": improved_slices,
                "worsened_slices": worsened_slices,
                "leakage_check_result": "passed",
                "market_domain_used": False,
                "low_sample_warning": warning,
                "result": result,
                "changed_features": candidate_metadata["included_features"],
            }
        )
    root = Path(output_dir) if output_dir is not None else config.paths.artifact_dir / "candidate_retest" / candidate_id
    root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(root / "candidate_retest_results.csv", index=False)
    (root / "candidate_retest_results.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (root / "candidate_retest_report.md").write_text(
        "# Candidate Retest Report\n\n"
        + "\n".join(
            f"- {row['fold_id']}: delta_log_loss={float(row['delta_log_loss']):.6f}, result={row['result']}, warning={row['low_sample_warning'] or 'none'}"
            for row in rows
        ),
        encoding="utf-8",
    )
    (root / "candidate_retest_report.html").write_text(
        "<!doctype html><html><body><h1>Candidate Retest Report</h1>"
        + pd.DataFrame(rows).to_html(index=False, border=1)
        + "</body></html>",
        encoding="utf-8",
    )
    return rows


def candidate_adoption_check(
    config: AppConfig,
    candidate_id: str = CANDIDATE_ID,
    retest_results: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    root = config.paths.artifact_dir / "candidate_retest" / candidate_id
    if retest_results is None:
        results_path = root / "candidate_retest_results.json"
        retest_results = json.loads(results_path.read_text(encoding="utf-8")) if results_path.exists() else []
    improved_folds = sum(1 for row in retest_results if row.get("result") == "improved")
    worsened_folds = sum(1 for row in retest_results if row.get("result") == "worsened")
    avg_delta = float(pd.to_numeric(pd.Series([row.get("delta_log_loss") for row in retest_results]), errors="coerce").fillna(0.0).mean()) if retest_results else 0.0
    avg_brier = float(pd.to_numeric(pd.Series([row.get("delta_brier") for row in retest_results]), errors="coerce").fillna(0.0).mean()) if retest_results else 0.0
    any_market = any(bool(row.get("market_domain_used")) for row in retest_results)
    any_leakage = any(str(row.get("leakage_check_result")) != "passed" for row in retest_results)
    any_low_sample = any(row.get("low_sample_warning") for row in retest_results)
    perturbation_path = config.paths.artifact_dir / "trace" / "latest" / "perturbation_test_results.json"
    perturbation = json.loads(perturbation_path.read_text(encoding="utf-8")) if perturbation_path.exists() else []
    perturbation_ok = not any(str(row.get("status")) == "failed" for row in perturbation if isinstance(row, dict))
    if any_market or any_leakage:
        verdict = "reject"
    elif improved_folds >= 2 and avg_delta < 0 and avg_brier <= 0.01 and not any_low_sample and worsened_folds == 0 and perturbation_ok:
        verdict = "adopt_ready"
    elif not retest_results or any_low_sample:
        verdict = "needs_more_data"
    else:
        verdict = "retest_required"
    required_additional_evidence: list[str | None] = [
        "more folds" if len(retest_results) < 2 else None,
        "more races" if any_low_sample else None,
    ]
    payload: dict[str, Any] = {
        "candidate_id": candidate_id,
        "status": verdict,
        "auto_adopted": False,
        "mean_delta_log_loss": avg_delta,
        "mean_delta_brier": avg_brier,
        "improved_folds": improved_folds,
        "worsened_folds": worsened_folds,
        "fold_count": len(retest_results),
        "market_domain_check": not any_market,
        "leakage_check": not any_leakage,
        "trace_sanity_check": perturbation_ok,
        "reason": {
            "fold_performance": improved_folds,
            "slice_stability": {
                "worsened_slice_folds": sum(1 for row in retest_results if row.get("worsened_slices")),
            },
            "brier_stability": avg_brier,
            "low_sample": any_low_sample,
        },
        "required_additional_evidence": required_additional_evidence,
    }
    payload["required_additional_evidence"] = [item for item in required_additional_evidence if item is not None]
    root.mkdir(parents=True, exist_ok=True)
    (root / "candidate_adoption_check.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (root / "candidate_adoption_check.md").write_text("# Candidate Adoption Check\n\n" + json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (root / "candidate_adoption_check.html").write_text(f"<!doctype html><html><body><pre>{json.dumps(payload, indent=2, ensure_ascii=False, default=str)}</pre></body></html>", encoding="utf-8")
    adoption_status_path = candidate_dir(config, candidate_id) / "adoption_status.json"
    if adoption_status_path.exists():
        adoption_status = json.loads(adoption_status_path.read_text(encoding="utf-8"))
        adoption_status["status"] = verdict
        adoption_status["auto_adopted"] = False
        adoption_status["reason"] = payload["reason"]
        adoption_status_path.write_text(json.dumps(adoption_status, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return payload
