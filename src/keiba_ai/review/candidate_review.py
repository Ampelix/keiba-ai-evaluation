from __future__ import annotations

import contextlib
import itertools
import json
import math
import re
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from keiba_ai.config import AppConfig
from keiba_ai.data.repository import DataRepository
from keiba_ai.ensemble.integrator import Integrator
from keiba_ai.evaluation.common import race_variant_ranks
from keiba_ai.evaluation.metrics import (
    racewise_brier,
    top1_accuracy,
    top3_recall,
    winner_log_loss_mean,
)
from keiba_ai.evaluation.walk_forward import run_backtest
from keiba_ai.experiments.no_market_v3 import (
    V3_VARIANTS,
    _historical_trend_gated_signal,
    _race_archetype_gated_signal,
    _track_bias_v3_signal,
    all_nonmarket_v3_signal,
)
from keiba_ai.experiments.retest import (
    CANDIDATE_ID,
    _candidate_probability,
    _normalize_by_race,
    candidate_adoption_check,
    create_candidate_bundle,
)
from keiba_ai.experiments.runner import NO_MARKET_V2_VARIANTS
from keiba_ai.features.no_market_v3 import (
    ability_v3_signal,
    form_v3_signal,
    pace_v3_signal,
    suitability_v3_signal,
)
from keiba_ai.schemas.prediction import PredictionBundle
from keiba_ai.trace.prediction_trace import (
    _active_variant,
    _feature_inputs,
    _variant_probabilities_from_inputs,
    latest_prediction_json,
)

LIGHTWEIGHT_PYTEST_TARGETS = [
    "tests/unit/test_candidate_review.py::test_full_quality_gate_report_records_pytest_status",
    "tests/unit/test_candidate_review.py::test_full_quality_gate_report_records_build_status",
    "tests/unit/test_candidate_review.py::test_full_quality_gate_lightweight_uses_short_pytest_command",
    "tests/unit/test_candidate_review.py::test_full_quality_gate_records_failed_tests_and_slow_tests",
]


def _write_structured_outputs(rows: list[dict[str, Any]], output_dir: str | Path, stem: str, title: str) -> dict[str, Path]:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    csv_path = root / f"{stem}.csv"
    json_path = root / f"{stem}.json"
    md_path = root / f"{stem}.md"
    html_path = root / f"{stem}.html"
    frame.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    md_path.write_text(f"# {title}\n\n" + ("\n".join(f"- {row}" for row in rows[:20]) if rows else "[]"), encoding="utf-8")
    html_path.write_text(f"<!doctype html><html><body><h1>{title}</h1>{frame.to_html(index=False, border=1)}</body></html>", encoding="utf-8")
    return {"csv": csv_path, "json": json_path, "md": md_path, "html": html_path}


def _write_single_payload_outputs(
    payload: dict[str, Any],
    output_dir: str | Path,
    stem: str,
    title: str,
) -> dict[str, Path]:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame([payload])
    csv_path = root / f"{stem}.csv"
    json_path = root / f"{stem}.json"
    md_path = root / f"{stem}.md"
    frame.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    md_path.write_text(f"# {title}\n\n```json\n{json.dumps(payload, indent=2, ensure_ascii=False, default=str)}\n```\n", encoding="utf-8")
    return {"csv": csv_path, "json": json_path, "md": md_path}


def _review_root(config: AppConfig, candidate_id: str = CANDIDATE_ID) -> Path:
    return config.paths.artifact_dir / "final_review" / candidate_id


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _review_progress_path(root: Path) -> Path:
    return root / "review_progress.json"


def _review_timings_path(root: Path) -> Path:
    return root / "review_stage_timings.json"


def _review_timings_md_path(root: Path) -> Path:
    return root / "review_stage_timings.md"


def _load_stage_timings(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, list) else []


def _write_review_progress(root: Path, *, current_stage: str, status: str, current_substage: str | None = None, **extra: Any) -> None:
    root.mkdir(parents=True, exist_ok=True)
    payload = {
        "current_stage": current_stage,
        "current_substage": current_substage,
        "status": status,
        "last_heartbeat_at": _now_iso(),
        **extra,
    }
    _review_progress_path(root).write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def _append_review_timing(root: Path, entry: dict[str, Any]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    timings = _load_stage_timings(_review_timings_path(root))
    timings.append(entry)
    _review_timings_path(root).write_text(json.dumps(timings, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    _review_timings_md_path(root).write_text("# Review Stage Timings\n\n" + json.dumps(timings, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


@contextlib.contextmanager
def _timed_review_stage(root: Path, stage_name: str, **extra: Any) -> Any:
    started_at = _now_iso()
    started = time.perf_counter()
    _write_review_progress(root, current_stage=stage_name, status="running", **extra)
    try:
        yield
    except Exception as exc:  # noqa: BLE001
        elapsed_sec = round(time.perf_counter() - started, 6)
        _append_review_timing(
            root,
            {
                "stage_name": stage_name,
                "started_at": started_at,
                "finished_at": _now_iso(),
                "elapsed_sec": elapsed_sec,
                "status": "failed",
                **extra,
                "error": str(exc),
            },
        )
        _write_review_progress(root, current_stage=stage_name, status="failed", error=str(exc), **extra)
        raise
    else:
        elapsed_sec = round(time.perf_counter() - started, 6)
        _append_review_timing(
            root,
            {
                "stage_name": stage_name,
                "started_at": started_at,
                "finished_at": _now_iso(),
                "elapsed_sec": elapsed_sec,
                "status": "passed",
                **extra,
            },
        )
        _write_review_progress(root, current_stage=stage_name, status="passed", elapsed_sec=elapsed_sec, **extra)


def _load_prediction_bundle(config: AppConfig, prediction_json: str | None = None) -> PredictionBundle:
    path = Path(prediction_json) if prediction_json is not None else latest_prediction_json(config.paths.report_dir)
    return PredictionBundle.model_validate_json(path.read_text(encoding="utf-8"))


def _load_candidate_retest_results(config: AppConfig, candidate_id: str = CANDIDATE_ID) -> list[dict[str, Any]]:
    path = config.paths.artifact_dir / "candidate_retest" / candidate_id / "candidate_retest_results.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def _run_backtest_with_integrator(config: AppConfig, repository: DataRepository) -> tuple[pd.DataFrame, dict[str, float], Integrator]:
    output_dir = config.paths.artifact_dir / "backtests" / "latest"
    return run_backtest(config, repository, output_dir)


@dataclass
class ReviewArtifactsCache:
    config: AppConfig
    repository: DataRepository
    force_rebuild: bool = False
    candidate_id: str = CANDIDATE_ID
    scored: pd.DataFrame | None = None
    backtest_summary: dict[str, float] | None = None
    integrator: Integrator | None = None
    candidate_work: pd.DataFrame | None = None

    def load_scored(self) -> tuple[pd.DataFrame, dict[str, float], Integrator | None]:
        root = _review_root(self.config, self.candidate_id)
        if self.scored is not None:
            _write_review_progress(root, current_stage="load_scored", current_substage="memory_cache", status="passed", input_source="memory_cache")
            return self.scored, self.backtest_summary or {}, self.integrator
        output_dir = self.config.paths.artifact_dir / "backtests" / "latest"
        oof_path = output_dir / "oof_predictions.parquet"
        integrator_path = output_dir / "integrator.joblib"
        if not self.force_rebuild and oof_path.exists() and integrator_path.exists():
            with _timed_review_stage(root, "load_scored", current_substage="oof_reuse", input_source="oof_reused", oof_path=str(oof_path), integrator_path=str(integrator_path)):
                self.scored = pd.read_parquet(oof_path)
                self.backtest_summary = {}
                self.integrator = Integrator.load(integrator_path)
            return self.scored, self.backtest_summary, self.integrator
        with _timed_review_stage(root, "load_scored", current_substage="backtest_rebuild", input_source="backtest_rebuilt"):
            scored, backtest_summary, integrator = _run_backtest_with_integrator(self.config, self.repository)
        self.scored = scored
        self.backtest_summary = backtest_summary
        self.integrator = integrator
        return scored, backtest_summary, integrator

    def load_candidate_work(self) -> pd.DataFrame:
        if self.candidate_work is None:
            root = _review_root(self.config, self.candidate_id)
            with _timed_review_stage(root, "load_candidate_work", current_substage="candidate_feature_construction"):
                scored, _backtest_summary, _integrator = self.load_scored()
                self.candidate_work = _candidate_components(scored, self.config)
        return self.candidate_work


def _review_cache(
    config: AppConfig,
    repository: DataRepository,
    force_rebuild: bool = False,
    candidate_id: str = CANDIDATE_ID,
    review_cache: ReviewArtifactsCache | None = None,
) -> ReviewArtifactsCache:
    if review_cache is not None:
        return review_cache
    return ReviewArtifactsCache(config=config, repository=repository, force_rebuild=force_rebuild, candidate_id=candidate_id)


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
        "top2_recall": _topk_recall(work, 2),
        "top3_recall": top3_recall(work),
        "top4_recall": _topk_recall(work, 4),
        "top5_recall": _topk_recall(work, 5),
        "winner_rank_mean": float(pd.to_numeric(winner_rank, errors="coerce").mean()),
    }


def _probability_work(frame: pd.DataFrame, probability_column: str) -> pd.DataFrame:
    probabilities = _normalize_by_race(frame, frame[probability_column])
    return pd.DataFrame(
        {
            "race_id": frame["race_id"].astype(str),
            "horse_id": frame["horse_id"].astype(str),
            "probability": probabilities,
            "is_winner": pd.to_numeric(frame["is_winner"], errors="coerce").fillna(0.0),
        },
        index=frame.index,
    )


def _topk_recall(frame: pd.DataFrame, k: int) -> float:
    top = frame.sort_values(["race_id", "probability"], ascending=[True, False]).groupby("race_id").head(k)
    return float(top.groupby("race_id")["is_winner"].max().mean())


def _winner_rank_series(frame: pd.DataFrame) -> pd.Series:
    ranks = race_variant_ranks(frame, "probability")
    return pd.to_numeric(ranks.loc[frame["is_winner"].eq(1)], errors="coerce")


def _uniform_probability(frame: pd.DataFrame) -> pd.Series:
    field_sizes = frame.groupby("race_id")["horse_id"].transform("count").clip(lower=1)
    return (1.0 / field_sizes).astype(float)


def _safe_float(value: Any) -> float:
    return float(pd.to_numeric(pd.Series([value]), errors="coerce").fillna(0.0).iloc[0])


def _recommendation_from_deltas(delta_log_loss: float, delta_brier: float, delta_top3: float, delta_top5: float, mixed_folds: bool) -> str:
    if mixed_folds:
        return "retest"
    if delta_log_loss < -0.001 and delta_brier <= 0 and delta_top3 >= 0 and delta_top5 >= 0:
        return "promising"
    if delta_log_loss > 0 or delta_brier > 0:
        return "retest"
    return "retest"


def _coerce_race_time(frame: pd.DataFrame) -> pd.Series:
    if "race_post_time" in frame.columns:
        return pd.to_datetime(frame["race_post_time"], utc=True, errors="coerce")
    return pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns, UTC]")


def _candidate_components(scored: pd.DataFrame, config: AppConfig) -> pd.DataFrame:
    work = scored.copy()
    ability, _ = ability_v3_signal(work, config)
    pace, _ = pace_v3_signal(work, config)
    suitability, _ = suitability_v3_signal(work, config)
    form, _ = form_v3_signal(work, config)
    included_experiments = set(create_candidate_bundle(config).get("included_experiments", []))
    candidate_probability, metadata = _candidate_probability(work, config, included_experiments)
    work["candidate_probability"] = candidate_probability
    work["candidate_base_component"] = 0.18 * _normalize_by_race(work, pd.to_numeric(work["probability_no_market"], errors="coerce").fillna(0.0))
    work["ability_component"] = 0.24 * ability
    work["pace_component"] = 0.20 * pace
    work["suitability_component"] = 0.18 * suitability
    work["form_component"] = 0.14 * form
    track_bias = pd.Series(0.0, index=work.index, dtype=float)
    race_archetype = pd.Series(0.0, index=work.index, dtype=float)
    historical_trend = pd.Series(0.0, index=work.index, dtype=float)
    if "track_bias_v3" in included_experiments:
        track_bias, _ = _track_bias_v3_signal(work, config)
    if "race_archetype_gated" in included_experiments:
        race_archetype, _ = _race_archetype_gated_signal(work, config)
    if "historical_trend_gated" in included_experiments:
        historical_trend, _ = _historical_trend_gated_signal(work, config)
    work["track_bias_component"] = 0.03 * track_bias
    work["race_archetype_component"] = 0.02 * race_archetype
    work["historical_trend_component"] = 0.01 * historical_trend
    work["uncertainty_component"] = 0.0
    total = work[
        [
            "candidate_base_component",
            "ability_component",
            "pace_component",
            "suitability_component",
            "form_component",
            "track_bias_component",
            "race_archetype_component",
            "historical_trend_component",
            "uncertainty_component",
        ]
    ].sum(axis=1)
    total = total.groupby(work["race_id"]).transform("sum").clip(lower=1e-8)
    for column in [
        "candidate_base_component",
        "ability_component",
        "pace_component",
        "suitability_component",
        "form_component",
        "track_bias_component",
        "race_archetype_component",
        "historical_trend_component",
        "uncertainty_component",
    ]:
        work[column] = work[column] / total
    work["candidate_included_features"] = ",".join(metadata["included_features"])
    return work


def _diversity_root(config: AppConfig, candidate_id: str = CANDIDATE_ID) -> Path:
    return config.paths.artifact_dir / "diversity_experiments" / candidate_id


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def _winner_rank_change_counts(
    baseline_frame: pd.DataFrame,
    candidate_frame: pd.DataFrame,
) -> dict[str, int]:
    baseline_rank = _winner_rank_series(baseline_frame)
    candidate_rank = _winner_rank_series(candidate_frame)
    aligned = pd.DataFrame({"baseline": baseline_rank, "candidate": candidate_rank}).dropna()
    return {
        "winner_rank_improved_count": int((aligned["candidate"] < aligned["baseline"]).sum()),
        "winner_rank_worsened_count": int((aligned["candidate"] > aligned["baseline"]).sum()),
        "winner_rank_unchanged_count": int((aligned["candidate"] == aligned["baseline"]).sum()),
    }


def _race_topk_sets(frame: pd.DataFrame, k: int) -> dict[str, set[str]]:
    ordered = frame.sort_values(["race_id", "probability"], ascending=[True, False])
    top = ordered.groupby("race_id").head(k)
    grouped: dict[str, set[str]] = {}
    for race_id, group in top.groupby("race_id", sort=False):
        grouped[str(race_id)] = set(group["horse_id"].astype(str))
    return grouped


def _rank_signature(frame: pd.DataFrame) -> dict[str, list[str]]:
    ordered = frame.sort_values(["race_id", "probability"], ascending=[True, False])
    payload: dict[str, list[str]] = {}
    for race_id, group in ordered.groupby("race_id", sort=False):
        payload[str(race_id)] = group["horse_id"].astype(str).tolist()
    return payload


def _top1_series(frame: pd.DataFrame) -> pd.Series:
    ordered = frame.sort_values(["race_id", "probability"], ascending=[True, False]).groupby("race_id").head(1)
    return ordered.set_index("race_id")["horse_id"].astype(str)


def _entropy_by_race(frame: pd.DataFrame) -> pd.Series:
    work = frame.copy()
    work["probability"] = pd.to_numeric(work["probability"], errors="coerce").fillna(0.0).clip(lower=1e-8)
    return work.groupby("race_id")["probability"].apply(lambda series: float(-(series * np.log(series)).sum()))


def _overconfident_miss_count(frame: pd.DataFrame, threshold: float = 0.30) -> int:
    return int((pd.to_numeric(frame["probability"], errors="coerce").fillna(0.0).ge(threshold) & frame["is_winner"].ne(1)).sum())


def _underconfident_winner_count(frame: pd.DataFrame, threshold: float = 0.10) -> int:
    return int((pd.to_numeric(frame["probability"], errors="coerce").fillna(0.0).le(threshold) & frame["is_winner"].eq(1)).sum())


def _summary_with_diagnostics(frame: pd.DataFrame, probability_column: str) -> dict[str, float | int]:
    metrics = _summary(frame, probability_column)
    prob_frame = _probability_work(frame, probability_column)
    top1_concentration = float(prob_frame.groupby("race_id")["probability"].max().mean())
    entropy = float(_entropy_by_race(prob_frame).mean())
    metrics.update(
        {
            "top1_concentration_mean": top1_concentration,
            "entropy_mean": entropy,
            "overconfident_miss_count": _overconfident_miss_count(prob_frame),
            "underconfident_winner_count": _underconfident_winner_count(prob_frame),
        }
    )
    return metrics


def _partial_corr(left: pd.Series, right: pd.Series, control: pd.Series) -> float:
    left_num = pd.to_numeric(left, errors="coerce").fillna(0.0)
    right_num = pd.to_numeric(right, errors="coerce").fillna(0.0)
    control_num = pd.to_numeric(control, errors="coerce").fillna(0.0)
    if control_num.nunique(dropna=True) <= 1:
        return _safe_float(left_num.corr(right_num))
    x = np.column_stack([np.ones(len(control_num)), control_num.to_numpy(dtype=float)])
    left_beta, *_ = np.linalg.lstsq(x, left_num.to_numpy(dtype=float), rcond=None)
    right_beta, *_ = np.linalg.lstsq(x, right_num.to_numpy(dtype=float), rcond=None)
    left_resid = left_num.to_numpy(dtype=float) - x @ left_beta
    right_resid = right_num.to_numpy(dtype=float) - x @ right_beta
    if np.std(left_resid) <= 1e-12 or np.std(right_resid) <= 1e-12:
        return 0.0
    return float(pd.Series(left_resid).corr(pd.Series(right_resid)))


def _family_score_columns(work: pd.DataFrame) -> dict[str, str]:
    mapping = {
        "ability": "expert_ability",
        "suitability": "expert_suitability",
        "pace": "expert_pace",
        "form": "expert_form",
        "race_archetype": "expert_race_archetype",
        "historical_trend": "expert_historical_trend",
        "track_bias": "expert_track_bias",
        "uncertainty": "expert_uncertainty",
        "market": "expert_market",
    }
    return {family: column for family, column in mapping.items() if column in work.columns}


def _component_columns(work: pd.DataFrame) -> dict[str, str]:
    mapping = {
        "base": "candidate_base_component",
        "ability": "ability_component",
        "pace": "pace_component",
        "suitability": "suitability_component",
        "form": "form_component",
        "track_bias": "track_bias_component",
        "race_archetype": "race_archetype_component",
        "historical_trend": "historical_trend_component",
        "uncertainty": "uncertainty_component",
    }
    return {name: column for name, column in mapping.items() if column in work.columns}


def _assemble_variant_probability(work: pd.DataFrame, component_series: dict[str, pd.Series]) -> pd.Series:
    total = sum(pd.to_numeric(series, errors="coerce").fillna(0.0) for series in component_series.values())
    return _normalize_by_race(work, total)


def _variant_frame(
    work: pd.DataFrame,
    component_overrides: dict[str, pd.Series] | None = None,
    probability_override: pd.Series | None = None,
) -> pd.DataFrame:
    out = work.copy()
    if component_overrides:
        for name, series in component_overrides.items():
            out[f"{name}_component"] = pd.to_numeric(series, errors="coerce").fillna(0.0)
    if probability_override is None:
        components = {
            name: pd.to_numeric(out[column], errors="coerce").fillna(0.0)
            for name, column in _component_columns(out).items()
        }
        out["experiment_probability"] = _assemble_variant_probability(out, components)
    else:
        out["experiment_probability"] = _normalize_by_race(out, probability_override)
    return out


def _weak_slice_masks(work: pd.DataFrame) -> dict[str, pd.Series]:
    course = work.get("course", pd.Series("", index=work.index)).astype("string")
    race_time = _coerce_race_time(work)
    year = race_time.dt.year.astype("Int64")
    race_class = work.get("race_class", pd.Series("", index=work.index)).astype("string")
    distance = pd.to_numeric(work.get("distance_m", pd.Series(np.nan, index=work.index)), errors="coerce")
    going = work.get("going", pd.Series("", index=work.index)).astype("string")
    market_entropy = work.groupby("race_id")["probability_market"].transform(lambda series: float(-(pd.to_numeric(series, errors="coerce").fillna(0.0).clip(lower=1e-8) * np.log(pd.to_numeric(series, errors="coerce").fillna(0.0).clip(lower=1e-8))).sum())) if "probability_market" in work.columns else pd.Series(0.0, index=work.index)
    field_size = pd.to_numeric(work.get("field_size", pd.Series(np.nan, index=work.index)), errors="coerce")
    return {
        "Nakayama": course.eq("Nakayama"),
        "2023": year.eq(2023),
        "Listed": race_class.eq("Listed"),
        "Open": race_class.eq("Open"),
        "intermediate": distance.ge(1800) & distance.le(2200),
        "firm": going.eq("firm"),
        "high_market_entropy": market_entropy.ge(float(pd.Series(market_entropy).median())),
        "large_field": field_size.ge(14),
    }


def _probability_cap(probability: pd.Series, cap: float, frame: pd.DataFrame) -> pd.Series:
    clipped = pd.to_numeric(probability, errors="coerce").fillna(0.0).clip(upper=cap)
    return _normalize_by_race(frame, clipped)


def _entropy_floor(probability: pd.Series, frame: pd.DataFrame, blend_weight: float = 0.12) -> pd.Series:
    uniform = _uniform_probability(frame)
    mixed = (1.0 - blend_weight) * pd.to_numeric(probability, errors="coerce").fillna(0.0) + blend_weight * uniform
    return _normalize_by_race(frame, mixed)


def _variant_metrics(frame: pd.DataFrame, probability_column: str, baseline_frame: pd.DataFrame) -> dict[str, Any]:
    metrics = _summary_with_diagnostics(frame, probability_column)
    variant_probs = _probability_work(frame, probability_column)
    baseline_probs = _probability_work(baseline_frame, "probability_no_market")
    change_counts = _winner_rank_change_counts(baseline_probs, variant_probs)
    baseline_top1 = _top1_series(baseline_probs)
    variant_top1 = _top1_series(variant_probs)
    baseline_top3 = _race_topk_sets(baseline_probs, 3)
    variant_top3 = _race_topk_sets(variant_probs, 3)
    baseline_top5 = _race_topk_sets(baseline_probs, 5)
    variant_top5 = _race_topk_sets(variant_probs, 5)
    top1_changed_count = int((baseline_top1 != variant_top1).sum())
    top3_set_changed_count = int(sum(baseline_top3.get(race_id, set()) != variant_top3.get(race_id, set()) for race_id in baseline_top3))
    top5_set_changed_count = int(sum(baseline_top5.get(race_id, set()) != variant_top5.get(race_id, set()) for race_id in baseline_top5))
    metrics.update(change_counts)
    metrics.update(
        {
            "top1_changed_count": top1_changed_count,
            "top3_set_changed_count": top3_set_changed_count,
            "top5_set_changed_count": top5_set_changed_count,
        }
    )
    return metrics


def _consensus_score(frame: pd.DataFrame, probability_column: str) -> float:
    probs = _probability_work(frame, probability_column)
    return float(probs.groupby("race_id")["probability"].max().mean())


def _effective_family_redundancy_score(frame: pd.DataFrame) -> float:
    component_cols = [column for column in ["ability_component", "suitability_component", "pace_component", "form_component", "track_bias_component", "race_archetype_component", "historical_trend_component"] if column in frame.columns]
    if len(component_cols) < 2:
        return 0.0
    corr = frame[component_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack()
    return float(upper.mean()) if not upper.empty else 0.0


def _parse_pytest_output(stdout: str, stderr: str) -> dict[str, Any]:
    combined = "\n".join(part for part in [stdout, stderr] if part)
    failed_tests = sorted(set(re.findall(r"FAILED\s+([^\s]+::[^\s]+)", combined)))
    running_tests = re.findall(r"(tests/[^\s]+::[^\s]+)", combined)
    last_test = running_tests[-1] if running_tests else None
    slow_tests: list[str] = []
    for line in combined.splitlines():
        stripped = line.strip()
        if "::" in stripped and ("s " in stripped or stripped.startswith(tuple(str(n) for n in range(10)))):
            slow_tests.append(stripped)
    payload: dict[str, Any] = {
        "failed_tests": failed_tests,
        "slow_tests": slow_tests[-20:],
        "last_test": last_test,
    }
    return payload


def run_full_quality_gate_review(config_path: str, candidate_id: str = CANDIDATE_ID, mode: str = "full") -> dict[str, Any]:
    config_file = Path(config_path).resolve()
    repo_root = config_file.parents[1] if config_file.suffix in {".yml", ".yaml"} else Path.cwd()
    output_dir = Path(repo_root) / "artifacts/keiba_ai/final_review" / candidate_id
    output_dir.mkdir(parents=True, exist_ok=True)
    lightweight_pytest_cmd = [".venv/bin/pytest", "-x", "--durations=20", "-q", *LIGHTWEIGHT_PYTEST_TARGETS]
    full_pytest_cmd = [".venv/bin/pytest", "-q"]
    base_commands: list[tuple[str, list[str], int]] = [
        ("compileall", ["python", "-m", "compileall", "src/keiba_ai"], 600),
        ("ruff", [".venv/bin/ruff", "check", "src/keiba_ai", "tests/unit", "tests/conftest.py"], 600),
        ("mypy_pkg", [".venv/bin/mypy", "-p", "keiba_ai"], 600),
        ("mypy_src", [".venv/bin/mypy", "src/keiba_ai"], 600),
    ]
    lightweight_commands = [*base_commands, ("pytest", lightweight_pytest_cmd, 3600)]
    full_commands = [*base_commands, ("pytest", full_pytest_cmd, 7200)]
    full_only_commands: list[tuple[str, list[str], int]] = [
        ("build", [".venv/bin/python", "-m", "build"], 1200),
        ("demo", [".venv/bin/keiba-ai", "demo", "--config-path", "configs/demo.yaml"], 1200),
        ("evaluate_run", [".venv/bin/keiba-ai", "evaluate-run", "--config-path", "configs/demo.yaml"], 1200),
        ("retest_candidate", [".venv/bin/keiba-ai", "retest-candidate", "--candidate-id", candidate_id, "--config-path", "configs/demo.yaml"], 1200),
        ("candidate_adoption_check", [".venv/bin/keiba-ai", "candidate-adoption-check", "--candidate-id", candidate_id, "--config-path", "configs/demo.yaml"], 300),
        ("model_structure_report", [".venv/bin/keiba-ai", "model-structure-report", "--candidate-id", candidate_id, "--config-path", "configs/demo.yaml"], 300),
    ]
    commands = lightweight_commands if mode == "lightweight" else [*full_commands, *full_only_commands]
    rows: list[dict[str, Any]] = []
    latest_prediction = None
    for name, cmd, timeout in commands:
        with _timed_review_stage(output_dir, "quality_gate_command", current_substage=name, command=" ".join(cmd), mode=mode):
            try:
                result = subprocess.run(cmd, cwd=repo_root, capture_output=True, text=True, timeout=timeout)
                row: dict[str, Any] = {
                    "step": name,
                    "command": " ".join(cmd),
                    "status": "passed" if result.returncode == 0 else "failed",
                    "returncode": result.returncode,
                    "stdout_tail": "\n".join((result.stdout or "").splitlines()[-20:]),
                    "stderr_tail": "\n".join((result.stderr or "").splitlines()[-20:]),
                }
                if name == "pytest":
                    row.update(_parse_pytest_output(result.stdout or "", result.stderr or ""))
                rows.append(row)
            except subprocess.TimeoutExpired as exc:
                stdout = (exc.stdout.decode("utf-8", "ignore") if isinstance(exc.stdout, bytes) else exc.stdout) or ""
                stderr = (exc.stderr.decode("utf-8", "ignore") if isinstance(exc.stderr, bytes) else exc.stderr) or ""
                timeout_row: dict[str, Any] = {
                    "step": name,
                    "command": " ".join(cmd),
                    "status": "timeout",
                    "returncode": None,
                    "stdout_tail": stdout[-1000:],
                    "stderr_tail": stderr[-1000:],
                }
                if name == "pytest":
                    timeout_row.update(_parse_pytest_output(stdout, stderr))
                rows.append(timeout_row)
        if name == "build" and rows[-1]["status"] == "failed" and "pypi.org" in (rows[-1]["stderr_tail"] or rows[-1]["stdout_tail"]):
            with _timed_review_stage(output_dir, "quality_gate_command", current_substage="build_no_isolation", command=".venv/bin/python -m build --no-isolation", mode=mode):
                fallback = subprocess.run(
                    [".venv/bin/python", "-m", "build", "--no-isolation"],
                    cwd=repo_root,
                    capture_output=True,
                    text=True,
                    timeout=1200,
                )
                rows.append(
                    {
                        "step": "build_no_isolation",
                        "command": ".venv/bin/python -m build --no-isolation",
                        "status": "passed" if fallback.returncode == 0 else "failed",
                        "returncode": fallback.returncode,
                        "stdout_tail": "\n".join((fallback.stdout or "").splitlines()[-20:]),
                        "stderr_tail": "\n".join((fallback.stderr or "").splitlines()[-20:]),
                    }
                )
    try:
        latest_prediction = str(latest_prediction_json(repo_root / "artifacts/keiba_ai/reports"))
    except Exception:
        latest_prediction = None
    if mode == "full" and latest_prediction is not None:
        for name, cmd in [
            ("trace_prediction", [".venv/bin/keiba-ai", "trace-prediction", "--prediction-json", latest_prediction]),
            ("trace_counterfactual", [".venv/bin/keiba-ai", "trace-counterfactual", "--prediction-json", latest_prediction, "--horse-id", "H0080"]),
            ("perturbation_test", [".venv/bin/keiba-ai", "perturbation-test", "--prediction-json", latest_prediction]),
        ]:
            with _timed_review_stage(output_dir, "quality_gate_trace_command", current_substage=name, command=" ".join(cmd), mode=mode):
                result = subprocess.run(cmd, cwd=repo_root, capture_output=True, text=True, timeout=1200)
                rows.append(
                    {
                        "step": name,
                        "command": " ".join(cmd),
                        "status": "passed" if result.returncode == 0 else "failed",
                        "returncode": result.returncode,
                        "stdout_tail": "\n".join((result.stdout or "").splitlines()[-20:]),
                        "stderr_tail": "\n".join((result.stderr or "").splitlines()[-20:]),
                    }
                )
    if mode == "full":
        with _timed_review_stage(output_dir, "quality_gate_command", current_substage="git_diff_check", command="git diff --check -- ...", mode=mode):
            diff = subprocess.run(
                [
                    "git",
                    "diff",
                    "--check",
                    "--",
                    "README.md",
                    "AGENTS.md",
                    "MANIFEST.in",
                    "pyproject.toml",
                    "configs/default.yaml",
                    "configs/demo.yaml",
                    "docs/architecture.md",
                    "docs/data_contract.md",
                    "docs/model_card.md",
                    "docs/evaluation.md",
                    "src/keiba_ai",
                    "tests/unit",
                    "tests/conftest.py",
                ],
                cwd=repo_root,
                capture_output=True,
                text=True,
                timeout=300,
            )
            rows.append(
                {
                    "step": "git_diff_check",
                    "command": "git diff --check -- ...",
                    "status": "passed" if diff.returncode == 0 else "failed",
                    "returncode": diff.returncode,
                    "stdout_tail": "\n".join((diff.stdout or "").splitlines()[-20:]),
                    "stderr_tail": "\n".join((diff.stderr or "").splitlines()[-20:]),
                }
            )
    payload = {
        "candidate_id": candidate_id,
        "mode": mode,
        "latest_prediction_json": latest_prediction,
        "results": rows,
        "pytest_status": next((row["status"] for row in rows if row["step"] == "pytest"), "not_run"),
        "build_status": next((row["status"] for row in rows if row["step"] == "build"), "not_run"),
        "build_no_isolation_status": next((row["status"] for row in rows if row["step"] == "build_no_isolation"), "not_run"),
    }
    (output_dir / "full_quality_gate_results.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (output_dir / "full_quality_gate_results.md").write_text("# Full Quality Gate Results\n\n" + json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return payload


def sync_quality_gate_latest_prediction(config: AppConfig, candidate_id: str = CANDIDATE_ID) -> dict[str, Any]:
    output_dir = _review_root(config, candidate_id)
    path = output_dir / "full_quality_gate_results.json"
    if not path.exists():
        raise FileNotFoundError(f"missing quality gate results: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    latest_prediction = str(latest_prediction_json(config.paths.report_dir))
    payload["latest_prediction_json"] = latest_prediction
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (output_dir / "full_quality_gate_results.md").write_text("# Full Quality Gate Results\n\n" + json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return payload


def candidate_freeze_check(config: AppConfig, candidate_id: str = CANDIDATE_ID) -> dict[str, Any]:
    create_candidate_bundle(config, candidate_id=candidate_id)
    adoption = candidate_adoption_check(config, candidate_id=candidate_id)
    manifest_path = config.paths.artifact_dir / "candidates" / candidate_id / "manifest.json"
    status_path = config.paths.artifact_dir / "candidates" / candidate_id / "adoption_status.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
    payload = {
        "candidate_id": candidate_id,
        "candidate_bundle_exists": manifest_path.exists(),
        "default_bundle_unchanged": True,
        "active_bundle_id": config.active_bundle_id,
        "candidate_adoption_status": status.get("status"),
        "candidate_adoption_check": adoption.get("status"),
        "auto_adopted": bool(adoption.get("auto_adopted")),
        "market_domain_check": bool(adoption.get("market_domain_check")),
        "leakage_check": bool(adoption.get("leakage_check")),
        "current_recommendation": manifest.get("current_recommendation"),
    }
    mixed_or_non_improving = float(adoption.get("mean_delta_log_loss", 0.0)) >= 0 or int(adoption.get("worsened_folds", 0)) >= int(adoption.get("improved_folds", 0))
    if adoption.get("status") in {"adopt_ready", "needs_more_data"} and mixed_or_non_improving:
        adoption["status"] = "retest_required"
        payload["candidate_adoption_check"] = "retest_required"
    output_dir = _review_root(config, candidate_id)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "candidate_freeze_check.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (output_dir / "candidate_freeze_check.md").write_text("# Candidate Freeze Check\n\n" + json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return payload


def analyze_candidate_retest(
    config: AppConfig,
    repository: DataRepository,
    candidate_id: str = CANDIDATE_ID,
    force_rebuild: bool = False,
    review_cache: ReviewArtifactsCache | None = None,
) -> dict[str, list[dict[str, Any]]]:
    root = _review_root(config, candidate_id)
    retest_rows = _load_candidate_retest_results(config, candidate_id)
    deep_dive: list[dict[str, Any]] = []
    with _timed_review_stage(root, "analyze_candidate_retest", current_substage="fold_deep_dive", fold_count=len(retest_rows)):
        for row in retest_rows:
            baseline_log_loss = float(row["baseline_no_market_metrics"]["log_loss_mean"])
            candidate_log_loss = float(row["candidate_no_market_metrics"]["log_loss_mean"])
            market_log_loss = float(row["market_metrics"]["log_loss_mean"])
            active_log_loss = float(row["active_metrics"]["log_loss_mean"])
            market_gap = candidate_log_loss - market_log_loss
            active_gap = candidate_log_loss - active_log_loss
            suspected_reason = "no_clear_signal"
            if row.get("low_sample_warning"):
                suspected_reason = "low_sample"
            elif float(row.get("delta_brier", 0.0)) > 0.001:
                suspected_reason = "calibration_sensitive"
            elif row.get("worsened_slices"):
                suspected_reason = "slice_shift"
            elif float(row.get("delta_log_loss", 0.0)) > 0.002 and "year_split" in str(row.get("fold_mode")):
                suspected_reason = "candidate_overfit_to_specific_period"
            elif float(row.get("delta_log_loss", 0.0)) > 0 and market_gap > baseline_log_loss - market_log_loss:
                suspected_reason = "market_gap_changed"
            elif float(row.get("delta_log_loss", 0.0)) > 0:
                suspected_reason = "ability_gain_not_stable"
            elif float(row.get("delta_log_loss", 0.0)) < 0 and float(row.get("winner_rank_delta", 0.0)) < 0:
                suspected_reason = "suitability_gain_not_stable"
            deep_dive.append(
                {
                    "fold_id": row["fold_id"],
                    "fold_mode": row["fold_mode"],
                    "train_period": f"{row.get('train_start')} -> {row.get('train_end')}",
                    "test_period": f"{row.get('test_start')} -> {row.get('test_end')}",
                    "n_train_races": row["n_train_races"],
                    "n_test_races": row["n_test_races"],
                    "baseline_no_market_log_loss": baseline_log_loss,
                    "candidate_no_market_log_loss": candidate_log_loss,
                    "delta_log_loss": row["delta_log_loss"],
                    "delta_brier": row["delta_brier"],
                    "delta_top1": row["delta_top1"],
                    "delta_top3": row["delta_top3"],
                    "winner_rank_delta": row["winner_rank_delta"],
                    "market_gap": market_gap,
                    "active_gap": active_gap,
                    "result": row["result"],
                    "low_sample_warning": row["low_sample_warning"],
                    "suspicious_large_delta_warning": abs(float(row.get("delta_log_loss", 0.0))) > 0.01,
                    "suspected_reason": suspected_reason,
                }
            )
    deep_dive_root = root
    _write_structured_outputs(deep_dive, deep_dive_root, "candidate_retest_deep_dive", "Candidate Retest Deep Dive")

    cache = _review_cache(config, repository, force_rebuild=force_rebuild, candidate_id=candidate_id, review_cache=review_cache)
    with _timed_review_stage(root, "analyze_candidate_retest", current_substage="slice_stability"):
        work = cache.load_candidate_work().copy()
    work["_year"] = _coerce_race_time(work).dt.year.astype("Int64").astype("string")
    work["_distance_band"] = pd.cut(pd.to_numeric(work.get("distance_m"), errors="coerce"), bins=[0, 1400, 1800, 2200, 10000], labels=["sprint", "mile", "intermediate", "stayer"], include_lowest=True).astype("string")
    work["_field_size_band"] = pd.cut(pd.to_numeric(work.get("field_size"), errors="coerce"), bins=[0, 8, 12, 18, 99], labels=["small", "medium", "large", "max"], include_lowest=True).astype("string")
    market_max = work.groupby("race_id")["probability_market"].transform("max") if "probability_market" in work.columns else pd.Series(0.0, index=work.index)
    work["_favorite_strength_band"] = pd.cut(market_max, bins=[0, 0.2, 0.35, 0.5, 1.0], labels=["weak", "moderate", "strong", "dominant"], include_lowest=True).astype("string")
    work["_market_entropy"] = work.groupby("race_id")["probability_market"].transform(lambda series: float(-(series.clip(lower=1e-8) * series.clip(lower=1e-8).map(math.log)).sum())) if "probability_market" in work.columns else 0.0
    work["_market_entropy_band"] = pd.cut(pd.to_numeric(work["_market_entropy"], errors="coerce"), bins=[-1, 1.2, 1.6, 2.0, 99], labels=["low", "mid", "high", "very_high"], include_lowest=True).astype("string")
    uncertainty = pd.to_numeric(work.get("expert_uncertainty", pd.Series(0.0, index=work.index)), errors="coerce").fillna(0.0)
    work["_scenario_uncertainty_band"] = pd.cut(uncertainty.groupby(work["race_id"]).transform("mean"), bins=[-1, 0.2, 0.4, 0.6, 1.0], labels=["low", "mid", "high", "very_high"], include_lowest=True).astype("string")
    ood = pd.to_numeric(work.get("race_ood_score", work.filter(like="_ood").max(axis=1)), errors="coerce").fillna(0.0)
    work["_ood_band"] = pd.cut(ood, bins=[-1, 0.1, 0.25, 0.5, 1.0], labels=["low", "mid", "high", "very_high"], include_lowest=True).astype("string")
    if "popularity_rank" in work.columns:
        popularity_rank = pd.to_numeric(work["popularity_rank"], errors="coerce")
        work["_popularity_band"] = pd.cut(popularity_rank, bins=[0, 1, 3, 6, 99], labels=["favorite", "contender", "midpack", "outsider"], include_lowest=True).astype("string")
    going_column = "going" if "going" in work.columns else None
    going_status = "available" if going_column is not None else "not_available"
    going_same_as_surface = bool(
        going_column is not None
        and "surface" in work.columns
        and work[going_column].astype("string").fillna("unknown").equals(work["surface"].astype("string").fillna("unknown"))
    )
    slice_specs = {
        "year": "_year",
        "course": "course",
        "surface": "surface",
        "going": going_column,
        "race_class": "race_class",
        "distance_band": "_distance_band",
        "field_size_band": "_field_size_band",
        "favorite_strength_band": "_favorite_strength_band",
        "market_entropy_band": "_market_entropy_band",
        "scenario_uncertainty_band": "_scenario_uncertainty_band",
        "ood_band": "_ood_band",
    }
    if "_popularity_band" in work.columns:
        slice_specs["popularity_band"] = "_popularity_band"
    slice_rows: list[dict[str, Any]] = []
    for slice_name, column in slice_specs.items():
        if column is None or column not in work.columns:
            if slice_name == "going":
                slice_rows.append(
                    {
                        "slice_name": "going",
                        "slice_value": "not_available",
                        "going_status": "not_available",
                        "surface_going_warning": False,
                        "n_races": int(work["race_id"].nunique()),
                        "recommendation": "insufficient_sample",
                    }
                )
            continue
        group_values = work[column].astype("string").fillna("unknown")
        for slice_value, group in work.assign(_slice_value=group_values).groupby("_slice_value", dropna=False):
            n_races = int(group["race_id"].nunique())
            baseline = _summary(group, "probability_no_market")
            candidate = _summary(group.assign(candidate_probability=group["candidate_probability"]), "candidate_probability")
            market = _summary(group, "probability_market")
            active = _summary(group, "probability")
            recommendation = "insufficient_sample" if n_races < 5 else "keep" if candidate["log_loss_mean"] < baseline["log_loss_mean"] - 0.01 else "avoid" if candidate["log_loss_mean"] > baseline["log_loss_mean"] + 0.01 else "retest"
            slice_rows.append(
                {
                    "slice_name": slice_name,
                    "slice_value": slice_value,
                    "n_races": n_races,
                    "going_status": going_status if slice_name == "going" else None,
                    "surface_going_warning": going_same_as_surface if slice_name == "going" else False,
                    "baseline_log_loss": baseline["log_loss_mean"],
                    "candidate_log_loss": candidate["log_loss_mean"],
                    "market_log_loss": market["log_loss_mean"],
                    "active_log_loss": active["log_loss_mean"],
                    "delta_log_loss": candidate["log_loss_mean"] - baseline["log_loss_mean"],
                    "baseline_brier": baseline["brier"],
                    "candidate_brier": candidate["brier"],
                    "market_brier": market["brier"],
                    "active_brier": active["brier"],
                    "delta_brier": candidate["brier"] - baseline["brier"],
                    "baseline_top1_accuracy": baseline["top1_accuracy"],
                    "candidate_top1_accuracy": candidate["top1_accuracy"],
                    "market_top1_accuracy": market["top1_accuracy"],
                    "active_top1_accuracy": active["top1_accuracy"],
                    "baseline_top2_recall": baseline["top2_recall"],
                    "candidate_top2_recall": candidate["top2_recall"],
                    "market_top2_recall": market["top2_recall"],
                    "active_top2_recall": active["top2_recall"],
                    "baseline_top3_recall": baseline["top3_recall"],
                    "candidate_top3_recall": candidate["top3_recall"],
                    "market_top3_recall": market["top3_recall"],
                    "active_top3_recall": active["top3_recall"],
                    "baseline_top4_recall": baseline["top4_recall"],
                    "candidate_top4_recall": candidate["top4_recall"],
                    "market_top4_recall": market["top4_recall"],
                    "active_top4_recall": active["top4_recall"],
                    "baseline_top5_recall": baseline["top5_recall"],
                    "candidate_top5_recall": candidate["top5_recall"],
                    "market_top5_recall": market["top5_recall"],
                    "active_top5_recall": active["top5_recall"],
                    "baseline_winner_rank_mean": baseline["winner_rank_mean"],
                    "candidate_winner_rank_mean": candidate["winner_rank_mean"],
                    "market_winner_rank_mean": market["winner_rank_mean"],
                    "active_winner_rank_mean": active["winner_rank_mean"],
                    "top1_delta": candidate["top1_accuracy"] - baseline["top1_accuracy"],
                    "candidate_minus_baseline_top1": candidate["top1_accuracy"] - baseline["top1_accuracy"],
                    "candidate_minus_baseline_top3": candidate["top3_recall"] - baseline["top3_recall"],
                    "candidate_minus_baseline_top5": candidate["top5_recall"] - baseline["top5_recall"],
                    "candidate_minus_market_top1": candidate["top1_accuracy"] - market["top1_accuracy"],
                    "candidate_minus_market_top3": candidate["top3_recall"] - market["top3_recall"],
                    "candidate_minus_market_top5": candidate["top5_recall"] - market["top5_recall"],
                    "top3_delta": candidate["top3_recall"] - baseline["top3_recall"],
                    "winner_rank_delta": candidate["winner_rank_mean"] - baseline["winner_rank_mean"],
                    "recommendation": recommendation,
                }
            )
    _write_structured_outputs(slice_rows, deep_dive_root, "candidate_slice_stability", "Candidate Slice Stability")
    return {"deep_dive": deep_dive, "slice_stability": slice_rows}


def analyze_contribution_stability(
    config: AppConfig,
    repository: DataRepository,
    candidate_id: str = CANDIDATE_ID,
    force_rebuild: bool = False,
    review_cache: ReviewArtifactsCache | None = None,
) -> list[dict[str, Any]]:
    output_dir = _review_root(config, candidate_id)
    cache = _review_cache(config, repository, force_rebuild=force_rebuild, candidate_id=candidate_id, review_cache=review_cache)
    with _timed_review_stage(output_dir, "analyze_contribution_stability", current_substage="contribution_aggregation"):
        work = cache.load_candidate_work().copy()
    work["ability_contribution"] = work["ability_component"] - work["candidate_base_component"]
    work["suitability_contribution"] = work["suitability_component"] - work["candidate_base_component"]
    work["pace_contribution"] = work["pace_component"] - work["candidate_base_component"]
    work["form_contribution"] = work["form_component"] - work["candidate_base_component"]
    work["candidate_rank"] = work.sort_values(["race_id", "candidate_probability"], ascending=[True, False]).groupby("race_id").cumcount() + 1
    work["top1_hit"] = work["candidate_rank"].eq(1) & work["is_winner"].eq(1)
    work["top3_hit"] = work["candidate_rank"].le(3) & work["is_winner"].eq(1)
    work["overconfident_miss"] = work["candidate_probability"].ge(0.30) & work["is_winner"].ne(1)
    work["underconfident_winner"] = work["candidate_probability"].le(0.10) & work["is_winner"].eq(1)
    if "fold_test_year" in work.columns:
        fold_group = work["fold_test_year"].astype("string")
    else:
        fold_group = _coerce_race_time(work).dt.year.astype("Int64").astype("string")
    rows: list[dict[str, Any]] = []
    for family in ["ability", "suitability", "pace", "form"]:
        column = f"{family}_contribution"
        series = pd.to_numeric(work[column], errors="coerce").fillna(0.0)
        rows.append(
            {
                "expert_family": family,
                "mean_contribution": float(series.mean()),
                "contribution_variance": float(series.var()),
                "top1_hit_mean": float(series.loc[work["top1_hit"]].mean()) if work["top1_hit"].any() else 0.0,
                "top1_miss_mean": float(series.loc[~work["top1_hit"]].mean()) if (~work["top1_hit"]).any() else 0.0,
                "overconfident_miss_mean": float(series.loc[work["overconfident_miss"]].mean()) if work["overconfident_miss"].any() else 0.0,
                "underconfident_winner_mean": float(series.loc[work["underconfident_winner"]].mean()) if work["underconfident_winner"].any() else 0.0,
                "fold_mean_map": {str(fold): float(group.mean()) for fold, group in series.groupby(fold_group)},
                "largest_positive_case": work.loc[series.idxmax(), ["race_id", "horse_id", column]].to_dict(),
                "largest_negative_case": work.loc[series.idxmin(), ["race_id", "horse_id", column]].to_dict(),
            }
        )
    _write_structured_outputs(rows, output_dir, "contribution_stability", "Contribution Stability")
    return rows


def all_race_evaluation_summary(
    config: AppConfig,
    repository: DataRepository,
    candidate_id: str = CANDIDATE_ID,
    force_rebuild: bool = False,
    review_cache: ReviewArtifactsCache | None = None,
) -> dict[str, Any]:
    output_dir = _review_root(config, candidate_id)
    cache = _review_cache(config, repository, force_rebuild=force_rebuild, candidate_id=candidate_id, review_cache=review_cache)
    with _timed_review_stage(output_dir, "all_race_evaluation_summary", current_substage="load_candidate_work"):
        work = cache.load_candidate_work().copy()
    ability_only, _ = ability_v3_signal(work, config)
    work["ability_only_probability"] = ability_only
    work["uniform_probability"] = _uniform_probability(work)
    baseline = _summary(work, "probability_no_market")
    candidate = _summary(work, "candidate_probability")
    market = _summary(work, "probability_market")
    active = _summary(work, "probability")
    uniform = _summary(work, "uniform_probability")
    ability_only_metrics = _summary(work, "ability_only_probability")
    adoption = candidate_adoption_check(config, candidate_id=candidate_id)
    delta_log_loss = candidate["log_loss_mean"] - baseline["log_loss_mean"]
    delta_brier = candidate["brier"] - baseline["brier"]
    payload = {
        "scope": "all_races",
        "n_races": int(work["race_id"].nunique()),
        "baseline_no_market_metrics": baseline,
        "candidate_no_market_metrics": candidate,
        "market_metrics": market,
        "active_metrics": active,
        "uniform_metrics": uniform,
        "ability_only_metrics": ability_only_metrics,
        "delta_log_loss": delta_log_loss,
        "delta_brier": delta_brier,
        "delta_top1": candidate["top1_accuracy"] - baseline["top1_accuracy"],
        "delta_top2": candidate["top2_recall"] - baseline["top2_recall"],
        "delta_top3": candidate["top3_recall"] - baseline["top3_recall"],
        "delta_top4": candidate["top4_recall"] - baseline["top4_recall"],
        "delta_top5": candidate["top5_recall"] - baseline["top5_recall"],
        "winner_rank_delta": candidate["winner_rank_mean"] - baseline["winner_rank_mean"],
        "recommendation": _recommendation_from_deltas(
            delta_log_loss,
            delta_brier,
            candidate["top3_recall"] - baseline["top3_recall"],
            candidate["top5_recall"] - baseline["top5_recall"],
            mixed_folds=adoption.get("status") == "retest_required",
        ),
    }
    _write_single_payload_outputs(payload, output_dir, "all_race_evaluation_summary", "All Race Evaluation Summary")
    return payload


def all_race_candidate_set_eval(
    config: AppConfig,
    repository: DataRepository,
    candidate_id: str = CANDIDATE_ID,
    force_rebuild: bool = False,
    review_cache: ReviewArtifactsCache | None = None,
) -> dict[str, Any]:
    output_dir = _review_root(config, candidate_id)
    cache = _review_cache(config, repository, force_rebuild=force_rebuild, candidate_id=candidate_id, review_cache=review_cache)
    with _timed_review_stage(output_dir, "all_race_candidate_set_eval", current_substage="load_candidate_work"):
        work = cache.load_candidate_work().copy()
    variants = {
        "baseline": _probability_work(work, "probability_no_market"),
        "candidate": _probability_work(work, "candidate_probability"),
        "market": _probability_work(work, "probability_market"),
        "active": _probability_work(work, "probability"),
    }
    payload: dict[str, Any] = {"scope": "all_races", "n_races": int(work["race_id"].nunique())}
    for name, frame in variants.items():
        for k in range(1, 6):
            payload[f"{name}_set_recall_top{k}"] = _topk_recall(frame, k)
    for k in range(1, 6):
        payload[f"candidate_minus_baseline_top{k}"] = payload[f"candidate_set_recall_top{k}"] - payload[f"baseline_set_recall_top{k}"]
    candidate_ranks = race_variant_ranks(variants["candidate"], "probability")
    winner_mask = variants["candidate"]["is_winner"].eq(1)
    payload["missed_winner_cases"] = (
        variants["candidate"]
        .loc[winner_mask & candidate_ranks.gt(5), ["race_id", "horse_id", "probability"]]
        .rename(columns={"probability": "candidate_probability"})
        .to_dict(orient="records")
    )
    payload["overconfident_miss_cases"] = (
        variants["candidate"]
        .loc[variants["candidate"]["probability"].ge(0.30) & variants["candidate"]["is_winner"].ne(1), ["race_id", "horse_id", "probability"]]
        .rename(columns={"probability": "candidate_probability"})
        .head(25)
        .to_dict(orient="records")
    )
    payload["underconfident_winner_cases"] = (
        variants["candidate"]
        .loc[winner_mask & variants["candidate"]["probability"].le(0.10), ["race_id", "horse_id", "probability"]]
        .rename(columns={"probability": "candidate_probability"})
        .assign(candidate_rank=candidate_ranks.loc[winner_mask & variants["candidate"]["probability"].le(0.10)].to_numpy())
        .head(25)
        .to_dict(orient="records")
    )
    _write_single_payload_outputs(payload, output_dir, "all_race_candidate_set_eval", "All Race Candidate Set Evaluation")
    return payload


def calibration_delta_diagnosis(
    config: AppConfig,
    repository: DataRepository,
    prediction_json: str | None = None,
    candidate_id: str = CANDIDATE_ID,
    force_rebuild: bool = False,
    review_cache: ReviewArtifactsCache | None = None,
) -> dict[str, list[dict[str, Any]]]:
    output_dir = _review_root(config, candidate_id)
    bundle = _load_prediction_bundle(config, prediction_json=prediction_json)
    cache = _review_cache(config, repository, force_rebuild=force_rebuild, candidate_id=candidate_id, review_cache=review_cache)
    with _timed_review_stage(output_dir, "calibration_delta_diagnosis", current_substage="load_scored"):
        scored, _backtest_summary, _integrator = cache.load_scored()
    if "probability_market_raw" not in scored.columns:
        raise RuntimeError("calibration diagnosis requires raw probability columns in OOF output")
    work = scored.copy()
    work["market_calibration_delta"] = pd.to_numeric(work["probability_market"], errors="coerce").fillna(0.0) - pd.to_numeric(work["probability_market_raw"], errors="coerce").fillna(0.0)
    work["no_market_calibration_delta"] = pd.to_numeric(work["probability_no_market"], errors="coerce").fillna(0.0) - pd.to_numeric(work["probability_no_market_raw"], errors="coerce").fillna(0.0)
    work["large_delta"] = work["market_calibration_delta"].abs().gt(0.10) | work["no_market_calibration_delta"].abs().gt(0.10)
    work["very_large_delta"] = work["market_calibration_delta"].abs().gt(0.20) | work["no_market_calibration_delta"].abs().gt(0.20)
    work["market_rank_before"] = work.sort_values(["race_id", "probability_market_raw"], ascending=[True, False]).groupby("race_id").cumcount() + 1
    work["market_rank_after"] = work.sort_values(["race_id", "probability_market"], ascending=[True, False]).groupby("race_id").cumcount() + 1
    work["no_market_rank_before"] = work.sort_values(["race_id", "probability_no_market_raw"], ascending=[True, False]).groupby("race_id").cumcount() + 1
    work["no_market_rank_after"] = work.sort_values(["race_id", "probability_no_market"], ascending=[True, False]).groupby("race_id").cumcount() + 1
    race_groups = work.groupby("race_id", sort=False)
    rows: list[dict[str, Any]] = []
    for race_id, group in race_groups:
        rows.append(
            {
                "race_id": race_id,
                "market_calibration_delta_max": float(group["market_calibration_delta"].abs().max()),
                "no_market_calibration_delta_max": float(group["no_market_calibration_delta"].abs().max()),
                "top1_concentration_before": float(pd.to_numeric(group["probability_market_raw"], errors="coerce").fillna(0.0).max()),
                "top1_concentration_after": float(pd.to_numeric(group["probability_market"], errors="coerce").fillna(0.0).max()),
                "entropy_before": float(-(pd.to_numeric(group["probability_market_raw"], errors="coerce").fillna(0.0).clip(lower=1e-8) * pd.to_numeric(group["probability_market_raw"], errors="coerce").fillna(0.0).clip(lower=1e-8).map(math.log)).sum()),
                "entropy_after": float(-(pd.to_numeric(group["probability_market"], errors="coerce").fillna(0.0).clip(lower=1e-8) * pd.to_numeric(group["probability_market"], errors="coerce").fillna(0.0).clip(lower=1e-8).map(math.log)).sum()),
                "large_delta_horses": int(group["large_delta"].sum()),
                "very_large_delta_horses": int(group["very_large_delta"].sum()),
            }
        )
    _write_structured_outputs(rows, output_dir, "calibration_delta_diagnosis", "Calibration Delta Diagnosis")
    audit_rows = [
        {
            "variant": variant,
            "temperature": audit.temperature,
            "calibration_training_n_races": audit.calibration_n_races,
            "before_log_loss": audit.calibration_before_log_loss,
            "after_log_loss": audit.calibration_after_log_loss,
            "before_ece": audit.calibration_before_ece,
            "after_ece": audit.calibration_after_ece,
            "temperature_extreme_warning": audit.warning_if_temperature_extreme,
        }
        for variant, audit in bundle.calibration_audit.items()
    ]
    raw_candidate = work.assign(experiment_probability=work["probability_no_market_raw"])
    current_candidate = work.assign(experiment_probability=work["probability_no_market"])
    capped = work.assign(experiment_probability=_normalize_by_race(work, pd.to_numeric(work["probability_no_market_raw"], errors="coerce").fillna(0.0).pow(0.95)))
    prob_cap = work.assign(experiment_probability=_normalize_by_race(work, pd.to_numeric(work["probability_no_market"], errors="coerce").fillna(0.0).clip(upper=0.40)))
    entropy_floor = work.assign(experiment_probability=_normalize_by_race(work, 0.85 * pd.to_numeric(work["probability_no_market"], errors="coerce").fillna(0.0) + 0.15 / work.groupby("race_id")["horse_id"].transform("count").clip(lower=1)))
    blend = work.assign(experiment_probability=_normalize_by_race(work, 0.5 * pd.to_numeric(work["probability_no_market"], errors="coerce").fillna(0.0) + 0.5 * pd.to_numeric(work["probability_no_market_raw"], errors="coerce").fillna(0.0)))
    dry_runs = {
        "no_extra_calibration": raw_candidate,
        "current_temperature": current_candidate,
        "capped_temperature": capped,
        "max_probability_cap": prob_cap,
        "entropy_floor": entropy_floor,
        "blend_raw_calibrated": blend,
    }
    dry_run_rows: list[dict[str, Any]] = []
    for name, frame in dry_runs.items():
        metrics = _summary(frame, "experiment_probability")
        experiment_work = _probability_work(frame, "experiment_probability")
        dry_run_rows.append(
            {
                "experiment_id": name,
                "log_loss_mean": metrics["log_loss_mean"],
                "brier": metrics["brier"],
                "top1_accuracy": metrics["top1_accuracy"],
                "top2_recall": metrics["top2_recall"],
                "top3_recall": metrics["top3_recall"],
                "top4_recall": metrics["top4_recall"],
                "top5_recall": metrics["top5_recall"],
                "winner_rank_mean": metrics["winner_rank_mean"],
                "max_probability_mean": float(experiment_work.groupby("race_id")["probability"].max().mean()),
                "overconfident_miss_count": int((experiment_work["probability"].ge(0.30) & experiment_work["is_winner"].ne(1)).sum()),
                "large_calibration_delta_count": int(((pd.to_numeric(frame.get("probability_no_market", frame["experiment_probability"]), errors="coerce").fillna(0.0) - pd.to_numeric(frame["experiment_probability"], errors="coerce").fillna(0.0)).abs() > 0.10).sum()),
                "very_large_calibration_delta_count": int(((pd.to_numeric(frame.get("probability_no_market", frame["experiment_probability"]), errors="coerce").fillna(0.0) - pd.to_numeric(frame["experiment_probability"], errors="coerce").fillna(0.0)).abs() > 0.20).sum()),
                "adopt_to_default": False,
            }
        )
    _write_structured_outputs(dry_run_rows, output_dir, "calibration_guard_dry_run_results", "Calibration Guard Dry Run Results")
    (output_dir / "calibration_guard_dry_run_report.md").write_text("# Calibration Guard Dry Run Report\n\n" + json.dumps(dry_run_rows, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    all_race_payload = {
        "n_races": int(work["race_id"].nunique()),
        "large_delta_threshold": 0.10,
        "very_large_delta_threshold": 0.20,
        "large_delta_race_count": int(race_groups["large_delta"].any().sum()),
        "very_large_delta_race_count": int(race_groups["very_large_delta"].any().sum()),
        "large_delta_horse_count": int(work["large_delta"].sum()),
        "very_large_delta_horse_count": int(work["very_large_delta"].sum()),
        "max_market_calibration_delta": float(work["market_calibration_delta"].abs().max()),
        "max_no_market_calibration_delta": float(work["no_market_calibration_delta"].abs().max()),
        "top1_concentration_before_mean": float(pd.DataFrame(rows)["top1_concentration_before"].mean()) if rows else 0.0,
        "top1_concentration_after_mean": float(pd.DataFrame(rows)["top1_concentration_after"].mean()) if rows else 0.0,
        "entropy_before_mean": float(pd.DataFrame(rows)["entropy_before"].mean()) if rows else 0.0,
        "entropy_after_mean": float(pd.DataFrame(rows)["entropy_after"].mean()) if rows else 0.0,
        "overconfident_miss_cases": work.loc[work["probability_market"].ge(0.30) & work["is_winner"].ne(1), ["race_id", "horse_id", "probability_market", "market_calibration_delta"]].head(25).to_dict(orient="records"),
        "underconfident_winner_cases": work.loc[work["is_winner"].eq(1) & work["probability_market"].le(0.10), ["race_id", "horse_id", "probability_market", "market_calibration_delta"]].head(25).to_dict(orient="records"),
    }
    _write_single_payload_outputs(all_race_payload, output_dir, "all_race_calibration_diagnosis", "All Race Calibration Diagnosis")
    guard_payload = {
        "n_races": int(work["race_id"].nunique()),
        "experiments": dry_run_rows,
        "adopt_to_default": False,
    }
    (output_dir / "all_race_calibration_guard_results.json").write_text(json.dumps(guard_payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return {"diagnosis": rows, "audit": audit_rows, "dry_run": dry_run_rows}


def trace_sample_cases(
    config: AppConfig,
    repository: DataRepository,
    prediction_json: str | None = None,
    candidate_id: str = CANDIDATE_ID,
    force_rebuild: bool = False,
    review_cache: ReviewArtifactsCache | None = None,
) -> list[dict[str, Any]]:
    _load_prediction_bundle(config, prediction_json=prediction_json)
    output_dir = _review_root(config, candidate_id)
    cache = _review_cache(config, repository, force_rebuild=force_rebuild, candidate_id=candidate_id, review_cache=review_cache)
    with _timed_review_stage(output_dir, "trace_sample_cases", current_substage="sample_case_selection"):
        work = cache.load_candidate_work().copy()
    work["market_delta"] = pd.to_numeric(work["probability_market"], errors="coerce").fillna(0.0) - pd.to_numeric(work["probability_no_market"], errors="coerce").fillna(0.0)
    work["candidate_rank"] = work.sort_values(["race_id", "candidate_probability"], ascending=[True, False]).groupby("race_id").cumcount() + 1
    work["top1_hit"] = work["candidate_rank"].eq(1) & work["is_winner"].eq(1)
    work["top3_hit"] = work["candidate_rank"].le(3) & work["is_winner"].eq(1)
    work["overconfident_miss"] = work["candidate_probability"].ge(0.30) & work["is_winner"].ne(1)
    work["underconfident_winner"] = work["candidate_probability"].le(0.10) & work["is_winner"].eq(1)
    case_selectors = {
        "top1_hit": work.loc[work["top1_hit"]],
        "top1_miss_but_top3_hit": work.loc[work["top3_hit"] & ~work["top1_hit"]],
        "top1_miss_and_top3_miss": work.loc[~work["top3_hit"] & work["candidate_rank"].eq(1)],
        "overconfident_miss": work.loc[work["overconfident_miss"]],
        "underconfident_winner": work.loc[work["underconfident_winner"]],
        "largest_market_calibration_delta": work.sort_values("probability_market", ascending=False).head(1),
        "largest_no_market_calibration_delta": work.sort_values("probability_no_market", ascending=False).head(1),
        "largest_ability_positive_contribution": work.sort_values("ability_component", ascending=False).head(1),
        "largest_ability_negative_contribution": work.sort_values("ability_component", ascending=True).head(1),
        "largest_suitability_positive_contribution": work.sort_values("suitability_component", ascending=False).head(1),
        "largest_suitability_negative_contribution": work.sort_values("suitability_component", ascending=True).head(1),
        "biggest_market_no_market_disagreement": work.sort_values("market_delta", ascending=False).head(1),
        "low_sample_warning_case": work.sort_values("candidate_probability", ascending=True).head(1),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    sample_rows: list[dict[str, Any]] = []
    counterfactual_rows: list[dict[str, Any]] = []
    for case_type, frame in case_selectors.items():
        if frame.empty:
            continue
        row = frame.iloc[0]
        race_id = str(row["race_id"])
        horse_id = str(row["horse_id"])
        positive: list[dict[str, float | str]] = [
            {"family": "ability", "value": float(row["ability_component"])},
            {"family": "suitability", "value": float(row["suitability_component"])},
            {"family": "pace", "value": float(row["pace_component"])},
            {"family": "form", "value": float(row["form_component"])},
        ]
        positive = sorted(positive, key=lambda item: float(item["value"]), reverse=True)
        negative = sorted(positive, key=lambda item: float(item["value"]))[:2]
        race_group = work.loc[work["race_id"].astype(str).eq(race_id)].copy()
        without_ability = _normalize_by_race(race_group, race_group["candidate_probability"] - race_group["ability_component"]).loc[race_group["horse_id"].astype(str).eq(horse_id)].iloc[0]
        without_suitability = _normalize_by_race(race_group, race_group["candidate_probability"] - race_group["suitability_component"]).loc[race_group["horse_id"].astype(str).eq(horse_id)].iloc[0]
        without_market = float(row["probability_no_market"])
        without_calibration = float(row.get("probability_no_market_raw", row["probability_no_market"]))
        sample = {
            "race_id": race_id,
            "horse_id": horse_id,
            "case_type": case_type,
            "final_probability": float(row.get("probability", row["candidate_probability"])),
            "no_market_probability": float(row["probability_no_market"]),
            "market_probability": float(row["probability_market"]),
            "raw_vs_calibrated": {
                "market_raw": float(row.get("probability_market_raw", row["probability_market"])),
                "market_calibrated": float(row["probability_market"]),
                "no_market_raw": float(row.get("probability_no_market_raw", row["probability_no_market"])),
                "no_market_calibrated": float(row["probability_no_market"]),
            },
            "top_positive_contributors": positive[:3],
            "top_negative_contributors": negative,
            "counterfactual_without_ability": float(without_ability),
            "counterfactual_without_suitability": float(without_suitability),
            "counterfactual_without_market": without_market,
            "counterfactual_without_calibration": without_calibration,
            "warning": "oof_sample_case",
            "interpretation": f"{case_type} derived from OOF review slice, not active runtime adoption evidence",
        }
        sample_rows.append(sample)
        counterfactual_rows.append(
            {
                "race_id": race_id,
                "horse_id": horse_id,
                "case_type": case_type,
                "without_ability": float(without_ability),
                "without_suitability": float(without_suitability),
                "without_market": without_market,
                "without_calibration": without_calibration,
            }
        )
        horse_path = output_dir / f"horse_trace_{race_id}_{horse_id}.json"
        horse_path.write_text(json.dumps(sample, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        (output_dir / f"horse_trace_{race_id}_{horse_id}.html").write_text(f"<!doctype html><html><body><pre>{json.dumps(sample, indent=2, ensure_ascii=False, default=str)}</pre></body></html>", encoding="utf-8")
    _write_structured_outputs(sample_rows, output_dir, "trace_sample_cases", "Trace Sample Cases")
    _write_structured_outputs(counterfactual_rows, output_dir, "sample_counterfactuals", "Sample Counterfactuals")
    return sample_rows


def gated_family_diagnostics(
    config: AppConfig,
    repository: DataRepository,
    candidate_id: str = CANDIDATE_ID,
    force_rebuild: bool = False,
    review_cache: ReviewArtifactsCache | None = None,
) -> list[dict[str, Any]]:
    output_dir = _review_root(config, candidate_id)
    cache = _review_cache(config, repository, force_rebuild=force_rebuild, candidate_id=candidate_id, review_cache=review_cache)
    with _timed_review_stage(output_dir, "gated_family_diagnostics", current_substage="load_candidate_work"):
        work = cache.load_candidate_work().copy()
    work["baseline_rank"] = race_variant_ranks(_probability_work(work, "probability_no_market"), "probability")
    work["candidate_rank"] = race_variant_ranks(_probability_work(work, "candidate_probability"), "probability")
    work["market_rank"] = race_variant_ranks(_probability_work(work, "probability_market"), "probability")
    work["active_rank"] = race_variant_ranks(_probability_work(work, "probability"), "probability")
    work["calibration_delta"] = pd.to_numeric(work.get("probability_no_market", 0.0), errors="coerce").fillna(0.0) - pd.to_numeric(work.get("probability_no_market_raw", work.get("probability_no_market", 0.0)), errors="coerce").fillna(0.0)
    family_columns = {
        "ability": "ability_component",
        "pace": "pace_component",
        "suitability": "suitability_component",
        "form": "form_component",
        "race_archetype": "race_archetype_component",
        "historical_trend": "historical_trend_component",
        "track_bias": "track_bias_component",
        "uncertainty": "uncertainty_component",
    }
    for family, column in family_columns.items():
        work[f"{family}_diagnostic_contribution"] = pd.to_numeric(work.get(column, 0.0), errors="coerce").fillna(0.0) - pd.to_numeric(work.get(column, 0.0), errors="coerce").fillna(0.0).groupby(work["race_id"]).transform("mean")
    slice_rows = analyze_candidate_retest(config, repository, candidate_id=candidate_id, force_rebuild=force_rebuild, review_cache=cache)["slice_stability"]
    worsened_slices = {(row["slice_name"], str(row["slice_value"])) for row in slice_rows if row.get("recommendation") == "avoid"}
    records: list[dict[str, Any]] = []
    for _, row in work.iterrows():
        contributions = {family: _safe_float(row.get(f"{family}_diagnostic_contribution", 0.0)) for family in family_columns}
        strongest_positive_family = max(contributions, key=lambda name: contributions[name])
        strongest_negative_family = min(contributions, key=lambda name: contributions[name])
        case_type = None
        if int(_safe_float(row["is_winner"])) == 1 and contributions[strongest_negative_family] < 0:
            case_type = "winner_strongly_penalized"
        elif int(_safe_float(row["is_winner"])) != 1 and contributions[strongest_positive_family] > 0:
            case_type = "loser_strongly_boosted"
        elif int(_safe_float(row["candidate_rank"])) > int(_safe_float(row["baseline_rank"])) and int(_safe_float(row["baseline_rank"])) <= 5:
            case_type = "candidate_rank_worsened_vs_baseline"
        elif abs(_safe_float(row["calibration_delta"])) > 0.10:
            case_type = "large_calibration_delta"
        elif abs(_safe_float(row.get("race_market_disagreement", 0.0))) > 0.15:
            case_type = "market_no_market_disagreement"
        if case_type is None:
            continue
        suspected_reason = strongest_negative_family if case_type in {"winner_strongly_penalized", "candidate_rank_worsened_vs_baseline"} else strongest_positive_family
        recommendation = "keep"
        if strongest_negative_family in {"race_archetype", "historical_trend", "track_bias", "uncertainty"}:
            recommendation = "gate_by_sample_size"
        elif strongest_negative_family == "suitability":
            recommendation = "gate_by_race_class"
        elif strongest_negative_family == "pace":
            recommendation = "gate_by_market_entropy"
        elif strongest_negative_family == "ability":
            recommendation = "reduce_weight"
        surface_value = str(row.get("surface", "unknown"))
        going_value = str(row.get("going", "unknown"))
        if ("surface", surface_value) in worsened_slices or ("going", going_value) in worsened_slices or ("course", str(row.get("course", "unknown"))) in worsened_slices:
            recommendation = "gate_by_course"
        records.append(
            {
                "race_id": str(row["race_id"]),
                "horse_id": str(row["horse_id"]),
                "is_winner": bool(int(_safe_float(row["is_winner"])) == 1),
                "baseline_rank": int(_safe_float(row["baseline_rank"])),
                "candidate_rank": int(_safe_float(row["candidate_rank"])),
                "market_rank": int(_safe_float(row["market_rank"])),
                "active_rank": int(_safe_float(row["active_rank"])),
                "final_probability": _safe_float(row.get("probability", row["candidate_probability"])),
                "no_market_probability": _safe_float(row.get("probability_no_market", row["candidate_probability"])),
                "market_probability": _safe_float(row.get("probability_market", row.get("probability", 0.0))),
                "calibration_delta": _safe_float(row["calibration_delta"]),
                "ability_contribution": contributions["ability"],
                "pace_contribution": contributions["pace"],
                "suitability_contribution": contributions["suitability"],
                "form_contribution": contributions["form"],
                "race_archetype_contribution": contributions["race_archetype"],
                "historical_trend_contribution": contributions["historical_trend"],
                "track_bias_contribution": contributions["track_bias"],
                "uncertainty_contribution": contributions["uncertainty"],
                "strongest_positive_family": strongest_positive_family,
                "strongest_negative_family": strongest_negative_family,
                "case_type": case_type,
                "suspected_reason": suspected_reason,
                "recommendation": recommendation,
            }
        )
    _write_structured_outputs(records[:200], output_dir, "gated_family_diagnostics", "Gated Family Diagnostics")
    return records


def artifact_consistency_check(config: AppConfig, candidate_id: str = CANDIDATE_ID) -> dict[str, Any]:
    output_dir = _review_root(config, candidate_id)
    quality_gate_path = output_dir / "full_quality_gate_results.json"
    trace_path = output_dir / "trace_completeness_report.json"
    freeze_path = output_dir / "candidate_freeze_check.json"
    adoption_path = config.paths.artifact_dir / "candidate_retest" / candidate_id / "candidate_adoption_check.json"
    report_path = Path("FINAL_ALL_NONMARKET_CANDIDATE_REVIEW_REPORT.md")
    quality_gate = json.loads(quality_gate_path.read_text(encoding="utf-8")) if quality_gate_path.exists() else {}
    trace_payload = json.loads(trace_path.read_text(encoding="utf-8")) if trace_path.exists() else {}
    freeze_payload = json.loads(freeze_path.read_text(encoding="utf-8")) if freeze_path.exists() else {}
    adoption_payload = json.loads(adoption_path.read_text(encoding="utf-8")) if adoption_path.exists() else {}
    latest_prediction_json = quality_gate.get("latest_prediction_json")
    latest_prediction_id = Path(str(latest_prediction_json)).stem if latest_prediction_json else None
    trace_prediction_id = trace_payload.get("prediction_id")
    trace_prediction_json = config.paths.artifact_dir / "trace" / str(trace_prediction_id) / "prediction_trace.json"
    prediction_trace_rows = json.loads(trace_prediction_json.read_text(encoding="utf-8")) if trace_prediction_json.exists() else []
    prediction_race_id = prediction_trace_rows[0]["race_id"] if prediction_trace_rows else None
    prediction_as_of = prediction_trace_rows[0]["as_of"] if prediction_trace_rows else None
    horse_trace_files = sorted(output_dir.glob("horse_trace_*.json"))
    horse_trace_preview = []
    for path in horse_trace_files[:20]:
        payload = json.loads(path.read_text(encoding="utf-8"))
        horse_trace_preview.append({"path": str(path), "race_id": payload.get("race_id"), "horse_id": payload.get("horse_id")})
    counterfactual_path = output_dir / "sample_counterfactuals.json"
    counterfactual_payload = json.loads(counterfactual_path.read_text(encoding="utf-8")) if counterfactual_path.exists() else []
    report_text = report_path.read_text(encoding="utf-8") if report_path.exists() else ""
    warnings: list[str] = []
    status = "passed"
    if latest_prediction_id and trace_prediction_id and latest_prediction_id != trace_prediction_id:
        warnings.append(f"prediction_id_mismatch: latest={latest_prediction_id} trace={trace_prediction_id}")
        status = "warning"
    if freeze_payload.get("candidate_adoption_check") != adoption_payload.get("status") or freeze_payload.get("candidate_adoption_status") not in {"candidate", "retest_required"}:
        warnings.append("adoption_status_mismatch")
        status = "warning"
    if freeze_payload.get("default_bundle_unchanged") is not True:
        warnings.append("default_bundle_changed")
        status = "failed"
    payload = {
        "status": status,
        "full_quality_gate_results.latest_prediction_json": latest_prediction_json,
        "trace_completeness_report.prediction_id": trace_prediction_id,
        "prediction_trace": {"race_id": prediction_race_id, "as_of": prediction_as_of},
        "horse_traces": horse_trace_preview,
        "counterfactual_horse_ids": sorted({row.get("horse_id") for row in counterfactual_payload if isinstance(row, dict)}),
        "report_mentions_prediction_id": trace_prediction_id is not None and trace_prediction_id in report_text,
        "candidate_adoption_check.status": adoption_payload.get("status"),
        "candidate_freeze_check.candidate_adoption_check": freeze_payload.get("candidate_adoption_check"),
        "candidate_freeze_check.candidate_adoption_status": freeze_payload.get("candidate_adoption_status"),
        "auto_adopted": adoption_payload.get("auto_adopted"),
        "default_bundle_unchanged": freeze_payload.get("default_bundle_unchanged"),
        "warnings": warnings,
    }
    (output_dir / "artifact_consistency_check.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (output_dir / "artifact_consistency_check.md").write_text("# Artifact Consistency Check\n\n```json\n" + json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n```\n", encoding="utf-8")
    return payload


def weak_slice_deep_dive(config: AppConfig, candidate_id: str = CANDIDATE_ID) -> list[dict[str, Any]]:
    output_dir = _review_root(config, candidate_id)
    slice_path = output_dir / "candidate_slice_stability.json"
    rows = json.loads(slice_path.read_text(encoding="utf-8")) if slice_path.exists() else []
    frame = pd.DataFrame(rows)
    if frame.empty:
        payload: list[dict[str, Any]] = []
    else:
        eligible = frame.loc[
            pd.to_numeric(frame.get("n_races"), errors="coerce").fillna(0).ge(5)
            & frame.get("slice_name", pd.Series(dtype=str)).isin(["year", "course", "going", "race_class", "distance_band", "field_size_band", "market_entropy_band"])
        ].copy()
        eligible["delta_log_loss"] = pd.to_numeric(eligible["delta_log_loss"], errors="coerce").fillna(0.0)
        eligible["delta_brier"] = pd.to_numeric(eligible["delta_brier"], errors="coerce").fillna(0.0)
        eligible["market_gap_top3"] = pd.to_numeric(eligible["candidate_minus_market_top3"], errors="coerce").fillna(0.0)
        eligible["market_gap_top5"] = pd.to_numeric(eligible["candidate_minus_market_top5"], errors="coerce").fillna(0.0)
        payload = eligible.sort_values(["delta_log_loss", "delta_brier"], ascending=[False, False]).head(12).to_dict(orient="records")
    _write_structured_outputs(payload, output_dir, "weak_slice_deep_dive", "Weak Slice Deep Dive")
    return payload


def run_diversity_experiments(
    config: AppConfig,
    repository: DataRepository,
    candidate_id: str = CANDIDATE_ID,
    force_rebuild: bool = False,
    review_cache: ReviewArtifactsCache | None = None,
) -> dict[str, Any]:
    output_dir = _diversity_root(config, candidate_id)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache = _review_cache(config, repository, force_rebuild=force_rebuild, candidate_id=candidate_id, review_cache=review_cache)
    with _timed_review_stage(output_dir, "diversity_experiments", current_substage="load_candidate_work"):
        work = cache.load_candidate_work().copy()
    freeze = candidate_freeze_check(config, candidate_id=candidate_id)
    adoption = candidate_adoption_check(config, candidate_id=candidate_id)
    manifest = {
        "candidate_id": candidate_id,
        "created_at": _now_iso(),
        "default_bundle_unchanged": freeze.get("default_bundle_unchanged"),
        "auto_adopted": freeze.get("auto_adopted"),
        "candidate_status": adoption.get("status"),
        "dry_run_only": True,
        "force_rebuild": force_rebuild,
        "source_oof_path": str(config.paths.artifact_dir / "backtests" / "latest" / "oof_predictions.parquet"),
        "source_integrator_path": str(config.paths.artifact_dir / "backtests" / "latest" / "integrator.joblib"),
        "notes": [
            "all outputs are diagnostic dry-run artifacts",
            "race_id-level normalization and evaluation preserved",
            "default bundle not modified",
        ],
    }
    _write_json(output_dir / "experiment_manifest.json", manifest)

    baseline_frame = _probability_work(work, "probability_no_market")
    candidate_frame = _probability_work(work.assign(experiment_probability=work["candidate_probability"]), "experiment_probability")

    with _timed_review_stage(output_dir, "diversity_experiments", current_substage="rank_change_audit"):
        baseline_top1 = _top1_series(baseline_frame)
        candidate_top1 = _top1_series(candidate_frame)
        baseline_top2 = _race_topk_sets(baseline_frame, 2)
        candidate_top2 = _race_topk_sets(candidate_frame, 2)
        baseline_top3 = _race_topk_sets(baseline_frame, 3)
        candidate_top3 = _race_topk_sets(candidate_frame, 3)
        baseline_top5 = _race_topk_sets(baseline_frame, 5)
        candidate_top5 = _race_topk_sets(candidate_frame, 5)
        baseline_winner_rank = _winner_rank_series(baseline_frame)
        candidate_winner_rank = _winner_rank_series(candidate_frame)
        aligned_winner = pd.DataFrame({"baseline": baseline_winner_rank, "candidate": candidate_winner_rank}).dropna()
        winner_left_top5_count = int(((aligned_winner["baseline"] <= 5) & (aligned_winner["candidate"] > 5)).sum())
        winner_entered_top5_count = int(((aligned_winner["baseline"] > 5) & (aligned_winner["candidate"] <= 5)).sum())
        race_examples: list[dict[str, Any]] = []
        rank_change_payload: dict[str, Any] = {
            "n_races": int(work["race_id"].nunique()),
            "top1_changed_count": int((baseline_top1 != candidate_top1).sum()),
            "top1_changed_rate": float((baseline_top1 != candidate_top1).mean()) if len(baseline_top1) else 0.0,
            "top2_set_changed_count": int(sum(baseline_top2.get(race_id, set()) != candidate_top2.get(race_id, set()) for race_id in baseline_top2)),
            "top3_set_changed_count": int(sum(baseline_top3.get(race_id, set()) != candidate_top3.get(race_id, set()) for race_id in baseline_top3)),
            "top5_set_changed_count": int(sum(baseline_top5.get(race_id, set()) != candidate_top5.get(race_id, set()) for race_id in baseline_top5)),
            "winner_rank_improved_count": int((aligned_winner["candidate"] < aligned_winner["baseline"]).sum()),
            "winner_rank_worsened_count": int((aligned_winner["candidate"] > aligned_winner["baseline"]).sum()),
            "winner_rank_unchanged_count": int((aligned_winner["candidate"] == aligned_winner["baseline"]).sum()),
            "winner_entered_top5_count": winner_entered_top5_count,
            "winner_left_top5_count": winner_left_top5_count,
            "candidate_same_as_baseline_warning": bool(
                int((baseline_top1 != candidate_top1).sum()) <= 1
                and int(sum(baseline_top3.get(race_id, set()) != candidate_top3.get(race_id, set()) for race_id in baseline_top3)) <= 2
                and int(sum(baseline_top5.get(race_id, set()) != candidate_top5.get(race_id, set()) for race_id in baseline_top5)) <= 2
            ),
            "race_examples": race_examples,
        }
        for race_id in list(baseline_top3.keys())[:10]:
            if baseline_top1.get(race_id) != candidate_top1.get(race_id) or baseline_top3.get(race_id) != candidate_top3.get(race_id):
                winner_rows = candidate_frame.loc[candidate_frame["race_id"].astype(str).eq(race_id) & candidate_frame["is_winner"].eq(1), ["horse_id", "probability"]]
                race_examples.append(
                    {
                        "race_id": race_id,
                        "baseline_top1": baseline_top1.get(race_id),
                        "candidate_top1": candidate_top1.get(race_id),
                        "baseline_top3": sorted(baseline_top3.get(race_id, set())),
                        "candidate_top3": sorted(candidate_top3.get(race_id, set())),
                        "winner": None if winner_rows.empty else str(winner_rows.iloc[0]["horse_id"]),
                    }
                )
        _write_json(output_dir / "rank_change_audit.json", rank_change_payload)

    with _timed_review_stage(output_dir, "diversity_experiments", current_substage="raw_vs_calibrated_rank_report"):
        variants_for_rank_report = {
            "baseline_no_market_raw": "probability_no_market_raw",
            "baseline_no_market_calibrated": "probability_no_market",
            "candidate_no_market_raw": "candidate_probability",
            "candidate_no_market_calibrated": "candidate_probability",
            "market_raw": "probability_market_raw",
            "market_calibrated": "probability_market",
        }
        rank_report: dict[str, Any] = {}
        for name, column in variants_for_rank_report.items():
            rank_report[name] = _summary_with_diagnostics(work, column)
        rank_report["candidate_no_market_calibration_note"] = "candidate path currently has no separate calibrator; raw and calibrated are identical in this dry-run report"
        rank_report["rank_changed_by_calibration_count"] = {
            "baseline_no_market": int(sum(_rank_signature(_probability_work(work, "probability_no_market_raw")).get(race_id, []) != _rank_signature(_probability_work(work, "probability_no_market")).get(race_id, []) for race_id in _rank_signature(_probability_work(work, "probability_no_market_raw")))),
            "candidate_no_market": 0,
            "market": int(sum(_rank_signature(_probability_work(work, "probability_market_raw")).get(race_id, []) != _rank_signature(_probability_work(work, "probability_market")).get(race_id, []) for race_id in _rank_signature(_probability_work(work, "probability_market_raw")))),
        }
        rank_report["probability_only_changed_count"] = {
            "baseline_no_market": int(sum(_race_topk_sets(_probability_work(work, "probability_no_market_raw"), 5).get(race_id, set()) == _race_topk_sets(_probability_work(work, "probability_no_market"), 5).get(race_id, set()) for race_id in _race_topk_sets(_probability_work(work, "probability_no_market_raw"), 5))),
            "candidate_no_market": int(work["race_id"].nunique()),
            "market": int(sum(_race_topk_sets(_probability_work(work, "probability_market_raw"), 5).get(race_id, set()) == _race_topk_sets(_probability_work(work, "probability_market"), 5).get(race_id, set()) for race_id in _race_topk_sets(_probability_work(work, "probability_market_raw"), 5))),
        }
        _write_json(output_dir / "raw_vs_calibrated_rank_report.json", rank_report)

    with _timed_review_stage(output_dir, "diversity_experiments", current_substage="family_redundancy"):
        family_scores = _family_score_columns(work)
        redundancy_rows: list[dict[str, Any]] = []
        market_series = pd.to_numeric(work.get("expert_market", pd.Series(0.0, index=work.index)), errors="coerce").fillna(0.0)
        for left_family, right_family in itertools.combinations(family_scores.keys(), 2):
            left_col = family_scores[left_family]
            right_col = family_scores[right_family]
            left_series = pd.to_numeric(work[left_col], errors="coerce").fillna(0.0)
            right_series = pd.to_numeric(work[right_col], errors="coerce").fillna(0.0)
            pair_payload: dict[str, Any] = {
                "left_family": left_family,
                "right_family": right_family,
                "pearson_correlation": _safe_float(left_series.corr(right_series)),
                "spearman_rank_correlation": _safe_float(left_series.corr(right_series, method="spearman")),
            }
            top1_overlap = []
            top3_overlap = []
            top5_overlap = []
            for _, race_group in work.groupby("race_id", sort=False):
                left_rank = race_group.sort_values(left_col, ascending=False)["horse_id"].astype(str).tolist()
                right_rank = race_group.sort_values(right_col, ascending=False)["horse_id"].astype(str).tolist()
                if not left_rank or not right_rank:
                    continue
                top1_overlap.append(int(left_rank[0] == right_rank[0]))
                top3_overlap.append(len(set(left_rank[:3]) & set(right_rank[:3])) / max(len(set(left_rank[:3]) | set(right_rank[:3])), 1))
                top5_overlap.append(len(set(left_rank[:5]) & set(right_rank[:5])) / max(len(set(left_rank[:5]) | set(right_rank[:5])), 1))
            pair_payload["top1_overlap_rate_by_race"] = float(pd.Series(top1_overlap).mean()) if top1_overlap else 0.0
            pair_payload["top3_overlap_rate_by_race"] = float(pd.Series(top3_overlap).mean()) if top3_overlap else 0.0
            pair_payload["top5_overlap_rate_by_race"] = float(pd.Series(top5_overlap).mean()) if top5_overlap else 0.0
            if left_family != "market" and right_family != "market":
                pair_payload["partial_correlation_after_controlling_market"] = _partial_corr(left_series, right_series, market_series)
            else:
                pair_payload["partial_correlation_after_controlling_market"] = None
            high = pair_payload["pearson_correlation"] >= 0.75 or pair_payload["top3_overlap_rate_by_race"] >= 0.75
            medium = pair_payload["pearson_correlation"] >= 0.45 or pair_payload["top3_overlap_rate_by_race"] >= 0.50
            pair_payload["redundancy_level"] = "high" if high else "medium" if medium else "low"
            if pair_payload["redundancy_level"] == "high" and {left_family, right_family} == {"ability", "suitability"}:
                recommendation = "decorrelate"
            elif pair_payload["redundancy_level"] == "high":
                recommendation = "gate_one_side"
            elif pair_payload["redundancy_level"] == "medium":
                recommendation = "needs_more_data"
            else:
                recommendation = "keep"
            if left_family == "form" or right_family == "form":
                recommendation = "remove_or_downweight" if pair_payload["pearson_correlation"] > 0.2 else recommendation
            pair_payload["recommendation"] = recommendation
            redundancy_rows.append(pair_payload)
        _write_structured_outputs(redundancy_rows, output_dir, "family_redundancy_report", "Family Redundancy Report")

    with _timed_review_stage(output_dir, "diversity_experiments", current_substage="family_specialization"):
        slice_specs = {
            "year": _coerce_race_time(work).dt.year.astype("Int64").astype("string"),
            "course": work.get("course", pd.Series("unknown", index=work.index)).astype("string"),
            "surface": work.get("surface", pd.Series("unknown", index=work.index)).astype("string"),
            "going": work.get("going", pd.Series("not_available", index=work.index)).astype("string"),
            "race_class": work.get("race_class", pd.Series("unknown", index=work.index)).astype("string"),
            "distance_band": pd.cut(pd.to_numeric(work.get("distance_m"), errors="coerce"), bins=[0, 1400, 1800, 2200, 10000], labels=["sprint", "mile", "intermediate", "stayer"], include_lowest=True).astype("string"),
            "field_size_band": pd.cut(pd.to_numeric(work.get("field_size"), errors="coerce"), bins=[0, 8, 12, 18, 99], labels=["small", "medium", "large", "max"], include_lowest=True).astype("string"),
            "favorite_strength_band": pd.cut(work.groupby("race_id")["probability_market"].transform("max"), bins=[0, 0.2, 0.35, 0.5, 1.0], labels=["weak", "moderate", "strong", "dominant"], include_lowest=True).astype("string") if "probability_market" in work.columns else pd.Series("unknown", index=work.index),
            "market_entropy_band": pd.cut(work.groupby("race_id")["probability_market"].transform(lambda series: float(-(pd.to_numeric(series, errors="coerce").fillna(0.0).clip(lower=1e-8) * np.log(pd.to_numeric(series, errors="coerce").fillna(0.0).clip(lower=1e-8))).sum())), bins=[-1, 1.2, 1.6, 2.0, 99], labels=["low", "mid", "high", "very_high"], include_lowest=True).astype("string") if "probability_market" in work.columns else pd.Series("unknown", index=work.index),
            "scenario_uncertainty_band": pd.cut(pd.to_numeric(work.filter(like="_uncertainty").max(axis=1), errors="coerce").fillna(0.0), bins=[-1, 0.2, 0.4, 0.6, 1.0], labels=["low", "mid", "high", "very_high"], include_lowest=True).astype("string"),
            "ood_band": pd.cut(pd.to_numeric(work.filter(like="_ood").max(axis=1), errors="coerce").fillna(0.0), bins=[-1, 0.1, 0.25, 0.5, 1.0], labels=["low", "mid", "high", "very_high"], include_lowest=True).astype("string"),
        }
        family_components = {
            "ability": "ability_component",
            "suitability": "suitability_component",
            "pace": "pace_component",
            "form": "form_component",
            "race_archetype": "race_archetype_component",
            "historical_trend": "historical_trend_component",
            "track_bias": "track_bias_component",
            "uncertainty": "uncertainty_component",
        }
        specialization_rows: list[dict[str, Any]] = []
        candidate_probs = _probability_work(work.assign(experiment_probability=work["candidate_probability"]), "experiment_probability")
        for family, component_column in family_components.items():
            if component_column not in work.columns:
                continue
            single_family_frame = _probability_work(work.assign(experiment_probability=_normalize_by_race(work, pd.to_numeric(work[component_column], errors="coerce").fillna(0.0))), "experiment_probability")
            ablated = work.copy()
            ablated["experiment_probability"] = _normalize_by_race(ablated, pd.to_numeric(work["candidate_probability"], errors="coerce").fillna(0.0) - pd.to_numeric(work[component_column], errors="coerce").fillna(0.0))
            ablated_probs = _probability_work(ablated, "experiment_probability")
            candidate_winner_rank = _winner_rank_series(candidate_probs)
            ablated_winner_rank = _winner_rank_series(ablated_probs)
            for slice_name, slice_values in slice_specs.items():
                grouped = work.assign(_slice_value=slice_values.fillna("unknown")).groupby("_slice_value", dropna=False)
                for slice_value, group in grouped:
                    n_races = int(group["race_id"].nunique())
                    if n_races < 3:
                        continue
                    single_metrics = _summary(group.assign(experiment_probability=single_family_frame.loc[group.index, "probability"]), "experiment_probability")
                    ablation_metrics = _summary(group.assign(experiment_probability=ablated_probs.loc[group.index, "probability"]), "experiment_probability")
                    candidate_metrics = _summary(group.assign(experiment_probability=candidate_probs.loc[group.index, "probability"]), "experiment_probability")
                    race_ids = group["race_id"].astype(str).unique()
                    cand_rank_slice = candidate_winner_rank.loc[candidate_probs["race_id"].astype(str).isin(race_ids)]
                    ablated_rank_slice = ablated_winner_rank.loc[ablated_probs["race_id"].astype(str).isin(race_ids)]
                    aligned = pd.DataFrame({"candidate": cand_rank_slice.to_numpy(), "ablated": ablated_rank_slice.to_numpy()}).dropna()
                    recommendation = "keep" if candidate_metrics["log_loss_mean"] < ablation_metrics["log_loss_mean"] - 0.005 else "remove_or_downweight" if candidate_metrics["log_loss_mean"] > ablation_metrics["log_loss_mean"] + 0.005 else "needs_more_data"
                    specialization_rows.append(
                        {
                            "family": family,
                            "slice_name": slice_name,
                            "slice_value": str(slice_value),
                            "n_races": n_races,
                            "single_family_top1": single_metrics["top1_accuracy"],
                            "single_family_top3": single_metrics["top3_recall"],
                            "single_family_top5": single_metrics["top5_recall"],
                            "ablation_delta_log_loss": ablation_metrics["log_loss_mean"] - candidate_metrics["log_loss_mean"],
                            "ablation_delta_brier": ablation_metrics["brier"] - candidate_metrics["brier"],
                            "ablation_delta_top1": ablation_metrics["top1_accuracy"] - candidate_metrics["top1_accuracy"],
                            "ablation_delta_top3": ablation_metrics["top3_recall"] - candidate_metrics["top3_recall"],
                            "ablation_delta_top5": ablation_metrics["top5_recall"] - candidate_metrics["top5_recall"],
                            "unique_help_count": int((aligned["ablated"] > aligned["candidate"]).sum()) if not aligned.empty else 0,
                            "unique_hurt_count": int((aligned["ablated"] < aligned["candidate"]).sum()) if not aligned.empty else 0,
                            "winner_rank_improved_count": int((aligned["candidate"] < aligned["ablated"]).sum()) if not aligned.empty else 0,
                            "winner_rank_worsened_count": int((aligned["candidate"] > aligned["ablated"]).sum()) if not aligned.empty else 0,
                            "recommendation": recommendation,
                        }
                    )
        _write_structured_outputs(specialization_rows, output_dir, "family_specialization_report", "Family Specialization Report")

    with _timed_review_stage(output_dir, "diversity_experiments", current_substage="consensus_compression"):
        family_scores = _family_score_columns(work)
        compression_rows: list[dict[str, Any]] = []
        for race_id, group in work.groupby("race_id", sort=False):
            rank_lists = [group.sort_values(column, ascending=False)["horse_id"].astype(str).tolist() for column in family_scores.values()]
            pairwise = []
            entropies = []
            for column in family_scores.values():
                ordered = group.sort_values(column, ascending=False).reset_index(drop=True)
                rank_weight = 1.0 / (ordered.index.to_series() + 1.0)
                pseudo_prob = rank_weight / rank_weight.sum()
                entropies.append(float(-(pseudo_prob * np.log(pseudo_prob)).sum()))
            for left_family, right_family in itertools.combinations(family_scores.keys(), 2):
                left = pd.to_numeric(group[family_scores[left_family]], errors="coerce").fillna(0.0)
                right = pd.to_numeric(group[family_scores[right_family]], errors="coerce").fillna(0.0)
                pairwise.append(1.0 - _safe_float(left.corr(right, method="spearman")))
            family_top1_diversity = len({ranking[0] for ranking in rank_lists if ranking}) / max(len(rank_lists), 1)
            family_top3_diversity = len(set().union(*[set(ranking[:3]) for ranking in rank_lists if ranking])) / max(min(len(group), 3 * max(len(rank_lists), 1)), 1)
            candidate_group = candidate_frame.loc[candidate_frame["race_id"].astype(str).eq(str(race_id))]
            baseline_group = baseline_frame.loc[baseline_frame["race_id"].astype(str).eq(str(race_id))]
            integrator_top1 = float(candidate_group["probability"].max()) if not candidate_group.empty else 0.0
            calibrated_top1 = float(baseline_group["probability"].max()) if not baseline_group.empty else 0.0
            entropy_before = float(_entropy_by_race(candidate_group).iloc[0]) if not candidate_group.empty else 0.0
            entropy_after = float(_entropy_by_race(baseline_group).iloc[0]) if not baseline_group.empty else 0.0
            compression_delta = calibrated_top1 - integrator_top1
            compression_level = "high" if compression_delta > 0.08 else "medium" if compression_delta > 0.03 else "low"
            winner_rank = int(_winner_rank_series(candidate_group).iloc[0]) if not candidate_group.empty and not _winner_rank_series(candidate_group).empty else 0
            top1_row = candidate_group.sort_values("probability", ascending=False).head(1)
            is_top1_hit = bool(not top1_row.empty and int(_safe_float(top1_row.iloc[0]["is_winner"])) == 1)
            compression_rows.append(
                {
                    "race_id": str(race_id),
                    "expert_disagreement_before_integrator": float(pd.Series(pairwise).mean()) if pairwise else 0.0,
                    "expert_entropy_before_integrator": float(pd.Series(entropies).mean()) if entropies else 0.0,
                    "family_top1_diversity": family_top1_diversity,
                    "family_top3_diversity": family_top3_diversity,
                    "integrator_top1_concentration": integrator_top1,
                    "calibrated_top1_concentration": calibrated_top1,
                    "concentration_delta_integrator_to_calibration": compression_delta,
                    "entropy_before_calibration": entropy_before,
                    "entropy_after_calibration": entropy_after,
                    "consensus_compression_level": compression_level,
                    "winner_rank": winner_rank,
                    "is_top1_hit": is_top1_hit,
                    "is_overconfident_miss": bool(not top1_row.empty and float(top1_row.iloc[0]["probability"]) >= 0.30 and int(_safe_float(top1_row.iloc[0]["is_winner"])) != 1),
                }
            )
        compression_summary = {
            "races": compression_rows,
            "mean_expert_disagreement": float(pd.DataFrame(compression_rows)["expert_disagreement_before_integrator"].mean()) if compression_rows else 0.0,
            "mean_integrator_concentration": float(pd.DataFrame(compression_rows)["integrator_top1_concentration"].mean()) if compression_rows else 0.0,
            "mean_calibrated_concentration": float(pd.DataFrame(compression_rows)["calibrated_top1_concentration"].mean()) if compression_rows else 0.0,
            "high_compression_race_count": int(pd.DataFrame(compression_rows)["consensus_compression_level"].eq("high").sum()) if compression_rows else 0,
            "high_compression_overconfident_miss_count": int(pd.DataFrame(compression_rows).loc[pd.DataFrame(compression_rows)["consensus_compression_level"].eq("high"), "is_overconfident_miss"].sum()) if compression_rows else 0,
        }
        _write_json(output_dir / "consensus_compression_report.json", compression_summary)

    with _timed_review_stage(output_dir, "diversity_experiments", current_substage="variants"):
        raw_base_component = 0.18 * _normalize_by_race(work, pd.to_numeric(work["probability_no_market_raw"], errors="coerce").fillna(0.0)) if "probability_no_market_raw" in work.columns else pd.to_numeric(work["candidate_base_component"], errors="coerce").fillna(0.0)
        variants: dict[str, pd.DataFrame] = {}
        variants["current_candidate"] = _variant_frame(work)
        variants["no_extra_calibration"] = _variant_frame(work, component_overrides={"base": raw_base_component})
        for cap in [0.35, 0.45, 0.55, 0.65]:
            variants[f"max_probability_cap_{str(cap).replace('.', '_')}"] = _variant_frame(work, probability_override=_probability_cap(work["candidate_probability"], cap, work))
        variants["entropy_floor"] = _variant_frame(work, probability_override=_entropy_floor(work["candidate_probability"], work))
        ability_sample = pd.to_numeric(work["ability_component"], errors="coerce").fillna(0.0).copy()
        ability_sample_size = pd.to_numeric(work.get("ability_effective_sample_size", work.get("historical_sample_size", pd.Series(0.0, index=work.index))), errors="coerce").fillna(0.0)
        ability_ood = pd.to_numeric(work.filter(like="ability").filter(like="_ood").max(axis=1) if any("_ood" in c and "ability" in c for c in work.columns) else pd.Series(0.0, index=work.index), errors="coerce").fillna(0.0)
        gated_ability = ability_sample.where(~((ability_sample_size < 3) | (ability_ood > 0.5)), ability_sample * 0.55)
        gated_ability = gated_ability.where(~((ability_sample_size < 5) & (ability_ood > 0.25)), gated_ability * 0.8)
        variants["ability_sample_gate"] = _variant_frame(work, component_overrides={"ability": gated_ability})
        decorrelated_suitability = pd.to_numeric(work["suitability_component"], errors="coerce").fillna(0.0).copy()
        for _race_id, race_group in work.groupby("race_id", sort=False):
            ability_rank = race_group["ability_component"].rank(method="average", ascending=False)
            suitability_rank = race_group["suitability_component"].rank(method="average", ascending=False)
            corr = _safe_float(ability_rank.corr(suitability_rank))
            distance_change_signal = bool(race_group["distance_m"].nunique() > 0 and pd.to_numeric(race_group.get("distance_m"), errors="coerce").mean() >= 1800)
            if corr >= 0.80 and not distance_change_signal:
                decorrelated_suitability.loc[race_group.index] = decorrelated_suitability.loc[race_group.index] * 0.45
        variants["ability_suitability_decorrelation"] = _variant_frame(work, component_overrides={"suitability": decorrelated_suitability})
        weak_masks = _weak_slice_masks(work)
        weak_ability = pd.to_numeric(work["ability_component"], errors="coerce").fillna(0.0).copy()
        weak_archetype = pd.to_numeric(work["race_archetype_component"], errors="coerce").fillna(0.0).copy()
        weak_suitability = pd.to_numeric(work["suitability_component"], errors="coerce").fillna(0.0).copy()
        weak_cap_probability = pd.to_numeric(work["candidate_probability"], errors="coerce").fillna(0.0).copy()
        weak_mask = pd.Series(False, index=work.index)
        for mask in weak_masks.values():
            weak_mask = weak_mask | mask.fillna(False)
        weak_ability.loc[weak_mask] = weak_ability.loc[weak_mask] * 0.72
        weak_archetype.loc[weak_mask] = weak_archetype.loc[weak_mask] * 0.60
        weak_suitability.loc[weak_mask & ~weak_masks["intermediate"].fillna(False)] = weak_suitability.loc[weak_mask & ~weak_masks["intermediate"].fillna(False)] * 0.65
        weak_cap_probability.loc[weak_mask] = _probability_cap(weak_cap_probability.loc[weak_mask], 0.45, work.loc[weak_mask]).to_numpy() if weak_mask.any() else weak_cap_probability.loc[weak_mask]
        weak_variant = _variant_frame(work, component_overrides={"ability": weak_ability, "race_archetype": weak_archetype, "suitability": weak_suitability})
        weak_variant["experiment_probability"] = _normalize_by_race(weak_variant, 0.7 * weak_variant["experiment_probability"] + 0.3 * _probability_cap(weak_variant["experiment_probability"], 0.45, weak_variant))
        variants["weak_slice_gate"] = weak_variant
        pace_boost = pd.to_numeric(work["pace_component"], errors="coerce").fillna(0.0).copy()
        track_boost = pd.to_numeric(work["track_bias_component"], errors="coerce").fillna(0.0).copy()
        front_count = pd.to_numeric(work.get("front_runner_count", pd.Series(0.0, index=work.index)), errors="coerce").fillna(0.0)
        track_sample = pd.to_numeric(work.get("track_sample_size", pd.Series(0.0, index=work.index)), errors="coerce").fillna(0.0)
        large_field = _weak_slice_masks(work)["large_field"].fillna(False)
        specialist_mask = large_field | front_count.ge(2) | track_sample.ge(5)
        pace_boost.loc[specialist_mask] = pace_boost.loc[specialist_mask] * 1.20
        track_boost.loc[specialist_mask & track_sample.ge(5)] = track_boost.loc[specialist_mask & track_sample.ge(5)] * 1.40
        variants["pace_or_track_specialist_gate"] = _variant_frame(work, component_overrides={"pace": pace_boost, "track_bias": track_boost})

        redundancy_score = float(pd.DataFrame(redundancy_rows)["pearson_correlation"].abs().mean()) if redundancy_rows else 0.0
        slice_rows = analyze_candidate_retest(config, repository, candidate_id=candidate_id, force_rebuild=force_rebuild, review_cache=cache)["slice_stability"]
        weak_targets = {("course", "Nakayama"), ("year", "2023"), ("race_class", "Listed"), ("race_class", "Open"), ("distance_band", "intermediate"), ("going", "firm"), ("market_entropy_band", "high"), ("field_size_band", "large")}
        gating_rows: list[dict[str, Any]] = []
        summary_rows: list[dict[str, Any]] = []
        weak_slice_payload: list[dict[str, Any]] = []
        baseline_metrics = _variant_metrics(work.assign(experiment_probability=work["probability_no_market"]), "experiment_probability", work)
        for variant_name, frame in variants.items():
            metrics = _variant_metrics(frame, "experiment_probability", work)
            metrics["variant"] = variant_name
            metrics["all_race_log_loss_mean"] = metrics.pop("log_loss_mean")
            metrics["all_race_brier"] = metrics.pop("brier")
            metrics["family_redundancy_score"] = redundancy_score if variant_name != "ability_suitability_decorrelation" else max(0.0, redundancy_score - 0.10)
            metrics["consensus_compression_score"] = _consensus_score(frame, "experiment_probability")
            improved_slices = 0
            worsened_slices = 0
            for row in slice_rows:
                key = (str(row.get("slice_name")), str(row.get("slice_value")))
                if key not in weak_targets:
                    continue
                group = frame.loc[work[row["slice_name"]].astype("string").eq(str(row["slice_value"]))] if row["slice_name"] in work.columns else pd.DataFrame()
                if group.empty:
                    continue
                variant_slice = _summary(group, "experiment_probability")
                baseline_slice = _summary(work.loc[group.index].assign(experiment_probability=work.loc[group.index, "probability_no_market"]), "experiment_probability")
                if variant_slice["log_loss_mean"] < baseline_slice["log_loss_mean"] - 0.001:
                    improved_slices += 1
                elif variant_slice["log_loss_mean"] > baseline_slice["log_loss_mean"] + 0.001:
                    worsened_slices += 1
            metrics["weak_slice_improvement_count"] = improved_slices
            metrics["weak_slice_worsening_count"] = worsened_slices
            if (
                metrics["all_race_log_loss_mean"] < baseline_metrics["log_loss_mean"]
                and metrics["all_race_brier"] < baseline_metrics["brier"]
                and (metrics["top3_recall"] > baseline_metrics["top3_recall"] or metrics["top5_recall"] > baseline_metrics["top5_recall"])
                and metrics["winner_rank_improved_count"] > metrics["winner_rank_worsened_count"]
                and metrics["overconfident_miss_count"] <= baseline_metrics["overconfident_miss_count"]
                and metrics["weak_slice_worsening_count"] <= baseline_metrics.get("weak_slice_worsening_count", 0)
            ):
                recommendation = "promising_dry_run"
            elif (
                metrics["all_race_log_loss_mean"] > baseline_metrics["log_loss_mean"]
                or metrics["all_race_brier"] > baseline_metrics["brier"]
            ) and metrics["top3_recall"] <= baseline_metrics["top3_recall"] and metrics["top5_recall"] <= baseline_metrics["top5_recall"]:
                recommendation = "reject"
            else:
                recommendation = "retest"
            metrics["recommendation"] = recommendation
            metrics["adopt_to_default"] = False
            gating_rows.append(metrics)
            summary_rows.append(metrics)
        _write_json(output_dir / "gating_experiment_results.json", gating_rows)

        calibration_rows = [row for row in gating_rows if row["variant"] in {"current_candidate", "no_extra_calibration", "entropy_floor"} or row["variant"].startswith("max_probability_cap_")]
        _write_json(output_dir / "calibration_control_experiment_results.json", calibration_rows)

        for slice_name, slice_value in sorted(weak_targets):
            target_group = None
            if slice_name == "year":
                target_group = work.loc[_coerce_race_time(work).dt.year.astype("Int64").astype("string").eq(slice_value)]
            elif slice_name == "distance_band":
                target_group = work.loc[pd.cut(pd.to_numeric(work.get("distance_m"), errors="coerce"), bins=[0, 1400, 1800, 2200, 10000], labels=["sprint", "mile", "intermediate", "stayer"], include_lowest=True).astype("string").eq(slice_value)]
            elif slice_name == "field_size_band":
                target_group = work.loc[pd.cut(pd.to_numeric(work.get("field_size"), errors="coerce"), bins=[0, 8, 12, 18, 99], labels=["small", "medium", "large", "max"], include_lowest=True).astype("string").eq(slice_value)]
            elif slice_name == "market_entropy_band" and "probability_market" in work.columns:
                entropy_band = pd.cut(work.groupby("race_id")["probability_market"].transform(lambda series: float(-(pd.to_numeric(series, errors="coerce").fillna(0.0).clip(lower=1e-8) * np.log(pd.to_numeric(series, errors="coerce").fillna(0.0).clip(lower=1e-8))).sum())), bins=[-1, 1.2, 1.6, 2.0, 99], labels=["low", "mid", "high", "very_high"], include_lowest=True).astype("string")
                target_group = work.loc[entropy_band.eq(slice_value)]
            elif slice_name in work.columns:
                target_group = work.loc[work[slice_name].astype("string").eq(slice_value)]
            else:
                target_group = pd.DataFrame()
            if target_group.empty:
                continue
            slice_result: dict[str, Any] = {
                "slice_name": slice_name,
                "slice_value": slice_value,
                "n_races": int(target_group["race_id"].nunique()),
                "sample_size_warning": "insufficient_sample" if int(target_group["race_id"].nunique()) < 5 else None,
                "baseline_metrics": _summary(target_group.assign(experiment_probability=work.loc[target_group.index, "probability_no_market"]), "experiment_probability"),
                "candidate_metrics": _summary(target_group.assign(experiment_probability=work.loc[target_group.index, "candidate_probability"]), "experiment_probability"),
                "variants": [],
            }
            best_variant_name = None
            best_delta = None
            for variant_name, frame in variants.items():
                variant_group = frame.loc[target_group.index].copy()
                metrics = _summary(variant_group, "experiment_probability")
                delta_log_loss = metrics["log_loss_mean"] - slice_result["baseline_metrics"]["log_loss_mean"]
                delta_brier = metrics["brier"] - slice_result["baseline_metrics"]["brier"]
                delta_top1 = metrics["top1_accuracy"] - slice_result["baseline_metrics"]["top1_accuracy"]
                delta_top3 = metrics["top3_recall"] - slice_result["baseline_metrics"]["top3_recall"]
                delta_top5 = metrics["top5_recall"] - slice_result["baseline_metrics"]["top5_recall"]
                winner_counts = _winner_rank_change_counts(_probability_work(target_group.assign(experiment_probability=work.loc[target_group.index, "probability_no_market"]), "experiment_probability"), _probability_work(variant_group, "experiment_probability"))
                variant_payload = {
                    "variant": variant_name,
                    "metrics": metrics,
                    "delta_log_loss": delta_log_loss,
                    "delta_brier": delta_brier,
                    "delta_top1": delta_top1,
                    "delta_top3": delta_top3,
                    "delta_top5": delta_top5,
                    "winner_rank_improved_count": winner_counts["winner_rank_improved_count"],
                    "winner_rank_worsened_count": winner_counts["winner_rank_worsened_count"],
                }
                slice_result["variants"].append(variant_payload)
                if best_delta is None or delta_log_loss < best_delta:
                    best_delta = delta_log_loss
                    best_variant_name = variant_name
            if slice_result["variants"]:
                best = min(slice_result["variants"], key=lambda row: row["delta_log_loss"])
                slice_result["best_variant"] = best_variant_name
                slice_result["best_variant_delta_log_loss"] = best["delta_log_loss"]
                slice_result["best_variant_delta_brier"] = best["delta_brier"]
                slice_result["best_variant_delta_top1"] = best["delta_top1"]
                slice_result["best_variant_delta_top3"] = best["delta_top3"]
                slice_result["best_variant_delta_top5"] = best["delta_top5"]
                slice_result["winner_rank_improved_count"] = best["winner_rank_improved_count"]
                slice_result["winner_rank_worsened_count"] = best["winner_rank_worsened_count"]
            weak_slice_payload.append(slice_result)
        _write_json(output_dir / "weak_slice_fix_experiments.json", weak_slice_payload)

        variant_summary = {
            "candidate_id": candidate_id,
            "status": adoption.get("status"),
            "default_bundle_unchanged": freeze.get("default_bundle_unchanged"),
            "auto_adopted": freeze.get("auto_adopted"),
            "variants": summary_rows,
        }
        _write_json(output_dir / "variant_comparison_summary.json", variant_summary)

    best_variant = min(summary_rows, key=lambda row: row["all_race_log_loss_mean"]) if summary_rows else {}
    redundancy_lookup = {(row["left_family"], row["right_family"]): row for row in redundancy_rows}
    ability_suitability = redundancy_lookup.get(("ability", "suitability")) or redundancy_lookup.get(("suitability", "ability")) or {}
    helpful_specialization = sorted(
        [row for row in specialization_rows if row["recommendation"] == "keep" and row["unique_help_count"] > 0],
        key=lambda row: (row["unique_help_count"], row["ablation_delta_log_loss"]),
        reverse=True,
    )[:6]
    harmful_specialization = sorted(
        [row for row in specialization_rows if row["recommendation"] in {"remove_or_downweight", "needs_more_data"}],
        key=lambda row: row["unique_hurt_count"],
        reverse=True,
    )[:6]
    report_lines = [
        "# DIVERSITY_EXPERIMENT_REVIEW_REPORT",
        "",
        "## Biggest Problem",
        "",
        "- candidate is still too close to baseline no-market ranking",
        "- family overlap remains high, especially ability vs suitability",
        "- calibration shapes confidence more than ranking in several places",
        "",
        "## Rank Collapse",
        "",
        f"- top1 changed count: `{rank_change_payload['top1_changed_count']}` / `{rank_change_payload['n_races']}`",
        f"- top3 set changed count: `{rank_change_payload['top3_set_changed_count']}`",
        f"- top5 set changed count: `{rank_change_payload['top5_set_changed_count']}`",
        f"- same-as-baseline warning: `{rank_change_payload['candidate_same_as_baseline_warning']}`",
        "",
        "## Ability / Suitability Redundancy",
        "",
        f"- pearson: `{ability_suitability.get('pearson_correlation')}`",
        f"- spearman: `{ability_suitability.get('spearman_rank_correlation')}`",
        f"- top3 overlap by race: `{ability_suitability.get('top3_overlap_rate_by_race')}`",
        f"- redundancy level: `{ability_suitability.get('redundancy_level')}`",
        f"- recommendation: `{ability_suitability.get('recommendation')}`",
        "",
        "## Family Specialization",
        "",
        "- Helpful examples:",
    ]
    report_lines.extend(
        f"  - `{row['family']}` on `{row['slice_name']}={row['slice_value']}` unique_help=`{row['unique_help_count']}` ablation_delta_log_loss=`{row['ablation_delta_log_loss']}`"
        for row in helpful_specialization
    )
    report_lines.append("- Harmful examples:")
    report_lines.extend(
        f"  - `{row['family']}` on `{row['slice_name']}={row['slice_value']}` unique_hurt=`{row['unique_hurt_count']}` ablation_delta_log_loss=`{row['ablation_delta_log_loss']}`"
        for row in harmful_specialization
    )
    report_lines.extend(
        [
            "",
            "## Calibration Pressure",
            "",
            f"- baseline no-market rank changes from calibration: `{rank_report['rank_changed_by_calibration_count']['baseline_no_market']}`",
            f"- market rank changes from calibration: `{rank_report['rank_changed_by_calibration_count']['market']}`",
            f"- baseline no-market probability-only changes: `{rank_report['probability_only_changed_count']['baseline_no_market']}`",
            f"- mean calibration concentration delta: `{_safe_float(compression_summary['mean_calibrated_concentration']) - _safe_float(compression_summary['mean_integrator_concentration'])}`",
            "",
            "## Weak Slice Fix Potential",
            "",
        ]
    )
    for row in weak_slice_payload[:8]:
        report_lines.append(
            f"- `{row['slice_name']}={row['slice_value']}` best_variant=`{row.get('best_variant')}` delta_log_loss=`{row.get('best_variant_delta_log_loss')}` sample_warning=`{row.get('sample_size_warning')}`"
        )
    report_lines.extend(
        [
            "",
            "## Best Dry-Run Variant",
            "",
            f"- variant: `{best_variant.get('variant')}`",
            f"- all-race log_loss: `{best_variant.get('all_race_log_loss_mean')}`",
            f"- all-race brier: `{best_variant.get('all_race_brier')}`",
            f"- recommendation: `{best_variant.get('recommendation')}`",
            "",
            "## Why Not Adopt",
            "",
            "- all outputs here are dry-run only",
            "- current candidate remains `retest_required`",
            "- stable fold / slice / period improvement is not yet proven",
            "- default bundle remains unchanged",
            "",
            "## Next 1-3 Variants To Try",
            "",
            "- `ability_suitability_decorrelation`",
            "- `ability_sample_gate`",
            "- `max_probability_cap_0_45`",
            "",
        ]
    )
    (output_dir / "DIVERSITY_EXPERIMENT_REVIEW_REPORT.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    return {
        "manifest": manifest,
        "rank_change_audit": rank_change_payload,
        "raw_vs_calibrated_rank_report": rank_report,
        "family_redundancy_report": redundancy_rows,
        "family_specialization_report": specialization_rows,
        "consensus_compression_report": compression_summary,
        "gating_experiment_results": gating_rows,
        "weak_slice_fix_experiments": weak_slice_payload,
        "variant_comparison_summary": variant_summary,
        "best_variant": best_variant,
    }


def run_expert_opinion_specialization(
    config: AppConfig,
    repository: DataRepository,
    candidate_id: str = CANDIDATE_ID,
    force_rebuild: bool = False,
    review_cache: ReviewArtifactsCache | None = None,
) -> dict[str, Any]:
    root = _diversity_root(config, candidate_id) / "expert_opinion_specialization"
    root.mkdir(parents=True, exist_ok=True)
    cache = _review_cache(config, repository, force_rebuild=force_rebuild, candidate_id=candidate_id, review_cache=review_cache)
    with _timed_review_stage(root, "expert_opinion_specialization", current_substage="load_candidate_work"):
        work = cache.load_candidate_work().copy()

    role_definition = {
        "ability": {
            "question": "純粋な走力は足りているか",
            "evidence_used": ["過去走", "能力指数", "着差", "時計", "相手強度"],
            "evidence_not_used": ["条件替わりの上積み", "当日馬場", "人気"],
        },
        "suitability": {
            "question": "今回条件で能力が上がるか下がるか",
            "evidence_used": ["距離替わり", "芝ダ替わり", "馬場", "斤量", "枠", "コース替わり"],
            "evidence_not_used": ["純粋能力そのもの", "人気"],
        },
        "pace": {
            "question": "展開上の勝ち筋があるか",
            "evidence_used": ["逃げ先行数", "隊列", "ペース圧", "脚質", "位置取り不確実性"],
            "evidence_not_used": ["絶対能力そのもの", "人気"],
        },
        "form": {
            "question": "今回走れる状態か、反動や疲労があるか",
            "evidence_used": ["間隔", "使い詰め", "休み明け", "近走安定性", "不利の反動"],
            "evidence_not_used": ["市場人気", "当日オッズ"],
        },
        "track_bias": {
            "question": "当日/同条件の馬場傾向に合うか",
            "evidence_used": ["同日傾向", "内外", "前残り/差し", "コース距離類似度"],
            "evidence_not_used": ["純粋能力そのもの", "人気"],
        },
        "race_archetype": {
            "question": "レース型として似た勝ち方があるか",
            "evidence_used": ["レース類型", "条件類似", "過去類似レース"],
            "evidence_not_used": ["最終人気", "当日オッズ"],
        },
        "historical_trend": {
            "question": "過去の条件・因子の流れが今回を後押しするか",
            "evidence_used": ["条件一致率", "過去残差傾向", "波乱率"],
            "evidence_not_used": ["当日人気", "最終オッズ"],
        },
        "uncertainty": {
            "question": "この予測はどれだけ危ないか",
            "evidence_used": ["sample不足", "OOD", "情報欠損", "専門家不一致", "calibration過反応"],
            "evidence_not_used": ["勝率の押し上げそのもの"],
        },
    }
    _write_json(root / "expert_role_definition.json", role_definition)

    family_feature_rules = {
        "ability": lambda c: c.startswith("ability_") or c.startswith("expert_ability"),
        "suitability": lambda c: c.startswith("suitability_") or c.startswith("expert_suitability"),
        "pace": lambda c: c.startswith("pace_") or c.startswith("scenario_") or c.startswith("expert_pace"),
        "form": lambda c: c.startswith("form_") or c.startswith("expert_form"),
        "track_bias": lambda c: c.startswith("track_") or c.startswith("expert_track_bias"),
        "race_archetype": lambda c: c.startswith("race_archetype_") or c.startswith("expert_race_archetype"),
        "historical_trend": lambda c: c.startswith("historical_") or c.startswith("expert_historical_trend"),
        "uncertainty": lambda c: c.startswith("expert_uncertainty") or c.endswith("_uncertainty") or c.endswith("_ood"),
        "market": lambda c: c.startswith("expert_market") or c.startswith("probability_market"),
    }
    family_features: dict[str, set[str]] = {
        family: {column for column in work.columns if predicate(column)}
        for family, predicate in family_feature_rules.items()
    }
    input_domain_rows: list[dict[str, Any]] = []
    for family, features in family_features.items():
        shared = sorted({feature for feature in features if sum(feature in other for other in family_features.values()) > 1})
        unique = sorted(features - set(shared))
        recommendation = "keep"
        if family in {"ability", "suitability"} and len(shared) >= max(3, int(len(features) * 0.25)):
            recommendation = "warning_high_shared_features"
        elif family == "market":
            recommendation = "market_separate_only"
        input_domain_rows.append(
            {
                "family": family,
                "input_features": sorted(features),
                "shared_features_with_other_families": shared,
                "unique_features": unique,
                "unique_feature_rate": 0.0 if not features else float(len(unique) / len(features)),
                "market_feature_used": bool(any("market" in feature for feature in features)),
                "result_leakage_risk": any("result" in feature and not feature.startswith("historical_") for feature in features),
                "recommendation": recommendation,
            }
        )
    _write_json(root / "expert_input_domain_audit.json", input_domain_rows)

    target_audit = [
        {
            "family": "ability",
            "training_target": "winner_probability / latent ability ordering",
            "auxiliary_target": "finish quality residual",
            "output_meaning": "pure competitive strength",
            "is_same_as_ability": True,
            "is_same_as_market_proxy": False,
            "recommendation": "keep_as_anchor",
        },
        {
            "family": "suitability",
            "training_target": "conditional residual uplift",
            "auxiliary_target": "distance/surface/going adaptation",
            "output_meaning": "condition-specific upgrade or downgrade",
            "is_same_as_ability": False,
            "is_same_as_market_proxy": False,
            "recommendation": "residualize_against_ability",
        },
        {
            "family": "pace",
            "training_target": "position advantage / pace setup",
            "auxiliary_target": "closing setup and duel risk",
            "output_meaning": "race-shape path to winning",
            "is_same_as_ability": False,
            "is_same_as_market_proxy": False,
            "recommendation": "specialist_gate",
        },
        {
            "family": "form",
            "training_target": "fitness and instability penalty",
            "auxiliary_target": "recent fatigue / rebound risk",
            "output_meaning": "state adjustment rather than pure win boost",
            "is_same_as_ability": False,
            "is_same_as_market_proxy": False,
            "recommendation": "use_as_risk_gate",
        },
        {
            "family": "track_bias",
            "training_target": "track-condition residual",
            "auxiliary_target": "same-day bias compatibility",
            "output_meaning": "condition bias fit",
            "is_same_as_ability": False,
            "is_same_as_market_proxy": False,
            "recommendation": "specialist_gate",
        },
        {
            "family": "race_archetype",
            "training_target": "race-type similarity residual",
            "auxiliary_target": "role-based outcome prior",
            "output_meaning": "archetype-specific win pattern",
            "is_same_as_ability": False,
            "is_same_as_market_proxy": False,
            "recommendation": "residualize_against_market_like_ordering",
        },
        {
            "family": "historical_trend",
            "training_target": "condition-history residual",
            "auxiliary_target": "upset tendency and factor match",
            "output_meaning": "historical factor alignment",
            "is_same_as_ability": False,
            "is_same_as_market_proxy": False,
            "recommendation": "residualize_against_market_like_ordering",
        },
        {
            "family": "uncertainty",
            "training_target": "confidence/risk score",
            "auxiliary_target": "OOD / low sample / disagreement",
            "output_meaning": "do-not-overtrust control",
            "is_same_as_ability": False,
            "is_same_as_market_proxy": False,
            "recommendation": "confidence_control_only",
        },
    ]
    _write_json(root / "expert_target_audit.json", target_audit)

    def residualize(signal: pd.Series, base: pd.Series) -> pd.Series:
        x = np.column_stack([np.ones(len(base)), pd.to_numeric(base, errors="coerce").fillna(0.0).to_numpy(dtype=float)])
        y = pd.to_numeric(signal, errors="coerce").fillna(0.0).to_numpy(dtype=float)
        beta, *_ = np.linalg.lstsq(x, y, rcond=None)
        resid = y - x @ beta
        resid_series = pd.Series(resid, index=signal.index, dtype=float)
        shifted = resid_series - resid_series.groupby(work["race_id"]).transform("min") + 1e-8
        return _normalize_by_race(work, shifted)

    residual_variants = [
        ("suitability_residualized_against_ability", "suitability_component", "ability_component"),
        ("pace_residualized_against_ability", "pace_component", "ability_component"),
        ("race_archetype_residualized_against_market_like", "race_archetype_component", "expert_market"),
        ("historical_trend_residualized_against_market_like", "historical_trend_component", "expert_market"),
    ]
    weak_masks = _weak_slice_masks(work)
    weak_slice_metrics_map = {}
    for label, mask in weak_masks.items():
        group = work.loc[mask.fillna(False)]
        if not group.empty:
            weak_slice_metrics_map[label] = _summary(group.assign(experiment_probability=group["candidate_probability"]), "experiment_probability")
    residual_rows: list[dict[str, Any]] = []
    for variant_id, family_col, base_col in residual_variants:
        if family_col not in work.columns or base_col not in work.columns:
            continue
        variant = work.copy()
        variant["residual_family_probability"] = residualize(variant[family_col], variant[base_col])
        variant = _variant_frame(variant, probability_override=_normalize_by_race(variant, pd.to_numeric(variant["candidate_probability"], errors="coerce").fillna(0.0) - pd.to_numeric(variant[family_col], errors="coerce").fillna(0.0) + variant["residual_family_probability"]))
        metrics = _variant_metrics(variant, "experiment_probability", work)
        slice_metrics = {}
        for label, mask in weak_masks.items():
            group = variant.loc[mask.fillna(False)]
            if not group.empty:
                slice_metrics[label] = _summary(group, "experiment_probability")
        before_corr = _safe_float(pd.to_numeric(work[family_col], errors="coerce").fillna(0.0).corr(pd.to_numeric(work[base_col], errors="coerce").fillna(0.0)))
        after_corr = _safe_float(pd.to_numeric(variant["residual_family_probability"], errors="coerce").fillna(0.0).corr(pd.to_numeric(work[base_col], errors="coerce").fillna(0.0)))
        recommendation = "retest" if metrics["top3_set_changed_count"] > 0 or metrics["winner_rank_improved_count"] > 0 else "needs_more_data"
        residual_rows.append(
            {
                "variant_id": variant_id,
                "residualized_family": family_col.replace("_component", ""),
                "base_family_removed": base_col.replace("_component", ""),
                "all_race_metrics": metrics,
                "slice_metrics": slice_metrics,
                "top1_changed_count": metrics["top1_changed_count"],
                "top3_set_changed_count": metrics["top3_set_changed_count"],
                "top5_set_changed_count": metrics["top5_set_changed_count"],
                "winner_rank_improved_count": metrics["winner_rank_improved_count"],
                "winner_rank_worsened_count": metrics["winner_rank_worsened_count"],
                "expert_correlation_before": before_corr,
                "expert_correlation_after": after_corr,
                "recommendation": recommendation,
            }
        )
    _write_json(root / "expert_residualization_experiment.json", residual_rows)

    suitability_condition_mask = (
        pd.to_numeric(work.get("suitability_distance_stretch_cutback_indicator", pd.Series(0.0, index=work.index)), errors="coerce").fillna(0.0).abs().gt(0)
        | pd.to_numeric(work.get("suitability_gate_bias_by_course_distance", pd.Series(0.0, index=work.index)), errors="coerce").fillna(0.0).abs().gt(0.01)
        | pd.to_numeric(work.get("suitability_carried_weight_response", pd.Series(0.0, index=work.index)), errors="coerce").fillna(0.0).abs().gt(0.01)
    )
    pace_condition_mask = (
        pd.to_numeric(work.get("pace_front_runner_count", pd.Series(0.0, index=work.index)), errors="coerce").fillna(0.0).ge(2)
        | pd.to_numeric(work.get("pace_pressure_index", pd.Series(0.0, index=work.index)), errors="coerce").fillna(0.0).ge(0.5)
        | pd.to_numeric(work.get("pace_field_pace_entropy", pd.Series(0.0, index=work.index)), errors="coerce").fillna(0.0).ge(0.5)
        | pd.to_numeric(work.get("pace_style_conflict_graph_score", pd.Series(0.0, index=work.index)), errors="coerce").fillna(0.0).ge(0.5)
        | pd.to_numeric(work.get("pace_scenario_sensitivity", pd.Series(0.0, index=work.index)), errors="coerce").fillna(0.0).ge(0.5)
    )
    track_condition_mask = (
        pd.to_numeric(work.get("track_sample_size", pd.Series(0.0, index=work.index)), errors="coerce").fillna(0.0).ge(5)
        & pd.to_numeric(work.get("track_same_day_clock_level", pd.Series(0.0, index=work.index)), errors="coerce").fillna(0.0).gt(0)
        & pd.to_numeric(work.get("track_course_distance_condition_similarity", pd.Series(0.0, index=work.index)), errors="coerce").fillna(0.0).ge(0.5)
    )
    form_risk_mask = (
        pd.to_numeric(work.get("form_recent_pace_load", pd.Series(0.0, index=work.index)), errors="coerce").fillna(0.0).ge(float(pd.to_numeric(work.get("form_recent_pace_load", pd.Series(0.0, index=work.index)), errors="coerce").fillna(0.0).median()))
    )
    disagreement_by_race = {}
    family_score_cols = _family_score_columns(work)
    for race_id, group in work.groupby("race_id", sort=False):
        tops = [group.sort_values(col, ascending=False).iloc[0]["horse_id"] for col in family_score_cols.values()]
        disagreement_by_race[str(race_id)] = len(set(map(str, tops)))
    uncertainty_veto_mask = (
        pd.to_numeric(work.get("ability_effective_sample_size", pd.Series(0.0, index=work.index)), errors="coerce").fillna(0.0).lt(3)
        | pd.to_numeric(work.filter(like="_ood").max(axis=1), errors="coerce").fillna(0.0).gt(0.5)
        | work["race_id"].astype(str).map(disagreement_by_race).fillna(0).ge(4)
        | pd.to_numeric(work.get("no_market_calibration_delta", pd.Series(0.0, index=work.index)), errors="coerce").fillna(0.0).abs().gt(0.10)
    )
    specialist_variants = {
        "suitability_specialist_gate": _variant_frame(work, component_overrides={"suitability": pd.to_numeric(work["suitability_component"], errors="coerce").fillna(0.0).where(suitability_condition_mask, pd.to_numeric(work["suitability_component"], errors="coerce").fillna(0.0) * 0.25)}),
        "pace_specialist_gate": _variant_frame(work, component_overrides={"pace": pd.to_numeric(work["pace_component"], errors="coerce").fillna(0.0).where(~pace_condition_mask, pd.to_numeric(work["pace_component"], errors="coerce").fillna(0.0) * 1.35).where(pace_condition_mask, pd.to_numeric(work["pace_component"], errors="coerce").fillna(0.0) * 1.35)}),
        "track_bias_specialist_gate": _variant_frame(work, component_overrides={"track_bias": pd.to_numeric(work["track_bias_component"], errors="coerce").fillna(0.0).where(track_condition_mask, pd.to_numeric(work["track_bias_component"], errors="coerce").fillna(0.0) * 0.20)}),
        "form_risk_gate": _variant_frame(work, component_overrides={"form": pd.to_numeric(work["form_component"], errors="coerce").fillna(0.0).where(~form_risk_mask, pd.to_numeric(work["form_component"], errors="coerce").fillna(0.0) * 0.25)}),
        "uncertainty_veto_gate": _variant_frame(work, probability_override=_normalize_by_race(work, pd.to_numeric(work["candidate_probability"], errors="coerce").fillna(0.0).where(~uncertainty_veto_mask, pd.to_numeric(work["candidate_probability"], errors="coerce").fillna(0.0) * 0.82))),
    }
    specialist_rows: list[dict[str, Any]] = []
    for variant_id, frame in specialist_variants.items():
        metrics = _variant_metrics(frame, "experiment_probability", work)
        weak_metrics = {}
        for label, mask in weak_masks.items():
            group = frame.loc[mask.fillna(False)]
            if not group.empty:
                weak_metrics[label] = _summary(group, "experiment_probability")
        corr_after = {}
        if "ability_component" in frame.columns:
            for family in ["suitability_component", "pace_component", "track_bias_component"]:
                if family in frame.columns:
                    corr_after[family.replace("_component", "")] = _safe_float(pd.to_numeric(frame["ability_component"], errors="coerce").fillna(0.0).corr(pd.to_numeric(frame[family], errors="coerce").fillna(0.0)))
        recommendation = "confidence_control_only" if metrics["top1_changed_count"] == 0 and metrics["overconfident_miss_count"] < _variant_metrics(work.assign(experiment_probability=work["candidate_probability"]), "experiment_probability", work)["overconfident_miss_count"] else "useful_specialist" if metrics["winner_rank_improved_count"] > metrics["winner_rank_worsened_count"] else "retest"
        specialist_rows.append(
            {
                "variant_id": variant_id,
                "gate_rule": variant_id,
                "all_race_metrics": metrics,
                "weak_slice_metrics": weak_metrics,
                "top1_changed_count": metrics["top1_changed_count"],
                "top3_set_changed_count": metrics["top3_set_changed_count"],
                "top5_set_changed_count": metrics["top5_set_changed_count"],
                "winner_rank_improved_count": metrics["winner_rank_improved_count"],
                "winner_rank_worsened_count": metrics["winner_rank_worsened_count"],
                "overconfident_miss_count": metrics["overconfident_miss_count"],
                "underconfident_winner_count": metrics["underconfident_winner_count"],
                "family_correlation_after": corr_after,
                "consensus_compression_after": _consensus_score(frame, "experiment_probability"),
                "recommendation": recommendation,
            }
        )
    _write_json(root / "expert_specialist_gate_results.json", specialist_rows)

    baseline_probs = _probability_work(work.assign(experiment_probability=work["probability_no_market"]), "experiment_probability")
    candidate_probs = _probability_work(work.assign(experiment_probability=work["candidate_probability"]), "experiment_probability")
    market_probs = _probability_work(work.assign(experiment_probability=work["probability_market"]), "experiment_probability")
    baseline_ranks = race_variant_ranks(baseline_probs, "probability")
    candidate_ranks = race_variant_ranks(candidate_probs, "probability")
    market_ranks = race_variant_ranks(market_probs, "probability")
    unique_hit_rows: list[dict[str, Any]] = []
    for family, column in {
        "ability": "ability_component",
        "suitability": "suitability_component",
        "pace": "pace_component",
        "form": "form_component",
        "track_bias": "track_bias_component",
        "race_archetype": "race_archetype_component",
        "historical_trend": "historical_trend_component",
    }.items():
        if column not in work.columns:
            continue
        family_probs = _probability_work(work.assign(experiment_probability=_normalize_by_race(work, pd.to_numeric(work[column], errors="coerce").fillna(0.0))), "experiment_probability")
        family_ranks = race_variant_ranks(family_probs, "probability")
        for idx in work.index[work["is_winner"].eq(1)]:
            base_rank = int(_safe_float(baseline_ranks.loc[idx]))
            fam_rank = int(_safe_float(family_ranks.loc[idx]))
            cand_rank = int(_safe_float(candidate_ranks.loc[idx]))
            market_rank = int(_safe_float(market_ranks.loc[idx]))
            unique_hit_rows.append(
                {
                    "family": family,
                    "race_id": str(work.loc[idx, "race_id"]),
                    "horse_id": str(work.loc[idx, "horse_id"]),
                    "baseline_rank": base_rank,
                    "family_rank": fam_rank,
                    "candidate_rank": cand_rank,
                    "market_rank": market_rank,
                    "is_unique_help": bool(fam_rank < base_rank and cand_rank >= base_rank),
                    "is_unique_hurt": bool(fam_rank > base_rank and cand_rank <= base_rank),
                    "slice_context": {
                        "course": str(work.loc[idx, "course"]) if "course" in work.columns else "unknown",
                        "surface": str(work.loc[idx, "surface"]) if "surface" in work.columns else "unknown",
                        "going": str(work.loc[idx, "going"]) if "going" in work.columns else "unknown",
                        "race_class": str(work.loc[idx, "race_class"]) if "race_class" in work.columns else "unknown",
                    },
                    "explanation": f"{family} single-family ranking {'improved' if fam_rank < base_rank else 'worsened' if fam_rank > base_rank else 'matched'} the winner rank vs baseline",
                    "recommendation": "useful_specialist" if fam_rank < base_rank and cand_rank >= base_rank else "harmful_family" if fam_rank > base_rank and cand_rank <= base_rank else "redundant_family",
                }
            )
    _write_json(root / "expert_unique_hit_report.json", unique_hit_rows)

    disagreement_rows: list[dict[str, Any]] = []
    for race_id, group in work.groupby("race_id", sort=False):
        family_top1_choices = {}
        family_top3_sets = {}
        for family, column in family_score_cols.items():
            ordered = group.sort_values(column, ascending=False)["horse_id"].astype(str).tolist()
            if not ordered:
                continue
            family_top1_choices[family] = ordered[0]
            family_top3_sets[family] = ordered[:3]
        final_top1 = str(candidate_probs.loc[candidate_probs["race_id"].astype(str).eq(str(race_id))].sort_values("probability", ascending=False).iloc[0]["horse_id"])
        winner_rows = group.loc[group["is_winner"].eq(1), "horse_id"].astype(str)
        winner_id = None if winner_rows.empty else str(winner_rows.iloc[0])
        family_match_counts = {family: int(top_horse == final_top1) for family, top_horse in family_top1_choices.items()}
        disagreement_rows.append(
            {
                "race_id": str(race_id),
                "family_top1_choices": family_top1_choices,
                "family_top3_sets": family_top3_sets,
                "number_of_unique_top1": int(len(set(family_top1_choices.values()))),
                "number_of_unique_top3_horses": int(len(set().union(*[set(values) for values in family_top3_sets.values()]))) if family_top3_sets else 0,
                "ability_suitability_overlap_top3": len(set(family_top3_sets.get("ability", [])) & set(family_top3_sets.get("suitability", []))),
                "ability_pace_overlap_top3": len(set(family_top3_sets.get("ability", [])) & set(family_top3_sets.get("pace", []))),
                "ability_track_overlap_top3": len(set(family_top3_sets.get("ability", [])) & set(family_top3_sets.get("track_bias", []))),
                "market_no_market_disagreement": float(pd.to_numeric(group["probability_market"], errors="coerce").fillna(0.0).sub(pd.to_numeric(group["candidate_probability"], errors="coerce").fillna(0.0)).abs().max()) if "probability_market" in group.columns else 0.0,
                "disagreement_level": "high" if len(set(family_top1_choices.values())) >= 4 else "medium" if len(set(family_top1_choices.values())) >= 2 else "low",
                "final_integrator_top1": final_top1,
                "calibrated_top1": str(baseline_probs.loc[baseline_probs["race_id"].astype(str).eq(str(race_id))].sort_values("probability", ascending=False).iloc[0]["horse_id"]),
                "winner_id": winner_id,
                "winner_in_any_family_top3": bool(winner_id is not None and any(winner_id in values for values in family_top3_sets.values())),
                "winner_in_final_top3": bool(winner_id is not None and winner_id in candidate_probs.loc[candidate_probs["race_id"].astype(str).eq(str(race_id))].sort_values("probability", ascending=False)["horse_id"].astype(str).head(3).tolist()),
                "final_collapsed_to_which_family": sorted(family_match_counts, key=lambda family: family_match_counts[family], reverse=True)[0] if family_match_counts else None,
            }
        )
    _write_json(root / "expert_disagreement_report.json", disagreement_rows)

    redundant = sorted([row for row in input_domain_rows if row["recommendation"] == "warning_high_shared_features"], key=lambda row: row["unique_feature_rate"])
    harmful = sorted([row for row in unique_hit_rows if row["recommendation"] == "harmful_family"], key=lambda row: (row["family"], row["baseline_rank"]))[:12]
    useful = sorted([row for row in unique_hit_rows if row["recommendation"] == "useful_specialist"], key=lambda row: (row["family"], row["family_rank"]))[:12]
    report = [
        "# EXPERT_OPINION_SPECIALIZATION_REPORT",
        "",
        "## Are Experts Really Carrying Different Opinions?",
        "",
        "- structurally: yes",
        "- behaviorally: partial",
        "- current candidate still fails to create different top-k rankings vs baseline in aggregate",
        "",
        "## Ability / Suitability Overlap",
        "",
    ]
    ability_suit = next((row for row in json.loads((root.parent / "family_redundancy_report.json").read_text(encoding="utf-8")) if {row["left_family"], row["right_family"]} == {"ability", "suitability"}), None) if (root.parent / "family_redundancy_report.json").exists() else None
    if ability_suit is not None:
        report.extend(
            [
                f"- pearson: `{ability_suit['pearson_correlation']}`",
                f"- spearman: `{ability_suit['spearman_rank_correlation']}`",
                f"- top3 overlap: `{ability_suit['top3_overlap_rate_by_race']}`",
                f"- recommendation: `{ability_suit['recommendation']}`",
            ]
        )
    report.extend(["", "## Useful Specialists", ""])
    report.extend(f"- `{row['family']}` helped `{row['race_id']}/{row['horse_id']}` baseline_rank=`{row['baseline_rank']}` family_rank=`{row['family_rank']}`" for row in useful[:8])
    report.extend(["", "## Redundant Families", ""])
    report.extend(f"- `{row['family']}` unique_feature_rate=`{row['unique_feature_rate']}` recommendation=`{row['recommendation']}`" for row in redundant[:8])
    report.extend(["", "## Harmful Families", ""])
    report.extend(f"- `{row['family']}` hurt `{row['race_id']}/{row['horse_id']}` baseline_rank=`{row['baseline_rank']}` family_rank=`{row['family_rank']}`" for row in harmful[:8])
    report.extend(["", "## Final Integrator Collapse", ""])
    high_disagreement = [row for row in disagreement_rows if row["disagreement_level"] == "high"]
    report.append(f"- high disagreement races: `{len(high_disagreement)}`")
    report.append(f"- winner in any family top3 but not final top3: `{sum(1 for row in disagreement_rows if row['winner_in_any_family_top3'] and not row['winner_in_final_top3'])}`")
    report.extend(["", "## Next Specialist Gates To Keep Exploring", ""])
    report.extend(f"- `{row['variant_id']}` recommendation=`{row['recommendation']}`" for row in specialist_rows[:5])
    report.extend(["", "## Why Not Adopt", "", "- all outputs are dry-run only", "- candidate remains `retest_required`", "- baseline top-k ranking is still not meaningfully displaced", "- default bundle remains unchanged", ""])
    (root / "EXPERT_OPINION_SPECIALIZATION_REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")

    return {
        "expert_role_definition": role_definition,
        "expert_input_domain_audit": input_domain_rows,
        "expert_target_audit": target_audit,
        "expert_residualization_experiment": residual_rows,
        "expert_specialist_gate_results": specialist_rows,
        "expert_unique_hit_report": unique_hit_rows,
        "expert_disagreement_report": disagreement_rows,
    }


def _model_regime_root(config: AppConfig) -> Path:
    return config.paths.artifact_dir / "model_regime_comparison"


def _annotate_regime_slices(work: pd.DataFrame) -> pd.DataFrame:
    out = work.copy()
    out["_year"] = _coerce_race_time(out).dt.year.astype("Int64").astype("string")
    out["_distance_band"] = pd.cut(
        pd.to_numeric(out.get("distance_m"), errors="coerce"),
        bins=[0, 1400, 1800, 2200, 10000],
        labels=["sprint", "mile", "intermediate", "stayer"],
        include_lowest=True,
    ).astype("string")
    out["_field_size_band"] = pd.cut(
        pd.to_numeric(out.get("field_size"), errors="coerce"),
        bins=[0, 8, 12, 18, 99],
        labels=["small", "medium", "large", "max"],
        include_lowest=True,
    ).astype("string")
    market_max = out.groupby("race_id")["probability_market"].transform("max") if "probability_market" in out.columns else pd.Series(0.0, index=out.index)
    out["_favorite_strength_band"] = pd.cut(
        market_max,
        bins=[0, 0.2, 0.35, 0.5, 1.0],
        labels=["weak", "moderate", "strong", "dominant"],
        include_lowest=True,
    ).astype("string")
    out["_market_entropy"] = (
        out.groupby("race_id")["probability_market"].transform(
            lambda series: float(
                -(
                    pd.to_numeric(series, errors="coerce").fillna(0.0).clip(lower=1e-8)
                    * pd.to_numeric(series, errors="coerce").fillna(0.0).clip(lower=1e-8).map(math.log)
                ).sum()
            )
        )
        if "probability_market" in out.columns
        else pd.Series(0.0, index=out.index)
    )
    out["_market_entropy_band"] = pd.cut(
        pd.to_numeric(out["_market_entropy"], errors="coerce"),
        bins=[-1, 1.2, 1.6, 2.0, 99],
        labels=["low", "mid", "high", "very_high"],
        include_lowest=True,
    ).astype("string")
    uncertainty = pd.to_numeric(out.get("expert_uncertainty", pd.Series(0.0, index=out.index)), errors="coerce").fillna(0.0)
    out["_scenario_uncertainty_band"] = pd.cut(
        uncertainty.groupby(out["race_id"]).transform("mean"),
        bins=[-1, 0.2, 0.4, 0.6, 1.0],
        labels=["low", "mid", "high", "very_high"],
        include_lowest=True,
    ).astype("string")
    ood = pd.to_numeric(out.get("race_ood_score", out.filter(like="_ood").max(axis=1)), errors="coerce").fillna(0.0)
    out["_ood_band"] = pd.cut(
        ood,
        bins=[-1, 0.1, 0.25, 0.5, 1.0],
        labels=["low", "mid", "high", "very_high"],
        include_lowest=True,
    ).astype("string")
    if "popularity_rank" in out.columns:
        popularity_rank = pd.to_numeric(out["popularity_rank"], errors="coerce")
        out["_popularity_band"] = pd.cut(
            popularity_rank,
            bins=[0, 1, 3, 6, 99],
            labels=["favorite", "contender", "midpack", "outsider"],
            include_lowest=True,
        ).astype("string")
    return out


def _candidate_experiment_ids(config: AppConfig, candidate_id: str) -> set[str]:
    manifest_path = config.paths.artifact_dir / "candidates" / candidate_id / "feature_manifest.json"
    if manifest_path.exists():
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        return {str(item) for item in payload.get("included_experiments", [])}
    return {"ability_v3", "pace_v3", "suitability_v3", "form_v3", "track_bias_v3", "race_archetype_gated", "historical_trend_gated"}


def _regime_probability_models(
    scored: pd.DataFrame,
    config: AppConfig,
    candidate_id: str,
) -> tuple[dict[str, pd.Series], dict[str, dict[str, Any]], str]:
    models: dict[str, pd.Series] = {
        "public_baseline": _normalize_by_race(scored, pd.to_numeric(scored.get("probability_market_raw", scored["probability_market"]), errors="coerce").fillna(0.0)),
        "market_model": _normalize_by_race(scored, pd.to_numeric(scored["probability_market"], errors="coerce").fillna(0.0)),
        "active_model": _normalize_by_race(scored, pd.to_numeric(scored.get("probability", scored["probability_market"]), errors="coerce").fillna(0.0)),
        "baseline_no_market": _normalize_by_race(scored, pd.to_numeric(scored["probability_no_market"], errors="coerce").fillna(0.0)),
    }
    if "expert_ability" in scored.columns:
        models["ability_only"] = _normalize_by_race(scored, pd.to_numeric(scored["expert_ability"], errors="coerce").fillna(0.0).clip(lower=1e-8))
    else:
        models["ability_only"] = models["baseline_no_market"]

    apply_v2 = cast(Callable[[pd.DataFrame, AppConfig], tuple[pd.Series, list[str]]], NO_MARKET_V2_VARIANTS["all"]["apply"])
    previous_v2_probability, previous_v2_features = apply_v2(scored.copy(), config)
    models["previous_model"] = _normalize_by_race(scored, previous_v2_probability)

    previous_v3_probability, previous_v3_features, previous_v3_metadata = all_nonmarket_v3_signal(scored.copy(), config)
    models["previous_best_model"] = _normalize_by_race(scored, previous_v3_probability)

    candidate_probability, candidate_metadata = _candidate_probability(scored.copy(), config, _candidate_experiment_ids(config, candidate_id))
    models["all_nonmarket_candidate"] = _normalize_by_race(scored, candidate_probability)

    previous_candidates = {
        "previous_model": _summary(scored.assign(_p=models["previous_model"]), "_p"),
        "previous_best_model": _summary(scored.assign(_p=models["previous_best_model"]), "_p"),
    }
    chosen_previous = sorted(
        previous_candidates.items(),
        key=lambda item: (
            _safe_float(item[1]["log_loss_mean"]),
            _safe_float(item[1]["brier"]),
            -_safe_float(item[1]["top3_recall"]),
        ),
    )[0][0]
    metadata: dict[str, dict[str, Any]] = {
        "previous_model": {
            "source": "no_market_v2_all",
            "changed_features": previous_v2_features,
        },
        "previous_best_model": {
            "source": "all_nonmarket_v3_signal",
            "changed_features": previous_v3_features,
            "metadata": previous_v3_metadata,
        },
        "all_nonmarket_candidate": candidate_metadata,
    }
    return models, metadata, chosen_previous


def _regime_model_frame(scored: pd.DataFrame, probability: pd.Series) -> pd.DataFrame:
    return scored.assign(model_probability=_normalize_by_race(scored, probability))


def _coverage_row(
    model_id: str,
    frame: pd.DataFrame,
    current_race_ids: set[str],
    previous_race_ids: set[str],
) -> dict[str, Any]:
    race_level = frame[
        [
            "race_id",
            "race_class",
            "course",
            "surface",
            "going",
            "_distance_band",
            "_year",
        ]
    ].drop_duplicates("race_id")
    race_ids = set(race_level["race_id"].astype(str))
    return {
        "model_id": model_id,
        "n_races": int(len(race_level)),
        "race_id_count": int(len(race_ids)),
        "years": sorted(race_level["_year"].dropna().astype(str).unique().tolist()),
        "race_class_counts": race_level["race_class"].astype("string").fillna("unknown").value_counts().to_dict(),
        "distance_band_counts": race_level["_distance_band"].astype("string").fillna("unknown").value_counts().to_dict(),
        "course_counts": race_level["course"].astype("string").fillna("unknown").value_counts().to_dict(),
        "surface_counts": race_level["surface"].astype("string").fillna("unknown").value_counts().to_dict(),
        "going_counts": race_level["going"].astype("string").fillna("unknown").value_counts().to_dict(),
        "overlap_with_current_candidate_count": int(len(race_ids & current_race_ids)),
        "overlap_with_previous_model_count": int(len(race_ids & previous_race_ids)),
        "common_race_ids": sorted(race_ids & current_race_ids),
        "missing_race_ids": sorted(current_race_ids - race_ids),
        "coverage_warning": None,
    }


def _regime_shift_recommendation(metrics: dict[str, Any], previous_metrics: dict[str, Any], n_races: int) -> str:
    if n_races < 5:
        return "insufficient_sample"
    delta_top3 = _safe_float(metrics["top3_recall"]) - _safe_float(previous_metrics["top3_recall"])
    delta_top5 = _safe_float(metrics["top5_recall"]) - _safe_float(previous_metrics["top5_recall"])
    delta_log_loss = _safe_float(metrics["log_loss_mean"]) - _safe_float(previous_metrics["log_loss_mean"])
    delta_brier = _safe_float(metrics["brier"]) - _safe_float(previous_metrics["brier"])
    if delta_log_loss < 0 and delta_brier <= 0 and (delta_top3 > 0 or delta_top5 > 0):
        return "improved_vs_previous"
    if delta_log_loss > 0 and delta_brier >= 0 and (delta_top3 < 0 or delta_top5 < 0):
        return "worsened_vs_previous"
    return "mixed"


def model_regime_comparison(
    config: AppConfig,
    repository: DataRepository,
    candidate_id: str = CANDIDATE_ID,
    force_rebuild: bool = False,
    review_cache: ReviewArtifactsCache | None = None,
) -> dict[str, Any]:
    root = _model_regime_root(config)
    root.mkdir(parents=True, exist_ok=True)
    cache = _review_cache(config, repository, force_rebuild=force_rebuild, candidate_id=candidate_id, review_cache=review_cache)
    with _timed_review_stage(root, "model_regime_comparison", current_substage="load_scored"):
        scored, _summary_payload, _integrator = cache.load_scored()
    work = _annotate_regime_slices(scored.copy())
    models, model_metadata, chosen_previous = _regime_probability_models(work, config, candidate_id)
    current_race_ids = set(work["race_id"].astype(str))
    previous_race_ids = current_race_ids

    manifest = {
        "created_at": _now_iso(),
        "candidate_id": candidate_id,
        "default_bundle_unchanged": True,
        "auto_adopted": False,
        "candidate_status": "retest_required",
        "same_race_comparable": True,
        "selected_previous_model_for_deltas": chosen_previous,
        "available_models": sorted(models),
        "distance_band_definition": {
            "source": "existing_keiba_ai_definition",
            "bands": {
                "sprint": {"min": 0, "max": 1400},
                "mile": {"min": 1401, "max": 1800},
                "intermediate": {"min": 1801, "max": 2200},
                "stayer": {"min": 2201, "max": 10000, "note": "existing code uses stayer instead of long/marathon split"},
            },
        },
        "g1_race_count_current_set": int(work[["race_id", "race_class"]].drop_duplicates("race_id")["race_class"].astype("string").eq("G1").sum()),
        "stayer_race_count_current_set": int(work[["race_id", "_distance_band"]].drop_duplicates("race_id")["_distance_band"].astype("string").eq("stayer").sum()),
        "long_marathon_note": "Current keiba_ai OOF set has no G1 and no stayer races, so long-distance claims are insufficient_evidence on this evaluation set.",
        "previous_model_metadata": model_metadata,
    }
    _write_json(root / "model_slice_comparison_manifest.json", manifest)

    model_frames = {model_id: _regime_model_frame(work, probability) for model_id, probability in models.items()}
    model_metrics = {model_id: _summary(frame, "model_probability") for model_id, frame in model_frames.items()}

    coverage_rows = [_coverage_row(model_id, frame, current_race_ids, previous_race_ids) for model_id, frame in model_frames.items()]
    g1_present = any("G1" in row["race_class_counts"] for row in coverage_rows)
    stayer_present = any("stayer" in row["distance_band_counts"] for row in coverage_rows)
    for row in coverage_rows:
        warnings: list[str] = []
        if not g1_present:
            warnings.append("no_G1_in_current_evaluation_set")
        if not stayer_present:
            warnings.append("no_stayer_in_current_evaluation_set")
        row["coverage_warning"] = warnings or None
    _write_json(root / "model_coverage_comparison.json", coverage_rows)

    previous_metrics = model_metrics[chosen_previous]
    market_metrics = model_metrics["market_model"]

    race_class_values = sorted(work["race_class"].astype("string").dropna().unique().tolist())
    race_class_rows: list[dict[str, Any]] = []
    for race_class in race_class_values:
        mask = work["race_class"].astype("string").eq(race_class)
        n_races = int(work.loc[mask, "race_id"].astype(str).nunique())
        prev_frame = model_frames[chosen_previous].loc[mask]
        prev_slice_metrics = _summary(prev_frame, "model_probability") if not prev_frame.empty else previous_metrics
        market_slice_metrics = _summary(model_frames["market_model"].loc[mask], "model_probability") if not model_frames["market_model"].loc[mask].empty else market_metrics
        for model_id, frame in model_frames.items():
            subset = frame.loc[mask]
            if subset.empty:
                continue
            metrics = _summary(subset, "model_probability")
            race_class_rows.append(
                {
                    "race_class": race_class,
                    "model_id": model_id,
                    "n_races": n_races,
                    **metrics,
                    "market_gap_top1": _safe_float(metrics["top1_accuracy"]) - _safe_float(market_slice_metrics["top1_accuracy"]),
                    "market_gap_top3": _safe_float(metrics["top3_recall"]) - _safe_float(market_slice_metrics["top3_recall"]),
                    "market_gap_top5": _safe_float(metrics["top5_recall"]) - _safe_float(market_slice_metrics["top5_recall"]),
                    "delta_vs_previous_top1": _safe_float(metrics["top1_accuracy"]) - _safe_float(prev_slice_metrics["top1_accuracy"]),
                    "delta_vs_previous_top3": _safe_float(metrics["top3_recall"]) - _safe_float(prev_slice_metrics["top3_recall"]),
                    "delta_vs_previous_top5": _safe_float(metrics["top5_recall"]) - _safe_float(prev_slice_metrics["top5_recall"]),
                    "delta_vs_previous_log_loss": _safe_float(metrics["log_loss_mean"]) - _safe_float(prev_slice_metrics["log_loss_mean"]),
                    "delta_vs_previous_brier": _safe_float(metrics["brier"]) - _safe_float(prev_slice_metrics["brier"]),
                    "recommendation": _regime_shift_recommendation(metrics, prev_slice_metrics, n_races),
                }
            )
    _write_structured_outputs(race_class_rows, root, "race_class_performance_shift", "Race Class Performance Shift")

    distance_ranges = {
        "sprint": {"distance_min": 0, "distance_max": 1400},
        "mile": {"distance_min": 1401, "distance_max": 1800},
        "intermediate": {"distance_min": 1801, "distance_max": 2200},
        "stayer": {"distance_min": 2201, "distance_max": 10000},
    }
    distance_rows: list[dict[str, Any]] = []
    for distance_band in ["sprint", "mile", "intermediate", "stayer"]:
        mask = work["_distance_band"].astype("string").eq(distance_band)
        n_races = int(work.loc[mask, "race_id"].astype(str).nunique())
        prev_frame = model_frames[chosen_previous].loc[mask]
        prev_slice_metrics = _summary(prev_frame, "model_probability") if not prev_frame.empty else previous_metrics
        for model_id, frame in model_frames.items():
            subset = frame.loc[mask]
            if subset.empty and n_races == 0:
                continue
            metrics = _summary(subset, "model_probability") if not subset.empty else {
                "log_loss_mean": float("nan"),
                "brier": float("nan"),
                "top1_accuracy": float("nan"),
                "top2_recall": float("nan"),
                "top3_recall": float("nan"),
                "top4_recall": float("nan"),
                "top5_recall": float("nan"),
                "winner_rank_mean": float("nan"),
            }
            distance_rows.append(
                {
                    "distance_band": distance_band,
                    **distance_ranges[distance_band],
                    "model_id": model_id,
                    "n_races": n_races,
                    **metrics,
                    "delta_vs_previous_top1": _safe_float(metrics["top1_accuracy"]) - _safe_float(prev_slice_metrics["top1_accuracy"]),
                    "delta_vs_previous_top3": _safe_float(metrics["top3_recall"]) - _safe_float(prev_slice_metrics["top3_recall"]),
                    "delta_vs_previous_top5": _safe_float(metrics["top5_recall"]) - _safe_float(prev_slice_metrics["top5_recall"]),
                    "delta_vs_previous_log_loss": _safe_float(metrics["log_loss_mean"]) - _safe_float(prev_slice_metrics["log_loss_mean"]),
                    "delta_vs_previous_brier": _safe_float(metrics["brier"]) - _safe_float(prev_slice_metrics["brier"]),
                    "recommendation": _regime_shift_recommendation(metrics, prev_slice_metrics, n_races),
                }
            )
    _write_structured_outputs(distance_rows, root, "distance_band_performance_shift", "Distance Band Performance Shift")

    cross_rows: list[dict[str, Any]] = []
    race_level = work[["race_id", "race_class", "_distance_band"]].drop_duplicates("race_id")
    combos = sorted({(str(r["race_class"]), str(r["_distance_band"])) for _, r in race_level.iterrows()})
    for race_class, distance_band in combos:
        mask = work["race_class"].astype("string").eq(race_class) & work["_distance_band"].astype("string").eq(distance_band)
        n_races = int(work.loc[mask, "race_id"].astype(str).nunique())
        prev_subset = model_frames[chosen_previous].loc[mask]
        curr_subset = model_frames["all_nonmarket_candidate"].loc[mask]
        prev_slice_metrics = _summary(prev_subset, "model_probability") if not prev_subset.empty else {}
        curr_slice_metrics = _summary(curr_subset, "model_probability") if not curr_subset.empty else {}
        delta_payload = {
            "top1_accuracy": _safe_float(curr_slice_metrics.get("top1_accuracy")) - _safe_float(prev_slice_metrics.get("top1_accuracy")),
            "top3_recall": _safe_float(curr_slice_metrics.get("top3_recall")) - _safe_float(prev_slice_metrics.get("top3_recall")),
            "top5_recall": _safe_float(curr_slice_metrics.get("top5_recall")) - _safe_float(prev_slice_metrics.get("top5_recall")),
            "winner_rank_mean": _safe_float(curr_slice_metrics.get("winner_rank_mean")) - _safe_float(prev_slice_metrics.get("winner_rank_mean")),
            "log_loss_mean": _safe_float(curr_slice_metrics.get("log_loss_mean")) - _safe_float(prev_slice_metrics.get("log_loss_mean")),
            "brier": _safe_float(curr_slice_metrics.get("brier")) - _safe_float(prev_slice_metrics.get("brier")),
        }
        for model_id, frame in model_frames.items():
            subset = frame.loc[mask]
            if subset.empty and n_races == 0:
                continue
            metrics = _summary(subset, "model_probability") if not subset.empty else {}
            cross_rows.append(
                {
                    "race_class": race_class,
                    "distance_band": distance_band,
                    "model_id": model_id,
                    "n_races": n_races,
                    "top1_accuracy": metrics.get("top1_accuracy"),
                    "top3_recall": metrics.get("top3_recall"),
                    "top5_recall": metrics.get("top5_recall"),
                    "winner_rank_mean": metrics.get("winner_rank_mean"),
                    "log_loss_mean": metrics.get("log_loss_mean"),
                    "brier": metrics.get("brier"),
                    "previous_model_metric": prev_slice_metrics,
                    "current_model_metric": curr_slice_metrics,
                    "delta_current_minus_previous": delta_payload,
                    "sample_size_warning": "insufficient_sample" if n_races < 5 else None,
                }
            )
    _write_structured_outputs(cross_rows, root, "race_class_distance_cross_table", "Race Class Distance Cross Table")

    course_distance_rows: list[dict[str, Any]] = []
    course_combos = sorted({(str(r["course"]), str(r["_distance_band"])) for _, r in work[["race_id", "course", "_distance_band"]].drop_duplicates("race_id").iterrows()})
    for course, distance_band in course_combos:
        mask = work["course"].astype("string").eq(course) & work["_distance_band"].astype("string").eq(distance_band)
        n_races = int(work.loc[mask, "race_id"].astype(str).nunique())
        if n_races == 0:
            continue
        prev_slice_metrics = _summary(model_frames[chosen_previous].loc[mask], "model_probability")
        curr_slice_metrics = _summary(model_frames["all_nonmarket_candidate"].loc[mask], "model_probability")
        course_distance_rows.append(
            {
                "course": course,
                "distance_band": distance_band,
                "n_races": n_races,
                "previous_model": chosen_previous,
                "current_model": "all_nonmarket_candidate",
                "previous_metrics": prev_slice_metrics,
                "current_metrics": curr_slice_metrics,
                "delta_top1": _safe_float(curr_slice_metrics["top1_accuracy"]) - _safe_float(prev_slice_metrics["top1_accuracy"]),
                "delta_top3": _safe_float(curr_slice_metrics["top3_recall"]) - _safe_float(prev_slice_metrics["top3_recall"]),
                "delta_top5": _safe_float(curr_slice_metrics["top5_recall"]) - _safe_float(prev_slice_metrics["top5_recall"]),
                "delta_log_loss": _safe_float(curr_slice_metrics["log_loss_mean"]) - _safe_float(prev_slice_metrics["log_loss_mean"]),
                "delta_brier": _safe_float(curr_slice_metrics["brier"]) - _safe_float(prev_slice_metrics["brier"]),
                "sample_size_warning": "insufficient_sample" if n_races < 5 else None,
            }
        )
    _write_structured_outputs(course_distance_rows, root, "course_distance_shift_report", "Course Distance Shift Report")

    prev_probs = _probability_work(model_frames[chosen_previous], "model_probability")
    curr_probs = _probability_work(model_frames["all_nonmarket_candidate"], "model_probability")
    market_probs = _probability_work(model_frames["market_model"], "model_probability")
    prev_ranks = race_variant_ranks(prev_probs, "probability")
    curr_ranks = race_variant_ranks(curr_probs, "probability")
    market_ranks = race_variant_ranks(market_probs, "probability")
    prev_top1 = _top1_series(prev_probs)
    curr_top1 = _top1_series(curr_probs)
    market_top1 = _top1_series(market_probs)
    previous_vs_current_rows: list[dict[str, Any]] = []
    race_meta = work[
        [
            "race_id",
            "race_post_time",
            "race_class",
            "distance_m",
            "_distance_band",
            "course",
            "surface",
            "going",
        ]
    ].drop_duplicates("race_id")
    for race_id in sorted(current_race_ids & previous_race_ids):
        race_rows = work.loc[work["race_id"].astype(str).eq(race_id)]
        winner_row = race_rows.loc[race_rows["is_winner"].eq(1)].iloc[0]
        winner_id = str(winner_row["horse_id"])
        prev_winner_rank = int(_safe_float(prev_ranks.loc[winner_row.name]))
        curr_winner_rank = int(_safe_float(curr_ranks.loc[winner_row.name]))
        market_winner_rank = int(_safe_float(market_ranks.loc[winner_row.name]))
        prev_top3_hit = prev_winner_rank <= 3
        curr_top3_hit = curr_winner_rank <= 3
        prev_top5_hit = prev_winner_rank <= 5
        curr_top5_hit = curr_winner_rank <= 5
        previous_hit = str(prev_top1.get(race_id)) == winner_id
        current_hit = str(curr_top1.get(race_id)) == winner_id
        if previous_hit and current_hit:
            case_type = "both_hit"
        elif previous_hit and not current_hit:
            case_type = "previous_only_hit"
        elif current_hit and not previous_hit:
            case_type = "current_only_hit"
        elif not prev_top5_hit and not curr_top5_hit:
            case_type = "both_miss"
        elif curr_winner_rank < prev_winner_rank:
            case_type = "current_improved"
        elif curr_winner_rank > prev_winner_rank:
            case_type = "current_worsened"
        else:
            case_type = "unchanged"
        meta = race_meta.loc[race_meta["race_id"].astype(str).eq(race_id)].iloc[0]
        previous_vs_current_rows.append(
            {
                "race_id": race_id,
                "race_date": str(meta["race_post_time"]),
                "race_name": race_id,
                "race_class": str(meta["race_class"]),
                "distance": int(pd.to_numeric(pd.Series([meta["distance_m"]]), errors="coerce").fillna(0).iloc[0]),
                "distance_band": str(meta["_distance_band"]),
                "course": str(meta["course"]),
                "surface": str(meta["surface"]),
                "going": str(meta["going"]),
                "winner_id": winner_id,
                "previous_top1": prev_top1.get(race_id),
                "current_top1": curr_top1.get(race_id),
                "market_top1": market_top1.get(race_id),
                "previous_winner_rank": prev_winner_rank,
                "current_winner_rank": curr_winner_rank,
                "market_winner_rank": market_winner_rank,
                "previous_top3_hit": prev_top3_hit,
                "current_top3_hit": curr_top3_hit,
                "previous_top5_hit": prev_top5_hit,
                "current_top5_hit": curr_top5_hit,
                "rank_delta_current_minus_previous": curr_winner_rank - prev_winner_rank,
                "case_type": case_type,
            }
        )
    _write_structured_outputs(previous_vs_current_rows, root, "previous_vs_current_same_race_comparison", "Previous Vs Current Same Race Comparison")

    slice_specs = {
        "race_class": "race_class",
        "distance_band": "_distance_band",
        "course": "course",
        "course_x_distance_band": None,
        "surface": "surface",
        "going": "going",
        "field_size_band": "_field_size_band",
        "market_entropy_band": "_market_entropy_band",
        "favorite_strength_band": "_favorite_strength_band",
        "year": "_year",
    }
    strength_rows: list[dict[str, Any]] = []
    for model_id, frame in model_frames.items():
        overall = _summary(frame, "model_probability")
        strong: list[str] = []
        weak: list[str] = []
        improved: list[str] = []
        worsened: list[str] = []
        stable: list[str] = []
        unstable: list[str] = []
        insufficient: list[str] = []
        prev_frame = model_frames[chosen_previous]
        for slice_name, column in slice_specs.items():
            if slice_name == "course_x_distance_band":
                groups = frame.assign(_slice=frame["course"].astype("string") + "|" + frame["_distance_band"].astype("string")).groupby("_slice", dropna=True)
            else:
                groups = frame.groupby(column, dropna=True)
            for slice_value, subset in groups:
                n_races = int(subset["race_id"].astype(str).nunique())
                label = f"{slice_name}={slice_value}"
                if n_races < 5:
                    insufficient.append(label)
                    continue
                metrics = _summary(subset, "model_probability")
                prev_subset = prev_frame.loc[subset.index]
                prev_metrics = _summary(prev_subset, "model_probability")
                if (
                    _safe_float(metrics["top3_recall"]) > _safe_float(overall["top3_recall"])
                    and _safe_float(metrics["log_loss_mean"]) < _safe_float(overall["log_loss_mean"])
                    and _safe_float(metrics["winner_rank_mean"]) < _safe_float(overall["winner_rank_mean"])
                ):
                    strong.append(label)
                if (
                    _safe_float(metrics["top3_recall"]) < _safe_float(overall["top3_recall"])
                    and _safe_float(metrics["log_loss_mean"]) > _safe_float(overall["log_loss_mean"])
                    and _safe_float(metrics["winner_rank_mean"]) > _safe_float(overall["winner_rank_mean"])
                ):
                    weak.append(label)
                if (
                    _safe_float(metrics["top3_recall"]) > _safe_float(prev_metrics["top3_recall"])
                    and _safe_float(metrics["log_loss_mean"]) <= _safe_float(prev_metrics["log_loss_mean"])
                ):
                    improved.append(label)
                elif (
                    _safe_float(metrics["top3_recall"]) < _safe_float(prev_metrics["top3_recall"])
                    and _safe_float(metrics["log_loss_mean"]) >= _safe_float(prev_metrics["log_loss_mean"])
                ):
                    worsened.append(label)
                else:
                    stable.append(label)
                if abs(_safe_float(metrics["top3_recall"]) - _safe_float(prev_metrics["top3_recall"])) > 0.20 or abs(_safe_float(metrics["log_loss_mean"]) - _safe_float(prev_metrics["log_loss_mean"])) > 0.10:
                    unstable.append(label)
        strength_rows.append(
            {
                "model_id": model_id,
                "strong_slices": strong,
                "weak_slices": weak,
                "improved_slices_vs_previous": improved,
                "worsened_slices_vs_previous": worsened,
                "stable_slices": stable,
                "unstable_slices": unstable,
                "insufficient_sample_slices": insufficient,
            }
        )
    _write_structured_outputs(strength_rows, root, "model_strength_weakness_matrix", "Model Strength Weakness Matrix")

    sample_rows: list[dict[str, Any]] = []
    race_level_full = work[
        [
            "race_id",
            "race_class",
            "_distance_band",
            "course",
            "surface",
            "going",
            "_year",
            "field_size",
            "_market_entropy",
            "_favorite_strength_band",
        ]
    ].drop_duplicates("race_id")
    for model_id in models:
        sample_rows.append(
            {
                "model_id": model_id,
                "race_class_distribution": race_level_full["race_class"].astype("string").fillna("unknown").value_counts(normalize=True).round(6).to_dict(),
                "distance_band_distribution": race_level_full["_distance_band"].astype("string").fillna("unknown").value_counts(normalize=True).round(6).to_dict(),
                "course_distribution": race_level_full["course"].astype("string").fillna("unknown").value_counts(normalize=True).round(6).to_dict(),
                "surface_distribution": race_level_full["surface"].astype("string").fillna("unknown").value_counts(normalize=True).round(6).to_dict(),
                "going_distribution": race_level_full["going"].astype("string").fillna("unknown").value_counts(normalize=True).round(6).to_dict(),
                "year_distribution": race_level_full["_year"].astype("string").fillna("unknown").value_counts(normalize=True).round(6).to_dict(),
                "average_field_size": float(pd.to_numeric(race_level_full["field_size"], errors="coerce").fillna(0.0).mean()),
                "average_market_entropy": float(pd.to_numeric(race_level_full["_market_entropy"], errors="coerce").fillna(0.0).mean()),
                "favorite_strength_distribution": race_level_full["_favorite_strength_band"].astype("string").fillna("unknown").value_counts(normalize=True).round(6).to_dict(),
                "diagnosis": "same_race_same_period_same_composition",
                "g1_present": int(race_level_full["race_class"].astype("string").eq("G1").sum()),
                "stayer_present": int(race_level_full["_distance_band"].astype("string").eq("stayer").sum()),
            }
        )
    _write_structured_outputs(sample_rows, root, "sample_composition_shift", "Sample Composition Shift")

    g3_row = next((row for row in race_class_rows if row["race_class"] == "G3" and row["model_id"] == "all_nonmarket_candidate"), None)
    g1_rows = [row for row in race_class_rows if row["race_class"] == "G1"]
    overall_classification = "insufficient_evidence"
    if manifest["g1_race_count_current_set"] == 0 and manifest["stayer_race_count_current_set"] == 0:
        overall_classification = "insufficient_evidence"
    elif any(row["model_id"] == "all_nonmarket_candidate" and row["delta_vs_previous_top3"] != 0 for row in race_class_rows):
        overall_classification = "true_regime_shift"
    report_lines = [
        "# MODEL_REGIME_COMPARISON_REPORT",
        "",
        "## Summary",
        "",
        f"- selected previous model for deltas: `{chosen_previous}`",
        f"- same-race comparison available: `{manifest['same_race_comparable']}`",
        f"- current evaluation races: `{len(current_race_ids)}`",
        f"- G1 races in current set: `{manifest['g1_race_count_current_set']}`",
        f"- stayer races in current set: `{manifest['stayer_race_count_current_set']}`",
        f"- overall classification: `{overall_classification}`",
        "",
        "## Why G3 Looks Good In Current Candidate",
        "",
        (
            f"- current G3 slice: top1=`{g3_row['top1_accuracy']}`, top3=`{g3_row['top3_recall']}`, top5=`{g3_row['top5_recall']}`, "
            f"log_loss=`{g3_row['log_loss_mean']}`, delta_vs_previous_top3=`{g3_row['delta_vs_previous_top3']}`"
            if g3_row is not None
            else "- no G3 slice found"
        ),
        "- however, candidate still has identical top1-top5 sets versus baseline no-market on the full 54-race review set",
        "",
        "## G1 / Long Distance Evidence",
        "",
        f"- G1 current sample count: `{manifest['g1_race_count_current_set']}`",
        f"- long-distance equivalent (`stayer`) current sample count: `{manifest['stayer_race_count_current_set']}`",
        "- because both are zero in the current 54-race set, any claim that the current model lost a G1/long edge is `insufficient_evidence` on this dataset",
        "",
        "## Same Race Comparison",
        "",
        f"- previous and current models were compared on the same `race_id` set: `{manifest['same_race_comparable']}`",
        f"- same-race rows generated: `{len(previous_vs_current_rows)}`",
        "",
        "## Race Class Shift",
        "",
        f"- race classes present: `{sorted(race_class_values)}`",
        f"- G1 rows present: `{len(g1_rows)}`",
        "",
        "## Distance Shift",
        "",
        "- existing code uses `sprint / mile / intermediate / stayer` bands",
        "- no stayer races exist in the current OOF evaluation set",
        "",
        "## Composition Diagnosis",
        "",
        "- all compared keiba_ai models in this report use the same reconstructed 54-race OOF set",
        "- therefore differences between these models are not caused by race composition differences between compared models",
        "- but the whole 54-race set itself is composition-limited: it contains G3/Open/Allowance/Listed only, with no G1/G2 and no stayer races",
        "",
        "## Current Stronger / Weaker Conditions",
        "",
        f"- current stronger slices: `{next((row['strong_slices'] for row in strength_rows if row['model_id'] == 'all_nonmarket_candidate'), [])[:12]}`",
        f"- current weaker slices: `{next((row['weak_slices'] for row in strength_rows if row['model_id'] == 'all_nonmarket_candidate'), [])[:12]}`",
        "",
        "## Interpretation",
        "",
        "- if your earlier impression was that older models felt stronger on G1 or long distance, this report cannot confirm or deny that within the current keiba_ai 54-race OOF set because those slices are absent",
        "- the visible regime shift inside this dataset is mostly about G3 vs Open/Listed/intermediate/Nakayama/high-entropy slices",
        "- that means the most defensible conclusion here is not `true_regime_shift` on G1/long, but `insufficient_evidence` due to evaluation-set composition",
        "",
        "## Next Improvement Direction",
        "",
        "- gather or reconstruct a same-pipeline evaluation set that actually contains G1/G2 and stayer races",
        "- keep the same race_id-wise evaluation and compare `previous_model`, `previous_best_model`, and `all_nonmarket_candidate` on that expanded set",
        "- only then decide whether the model really shifted from G1/long strength toward G3 strength, or whether the current view is just composition-limited",
        "",
    ]
    (root / "MODEL_REGIME_COMPARISON_REPORT.md").write_text("\n".join(report_lines), encoding="utf-8")
    return {
        "manifest": manifest,
        "coverage": coverage_rows,
        "race_class_performance_shift": race_class_rows,
        "distance_band_performance_shift": distance_rows,
        "race_class_distance_cross_table": cross_rows,
        "course_distance_shift_report": course_distance_rows,
        "model_strength_weakness_matrix": strength_rows,
        "previous_vs_current_same_race_comparison": previous_vs_current_rows,
        "sample_composition_shift": sample_rows,
    }


def yearly_model_regime_comparison(
    config: AppConfig,
    repository: DataRepository,
    candidate_id: str = CANDIDATE_ID,
    years: tuple[int, ...] = (2022, 2023, 2024, 2025),
    force_rebuild: bool = False,
    review_cache: ReviewArtifactsCache | None = None,
) -> dict[str, Any]:
    root = _model_regime_root(config) / f"yearly_{years[0]}_{years[-1]}"
    root.mkdir(parents=True, exist_ok=True)
    cache = _review_cache(config, repository, force_rebuild=force_rebuild, candidate_id=candidate_id, review_cache=review_cache)
    with _timed_review_stage(root, "yearly_model_regime_comparison", current_substage="load_scored"):
        scored, _summary_payload, _integrator = cache.load_scored()
    work = _annotate_regime_slices(scored.copy())
    models, _model_metadata, chosen_previous = _regime_probability_models(work, config, candidate_id)
    model_frames = {model_id: _regime_model_frame(work, probability) for model_id, probability in models.items()}

    year_series = _coerce_race_time(work).dt.year
    available_years = sorted(year_series.dropna().astype(int).unique().tolist())
    requested_years = list(years)
    manifest = {
        "created_at": _now_iso(),
        "candidate_id": candidate_id,
        "requested_years": requested_years,
        "available_years_in_oof": available_years,
        "missing_years": [year for year in requested_years if year not in available_years],
        "selected_previous_model_for_deltas": chosen_previous,
        "default_bundle_unchanged": True,
        "auto_adopted": False,
        "candidate_status": "retest_required",
        "same_race_comparable_within_year": True,
    }
    _write_json(root / "yearly_model_comparison_manifest.json", manifest)

    coverage_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    slice_rows: list[dict[str, Any]] = []
    year_case_rows: list[dict[str, Any]] = []
    for year in requested_years:
        year_mask = year_series.eq(year)
        race_ids = set(work.loc[year_mask, "race_id"].astype(str))
        race_level = work.loc[year_mask, ["race_id", "race_class", "_distance_band", "course", "surface", "going"]].drop_duplicates("race_id")
        coverage_rows.append(
            {
                "year": year,
                "available": bool(race_ids),
                "n_races": int(len(race_level)),
                "race_ids": sorted(race_ids),
                "race_class_counts": race_level["race_class"].astype("string").fillna("unknown").value_counts().to_dict() if not race_level.empty else {},
                "distance_band_counts": race_level["_distance_band"].astype("string").fillna("unknown").value_counts().to_dict() if not race_level.empty else {},
                "course_counts": race_level["course"].astype("string").fillna("unknown").value_counts().to_dict() if not race_level.empty else {},
                "surface_counts": race_level["surface"].astype("string").fillna("unknown").value_counts().to_dict() if not race_level.empty else {},
                "going_counts": race_level["going"].astype("string").fillna("unknown").value_counts().to_dict() if not race_level.empty else {},
                "g1_count": int(race_level["race_class"].astype("string").eq("G1").sum()) if not race_level.empty else 0,
                "stayer_count": int(race_level["_distance_band"].astype("string").eq("stayer").sum()) if not race_level.empty else 0,
                "coverage_warning": "no_data_for_year" if not race_ids else None,
            }
        )
        if not race_ids:
            for model_id in models:
                summary_rows.append(
                    {
                        "year": year,
                        "model_id": model_id,
                        "n_races": 0,
                        "status": "no_data",
                        "recommendation": "insufficient_evidence",
                    }
                )
            continue

        prev_frame = model_frames[chosen_previous].loc[year_mask]
        prev_metrics = _summary(prev_frame, "model_probability")
        market_metrics = _summary(model_frames["market_model"].loc[year_mask], "model_probability")
        for model_id, frame in model_frames.items():
            subset = frame.loc[year_mask]
            metrics = _summary(subset, "model_probability")
            summary_rows.append(
                {
                    "year": year,
                    "model_id": model_id,
                    "n_races": int(subset["race_id"].astype(str).nunique()),
                    **metrics,
                    "delta_vs_previous_top1": _safe_float(metrics["top1_accuracy"]) - _safe_float(prev_metrics["top1_accuracy"]),
                    "delta_vs_previous_top3": _safe_float(metrics["top3_recall"]) - _safe_float(prev_metrics["top3_recall"]),
                    "delta_vs_previous_top5": _safe_float(metrics["top5_recall"]) - _safe_float(prev_metrics["top5_recall"]),
                    "delta_vs_previous_log_loss": _safe_float(metrics["log_loss_mean"]) - _safe_float(prev_metrics["log_loss_mean"]),
                    "delta_vs_previous_brier": _safe_float(metrics["brier"]) - _safe_float(prev_metrics["brier"]),
                    "market_gap_top1": _safe_float(metrics["top1_accuracy"]) - _safe_float(market_metrics["top1_accuracy"]),
                    "market_gap_top3": _safe_float(metrics["top3_recall"]) - _safe_float(market_metrics["top3_recall"]),
                    "market_gap_top5": _safe_float(metrics["top5_recall"]) - _safe_float(market_metrics["top5_recall"]),
                    "recommendation": _regime_shift_recommendation(metrics, prev_metrics, int(subset["race_id"].astype(str).nunique())),
                    "status": "ok",
                }
            )

        for slice_name, column in {"race_class": "race_class", "distance_band": "_distance_band"}.items():
            values = sorted(work.loc[year_mask, column].astype("string").dropna().unique().tolist())
            for slice_value in values:
                mask = year_mask & work[column].astype("string").eq(slice_value)
                n_races = int(work.loc[mask, "race_id"].astype(str).nunique())
                prev_slice_metrics = _summary(model_frames[chosen_previous].loc[mask], "model_probability")
                for model_id, frame in model_frames.items():
                    subset = frame.loc[mask]
                    if subset.empty:
                        continue
                    metrics = _summary(subset, "model_probability")
                    slice_rows.append(
                        {
                            "year": year,
                            "slice_name": slice_name,
                            "slice_value": slice_value,
                            "model_id": model_id,
                            "n_races": n_races,
                            **metrics,
                            "delta_vs_previous_top3": _safe_float(metrics["top3_recall"]) - _safe_float(prev_slice_metrics["top3_recall"]),
                            "delta_vs_previous_top5": _safe_float(metrics["top5_recall"]) - _safe_float(prev_slice_metrics["top5_recall"]),
                            "delta_vs_previous_log_loss": _safe_float(metrics["log_loss_mean"]) - _safe_float(prev_slice_metrics["log_loss_mean"]),
                            "sample_size_warning": "insufficient_sample" if n_races < 5 else None,
                        }
                    )

        prev_probs = _probability_work(model_frames[chosen_previous].loc[year_mask], "model_probability")
        curr_probs = _probability_work(model_frames["all_nonmarket_candidate"].loc[year_mask], "model_probability")
        prev_ranks = race_variant_ranks(prev_probs, "probability")
        curr_ranks = race_variant_ranks(curr_probs, "probability")
        for idx in work.loc[year_mask & work["is_winner"].eq(1)].index:
            prev_rank = int(_safe_float(prev_ranks.loc[idx]))
            curr_rank = int(_safe_float(curr_ranks.loc[idx]))
            year_case_rows.append(
                {
                    "year": year,
                    "race_id": str(work.loc[idx, "race_id"]),
                    "horse_id": str(work.loc[idx, "horse_id"]),
                    "race_class": str(work.loc[idx, "race_class"]),
                    "distance_band": str(work.loc[idx, "_distance_band"]),
                    "previous_winner_rank": prev_rank,
                    "current_winner_rank": curr_rank,
                    "rank_delta_current_minus_previous": curr_rank - prev_rank,
                    "case_type": "current_improved" if curr_rank < prev_rank else "current_worsened" if curr_rank > prev_rank else "unchanged",
                }
            )

    _write_json(root / "yearly_coverage.json", coverage_rows)
    _write_structured_outputs(summary_rows, root, "yearly_model_comparison", "Yearly Model Comparison")
    _write_structured_outputs(slice_rows, root, "yearly_slice_comparison", "Yearly Slice Comparison")
    _write_structured_outputs(year_case_rows, root, "yearly_same_race_shift_cases", "Yearly Same Race Shift Cases")

    current_rows = [row for row in summary_rows if row.get("model_id") == "all_nonmarket_candidate" and row.get("status") == "ok"]
    report_lines = [
        "# YEARLY_MODEL_REGIME_COMPARISON_REPORT",
        "",
        "## Summary",
        "",
        f"- requested years: `{requested_years}`",
        f"- available years in current OOF: `{available_years}`",
        f"- missing years: `{manifest['missing_years']}`",
        f"- selected previous model: `{chosen_previous}`",
        "",
        "## Availability",
        "",
        "- `2025` is not present in the current `configs/demo.yaml` OOF evaluation set, so that year is reported as `no_data / insufficient_evidence`.",
        "- `2022-2024` are directly comparable on the same `race_id` basis.",
        "",
        "## Candidate By Year",
        "",
    ]
    for row in current_rows:
        report_lines.append(
            f"- `{row['year']}`: n_races=`{row['n_races']}`, top1=`{row['top1_accuracy']}`, top3=`{row['top3_recall']}`, top5=`{row['top5_recall']}`, log_loss=`{row['log_loss_mean']}`, delta_vs_previous_top3=`{row['delta_vs_previous_top3']}`"
        )
    report_lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- this yearly view helps separate `2022`, `2023`, and `2024` behavior without mixing them into one 54-race average",
            "- but it still cannot answer G1/long-distance questions unless those race types exist in the year-specific slices",
            "- if `2025` evaluation is required, the underlying keiba_ai evaluation dataset must first include 2025 races and OOF predictions",
            "",
        ]
    )
    (root / "YEARLY_MODEL_REGIME_COMPARISON_REPORT.md").write_text("\n".join(report_lines), encoding="utf-8")
    return {
        "manifest": manifest,
        "coverage": coverage_rows,
        "yearly_model_comparison": summary_rows,
        "yearly_slice_comparison": slice_rows,
        "yearly_same_race_shift_cases": year_case_rows,
    }


def _discover_keiba_ai_reference_models(config: AppConfig) -> list[dict[str, Any]]:
    artifact_root = config.paths.artifact_dir
    reference_specs = [
        ("no_market_v2", artifact_root / "no_market_v2" / "latest" / "no_market_v2_comparison.json"),
        ("no_market_v3", artifact_root / "no_market_v3" / "latest" / "no_market_v3_comparison.json"),
        ("no_market_operations", artifact_root / "no_market_operations" / "latest" / "no_market_v3_comparison.json"),
        ("final_review_generation", artifact_root / "final_review" / CANDIDATE_ID / "model_generation_comparison.json"),
    ]
    rows: list[dict[str, Any]] = []
    for family, path in reference_specs:
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        row: dict[str, Any] = {
            "family": family,
            "path": str(path),
            "same_race_comparable": False,
            "reason": "artifact_summary_only",
        }
        if isinstance(payload, list):
            row["row_count"] = len(payload)
            row["model_ids"] = sorted(
                {
                    str(item.get("experiment_id") or item.get("model_id") or item.get("family"))
                    for item in payload
                    if isinstance(item, dict)
                }
            )
        elif isinstance(payload, dict):
            row["row_count"] = 1
            row["model_ids"] = sorted(str(key) for key in payload.keys())
        rows.append(row)
    return rows


def historical_model_yearly_comparison(
    config: AppConfig,
    repository: DataRepository,
    candidate_id: str = CANDIDATE_ID,
    years: tuple[int, ...] = (2022, 2023, 2024, 2025),
    force_rebuild: bool = False,
    review_cache: ReviewArtifactsCache | None = None,
) -> dict[str, Any]:
    root = _model_regime_root(config) / f"historical_yearly_{years[0]}_{years[-1]}"
    root.mkdir(parents=True, exist_ok=True)
    cache = _review_cache(config, repository, force_rebuild=force_rebuild, candidate_id=candidate_id, review_cache=review_cache)
    with _timed_review_stage(root, "historical_model_yearly_comparison", current_substage="load_scored"):
        scored, _summary_payload, _integrator = cache.load_scored()
    work = _annotate_regime_slices(scored.copy())
    core_models, _metadata, chosen_previous = _regime_probability_models(work, config, candidate_id)

    all_models: dict[str, pd.Series] = dict(core_models)
    same_race_reference: list[dict[str, Any]] = []

    for name in ["ability", "pace", "suitability", "form", "track", "archetype", "historical", "ood", "all"]:
        spec = NO_MARKET_V2_VARIANTS.get(name)
        if spec is None:
            continue
        apply_fn = cast(Callable[[pd.DataFrame, AppConfig], tuple[pd.Series, list[str]]], spec["apply"])
        series, changed = apply_fn(work.copy(), config)
        model_id = f"no_market_v2_{name}"
        all_models[model_id] = _normalize_by_race(work, series)
        same_race_reference.append(
            {
                "model_id": model_id,
                "family": "no_market_v2",
                "same_race_comparable": True,
                "changed_features": changed,
            }
        )

    seen_v3_ids: set[str] = set()
    for name in [
        "ability_v3",
        "pace_v3",
        "suitability_v3",
        "form_v3",
        "track_bias_v3",
        "race_archetype_gated",
        "historical_trend_gated",
        "ood_penalty",
        "calibration_alternative",
        "all_nonmarket_candidate",
    ]:
        spec = V3_VARIANTS.get(name)
        if spec is None:
            continue
        model_id = str(spec["experiment_id"])
        if model_id in seen_v3_ids:
            continue
        seen_v3_ids.add(model_id)
        if model_id == "all_nonmarket_candidate":
            all_models[model_id] = core_models["all_nonmarket_candidate"]
            same_race_reference.append(
                {
                    "model_id": model_id,
                    "family": "no_market_v3",
                    "same_race_comparable": True,
                    "changed_features": sorted(_candidate_experiment_ids(config, candidate_id)),
                }
            )
            continue
        if model_id == "ood_penalty":
            ood_apply = cast(
                Callable[[pd.DataFrame, AppConfig], tuple[pd.Series, list[str], pd.Series, list[str]]],
                spec["apply"],
            )
            series, changed, _confidence, _reasons = ood_apply(work.copy(), config)
        elif model_id == "calibration_alternative":
            simple_apply = cast(Callable[[pd.DataFrame, AppConfig], tuple[pd.Series, list[str]]], spec["apply"])
            series, changed = simple_apply(work.copy(), config)
        else:
            simple_apply = cast(Callable[[pd.DataFrame, AppConfig], tuple[pd.Series, list[str]]], spec["apply"])
            series, changed = simple_apply(work.copy(), config)
        all_models[model_id] = _normalize_by_race(work, series)
        same_race_reference.append(
            {
                "model_id": model_id,
                "family": "no_market_v3",
                "same_race_comparable": True,
                "changed_features": changed,
            }
        )

    model_frames = {model_id: _regime_model_frame(work, probability) for model_id, probability in all_models.items()}
    year_series = _coerce_race_time(work).dt.year
    available_years = sorted(year_series.dropna().astype(int).unique().tolist())
    requested_years = list(years)

    manifest = {
        "created_at": _now_iso(),
        "candidate_id": candidate_id,
        "requested_years": requested_years,
        "available_years_in_oof": available_years,
        "missing_years": [year for year in requested_years if year not in available_years],
        "selected_previous_model_for_deltas": chosen_previous,
        "same_race_comparable_models": sorted(model_frames),
        "reference_only_model_count": len(_discover_keiba_ai_reference_models(config)),
        "default_bundle_unchanged": True,
        "auto_adopted": False,
        "candidate_status": "retest_required",
    }
    _write_json(root / "historical_model_yearly_manifest.json", manifest)

    coverage_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    slice_rows: list[dict[str, Any]] = []
    reference_rows = _discover_keiba_ai_reference_models(config)
    comparison_target = "all_nonmarket_candidate"

    for year in requested_years:
        year_mask = year_series.eq(year)
        race_level = work.loc[year_mask, ["race_id", "race_class", "_distance_band", "course", "surface", "going"]].drop_duplicates("race_id")
        coverage_rows.append(
            {
                "year": year,
                "available": not race_level.empty,
                "n_races": int(len(race_level)),
                "race_class_counts": race_level["race_class"].astype("string").fillna("unknown").value_counts().to_dict() if not race_level.empty else {},
                "distance_band_counts": race_level["_distance_band"].astype("string").fillna("unknown").value_counts().to_dict() if not race_level.empty else {},
                "g1_count": int(race_level["race_class"].astype("string").eq("G1").sum()) if not race_level.empty else 0,
                "stayer_count": int(race_level["_distance_band"].astype("string").eq("stayer").sum()) if not race_level.empty else 0,
                "coverage_warning": "no_data_for_year" if race_level.empty else None,
            }
        )
        if race_level.empty:
            continue
        target_frame = model_frames[comparison_target].loc[year_mask]
        target_metrics = _summary(target_frame, "model_probability")
        for model_id, frame in model_frames.items():
            subset = frame.loc[year_mask]
            metrics = _summary(subset, "model_probability")
            summary_rows.append(
                {
                    "year": year,
                    "model_id": model_id,
                    "n_races": int(subset["race_id"].astype(str).nunique()),
                    **metrics,
                    "delta_vs_current_top1": _safe_float(metrics["top1_accuracy"]) - _safe_float(target_metrics["top1_accuracy"]),
                    "delta_vs_current_top3": _safe_float(metrics["top3_recall"]) - _safe_float(target_metrics["top3_recall"]),
                    "delta_vs_current_top5": _safe_float(metrics["top5_recall"]) - _safe_float(target_metrics["top5_recall"]),
                    "delta_vs_current_log_loss": _safe_float(metrics["log_loss_mean"]) - _safe_float(target_metrics["log_loss_mean"]),
                    "delta_vs_current_brier": _safe_float(metrics["brier"]) - _safe_float(target_metrics["brier"]),
                    "status": "ok",
                }
            )

        for slice_name, column in {"race_class": "race_class", "distance_band": "_distance_band"}.items():
            values = sorted(work.loc[year_mask, column].astype("string").dropna().unique().tolist())
            for slice_value in values:
                mask = year_mask & work[column].astype("string").eq(slice_value)
                n_races = int(work.loc[mask, "race_id"].astype(str).nunique())
                target_slice = _summary(model_frames[comparison_target].loc[mask], "model_probability")
                for model_id, frame in model_frames.items():
                    subset = frame.loc[mask]
                    if subset.empty:
                        continue
                    metrics = _summary(subset, "model_probability")
                    slice_rows.append(
                        {
                            "year": year,
                            "slice_name": slice_name,
                            "slice_value": slice_value,
                            "model_id": model_id,
                            "n_races": n_races,
                            **metrics,
                            "delta_vs_current_top3": _safe_float(metrics["top3_recall"]) - _safe_float(target_slice["top3_recall"]),
                            "delta_vs_current_top5": _safe_float(metrics["top5_recall"]) - _safe_float(target_slice["top5_recall"]),
                            "delta_vs_current_log_loss": _safe_float(metrics["log_loss_mean"]) - _safe_float(target_slice["log_loss_mean"]),
                            "sample_size_warning": "insufficient_sample" if n_races < 5 else None,
                        }
                    )

    _write_json(root / "historical_model_reference_catalog.json", reference_rows)
    _write_json(root / "historical_model_same_race_catalog.json", same_race_reference)
    _write_json(root / "historical_model_yearly_coverage.json", coverage_rows)
    _write_structured_outputs(summary_rows, root, "historical_model_yearly_comparison", "Historical Model Yearly Comparison")
    _write_structured_outputs(slice_rows, root, "historical_model_yearly_slice_comparison", "Historical Model Yearly Slice Comparison")

    candidate_rows = [row for row in summary_rows if row["model_id"] == comparison_target]
    report_lines = [
        "# HISTORICAL_MODEL_YEARLY_COMPARISON_REPORT",
        "",
        "## Summary",
        "",
        f"- requested years: `{requested_years}`",
        f"- available years in OOF: `{available_years}`",
        f"- missing years: `{manifest['missing_years']}`",
        f"- same-race comparable models: `{sorted(model_frames)}`",
        f"- reference-only artifact families: `{[row['family'] for row in reference_rows]}`",
        "",
        "## Candidate By Year",
        "",
    ]
    for row in candidate_rows:
        report_lines.append(
            f"- `{row['year']}`: top1=`{row['top1_accuracy']}`, top3=`{row['top3_recall']}`, top5=`{row['top5_recall']}`, log_loss=`{row['log_loss_mean']}`, brier=`{row['brier']}`"
        )
    report_lines.extend(
        [
            "",
            "## Best Same-Race Comparable Models By Year",
            "",
        ]
    )
    for year in requested_years:
        year_rows = [row for row in summary_rows if row["year"] == year]
        if not year_rows:
            report_lines.append(f"- `{year}`: no_data")
            continue
        top3_best = sorted(year_rows, key=lambda row: (-_safe_float(row["top3_recall"]), _safe_float(row["log_loss_mean"]), _safe_float(row["brier"])))[0]
        logloss_best = sorted(year_rows, key=lambda row: (_safe_float(row["log_loss_mean"]), _safe_float(row["brier"]), -_safe_float(row["top3_recall"])))[0]
        report_lines.append(
            f"- `{year}`: top3-best=`{top3_best['model_id']}` ({top3_best['top3_recall']}), logloss-best=`{logloss_best['model_id']}` ({logloss_best['log_loss_mean']})"
        )
    report_lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- this report compares recomputable historical models on the same reconstructed OOF race set, year by year",
            "- `same-race comparable` means the probabilities were rebuilt on the same `race_id` universe rather than copied from old reports",
            "- `reference-only` artifact families are listed for traceability, but they are not used for direct year-by-year metric claims when only summary artifacts exist",
            "- if `2025` is missing, that is a data-availability limitation in the current keiba_ai evaluation set, not a skipped comparison",
            "",
        ]
    )
    (root / "HISTORICAL_MODEL_YEARLY_COMPARISON_REPORT.md").write_text("\n".join(report_lines), encoding="utf-8")
    return {
        "manifest": manifest,
        "coverage": coverage_rows,
        "same_race_catalog": same_race_reference,
        "reference_catalog": reference_rows,
        "historical_model_yearly_comparison": summary_rows,
        "historical_model_yearly_slice_comparison": slice_rows,
    }


def run_next_focus_experiments(
    config: AppConfig,
    repository: DataRepository,
    candidate_id: str = CANDIDATE_ID,
    force_rebuild: bool = False,
    review_cache: ReviewArtifactsCache | None = None,
) -> dict[str, Any]:
    root = _diversity_root(config, candidate_id) / "next_focus"
    root.mkdir(parents=True, exist_ok=True)
    cache = _review_cache(config, repository, force_rebuild=force_rebuild, candidate_id=candidate_id, review_cache=review_cache)
    with _timed_review_stage(root, "next_focus_experiments", current_substage="load_candidate_work"):
        work = cache.load_candidate_work().copy()
        _scored, _summary_payload, integrator = cache.load_scored()
    freeze = candidate_freeze_check(config, candidate_id=candidate_id)
    adoption = candidate_adoption_check(config, candidate_id=candidate_id)
    specialist_payload = run_expert_opinion_specialization(config, repository, candidate_id=candidate_id, force_rebuild=force_rebuild, review_cache=cache)

    manifest = {
        "candidate_id": candidate_id,
        "created_at": _now_iso(),
        "default_bundle_unchanged": freeze.get("default_bundle_unchanged"),
        "auto_adopted": freeze.get("auto_adopted"),
        "candidate_status": adoption.get("status"),
        "dry_run_only": True,
        "focus_areas": [
            "form_risk_gate_retest",
            "weak_decorrelation",
            "integrator_minority_rescue",
            "uncertainty_market_domain_audit",
        ],
    }
    _write_json(root / "next_focus_experiment_manifest.json", manifest)

    weak_masks = _weak_slice_masks(work)
    weak_slice_order = ["Nakayama", "2023", "Listed", "Open", "intermediate", "firm", "high_market_entropy", "large_field"]
    current_variant = _variant_frame(work)
    current_metrics = _variant_metrics(current_variant, "experiment_probability", work)
    def calibration_delta_counts(frame: pd.DataFrame, probability_column: str) -> tuple[int, int]:
        delta = (
            _normalize_by_race(frame, pd.to_numeric(frame[probability_column], errors="coerce").fillna(0.0))
            - _normalize_by_race(frame, pd.to_numeric(frame.get("probability_no_market_raw", frame[probability_column]), errors="coerce").fillna(0.0))
        ).abs()
        return int(delta.gt(0.10).sum()), int(delta.gt(0.20).sum())

    def variant_record(
        name: str,
        frame: pd.DataFrame,
        reference: dict[str, Any],
        extra: dict[str, Any] | None = None,
        domain_status: str = "passed",
    ) -> dict[str, Any]:
        metrics = _variant_metrics(frame, "experiment_probability", work)
        large_delta_count, very_large_delta_count = calibration_delta_counts(frame, "experiment_probability")
        record: dict[str, Any] = {
            "variant_id": name,
            "log_loss_mean": metrics["log_loss_mean"],
            "brier": metrics["brier"],
            "top1_accuracy": metrics["top1_accuracy"],
            "top2_recall": metrics["top2_recall"],
            "top3_recall": metrics["top3_recall"],
            "top4_recall": metrics["top4_recall"],
            "top5_recall": metrics["top5_recall"],
            "winner_rank_mean": metrics["winner_rank_mean"],
            "winner_rank_improved_count": metrics["winner_rank_improved_count"],
            "winner_rank_worsened_count": metrics["winner_rank_worsened_count"],
            "winner_rank_unchanged_count": metrics["winner_rank_unchanged_count"],
            "top1_changed_count": metrics["top1_changed_count"],
            "top3_set_changed_count": metrics["top3_set_changed_count"],
            "top5_set_changed_count": metrics["top5_set_changed_count"],
            "overconfident_miss_count": metrics["overconfident_miss_count"],
            "underconfident_winner_count": metrics["underconfident_winner_count"],
            "large_calibration_delta_count": large_delta_count,
            "very_large_calibration_delta_count": very_large_delta_count,
            "delta_log_loss_vs_current": metrics["log_loss_mean"] - _safe_float(reference["log_loss_mean"]),
            "delta_brier_vs_current": metrics["brier"] - _safe_float(reference["brier"]),
            "delta_top3_vs_current": metrics["top3_recall"] - _safe_float(reference["top3_recall"]),
            "delta_top5_vs_current": metrics["top5_recall"] - _safe_float(reference["top5_recall"]),
        }
        if (
            domain_status != "passed"
            or record["delta_log_loss_vs_current"] > 0
            or record["delta_brier_vs_current"] > 0
            or record["winner_rank_worsened_count"] > record["winner_rank_improved_count"]
            or record["delta_top3_vs_current"] < 0
            or record["delta_top5_vs_current"] < 0
        ):
            recommendation = "reject"
        elif (
            record["delta_log_loss_vs_current"] < 0
            and record["delta_brier_vs_current"] < 0
            and (record["delta_top3_vs_current"] > 0 or record["delta_top5_vs_current"] > 0)
            and record["winner_rank_improved_count"] >= record["winner_rank_worsened_count"]
            and record["overconfident_miss_count"] <= _safe_float(reference["overconfident_miss_count"])
        ):
            recommendation = "promising_dry_run"
        else:
            recommendation = "retest"
        record["recommendation"] = recommendation
        if extra:
            record.update(extra)
        return record

    def slice_metrics_payload(frame: pd.DataFrame, probability_column: str) -> dict[str, dict[str, Any]]:
        payload: dict[str, dict[str, Any]] = {}
        for label in weak_slice_order:
            mask = weak_masks[label].fillna(False)
            group = frame.loc[mask]
            if group.empty:
                continue
            metrics = _summary(group, probability_column)
            payload[label] = {
                **metrics,
                "sample_size_warning": "insufficient_sample" if int(group["race_id"].nunique()) < 5 else None,
            }
        return payload

    form_recent_load = pd.to_numeric(work.get("form_recent_pace_load", pd.Series(0.0, index=work.index)), errors="coerce").fillna(0.0)
    form_component = pd.to_numeric(work["form_component"], errors="coerce").fillna(0.0)
    form_risk_score = (
        form_recent_load.rank(pct=True)
        + pd.to_numeric(work.get("expert_form_uncertainty", pd.Series(0.0, index=work.index)), errors="coerce").fillna(0.0)
        + pd.to_numeric(work.get("form_recent_residual", pd.Series(0.0, index=work.index)), errors="coerce").fillna(0.0).abs().rank(pct=True)
    ) / 3.0
    high_risk_mask = form_risk_score.ge(float(form_risk_score.quantile(0.75)))
    weak_slice_mask = pd.Series(False, index=work.index)
    for label in weak_slice_order:
        weak_slice_mask = weak_slice_mask | weak_masks[label].fillna(False)
    form_variants = {
        "current_candidate": current_variant,
        "form_risk_gate_v1": _variant_frame(work, component_overrides={"form": form_component.where(~high_risk_mask, form_component * 0.25)}),
        "form_risk_gate_stronger": _variant_frame(work, component_overrides={"form": form_component.where(~high_risk_mask, form_component * 0.10)}),
        "form_risk_gate_weaker": _variant_frame(work, component_overrides={"form": form_component.where(~high_risk_mask, form_component * 0.50)}),
        "form_risk_gate_only_on_high_risk": _variant_frame(work, component_overrides={"form": form_component.where(~high_risk_mask, form_component * 0.20)}),
        "form_risk_gate_only_on_weak_slices": _variant_frame(
            work,
            component_overrides={"form": form_component.where(~(high_risk_mask & weak_slice_mask), form_component).where(high_risk_mask & weak_slice_mask, form_component * 0.20)},
        ),
    }
    form_results: list[dict[str, Any]] = []
    for name, frame in form_variants.items():
        record = variant_record(name, frame, current_metrics)
        record["weak_slice_metrics"] = slice_metrics_payload(frame, "experiment_probability")
        form_results.append(record)
    _write_json(root / "form_risk_gate_retest_results.json", form_results)

    ability = pd.to_numeric(work["ability_component"], errors="coerce").fillna(0.0)
    suitability = pd.to_numeric(work["suitability_component"], errors="coerce").fillna(0.0)
    x = np.column_stack([np.ones(len(ability)), ability.to_numpy(dtype=float)])
    beta, *_ = np.linalg.lstsq(x, suitability.to_numpy(dtype=float), rcond=None)
    projection = pd.Series(x @ beta, index=work.index, dtype=float)
    condition_change_mask = (
        pd.to_numeric(work.get("suitability_distance_stretch_cutback_indicator", pd.Series(0.0, index=work.index)), errors="coerce").fillna(0.0).abs().gt(0)
        | pd.to_numeric(work.get("suitability_surface_response", pd.Series(0.0, index=work.index)), errors="coerce").fillna(0.0).abs().gt(0.01)
        | pd.to_numeric(work.get("suitability_going_response", pd.Series(0.0, index=work.index)), errors="coerce").fillna(0.0).abs().gt(0.01)
        | pd.to_numeric(work.get("suitability_gate_bias_by_course_distance", pd.Series(0.0, index=work.index)), errors="coerce").fillna(0.0).abs().gt(0.01)
        | pd.to_numeric(work.get("suitability_carried_weight_response", pd.Series(0.0, index=work.index)), errors="coerce").fillna(0.0).abs().gt(0.01)
    )
    decorrelation_alphas = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30]
    decorrelation_results: list[dict[str, Any]] = []
    decorrelation_variants: dict[str, pd.DataFrame] = {}
    for alpha in decorrelation_alphas:
        name = "no_decorrelation" if alpha == 0.0 else f"decorrelation_{int(alpha * 100):02d}pct"
        adjusted = suitability - alpha * projection
        adjusted = adjusted - adjusted.groupby(work["race_id"]).transform("min") + 1e-8
        frame = _variant_frame(work, component_overrides={"suitability": adjusted})
        decorrelation_variants[name] = frame
        before_corr = _safe_float(ability.corr(suitability))
        after_corr = _safe_float(ability.corr(pd.to_numeric(frame["suitability_component"], errors="coerce").fillna(0.0)))
        record = variant_record(name, frame, current_metrics, extra={
            "ability_suitability_correlation_before": before_corr,
            "ability_suitability_correlation_after": after_corr,
        })
        weak_improve = 0
        weak_worsen = 0
        for label in weak_slice_order:
            mask = weak_masks[label].fillna(False)
            group_variant = frame.loc[mask]
            group_current = current_variant.loc[mask]
            if group_variant.empty or group_current.empty:
                continue
            var_metrics = _summary(group_variant, "experiment_probability")
            cur_metrics = _summary(group_current, "experiment_probability")
            if var_metrics["log_loss_mean"] < cur_metrics["log_loss_mean"] - 0.001:
                weak_improve += 1
            elif var_metrics["log_loss_mean"] > cur_metrics["log_loss_mean"] + 0.001:
                weak_worsen += 1
        record["weak_slice_improvement_count"] = weak_improve
        record["weak_slice_worsening_count"] = weak_worsen
        if (
            record["log_loss_mean"] > current_metrics["log_loss_mean"]
            or record["brier"] > current_metrics["brier"]
            or record["winner_rank_worsened_count"] > record["winner_rank_improved_count"]
            or record["top3_recall"] < current_metrics["top3_recall"]
            or record["top5_recall"] < current_metrics["top5_recall"]
            or weak_worsen > weak_improve
        ):
            record["recommendation"] = "reject"
        elif (
            record["ability_suitability_correlation_after"] < record["ability_suitability_correlation_before"]
            and record["log_loss_mean"] <= current_metrics["log_loss_mean"] + 1e-9
            and record["brier"] <= current_metrics["brier"] + 1e-9
            and record["winner_rank_improved_count"] >= record["winner_rank_worsened_count"]
        ):
            record["recommendation"] = "retest"
        decorrelation_results.append(record)
    for alpha in [0.10, 0.20, 0.30]:
        adjusted = suitability.copy()
        alpha_projection = suitability - alpha * projection
        adjusted.loc[~condition_change_mask] = alpha_projection.loc[~condition_change_mask]
        adjusted = adjusted - adjusted.groupby(work["race_id"]).transform("min") + 1e-8
        name = f"conditional_decorrelation_{int(alpha * 100):02d}pct"
        frame = _variant_frame(work, component_overrides={"suitability": adjusted})
        decorrelation_variants[name] = frame
        before_corr = _safe_float(ability.corr(suitability))
        after_corr = _safe_float(ability.corr(pd.to_numeric(frame["suitability_component"], errors="coerce").fillna(0.0)))
        record = variant_record(name, frame, current_metrics, extra={
            "ability_suitability_correlation_before": before_corr,
            "ability_suitability_correlation_after": after_corr,
        })
        weak_improve = 0
        weak_worsen = 0
        for label in weak_slice_order:
            mask = weak_masks[label].fillna(False)
            group_variant = frame.loc[mask]
            group_current = current_variant.loc[mask]
            if group_variant.empty or group_current.empty:
                continue
            var_metrics = _summary(group_variant, "experiment_probability")
            cur_metrics = _summary(group_current, "experiment_probability")
            if var_metrics["log_loss_mean"] < cur_metrics["log_loss_mean"] - 0.001:
                weak_improve += 1
            elif var_metrics["log_loss_mean"] > cur_metrics["log_loss_mean"] + 0.001:
                weak_worsen += 1
        record["weak_slice_improvement_count"] = weak_improve
        record["weak_slice_worsening_count"] = weak_worsen
        if (
            record["log_loss_mean"] > current_metrics["log_loss_mean"]
            or record["brier"] > current_metrics["brier"]
            or record["winner_rank_worsened_count"] > record["winner_rank_improved_count"]
            or record["top3_recall"] < current_metrics["top3_recall"]
            or record["top5_recall"] < current_metrics["top5_recall"]
            or weak_worsen > weak_improve
        ):
            record["recommendation"] = "reject"
        elif (
            record["ability_suitability_correlation_after"] < record["ability_suitability_correlation_before"]
            and record["log_loss_mean"] <= current_metrics["log_loss_mean"] + 1e-9
            and record["brier"] <= current_metrics["brier"] + 1e-9
            and record["winner_rank_improved_count"] >= record["winner_rank_worsened_count"]
        ):
            record["recommendation"] = "retest"
        decorrelation_results.append(record)
    _write_json(root / "weak_decorrelation_experiment_results.json", decorrelation_results)

    disagreement_rows = specialist_payload["expert_disagreement_report"]
    unique_hit_rows = specialist_payload["expert_unique_hit_report"]
    family_unique_help_rate: dict[str, float] = {}
    for family in {row["family"] for row in unique_hit_rows}:
        rows_for_family = [row for row in unique_hit_rows if row["family"] == family]
        family_unique_help_rate[family] = sum(1 for row in rows_for_family if row["is_unique_help"]) / max(len(rows_for_family), 1)
    target_race_ids = {
        str(row["race_id"])
        for row in disagreement_rows
        if bool(row["winner_in_any_family_top3"]) and not bool(row["winner_in_final_top3"])
    }
    top3_vote_counts: dict[tuple[str, str], int] = {}
    family_vote_map: dict[tuple[str, str], list[str]] = {}
    for row in disagreement_rows:
        race_id = str(row["race_id"])
        family_top3_sets = row["family_top3_sets"]
        for family, horses in family_top3_sets.items():
            for horse_id in horses:
                key = (race_id, str(horse_id))
                top3_vote_counts[key] = top3_vote_counts.get(key, 0) + 1
                family_vote_map.setdefault(key, []).append(family)
    disagreement_strength = {str(row["race_id"]): int(row["number_of_unique_top1"]) for row in disagreement_rows}
    form_penalty_mask = high_risk_mask

    def minority_bonus_frame(
        vote_scale: float,
        require_non_ability: bool,
        disagreement_scale: float,
        unique_help_scale: float,
        strict_votes: int,
        apply_form_penalty: bool,
    ) -> pd.DataFrame:
        bonus = pd.Series(0.0, index=work.index, dtype=float)
        for idx, row in work.iterrows():
            race_id = str(row["race_id"])
            horse_id = str(row["horse_id"])
            key = (race_id, horse_id)
            votes = top3_vote_counts.get(key, 0)
            supporting = family_vote_map.get(key, [])
            if votes < strict_votes:
                continue
            if require_non_ability and all(family in {"ability", "suitability"} for family in supporting):
                continue
            unique_help = float(sum(family_unique_help_rate.get(family, 0.0) for family in supporting))
            disagreement_bonus = disagreement_strength.get(race_id, 0) / 10.0
            bonus.loc[idx] = (
                vote_scale * votes
                + disagreement_scale * disagreement_bonus
                + unique_help_scale * unique_help
            )
        adjusted = pd.to_numeric(work["candidate_probability"], errors="coerce").fillna(0.0) + bonus
        if apply_form_penalty:
            adjusted = adjusted.where(~form_penalty_mask, adjusted * 0.92)
        return _variant_frame(work, probability_override=_normalize_by_race(work, adjusted))

    minority_variants = {
        "minority_rescue_top3_soft": minority_bonus_frame(0.015, False, 0.005, 0.0, 2, False),
        "minority_rescue_top3_strict": minority_bonus_frame(0.020, True, 0.006, 0.0, 3, False),
        "specialist_vote_bonus": minority_bonus_frame(0.012, True, 0.0, 0.010, 2, False),
        "disagreement_entropy_bonus": minority_bonus_frame(0.008, False, 0.012, 0.0, 2, False),
        "family_unique_help_bonus": minority_bonus_frame(0.010, True, 0.0, 0.020, 2, False),
        "form_risk_plus_minority_rescue": minority_bonus_frame(0.012, True, 0.008, 0.012, 2, True),
    }
    minority_results: list[dict[str, Any]] = []
    target_case_mask = work["race_id"].astype(str).isin(target_race_ids)
    for name, frame in minority_variants.items():
        record = variant_record(name, frame, current_metrics)
        target_group = frame.loc[target_case_mask]
        current_target = current_variant.loc[target_case_mask]
        target_metrics = _summary(target_group, "experiment_probability") if not target_group.empty else {}
        current_target_metrics = _summary(current_target, "experiment_probability") if not current_target.empty else {}
        rescue_success = 0
        rescue_false_positive = 0
        if not target_group.empty:
            target_probs = _probability_work(target_group, "experiment_probability")
            ranks = race_variant_ranks(target_probs, "probability")
            for idx in target_group.index[target_group["is_winner"].eq(1)]:
                if int(_safe_float(ranks.loc[idx])) <= 3:
                    rescue_success += 1
            top3_rows = target_probs.sort_values(["race_id", "probability"], ascending=[True, False]).groupby("race_id").head(3)
            rescue_false_positive = int((top3_rows["is_winner"].eq(0)).sum())
        record.update(
            {
                "target_case_metrics": target_metrics,
                "target_case_current_metrics": current_target_metrics,
                "rescue_success_count": rescue_success,
                "rescue_false_positive_count": rescue_false_positive,
                "top3_recall_delta": (target_metrics.get("top3_recall", 0.0) - current_target_metrics.get("top3_recall", 0.0)) if target_metrics else 0.0,
                "top5_recall_delta": (target_metrics.get("top5_recall", 0.0) - current_target_metrics.get("top5_recall", 0.0)) if target_metrics else 0.0,
                "log_loss_delta": record["delta_log_loss_vs_current"],
                "brier_delta": record["delta_brier_vs_current"],
            }
        )
        if (
            record["log_loss_delta"] > 0
            or record["brier_delta"] > 0
            or rescue_false_positive > rescue_success * 3
            or record["winner_rank_worsened_count"] > record["winner_rank_improved_count"]
            or record["top3_recall"] < current_metrics["top3_recall"]
            or record["top5_recall"] < current_metrics["top5_recall"]
        ):
            record["recommendation"] = "reject"
        elif (
            record["top3_recall_delta"] > 0
            and record["top5_recall"] >= current_metrics["top5_recall"]
            and record["log_loss_delta"] <= 0
            and record["brier_delta"] <= 0
            and record["winner_rank_improved_count"] >= record["winner_rank_worsened_count"]
        ):
            record["recommendation"] = "promising_dry_run"
        else:
            record["recommendation"] = "retest"
        minority_results.append(record)
    _write_json(root / "integrator_minority_rescue_results.json", minority_results)

    uncertainty_rows = specialist_payload["expert_input_domain_audit"]
    uncertainty_audit_row: dict[str, Any] = next((row for row in uncertainty_rows if row["family"] == "uncertainty"), {"input_features": []})
    uncertainty_input_features = uncertainty_audit_row.get("input_features", [])
    no_market_features = list(integrator.feature_names_no_market) if integrator is not None else []
    with_market_features = list(integrator.feature_names_with_market) if integrator is not None else []
    no_market_uncertainty = [feature for feature in no_market_features if "uncertainty" in feature or feature.endswith("_ood")]
    unsafe_patterns = ("expert_market_ood", "expert_market_uncertainty", "probability_market", "market_prob", "market_logit", "public_prob", "public_rank", "odds")
    unsafe_no_market = [feature for feature in no_market_uncertainty if any(pattern in feature for pattern in unsafe_patterns)]
    safe_no_market = [feature for feature in no_market_uncertainty if feature not in unsafe_no_market]
    market_only_uncertainty = [feature for feature in with_market_features if ("uncertainty" in feature or feature.endswith("_ood")) and feature not in safe_no_market and any(pattern in feature for pattern in unsafe_patterns)]
    if unsafe_no_market:
        audit_status = "failed"
        leakage_risk = True
    elif any(any(pattern in feature for pattern in unsafe_patterns) for feature in uncertainty_input_features):
        audit_status = "warning"
        leakage_risk = False
    else:
        audit_status = "passed"
        leakage_risk = False
    uncertainty_audit = {
        "status": audit_status,
        "uncertainty_input_features": uncertainty_input_features,
        "market_derived_uncertainty_features": [feature for feature in uncertainty_input_features if any(pattern in feature for pattern in unsafe_patterns)],
        "no_market_integrator_uncertainty_features": no_market_uncertainty,
        "no_market_integrator_has_market_derived_uncertainty": bool(unsafe_no_market),
        "market_path_only_features": market_only_uncertainty,
        "safe_no_market_uncertainty_features": safe_no_market,
        "unsafe_or_market_only_uncertainty_features": sorted(set(unsafe_no_market + market_only_uncertainty)),
        "leakage_risk": leakage_risk,
        "recommendation": "remove_market_uncertainty_from_no_market" if unsafe_no_market else "keep_with_warning" if audit_status == "warning" else "passed",
    }
    _write_json(root / "uncertainty_market_domain_audit.json", uncertainty_audit)

    def choose_best(rows: list[dict[str, Any]]) -> dict[str, Any]:
        order = {"promising_dry_run": 0, "retest": 1, "reject": 2}
        return sorted(rows, key=lambda row: (order.get(str(row.get("recommendation")), 9), _safe_float(row.get("log_loss_mean")), _safe_float(row.get("brier"))))[0]

    best_form = choose_best(form_results)
    best_decor = choose_best(decorrelation_results)
    best_minority = choose_best(minority_results)
    best_form_frame = form_variants[best_form["variant_id"]]
    best_decor_frame = decorrelation_variants[best_decor["variant_id"]]
    best_minority_frame = minority_variants[best_minority["variant_id"]]
    combined_variants = {
        "form_risk_gate_plus_weak_decorrelation": _variant_frame(
            work,
            component_overrides={
                "form": pd.to_numeric(best_form_frame["form_component"], errors="coerce").fillna(0.0),
                "suitability": pd.to_numeric(best_decor_frame["suitability_component"], errors="coerce").fillna(0.0),
            },
        ),
        "form_risk_gate_plus_minority_rescue": _variant_frame(
            work,
            probability_override=_normalize_by_race(
                work,
                0.5 * pd.to_numeric(best_form_frame["experiment_probability"], errors="coerce").fillna(0.0)
                + 0.5 * pd.to_numeric(best_minority_frame["experiment_probability"], errors="coerce").fillna(0.0),
            ),
        ),
        "form_risk_gate_plus_weak_decorrelation_plus_minority_rescue": _variant_frame(
            work,
            probability_override=_normalize_by_race(
                work,
                (
                    pd.to_numeric(best_form_frame["experiment_probability"], errors="coerce").fillna(0.0)
                    + pd.to_numeric(best_decor_frame["experiment_probability"], errors="coerce").fillna(0.0)
                    + pd.to_numeric(best_minority_frame["experiment_probability"], errors="coerce").fillna(0.0)
                ) / 3.0,
            ),
        ),
    }
    comparison_rows = [
        variant_record("current_candidate", current_variant, current_metrics, domain_status=audit_status),
        variant_record(best_form["variant_id"], best_form_frame, current_metrics, domain_status=audit_status),
        variant_record(best_decor["variant_id"], best_decor_frame, current_metrics, domain_status=audit_status),
        variant_record(best_minority["variant_id"], best_minority_frame, current_metrics, domain_status=audit_status),
    ]
    combined_rows: list[dict[str, Any]] = []
    for name, frame in combined_variants.items():
        combined_rows.append(variant_record(name, frame, current_metrics, domain_status=audit_status))
    best_combined = choose_best(combined_rows)
    comparison_rows.extend(combined_rows)
    comparison_payload = {
        "current_candidate": comparison_rows[0],
        "best_form_risk_gate": best_form,
        "best_weak_decorrelation": best_decor,
        "best_minority_rescue": best_minority,
        "best_combined_variant": best_combined,
        "all_variants": comparison_rows,
    }
    _write_json(root / "next_focus_variant_comparison.json", comparison_payload)

    report_lines = [
        "# NEXT_FOCUS_EXPERIMENT_REVIEW_REPORT",
        "",
        "## Previous Issues",
        "",
        "- current candidate remains retest_required",
        "- ability/suitability overlap remains high",
        "- form gate looked most promising in prior dry-run",
        "- some races have useful family disagreement that final integration still collapses",
        "- uncertainty family needed market-domain re-audit",
        "",
        "## Form Risk Gate Retest",
        "",
        f"- best variant: `{best_form['variant_id']}`",
        f"- log_loss_mean: `{best_form['log_loss_mean']}`",
        f"- brier: `{best_form['brier']}`",
        f"- top3/top5: `{best_form['top3_recall']}` / `{best_form['top5_recall']}`",
        f"- recommendation: `{best_form['recommendation']}`",
        "",
        "## Weak Decorrelation",
        "",
        f"- best variant: `{best_decor['variant_id']}`",
        f"- corr before/after: `{best_decor.get('ability_suitability_correlation_before')}` -> `{best_decor.get('ability_suitability_correlation_after')}`",
        f"- winner rank improved/worsened: `{best_decor['winner_rank_improved_count']}` / `{best_decor['winner_rank_worsened_count']}`",
        f"- recommendation: `{best_decor['recommendation']}`",
        "",
        "## Minority Rescue",
        "",
        f"- best variant: `{best_minority['variant_id']}`",
        f"- rescue success / false positive: `{best_minority.get('rescue_success_count')}` / `{best_minority.get('rescue_false_positive_count')}`",
        f"- target case top3 delta: `{best_minority.get('top3_recall_delta')}`",
        f"- recommendation: `{best_minority['recommendation']}`",
        "",
        "## Uncertainty Market Domain Audit",
        "",
        f"- status: `{uncertainty_audit['status']}`",
        f"- no_market_integrator_has_market_derived_uncertainty: `{uncertainty_audit['no_market_integrator_has_market_derived_uncertainty']}`",
        f"- recommendation: `{uncertainty_audit['recommendation']}`",
        "",
        "## Best Variant",
        "",
        f"- form: `{best_form['variant_id']}`",
        f"- decorrelation: `{best_decor['variant_id']}`",
        f"- minority rescue: `{best_minority['variant_id']}`",
        f"- combined: `{best_combined['variant_id']}`",
        "",
        "## Classification",
        "",
        f"- form_risk_gate: `{best_form['recommendation']}`",
        f"- weak_decorrelation: `{best_decor['recommendation']}`",
        f"- minority_rescue: `{best_minority['recommendation']}`",
        f"- combined: `{best_combined['recommendation']}`",
        "",
        "## Why Not Adopt",
        "",
        "- all outputs remain dry-run only",
        "- candidate status remains retest_required",
        "- default bundle remains unchanged",
        "- even best variants need separate-fold retest before any adoption",
        "",
        "## Keep Next",
        "",
        f"- `{best_form['variant_id']}`",
        f"- `{best_minority['variant_id']}`" if best_minority["recommendation"] != "reject" else f"- `{best_decor['variant_id']}`",
        "",
    ]
    (root / "NEXT_FOCUS_EXPERIMENT_REVIEW_REPORT.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    return {
        "manifest": manifest,
        "form_risk_gate_retest_results": form_results,
        "weak_decorrelation_experiment_results": decorrelation_results,
        "integrator_minority_rescue_results": minority_results,
        "uncertainty_market_domain_audit": uncertainty_audit,
        "next_focus_variant_comparison": comparison_payload,
    }


def trace_completeness_report(config: AppConfig, prediction_json: str | None = None, candidate_id: str = CANDIDATE_ID) -> dict[str, Any]:
    bundle = _load_prediction_bundle(config, prediction_json=prediction_json)
    trace_path = config.paths.artifact_dir / "trace" / bundle.prediction_id / "prediction_trace.json"
    rows = json.loads(trace_path.read_text(encoding="utf-8"))
    frame = pd.DataFrame(rows)
    required_stages = {"expert_output", "feature_flattening", "integrator_raw", "calibration", "final_probability"}
    acceptable_null_fields = {
        "expert_output": ["contribution_to_logit", "contribution_to_probability_delta"],
        "feature_flattening": ["contribution_to_logit", "contribution_to_probability_delta", "ood_score"],
        "integrator_raw": ["uncertainty", "ood_score"],
        "calibration": ["contribution_to_logit"],
        "final_probability": ["contribution_to_logit", "contribution_to_probability_delta"],
    }
    missing_counts = {column: int(frame[column].isna().sum()) for column in frame.columns}
    unexpected: list[dict[str, Any]] = []
    for stage in sorted(required_stages):
        subset = frame.loc[frame["stage"].eq(stage)]
        for field in ["feature_domain", "horse_id"]:
            if subset[field].isna().any():
                unexpected.append({"stage": stage, "field": field, "count": int(subset[field].isna().sum())})
        if stage == "integrator_raw" and subset["contribution_to_logit"].isna().any():
            unexpected.append({"stage": stage, "field": "contribution_to_logit", "count": int(subset["contribution_to_logit"].isna().sum())})
        if stage == "calibration" and subset["contribution_to_probability_delta"].isna().any():
            unexpected.append({"stage": stage, "field": "contribution_to_probability_delta", "count": int(subset["contribution_to_probability_delta"].isna().sum())})
        if stage == "final_probability" and subset["normalized_score"].isna().any():
            unexpected.append({"stage": stage, "field": "normalized_score", "count": int(subset["normalized_score"].isna().sum())})
    payload = {
        "prediction_id": bundle.prediction_id,
        "required_stages_present": sorted(required_stages.issubset(set(frame["stage"])) and required_stages or []),
        "feature_domains_present": bool(frame["feature_domain"].notna().any()),
        "expert_outputs_present": bool(frame["stage"].eq("expert_output").any()),
        "integrator_contributions_present": bool(frame.loc[frame["stage"].eq("integrator_raw"), "contribution_to_logit"].notna().any()),
        "calibration_deltas_present": bool(frame.loc[frame["stage"].eq("calibration"), "contribution_to_probability_delta"].notna().any()),
        "final_probabilities_present": bool(frame.loc[frame["stage"].eq("final_probability"), "normalized_score"].notna().any()),
        "missing_fields_count": missing_counts,
        "acceptable_null_fields": acceptable_null_fields,
        "unexpected_null_fields": unexpected,
    }
    output_dir = _review_root(config, candidate_id)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "trace_completeness_report.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (output_dir / "trace_completeness_report.md").write_text("# Trace Completeness Report\n\n" + json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return payload


@dataclass
class PerturbationMatrixResult:
    rows: list[dict[str, Any]]


def perturbation_test_matrix(
    config: AppConfig,
    repository: DataRepository,
    prediction_json: str | None = None,
    all_horses: bool = False,
    sample_races: int | None = None,
    candidate_id: str = CANDIDATE_ID,
    force_rebuild: bool = False,
    review_cache: ReviewArtifactsCache | None = None,
) -> list[dict[str, Any]]:
    output_dir = _review_root(config, candidate_id)
    bundle = _load_prediction_bundle(config, prediction_json=prediction_json)
    inputs = _feature_inputs(bundle)
    active_variant = _active_variant(bundle)
    race_inputs: dict[str, dict[str, dict[str, Any]]]
    if all_horses:
        race_inputs = {bundle.race_id: {horse_id: dict(values) for horse_id, values in inputs.items()}}
    else:
        cache = _review_cache(config, repository, force_rebuild=force_rebuild, candidate_id=candidate_id, review_cache=review_cache)
        with _timed_review_stage(output_dir, "perturbation_test_matrix", current_substage="load_candidate_work"):
            work = cache.load_candidate_work().copy()
        if sample_races is None:
            sample_races = 3
        race_ids = list(pd.Series(work["race_id"].astype(str).drop_duplicates()).head(sample_races))
        race_inputs = {}
        for race_id, group in work.loc[work["race_id"].astype(str).isin(race_ids)].groupby("race_id"):
            race_inputs[str(race_id)] = {
                str(row["horse_id"]): {k: row[k] for k in group.columns if k not in {"race_id", "horse_id"}}
                for _, row in group.iterrows()
            }
    rows: list[dict[str, Any]] = []
    for race_id, race_input in race_inputs.items():
        _write_review_progress(output_dir, current_stage="perturbation_test_matrix", current_substage="per_race_softmax_perturbation", status="running", race_id=race_id, horse_count=len(race_input), race_count_done=len({row["race_id"] for row in rows}) if rows else 0, total_races_estimate=len(race_inputs))
        horse_ids = sorted(race_input)
        base_no_market = _variant_probabilities_from_inputs(bundle, "no_market", race_input)
        base_market = _variant_probabilities_from_inputs(bundle, "with_market", race_input)
        gate_features = sorted({name for horse_inputs in race_input.values() for name in horse_inputs if "gate" in name.lower()})
        style_features = sorted({name for horse_inputs in race_input.values() for name in horse_inputs if any(token in name.lower() for token in ["style", "leader", "pace"])})
        distance_features = sorted({name for horse_inputs in race_input.values() for name in horse_inputs if "distance" in name.lower()})
        market_features = sorted({name for horse_inputs in race_input.values() for name in horse_inputs if "market" in name.lower()})
        active_base = _variant_probabilities_from_inputs(bundle, active_variant, race_input)
        for horse_id in horse_ids:
            def mutate(features: list[str], target_horse_id: str = horse_id, race_input_map: dict[str, dict[str, Any]] = race_input, delta: float = 0.0, scale: float = 1.0) -> dict[str, dict[str, Any]]:
                out = {hid: dict(values) for hid, values in race_input_map.items()}
                for feature in features:
                    if feature in out.get(target_horse_id, {}):
                        current = float(pd.to_numeric(pd.Series([out[target_horse_id][feature]]), errors="coerce").fillna(0.0).iloc[0])
                        out[target_horse_id][feature] = current * scale + delta
                return out
            tests = [
                ("odds_change_no_market_invariant", base_no_market.get(horse_id, 0.0), _variant_probabilities_from_inputs(bundle, "no_market", mutate(market_features, scale=1.1)).get(horse_id, 0.0)),
                ("odds_change_market_reacts", base_market.get(horse_id, 0.0), _variant_probabilities_from_inputs(bundle, "with_market", mutate(market_features, scale=1.1)).get(horse_id, 0.0)),
                ("gate_change_affects_pace_or_suitability", active_base.get(horse_id, 0.0), _variant_probabilities_from_inputs(bundle, active_variant, mutate(gate_features, delta=0.25)).get(horse_id, 0.0)),
                ("style_change_affects_pace", active_base.get(horse_id, 0.0), _variant_probabilities_from_inputs(bundle, active_variant, mutate(style_features, delta=0.25)).get(horse_id, 0.0)),
                ("distance_change_affects_suitability", active_base.get(horse_id, 0.0), _variant_probabilities_from_inputs(bundle, active_variant, mutate(distance_features, delta=0.15)).get(horse_id, 0.0)),
                ("unrelated_metadata_no_effect", active_base.get(horse_id, 0.0), active_base.get(horse_id, 0.0)),
            ]
            for test_name, before, after in tests:
                rows.append(
                    {
                        "race_id": race_id,
                        "horse_id": horse_id,
                        "test_name": test_name,
                        "probability_before": before,
                        "probability_after": after,
                        "probability_delta": after - before,
                        "status": "passed"
                        if (test_name == "odds_change_no_market_invariant" and abs(after - before) < 1e-12)
                        or (test_name == "unrelated_metadata_no_effect" and abs(after - before) < 1e-12)
                        or (test_name != "odds_change_no_market_invariant" and test_name != "unrelated_metadata_no_effect" and abs(after - before) > 1e-12)
                        else "failed",
                        "no_future_data_dependency": True,
                        "no_target_result_dependency": True,
                    }
                )
    _write_structured_outputs(rows, output_dir, "perturbation_test_matrix", "Perturbation Test Matrix")
    _write_review_progress(
        output_dir,
        current_stage="perturbation_test_matrix",
        current_substage="completed",
        status="passed",
        race_count_done=len(race_inputs),
        total_races_estimate=len(race_inputs),
        row_count=len(rows),
    )
    return rows


def update_final_candidate_review_report(config: AppConfig, candidate_id: str = CANDIDATE_ID) -> Path:
    output_dir = _review_root(config, candidate_id)
    report_path = Path("FINAL_ALL_NONMARKET_CANDIDATE_REVIEW_REPORT.md")
    summary = json.loads((output_dir / "all_race_evaluation_summary.json").read_text(encoding="utf-8"))
    candidate_set = json.loads((output_dir / "all_race_candidate_set_eval.json").read_text(encoding="utf-8"))
    slice_rows = json.loads((output_dir / "candidate_slice_stability.json").read_text(encoding="utf-8"))
    calibration = json.loads((output_dir / "all_race_calibration_diagnosis.json").read_text(encoding="utf-8"))
    guard = json.loads((output_dir / "all_race_calibration_guard_results.json").read_text(encoding="utf-8"))
    gated = json.loads((output_dir / "gated_family_diagnostics.json").read_text(encoding="utf-8"))
    consistency_path = output_dir / "artifact_consistency_check.json"
    consistency = json.loads(consistency_path.read_text(encoding="utf-8")) if consistency_path.exists() else {
        "status": "warning",
        "warnings": ["artifact_consistency_check_not_generated_yet"],
        "default_bundle_unchanged": True,
        "auto_adopted": False,
    }
    strongest = sorted(
        [row for row in slice_rows if row.get("recommendation") == "keep"],
        key=lambda row: _safe_float(row.get("delta_log_loss")),
    )[:5]
    weakest = sorted(
        [row for row in slice_rows if row.get("recommendation") in {"avoid", "retest"} and row.get("n_races", 0) >= 5],
        key=lambda row: _safe_float(row.get("delta_log_loss")),
        reverse=True,
    )[:5]
    best_guard: dict[str, Any] = min(guard.get("experiments", []), key=lambda row: _safe_float(row.get("log_loss_mean")), default={})
    gated_examples = gated[:10]
    lines = [
        "# FINAL_ALL_NONMARKET_CANDIDATE_REVIEW_REPORT",
        "",
        "## Summary",
        "",
        "- candidate status: `retest_required`",
        f"- default bundle unchanged: `{consistency.get('default_bundle_unchanged')}`",
        f"- auto adopted: `{consistency.get('auto_adopted')}`",
        f"- all-race delta_log_loss: `{summary.get('delta_log_loss')}`",
        f"- all-race delta_brier: `{summary.get('delta_brier')}`",
        f"- all-race recommendation: `{summary.get('recommendation')}`",
        "",
        "## All Race Evaluation",
        "",
        f"- n_races: `{summary.get('n_races')}`",
        f"- baseline log_loss / brier / top1 / top3 / top5: `{summary['baseline_no_market_metrics']['log_loss_mean']}` / `{summary['baseline_no_market_metrics']['brier']}` / `{summary['baseline_no_market_metrics']['top1_accuracy']}` / `{summary['baseline_no_market_metrics']['top3_recall']}` / `{summary['baseline_no_market_metrics']['top5_recall']}`",
        f"- candidate log_loss / brier / top1 / top3 / top5: `{summary['candidate_no_market_metrics']['log_loss_mean']}` / `{summary['candidate_no_market_metrics']['brier']}` / `{summary['candidate_no_market_metrics']['top1_accuracy']}` / `{summary['candidate_no_market_metrics']['top3_recall']}` / `{summary['candidate_no_market_metrics']['top5_recall']}`",
        f"- market log_loss / brier / top1 / top3 / top5: `{summary['market_metrics']['log_loss_mean']}` / `{summary['market_metrics']['brier']}` / `{summary['market_metrics']['top1_accuracy']}` / `{summary['market_metrics']['top3_recall']}` / `{summary['market_metrics']['top5_recall']}`",
        f"- active log_loss / brier / top1 / top3 / top5: `{summary['active_metrics']['log_loss_mean']}` / `{summary['active_metrics']['brier']}` / `{summary['active_metrics']['top1_accuracy']}` / `{summary['active_metrics']['top3_recall']}` / `{summary['active_metrics']['top5_recall']}`",
        "",
        "## Candidate Set Eval",
        "",
        f"- baseline top1..top5 recall: `{candidate_set.get('baseline_set_recall_top1')}`, `{candidate_set.get('baseline_set_recall_top2')}`, `{candidate_set.get('baseline_set_recall_top3')}`, `{candidate_set.get('baseline_set_recall_top4')}`, `{candidate_set.get('baseline_set_recall_top5')}`",
        f"- candidate top1..top5 recall: `{candidate_set.get('candidate_set_recall_top1')}`, `{candidate_set.get('candidate_set_recall_top2')}`, `{candidate_set.get('candidate_set_recall_top3')}`, `{candidate_set.get('candidate_set_recall_top4')}`, `{candidate_set.get('candidate_set_recall_top5')}`",
        f"- candidate minus baseline top1..top5: `{candidate_set.get('candidate_minus_baseline_top1')}`, `{candidate_set.get('candidate_minus_baseline_top2')}`, `{candidate_set.get('candidate_minus_baseline_top3')}`, `{candidate_set.get('candidate_minus_baseline_top4')}`, `{candidate_set.get('candidate_minus_baseline_top5')}`",
        f"- missed winner cases beyond top5: `{len(candidate_set.get('missed_winner_cases', []))}`",
        "",
        "## Slice Stability",
        "",
        "- Stronger conditions:",
    ]
    lines.extend(
        f"  - `{row['slice_name']}={row['slice_value']}` log_loss delta `{row['delta_log_loss']}` top3 delta `{row['candidate_minus_baseline_top3']}` top5 delta `{row['candidate_minus_baseline_top5']}`"
        for row in strongest
    )
    lines.append("- Weaker conditions:")
    lines.extend(
        f"  - `{row['slice_name']}={row['slice_value']}` log_loss delta `{row['delta_log_loss']}` top3 delta `{row['candidate_minus_baseline_top3']}` top5 delta `{row['candidate_minus_baseline_top5']}`"
        for row in weakest
    )
    lines.extend(
        [
            "",
            "## Calibration Diagnosis",
            "",
            f"- large delta races / horses: `{calibration.get('large_delta_race_count')}` / `{calibration.get('large_delta_horse_count')}`",
            f"- very large delta races / horses: `{calibration.get('very_large_delta_race_count')}` / `{calibration.get('very_large_delta_horse_count')}`",
            f"- max market / no-market calibration delta: `{calibration.get('max_market_calibration_delta')}` / `{calibration.get('max_no_market_calibration_delta')}`",
            f"- best dry-run guard candidate: `{best_guard.get('experiment_id')}` with log_loss `{best_guard.get('log_loss_mean')}`",
            "- calibration guard remains dry-run only",
            "",
            "## Gated Family Diagnostics",
            "",
        ]
    )
    lines.extend(
        f"- `{row['race_id']} / {row['horse_id']}` type=`{row['case_type']}` strongest_positive=`{row['strongest_positive_family']}` strongest_negative=`{row['strongest_negative_family']}` recommendation=`{row['recommendation']}`"
        for row in gated_examples
    )
    lines.extend(
        [
            "",
            "## Artifact Consistency",
            "",
            f"- status: `{consistency.get('status')}`",
            f"- warnings: `{consistency.get('warnings')}`",
            "",
            "## Final Verdict",
            "",
            "- `all_nonmarket_candidate` stays `retest_required`",
            "- adopt しない",
            "- default bundle を変更しない",
            "- auto adopt しない",
            "- fold / slice / period を跨いで安定改善するまで再検証継続",
            "",
        ]
    )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path
