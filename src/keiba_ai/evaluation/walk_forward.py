from __future__ import annotations

import json
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import TracebackType
from typing import Literal

import pandas as pd

from keiba_ai.config import AppConfig
from keiba_ai.data.repository import DataRepository
from keiba_ai.data.snapshots import stable_hash
from keiba_ai.ensemble.integrator import Integrator, build_feature_manifest, flatten_expert_outputs
from keiba_ai.evaluation.calibration import expected_calibration_error
from keiba_ai.evaluation.metrics import (
    race_probability_sum_error,
    racewise_brier,
    top1_accuracy,
    top3_recall,
    winner_log_loss_mean,
    winner_log_loss_sum,
)
from keiba_ai.evaluation.reports import (
    write_backtest_report,
    write_full_evaluation_suite,
)
from keiba_ai.orchestration.pipeline import KeibaAIPipeline
from keiba_ai.schemas.feature import FeatureManifestEntry


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _backtest_progress_path(output_root: Path) -> Path:
    return output_root / "backtest_progress.json"


def _backtest_timings_path(output_root: Path) -> Path:
    return output_root / "backtest_stage_timings.json"


def _oof_checkpoint_path(output_root: Path) -> Path:
    return output_root / "oof_training_frame.parquet"


def _scored_checkpoint_path(output_root: Path) -> Path:
    return output_root / "scored_checkpoint.parquet"


def _feature_manifest_path(output_root: Path) -> Path:
    return output_root / "feature_manifest.json"


def _summary_path(output_root: Path) -> Path:
    return output_root / "backtest_summary.json"


def _scored_checkpoint_is_stale(scored: pd.DataFrame) -> bool:
    if "probability_active" not in scored.columns or "probability_pure_market" not in scored.columns:
        return True
    if "active_policy_name" not in scored.columns:
        return True
    active = pd.to_numeric(scored["probability_active"], errors="coerce").fillna(0.0)
    pure_market = pd.to_numeric(scored["probability_pure_market"], errors="coerce").fillna(0.0)
    return bool((active - pure_market).abs().max() <= 1e-12)


def _oof_checkpoint_dir(output_root: Path) -> Path:
    return output_root / "oof_checkpoints"


def _fold_oof_path(output_root: Path, fold_index: int) -> Path:
    return _oof_checkpoint_dir(output_root) / f"oof_fold_{fold_index:02d}.parquet"


def _fold_chunk_path(output_root: Path, fold_index: int, start_race_index: int, end_race_index: int) -> Path:
    return _oof_checkpoint_dir(output_root) / (
        f"oof_fold_{fold_index:02d}_chunk_{start_race_index:05d}_{end_race_index:05d}.parquet"
    )


def _write_backtest_progress(
    output_root: Path,
    *,
    current_stage: str,
    status: str,
    current_substage: object | None = None,
    **extra: object,
) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    payload = {
        "current_stage": current_stage,
        "current_substage": current_substage,
        "status": status,
        "last_heartbeat_at": _now_iso(),
        **extra,
    }
    _backtest_progress_path(output_root).write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def _append_backtest_timing(output_root: Path, entry: dict[str, object]) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    timings_path = _backtest_timings_path(output_root)
    timings = json.loads(timings_path.read_text(encoding="utf-8")) if timings_path.exists() else []
    if not isinstance(timings, list):
        timings = []
    timings.append(entry)
    timings_path.write_text(json.dumps(timings, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def _record_backtest_event(output_root: Path | None, stage_name: str, **extra: object) -> None:
    if output_root is None:
        return
    elapsed_sec = float(extra.pop("elapsed_sec", 0.0))
    finished_at = datetime.now(UTC)
    started_at = finished_at - timedelta(seconds=elapsed_sec)
    _append_backtest_timing(
        output_root,
        {
            "stage_name": stage_name,
            "started_at": started_at.isoformat(),
            "finished_at": finished_at.isoformat(),
            "elapsed_sec": elapsed_sec,
            "status": extra.pop("status", "passed"),
            **extra,
        },
    )


class _TimedBacktestStage:
    def __init__(self, output_root: Path, stage_name: str, **extra: object) -> None:
        self.output_root = output_root
        self.stage_name = stage_name
        self.extra = extra
        self.started_at = _now_iso()
        self.started = 0.0

    def __enter__(self) -> None:
        self.started = time.perf_counter()
        _write_backtest_progress(self.output_root, current_stage=self.stage_name, status="running", **self.extra)

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> Literal[False]:
        elapsed_sec = round(time.perf_counter() - self.started, 6)
        payload: dict[str, object] = {
            "stage_name": self.stage_name,
            "started_at": self.started_at,
            "finished_at": _now_iso(),
            "elapsed_sec": elapsed_sec,
            "status": "failed" if exc is not None else "passed",
            **self.extra,
        }
        if exc is not None:
            payload["error"] = str(exc)
        _append_backtest_timing(self.output_root, payload)
        _write_backtest_progress(self.output_root, current_stage=self.stage_name, status="failed" if exc is not None else "passed", elapsed_sec=elapsed_sec, **self.extra)
        return False


def _write_feature_manifest(output_root: Path, feature_manifest: list[FeatureManifestEntry]) -> None:
    _feature_manifest_path(output_root).write_text(
        json.dumps([item.model_dump(mode="json") for item in feature_manifest], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _load_feature_manifest(output_root: Path) -> list[FeatureManifestEntry]:
    payload = json.loads(_feature_manifest_path(output_root).read_text(encoding="utf-8"))
    return [FeatureManifestEntry.model_validate(item) for item in payload]


def _write_backtest_summary_json(output_root: Path, summary: dict[str, float]) -> None:
    _summary_path(output_root).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


def _load_backtest_summary_json(output_root: Path) -> dict[str, float]:
    payload = json.loads(_summary_path(output_root).read_text(encoding="utf-8"))
    return {str(key): float(value) for key, value in payload.items()}


def _fold_chunk_files(output_root: Path, fold_index: int) -> list[Path]:
    root = _oof_checkpoint_dir(output_root)
    if not root.exists():
        return []
    return sorted(root.glob(f"oof_fold_{fold_index:02d}_chunk_*.parquet"))


def _processed_race_count_from_chunks(output_root: Path, fold_index: int) -> int:
    processed = 0
    for path in _fold_chunk_files(output_root, fold_index):
        parts = path.stem.split("_")
        if len(parts) < 6:
            continue
        try:
            processed = max(processed, int(parts[-1]))
        except ValueError:
            continue
    return processed


def _combine_fold_chunks(output_root: Path, fold_index: int) -> pd.DataFrame:
    frames = [pd.read_parquet(path) for path in _fold_chunk_files(output_root, fold_index)]
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _materialize_fold_checkpoint(output_root: Path, fold_index: int) -> pd.DataFrame:
    frame = _combine_fold_chunks(output_root, fold_index)
    if frame.empty:
        return frame
    path = _fold_oof_path(output_root, fold_index)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    for chunk_path in _fold_chunk_files(output_root, fold_index):
        chunk_path.unlink(missing_ok=True)
    return frame


def _all_fold_paths(output_root: Path, fold_count: int) -> list[Path]:
    return [_fold_oof_path(output_root, fold_index) for fold_index in range(1, fold_count + 1)]


def _winner_map(repository: DataRepository, race_id: str) -> dict[str, int]:
    results = repository.tables["race_results"]
    group = results[results["race_id"].astype(str).eq(str(race_id))].copy()
    if group.empty:
        return {}
    winner = group.sort_values("finish_position").iloc[0]["horse_id"]
    return {str(winner): 1}


def _training_tables_for_years(repository: DataRepository, train_years: list[int]) -> dict[str, pd.DataFrame]:
    race_subset = repository.races_by_year(train_years)
    train_race_ids = set(race_subset["race_id"].astype(str))
    training_tables: dict[str, pd.DataFrame] = {}
    for name, frame in repository.tables.items():
        if name == "races":
            training_tables[name] = race_subset.copy()
        elif "race_id" in frame.columns:
            training_tables[name] = frame[frame["race_id"].astype(str).isin(train_race_ids)].copy()
        else:
            training_tables[name] = frame.copy()
    return training_tables


def _rebuild_feature_manifest_from_repository(config: AppConfig, repository: DataRepository) -> list[FeatureManifestEntry]:
    races = repository.tables["races"].sort_values("post_time")
    if races.empty:
        raise RuntimeError("cannot rebuild feature manifest without races")
    sample_race = races.iloc[-1]
    pipeline = KeibaAIPipeline(config, repository)
    pipeline.fit_experts(repository.tables)
    bundle = pipeline.predict(
        str(sample_race["race_id"]),
        (pd.Timestamp(sample_race["post_time"]) - pd.Timedelta(minutes=1)).to_pydatetime(),
        persist=False,
        oof_mode=True,
    )
    feature_manifest = build_feature_manifest(bundle.expert_outputs)
    if not feature_manifest:
        raise RuntimeError("rebuilding feature manifest produced an empty manifest")
    return feature_manifest


def build_oof_predictions(
    config: AppConfig,
    repository: DataRepository,
    progress_output_root: Path | None = None,
) -> pd.DataFrame:
    chunk_size = 250
    rows: list[pd.DataFrame] = []
    fold_count = len(config.evaluation.folds)
    for fold_index, fold in enumerate(config.evaluation.folds, start=1):
        if progress_output_root is not None and _fold_oof_path(progress_output_root, fold_index).exists():
            _record_backtest_event(
                progress_output_root,
                "build_oof_predictions.fold_resume_skip",
                fold_index=fold_index,
                fold_count=fold_count,
                fold_test_year=fold.test_year,
                checkpoint_path=str(_fold_oof_path(progress_output_root, fold_index)),
            )
            continue
        train_years = list(range(fold.train_start_year, fold.train_end_year + 1))
        test_years = [fold.test_year]
        training_tables = _training_tables_for_years(repository, train_years)
        if progress_output_root is not None:
            _write_backtest_progress(
                progress_output_root,
                current_stage="build_oof_predictions",
                current_substage="fit_fold_experts",
                status="running",
                fold_index=fold_index,
                fold_count=fold_count,
                fold_test_year=fold.test_year,
                train_years=train_years,
            )
        fit_started = time.perf_counter()
        pipeline = KeibaAIPipeline(config, repository)
        pipeline.fit_experts(training_tables)
        _record_backtest_event(
            progress_output_root,
            "build_oof_predictions.fold_fit_experts",
            elapsed_sec=round(time.perf_counter() - fit_started, 6),
            fold_index=fold_index,
            fold_count=fold_count,
            fold_test_year=fold.test_year,
            train_years=train_years,
        )
        test_races = repository.races_by_year(test_years).sort_values("post_time")
        total_test_races = int(len(test_races))
        chunk_rows: list[pd.DataFrame] = []
        processed_races = _processed_race_count_from_chunks(progress_output_root, fold_index) if progress_output_root is not None else 0
        if processed_races and progress_output_root is not None:
            _record_backtest_event(
                progress_output_root,
                "build_oof_predictions.fold_partial_resume",
                fold_index=fold_index,
                fold_count=fold_count,
                fold_test_year=fold.test_year,
                processed_races=processed_races,
            )
        if processed_races >= total_test_races and progress_output_root is not None:
            _materialize_fold_checkpoint(progress_output_root, fold_index)
            continue
        for race_index, (_, race) in enumerate(test_races.iloc[processed_races:].iterrows(), start=processed_races + 1):
            race_id = str(race["race_id"])
            if progress_output_root is not None:
                _write_backtest_progress(
                    progress_output_root,
                    current_stage="build_oof_predictions",
                    current_substage="predict_test_race",
                    status="running",
                    fold_index=fold_index,
                    fold_count=fold_count,
                    fold_test_year=fold.test_year,
                    race_index=race_index,
                    total_test_races=total_test_races,
                    race_id=race_id,
                )
            race_started = time.perf_counter()
            bundle = pipeline.predict(
                race_id,
                (race["post_time"] - pd.Timedelta(minutes=1)).to_pydatetime(),
                persist=False,
                oof_mode=True,
            )
            if progress_output_root is not None and not _feature_manifest_path(progress_output_root).exists():
                _write_feature_manifest(progress_output_root, build_feature_manifest(bundle.expert_outputs))
            row = flatten_expert_outputs(
                race_id,
                [item.horse_id for item in bundle.final_win_probabilities],
                bundle.expert_outputs,
                _winner_map(repository, race_id),
            )
            extra_columns: dict[str, object] = {
                "fold_test_year": fold.test_year,
                "course": race["course"],
                "surface": race["surface"],
                "distance_m": race["distance_m"],
                "going": race["going"],
                "field_size": race["field_size"],
                "race_class": race["race_class"],
                "race_post_time": race["post_time"],
                "scenario_top_choice_instability": bundle.uncertainty_summary.top_choice_instability,
                "scenario_variance": bundle.uncertainty_summary.scenario_variance,
                "race_market_disagreement": bundle.uncertainty_summary.market_fundamental_divergence,
                "race_similarity_data_scarcity": bundle.uncertainty_summary.similarity_data_scarcity,
                "race_ood_score": bundle.uncertainty_summary.ood_score,
            }
            for scenario_name, probability in bundle.scenario_probability_summary.expert_scenario_probabilities.items():
                extra_columns[f"scenario_prob__{scenario_name}"] = probability
            for scenario_name, probabilities in bundle.scenario_probability_summary.scenario_conditional_win_probabilities.items():
                extra_columns[f"scenario_conditional__{scenario_name}"] = row["horse_id"].map(probabilities)
            row = row.assign(**extra_columns)
            if progress_output_root is None:
                rows.append(row)
            else:
                chunk_rows.append(row)
                if len(chunk_rows) >= chunk_size:
                    chunk_frame = pd.concat(chunk_rows, ignore_index=True)
                    start_race_index = race_index - len(chunk_rows) + 1
                    chunk_path = _fold_chunk_path(progress_output_root, fold_index, start_race_index, race_index)
                    chunk_path.parent.mkdir(parents=True, exist_ok=True)
                    chunk_frame.to_parquet(chunk_path, index=False)
                    chunk_rows = []
            _record_backtest_event(
                progress_output_root,
                "build_oof_predictions.predict_test_race",
                elapsed_sec=round(time.perf_counter() - race_started, 6),
                fold_index=fold_index,
                fold_count=fold_count,
                fold_test_year=fold.test_year,
                race_index=race_index,
                total_test_races=total_test_races,
                race_id=race_id,
                horse_count=int(len(row)),
            )
        if progress_output_root is not None:
            if chunk_rows:
                start_race_index = total_test_races - len(chunk_rows) + 1
                chunk_path = _fold_chunk_path(progress_output_root, fold_index, start_race_index, total_test_races)
                chunk_path.parent.mkdir(parents=True, exist_ok=True)
                pd.concat(chunk_rows, ignore_index=True).to_parquet(chunk_path, index=False)
            _materialize_fold_checkpoint(progress_output_root, fold_index)
    if not rows:
        if progress_output_root is not None:
            fold_paths = [path for path in _all_fold_paths(progress_output_root, fold_count) if path.exists()]
            if fold_paths:
                return pd.concat([pd.read_parquet(path) for path in fold_paths], ignore_index=True)
        return pd.DataFrame(columns=["race_id", "horse_id", "is_winner"])
    normalized_rows = [frame.reset_index(drop=True) for frame in rows]
    columns = sorted({column for frame in normalized_rows for column in frame.columns})
    records: list[dict[str, object]] = []
    for frame in normalized_rows:
        aligned = frame.reindex(columns=columns)
        records.extend(aligned.to_dict(orient="records"))
    return pd.DataFrame.from_records(records, columns=columns)


def run_backtest(config: AppConfig, repository: DataRepository, output_dir: str | Path) -> tuple[pd.DataFrame, dict[str, float], Integrator]:
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    oof_checkpoint_path = _oof_checkpoint_path(output_root)
    scored_checkpoint_path = _scored_checkpoint_path(output_root)
    feature_manifest_path = _feature_manifest_path(output_root)
    summary_path = _summary_path(output_root)
    integrator_path = output_root / "integrator.joblib"

    use_scored_checkpoint = False
    if (
        scored_checkpoint_path.exists()
        and integrator_path.exists()
        and feature_manifest_path.exists()
        and summary_path.exists()
    ):
        scored = pd.read_parquet(scored_checkpoint_path)
        if _scored_checkpoint_is_stale(scored):
            _record_backtest_event(
                output_root,
                "resume_from_checkpoint.scored_stale",
                scored_rows=int(len(scored)),
                race_count=int(scored["race_id"].nunique()),
                status="failed",
                reason="probability_active_is_missing_or_aliases_pure_market",
            )
        else:
            summary = _load_backtest_summary_json(output_root)
            feature_manifest = _load_feature_manifest(output_root)
            integrator = Integrator.load(integrator_path)
            _record_backtest_event(
                output_root,
                "resume_from_checkpoint.scored",
                scored_rows=int(len(scored)),
                race_count=int(scored["race_id"].nunique()),
            )
            use_scored_checkpoint = True
    if not use_scored_checkpoint:
        if oof_checkpoint_path.exists():
            oof = pd.read_parquet(oof_checkpoint_path)
            _record_backtest_event(
                output_root,
                "resume_from_checkpoint.oof",
                oof_rows=int(len(oof)),
                race_count=int(oof["race_id"].nunique()) if not oof.empty else 0,
            )
        else:
            with _TimedBacktestStage(output_root, "build_oof_predictions", fold_count=len(config.evaluation.folds)):
                oof = build_oof_predictions(config, repository, progress_output_root=output_root)
            oof.to_parquet(oof_checkpoint_path, index=False)
        if oof.empty:
            raise RuntimeError("OOF predictions are empty")
        if feature_manifest_path.exists():
            feature_manifest = _load_feature_manifest(output_root)
        else:
            feature_manifest = _rebuild_feature_manifest_from_repository(config, repository)
            _write_feature_manifest(output_root, feature_manifest)
            _record_backtest_event(
                output_root,
                "rebuild_feature_manifest_from_repository",
                manifest_entries=len(feature_manifest),
            )
        with _TimedBacktestStage(output_root, "fit_integrator", oof_rows=len(oof), race_count=int(oof["race_id"].nunique())):
            integrator = Integrator()
            integrator.no_market_availability_gate_weight = config.experiments.no_market_availability_gate_weight
            integrator.no_market_uncertainty_penalty_weight = config.experiments.no_market_uncertainty_penalty_weight
            integrator.no_market_low_sample_penalty_weight = config.experiments.no_market_low_sample_penalty_weight
            integrator.fit(oof, feature_manifest=feature_manifest)
            scored = integrator.predict_frame(oof)
        if "probability_active" not in scored.columns:
            scored["probability_active"] = pd.to_numeric(
                scored.get("probability_market_integrated", scored.get("probability_market", scored.get("probability_no_market", 0.0))),
                errors="coerce",
            ).fillna(0.0)
        scored["probability"] = scored["probability_active"]
        summary = {
            "winner_log_loss_mean": winner_log_loss_mean(scored),
            "winner_log_loss_sum": winner_log_loss_sum(scored),
            "n_races": float(scored["race_id"].nunique()),
            "racewise_brier": racewise_brier(scored),
            "top1_accuracy": top1_accuracy(scored),
            "top3_recall": top3_recall(scored),
            "ece": expected_calibration_error(scored),
            "race_probability_sum_error": race_probability_sum_error(scored),
        }
        scored.to_parquet(scored_checkpoint_path, index=False)
        integrator.save(integrator_path)
        _write_feature_manifest(output_root, feature_manifest)
        _write_backtest_summary_json(output_root, summary)
    with _TimedBacktestStage(output_root, "write_backtest_artifacts", scored_rows=len(scored)):
        scored.to_parquet(output_root / "oof_predictions.parquet", index=False)
        scored.to_csv(output_root / "oof_predictions.csv", index=False)
        write_backtest_report(summary, output_root / "backtest_summary.md")
        write_full_evaluation_suite(
            scored,
            output_root,
            feature_manifest=feature_manifest,
            integrator=integrator,
            summary=summary,
            tables=repository.tables,
            progress_callback=lambda substage: _write_backtest_progress(
                output_root,
                current_stage="write_backtest_artifacts",
                current_substage=substage,
                status="running",
                scored_rows=len(scored),
            ),
            ablation_parallelism=config.experiments.ablation_parallelism,
        )
        integrator.save(output_root / "integrator.joblib")
        (output_root / "oof_metadata.json").write_text(
            stable_hash({"rows": len(scored), "columns": list(scored.columns)}),
            encoding="utf-8",
        )
    return scored, summary, integrator
