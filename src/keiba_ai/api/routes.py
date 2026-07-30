from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from keiba_ai.api.dependencies import get_config, get_repository
from keiba_ai.config import AppConfig
from keiba_ai.data.audit import validate_required_columns
from keiba_ai.data.repository import DataRepository
from keiba_ai.data.snapshots import stable_hash
from keiba_ai.evaluation.walk_forward import run_backtest
from keiba_ai.models.bundle import ModelRegistry
from keiba_ai.orchestration.pipeline import KeibaAIPipeline
from keiba_ai.schemas.prediction import PredictionBundle

router = APIRouter()
ConfigDep = Annotated[AppConfig, Depends(get_config)]
RepositoryDep = Annotated[DataRepository, Depends(get_repository)]


class PredictRequest(BaseModel):
    race_id: str
    as_of: datetime
    bundle_id: str | None = None
    model_path: str | None = None


class BacktestRequest(BaseModel):
    output_dir: str | None = None


def _bundle_status(config: AppConfig, prediction_as_of: datetime | None = None) -> dict[str, object]:
    registry = ModelRegistry(config.paths.bundle_dir)
    manifests = registry.list_manifests()
    target_as_of = prediction_as_of or datetime.now(UTC)
    try:
        loaded = registry.load_bundle(target_as_of, bundle_id=config.active_bundle_id)
    except Exception as exc:  # noqa: BLE001
        return {
            "ready": False,
            "bundle_id": None,
            "bundle_created_at": None,
            "training_data_max_available_at": None,
            "loaded_experts": [],
            "integrator_ready": False,
            "calibrators_ready": False,
            "schema_compatible": False,
            "errors": [str(exc)],
            "available_bundles": [manifest.bundle_id for manifest in manifests],
        }
    return {
        "ready": True,
        "bundle_id": loaded.manifest.bundle_id,
        "bundle_created_at": loaded.manifest.created_at,
        "training_data_max_available_at": loaded.manifest.training_data_max_available_at,
        "loaded_experts": [expert.name for expert in loaded.experts],
        "integrator_ready": loaded.integrator.market_model is not None and loaded.integrator.no_market_model is not None,
        "calibrators_ready": True,
        "schema_compatible": True,
        "errors": [],
        "available_bundles": [manifest.bundle_id for manifest in manifests],
    }


@router.get("/health")
def health(config: ConfigDep) -> dict[str, object]:
    status = _bundle_status(config)
    return {"status": "ok" if status["ready"] else "degraded", **status}


@router.get("/models")
def models(config: ConfigDep) -> dict[str, object]:
    registry = ModelRegistry(config.paths.bundle_dir)
    manifests = registry.list_manifests()
    return {
        "active_bundle": config.active_bundle_id,
        "bundles": [
            {
                "bundle_id": manifest.bundle_id,
                "created_at": manifest.created_at,
                "training_data_max_available_at": manifest.training_data_max_available_at,
                "feature_names_with_market": manifest.feature_names_with_market,
                "feature_names_no_market": manifest.feature_names_no_market,
            }
            for manifest in manifests
        ],
    }


@router.post("/validate")
def validate(repository: RepositoryDep) -> dict[str, object]:
    result = validate_required_columns(repository.tables)
    return {"passed": result.passed, "warnings": result.warnings, "findings": result.findings}


@router.post("/predict", response_model=PredictionBundle)
def predict(
    request: PredictRequest,
    config: ConfigDep,
    repository: RepositoryDep,
) -> PredictionBundle:
    registry = ModelRegistry(config.paths.bundle_dir)
    try:
        loaded = registry.load_bundle(request.as_of, bundle_id=request.bundle_id or config.active_bundle_id, model_path=request.model_path)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    pipeline = KeibaAIPipeline(
        config,
        repository,
        integrator=loaded.integrator,
        experts=loaded.experts,
        bundle_id=loaded.manifest.bundle_id,
        model_manifest_hash=stable_hash(loaded.manifest.model_dump(mode="json")),
        training_data_max_available_at=loaded.manifest.training_data_max_available_at,
        feature_manifest=loaded.feature_manifest,
    )
    return pipeline.predict(request.race_id, request.as_of)


@router.get("/predictions/{prediction_id}")
def prediction(prediction_id: str, config: ConfigDep) -> dict[str, object]:
    path = config.paths.report_dir / f"{prediction_id}.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="prediction not found")
    return PredictionBundle.model_validate_json(path.read_text(encoding="utf-8")).model_dump(mode="json")


@router.get("/predictions/{prediction_id}/report")
def prediction_report(prediction_id: str, config: ConfigDep) -> dict[str, str]:
    path = config.paths.report_dir / f"{prediction_id}.html"
    if not path.exists():
        raise HTTPException(status_code=404, detail="report not found")
    return {"path": str(path)}


@router.post("/backtests")
def backtests(
    request: BacktestRequest,
    config: ConfigDep,
    repository: RepositoryDep,
) -> dict[str, object]:
    output_dir = request.output_dir or str(config.paths.artifact_dir / "backtests" / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"))
    scored, summary, _ = run_backtest(config, repository, output_dir)
    return {"backtest_id": Path(output_dir).name, "summary": summary, "rows": len(scored)}


@router.get("/backtests/{backtest_id}")
def backtest(backtest_id: str, config: ConfigDep) -> dict[str, str]:
    path = config.paths.artifact_dir / "backtests" / backtest_id / "backtest_summary.md"
    if not path.exists():
        raise HTTPException(status_code=404, detail="backtest not found")
    return {"path": str(path)}
