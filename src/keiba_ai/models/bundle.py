from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import mkdtemp

import joblib
import yaml
from pydantic import BaseModel

from keiba_ai import __all__ as _keiba_ai_exports  # noqa: F401
from keiba_ai.config import AppConfig
from keiba_ai.data.snapshots import stable_hash
from keiba_ai.ensemble.calibration import TemperatureScaler
from keiba_ai.ensemble.integrator import Integrator
from keiba_ai.ensemble.race_softmax import RaceSoftmaxModel
from keiba_ai.experts.base import Expert
from keiba_ai.schemas.feature import FeatureManifestEntry

SCHEMA_VERSION = "1.0.0"


class ModelBundleManifest(BaseModel):
    bundle_id: str
    schema_version: str
    package_version: str
    created_at: datetime
    git_commit: str | None = None
    code_version: str
    training_start: datetime | None = None
    training_end: datetime | None = None
    training_data_max_available_at: datetime
    data_snapshot_hash: str
    config_hash: str
    experts: dict[str, dict[str, object]]
    integrators: dict[str, dict[str, object]]
    calibrators: dict[str, dict[str, object]]
    feature_manifest_hash: str
    feature_names_with_market: list[str]
    feature_names_no_market: list[str]
    oof_identifier: str
    training_metrics: dict[str, float]
    artifact_checksums: dict[str, str]


@dataclass
class LoadedModelBundle:
    root: Path
    manifest: ModelBundleManifest
    experts: list[Expert]
    integrator: Integrator
    feature_manifest: list[FeatureManifestEntry]

    @property
    def bundle_id(self) -> str:
        return self.manifest.bundle_id


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:  # noqa: BLE001
        return None
    return result.stdout.strip() or None


def create_bundle_id(created_at: datetime | None = None) -> str:
    ts = (created_at or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")
    return f"bundle_{ts}"


class ModelRegistry:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def list_bundle_paths(self) -> list[Path]:
        if not self.root.exists():
            return []
        return sorted(path for path in self.root.iterdir() if path.is_dir())

    def list_manifests(self) -> list[ModelBundleManifest]:
        manifests: list[ModelBundleManifest] = []
        for path in self.list_bundle_paths():
            manifest_path = path / "manifest.json"
            success_path = path / "_SUCCESS"
            if not manifest_path.exists() or not success_path.exists():
                continue
            manifests.append(ModelBundleManifest.model_validate_json(manifest_path.read_text(encoding="utf-8")))
        return sorted(manifests, key=lambda item: item.created_at)

    def resolve_bundle_path(
        self,
        prediction_as_of: datetime,
        bundle_id: str | None = None,
        model_path: str | Path | None = None,
    ) -> Path:
        if model_path is not None:
            return Path(model_path)
        manifests = self.list_manifests()
        if bundle_id is not None:
            for manifest in manifests:
                if manifest.bundle_id == bundle_id:
                    if manifest.training_data_max_available_at > prediction_as_of:
                        raise RuntimeError("bundle trained on future data for requested prediction as_of")
                    return self.root / manifest.bundle_id
            raise FileNotFoundError(f"bundle not found: {bundle_id}")
        eligible = [manifest for manifest in manifests if manifest.training_data_max_available_at <= prediction_as_of]
        if not eligible:
            raise FileNotFoundError("no eligible trained bundle for requested prediction as_of")
        return self.root / eligible[-1].bundle_id

    def load_bundle(
        self,
        prediction_as_of: datetime,
        bundle_id: str | None = None,
        model_path: str | Path | None = None,
    ) -> LoadedModelBundle:
        root = self.resolve_bundle_path(prediction_as_of, bundle_id=bundle_id, model_path=model_path)
        return load_model_bundle(root, prediction_as_of)


def _validate_bundle_layout(root: Path) -> tuple[Path, Path, Path, Path]:
    success_path = root / "_SUCCESS"
    manifest_path = root / "manifest.json"
    feature_manifest_path = root / "feature_manifest.json"
    config_snapshot_path = root / "config_snapshot.yaml"
    required_files = [
        success_path,
        manifest_path,
        feature_manifest_path,
        config_snapshot_path,
        root / "integrator_market.joblib",
        root / "integrator_no_market.joblib",
        root / "calibrator_market.joblib",
        root / "calibrator_no_market.joblib",
    ]
    if not all(path.exists() for path in required_files):
        missing = [str(path.relative_to(root)) for path in required_files if not path.exists()]
        raise RuntimeError(f"incomplete bundle: missing {missing}")
    return manifest_path, feature_manifest_path, config_snapshot_path, success_path


def load_model_bundle(root: str | Path, prediction_as_of: datetime) -> LoadedModelBundle:
    bundle_root = Path(root)
    manifest_path, feature_manifest_path, _config_snapshot_path, _success_path = _validate_bundle_layout(bundle_root)
    manifest = ModelBundleManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    if manifest.training_data_max_available_at > prediction_as_of:
        raise RuntimeError("bundle trained on future data for requested prediction as_of")
    actual_checksums = {
        rel_path: _sha256(bundle_root / rel_path)
        for rel_path in manifest.artifact_checksums
    }
    if actual_checksums != manifest.artifact_checksums:
        raise RuntimeError("bundle checksum mismatch")
    feature_manifest = [
        FeatureManifestEntry.model_validate(item)
        for item in json.loads(feature_manifest_path.read_text(encoding="utf-8"))
    ]
    if stable_hash({"feature_manifest": [item.model_dump(mode="json") for item in feature_manifest]}) != manifest.feature_manifest_hash:
        raise RuntimeError("feature manifest hash mismatch")
    experts_dir = bundle_root / "experts"
    experts = [joblib.load(path) for path in sorted(experts_dir.glob("*.joblib"))]
    market_model = joblib.load(bundle_root / "integrator_market.joblib")
    no_market_model = joblib.load(bundle_root / "integrator_no_market.joblib")
    market_scaler = joblib.load(bundle_root / "calibrator_market.joblib")
    no_market_scaler = joblib.load(bundle_root / "calibrator_no_market.joblib")
    if not isinstance(market_model, RaceSoftmaxModel) or not isinstance(no_market_model, RaceSoftmaxModel):
        raise RuntimeError("integrator schema mismatch")
    if not isinstance(market_scaler, TemperatureScaler) or not isinstance(no_market_scaler, TemperatureScaler):
        raise RuntimeError("calibrator schema mismatch")
    integrator = Integrator.from_components(
        market_model=market_model,
        no_market_model=no_market_model,
        market_scaler=market_scaler,
        no_market_scaler=no_market_scaler,
        feature_names_with_market=manifest.feature_names_with_market,
        feature_names_no_market=manifest.feature_names_no_market,
        feature_manifest=feature_manifest,
    )
    return LoadedModelBundle(
        root=bundle_root,
        manifest=manifest,
        experts=experts,
        integrator=integrator,
        feature_manifest=feature_manifest,
    )


def save_model_bundle(
    root: str | Path,
    config: AppConfig,
    bundle_id: str,
    experts: list[Expert],
    integrator: Integrator,
    feature_manifest: list[FeatureManifestEntry],
    training_metrics: dict[str, float],
    oof_identifier: str,
    training_start: datetime | None,
    training_end: datetime | None,
    training_data_max_available_at: datetime,
    data_snapshot_hash: str,
) -> Path:
    bundles_root = Path(root)
    bundles_root.mkdir(parents=True, exist_ok=True)
    temp_root = Path(mkdtemp(prefix=f"{bundle_id}_", dir=str(bundles_root)))
    experts_dir = temp_root / "experts"
    experts_dir.mkdir(parents=True, exist_ok=True)
    artifact_checksums: dict[str, str] = {}
    for expert in experts:
        path = experts_dir / f"{expert.name}.joblib"
        joblib.dump(expert, path)
    joblib.dump(integrator.market_model, temp_root / "integrator_market.joblib")
    joblib.dump(integrator.no_market_model, temp_root / "integrator_no_market.joblib")
    joblib.dump(integrator.market_scaler, temp_root / "calibrator_market.joblib")
    joblib.dump(integrator.no_market_scaler, temp_root / "calibrator_no_market.joblib")
    feature_manifest_path = temp_root / "feature_manifest.json"
    feature_manifest_path.write_text(
        json.dumps([item.model_dump(mode="json") for item in feature_manifest], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    config_snapshot_path = temp_root / "config_snapshot.yaml"
    config_snapshot_path.write_text(yaml.safe_dump(config.model_dump(mode="json"), sort_keys=True, allow_unicode=True), encoding="utf-8")
    for path in sorted(temp_root.rglob("*.joblib")):
        artifact_checksums[str(path.relative_to(temp_root))] = _sha256(path)
    artifact_checksums[str(feature_manifest_path.relative_to(temp_root))] = _sha256(feature_manifest_path)
    artifact_checksums[str(config_snapshot_path.relative_to(temp_root))] = _sha256(config_snapshot_path)
    manifest = ModelBundleManifest(
        bundle_id=bundle_id,
        schema_version=SCHEMA_VERSION,
        package_version=config.version,
        created_at=datetime.now(UTC),
        git_commit=_git_commit(),
        code_version=config.version,
        training_start=training_start,
        training_end=training_end,
        training_data_max_available_at=training_data_max_available_at,
        data_snapshot_hash=data_snapshot_hash,
        config_hash=stable_hash({"config": config.model_dump(mode="json")}),
        experts={expert.name: {"version": expert.version, "trained": expert.trained} for expert in experts},
        integrators={
            "market": {"trained": True, "version": "race_softmax"},
            "no_market": {"trained": True, "version": "race_softmax"},
        },
        calibrators={
            "market": {"trained": True, "version": "temperature_scaling", **integrator.market_scaler.metadata()},
            "no_market": {"trained": True, "version": "temperature_scaling", **integrator.no_market_scaler.metadata()},
        },
        feature_manifest_hash=stable_hash({"feature_manifest": [item.model_dump(mode="json") for item in feature_manifest]}),
        feature_names_with_market=integrator.feature_names_with_market,
        feature_names_no_market=integrator.feature_names_no_market,
        oof_identifier=oof_identifier,
        training_metrics=training_metrics,
        artifact_checksums=artifact_checksums,
    )
    manifest_path = temp_root / "manifest.json"
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    (temp_root / "_SUCCESS").write_text("ok\n", encoding="utf-8")
    final_root = bundles_root / bundle_id
    if final_root.exists():
        shutil.rmtree(final_root)
    temp_root.rename(final_root)
    return final_root
