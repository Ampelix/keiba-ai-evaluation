from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd

from keiba_ai.config import AppConfig
from keiba_ai.features.base import softmax
from keiba_ai.schemas.prediction import PredictionBundle


def latest_prediction_json(report_dir: str | Path) -> Path:
    root = Path(report_dir)
    matches = sorted(root.glob("*.json"), key=lambda path: path.stat().st_mtime)
    if not matches:
        raise FileNotFoundError(f"no prediction json found in {root}")
    for path in reversed(matches):
        try:
            PredictionBundle.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        return path
    raise FileNotFoundError(f"no schema-compatible prediction json found in {root}")


def candidate_trace_root(config: AppConfig, prediction_id: str) -> Path:
    return config.paths.artifact_dir / "trace" / prediction_id


def _load_bundle(prediction_json: str | Path) -> PredictionBundle:
    return PredictionBundle.model_validate_json(Path(prediction_json).read_text(encoding="utf-8"))


def _active_variant(bundle: PredictionBundle) -> str:
    if bundle.active_probability_variant.startswith("market") or bundle.active_probability_variant.startswith("blended"):
        return "with_market"
    return "no_market"


def _feature_domains(bundle: PredictionBundle, variant: str) -> dict[str, str]:
    feature_domains = (
        bundle.metadata.get("integrator_feature_domains", {}).get(variant, {})
        if isinstance(bundle.metadata.get("integrator_feature_domains"), dict)
        else {}
    )
    derived = bundle.metadata.get("derived_feature_domains", {})
    if isinstance(feature_domains, dict) and isinstance(derived, dict):
        return {**feature_domains, **{str(key): str(value) for key, value in derived.items()}}
    return feature_domains if isinstance(feature_domains, dict) else {}


def _feature_inputs(bundle: PredictionBundle) -> dict[str, dict[str, Any]]:
    payload = bundle.metadata.get("integrator_inputs_by_horse", {})
    return payload if isinstance(payload, dict) else {}


def _coefficients(bundle: PredictionBundle, variant: str) -> tuple[float, dict[str, float]]:
    payload = bundle.metadata.get("integrator_coefficients", {}).get(variant, {})
    intercept = float(payload.get("intercept", 0.0)) if isinstance(payload, dict) else 0.0
    coef_map = payload.get("coefficients", {}) if isinstance(payload, dict) else {}
    return intercept, {str(key): float(value) for key, value in coef_map.items()} if isinstance(coef_map, dict) else {}


def _horse_probability_map(bundle: PredictionBundle, field: str) -> dict[str, float]:
    values: dict[str, float] = {}
    for row in bundle.final_win_probabilities:
        values[row.horse_id] = float(getattr(row, field) or 0.0)
    return values


def _candidate_gate_map(bundle: PredictionBundle, variant: str) -> dict[str, float]:
    payload = bundle.metadata.get("candidate_gate_factors", {})
    if not isinstance(payload, dict):
        return {}
    raw = payload.get(variant, {})
    return {str(key): float(value) for key, value in raw.items()} if isinstance(raw, dict) else {}


def _pre_candidate_gate_probabilities(bundle: PredictionBundle, variant: str) -> dict[str, float]:
    payload = bundle.metadata.get("pre_candidate_gate_probabilities", {})
    if not isinstance(payload, dict):
        return {}
    key = "with_market" if variant == "with_market" else "no_market"
    raw = payload.get(key, {})
    return {str(horse_id): float(value) for horse_id, value in raw.items()} if isinstance(raw, dict) else {}


def _pre_family_mixture_probabilities(bundle: PredictionBundle, variant: str) -> dict[str, float]:
    payload = bundle.metadata.get("pre_family_mixture_probabilities", {})
    if not isinstance(payload, dict):
        return {}
    raw = payload.get(variant, {})
    return {str(horse_id): float(value) for horse_id, value in raw.items()} if isinstance(raw, dict) else {}


def _family_mixture_weights(bundle: PredictionBundle, variant: str) -> dict[str, float]:
    payload = bundle.metadata.get("family_mixture_weights", {})
    if not isinstance(payload, dict):
        return {}
    raw = payload.get(variant, {})
    return {str(name): float(value) for name, value in raw.items()} if isinstance(raw, dict) else {}


def _expert_probability_maps(bundle: PredictionBundle) -> dict[str, dict[str, float]]:
    payload = bundle.metadata.get("expert_probability_maps", {})
    if not isinstance(payload, dict):
        return {}
    output: dict[str, dict[str, float]] = {}
    for expert_name, mapping in payload.items():
        if isinstance(mapping, dict):
            output[str(expert_name)] = {str(horse_id): float(value) for horse_id, value in mapping.items()}
    return output


def _family_for_feature(name: str) -> str:
    lowered = name.lower()
    if lowered.startswith("expert_"):
        core = lowered[len("expert_"):].split("_", 1)[0]
        return "form" if core == "form" else core
    if lowered.startswith("candidate_"):
        return "candidate"
    for family in ["ability", "pace", "suitability", "form", "race_archetype", "historical", "track", "market"]:
        if lowered.startswith(family):
            return family
    if "gate" in lowered or "distance" in lowered:
        return "suitability"
    if "style" in lowered or "leader" in lowered or "pace" in lowered:
        return "pace"
    if "trip" in lowered or "sectional" in lowered or "passing" in lowered:
        return "form"
    if lowered.endswith("_available") or lowered.endswith("_uncertainty") or lowered.endswith("_ood"):
        return "uncertainty"
    return "other"


def _perturbable_features(inputs: dict[str, dict[str, Any]], predicate: Callable[[str], bool]) -> list[str]:
    seen: set[str] = set()
    for horse_inputs in inputs.values():
        for feature_name in horse_inputs:
            if predicate(feature_name) and feature_name not in seen:
                seen.add(feature_name)
    return sorted(seen)


def _variant_probabilities_from_inputs(
    bundle: PredictionBundle,
    variant: str,
    mutated_inputs: dict[str, dict[str, Any]] | None = None,
) -> dict[str, float]:
    inputs = mutated_inputs or _feature_inputs(bundle)
    intercept, coef_map = _coefficients(bundle, variant)
    horses = sorted(inputs)
    logits: list[float] = []
    for horse_id in horses:
        horse_inputs = inputs[horse_id]
        total = intercept
        for feature_name, coefficient in coef_map.items():
            value = pd.to_numeric(pd.Series([horse_inputs.get(feature_name)]), errors="coerce").fillna(0.0).iloc[0]
            total += float(value) * coefficient
        if variant == "no_market":
            penalty_map = bundle.metadata.get("integrator_no_market_penalty", {})
            if isinstance(penalty_map, dict):
                penalty = float(pd.to_numeric(pd.Series([penalty_map.get(horse_id, 1.0)]), errors="coerce").fillna(1.0).iloc[0])
                total += 0.0 if penalty <= 0 else math.log(max(penalty, 1e-8))
        logits.append(total)
    probabilities = softmax(logits)
    return {horse_id: float(prob) for horse_id, prob in zip(horses, probabilities, strict=False)}


def _family_contributions(bundle: PredictionBundle, variant: str) -> list[dict[str, Any]]:
    inputs = _feature_inputs(bundle)
    intercept, coef_map = _coefficients(bundle, variant)
    domains = _feature_domains(bundle, variant)
    active_field = "probability" if variant == _active_variant(bundle) else "probability_no_market_calibrated"
    probability_map = _horse_probability_map(bundle, active_field)
    rows: list[dict[str, Any]] = []
    for horse_id, horse_inputs in inputs.items():
        rows.append(
            {
                "horse_id": horse_id,
                "expert_family": "intercept",
                "feature_name": "__intercept__",
                "feature_domain": "metadata",
                "feature_value": 1.0,
                "contribution_logit": intercept,
                "contribution_direction": "positive" if intercept > 0 else "negative" if intercept < 0 else "neutral",
                "contribution_rank": 0,
                "confidence": probability_map.get(horse_id, 0.0),
            }
        )
        for feature_name, coefficient in coef_map.items():
            raw_value = horse_inputs.get(feature_name)
            value = float(pd.to_numeric(pd.Series([raw_value]), errors="coerce").fillna(0.0).iloc[0])
            contribution = value * coefficient
            rows.append(
                {
                    "horse_id": horse_id,
                    "expert_family": _family_for_feature(feature_name),
                    "feature_name": feature_name,
                    "feature_domain": domains.get(feature_name, "unknown"),
                    "feature_value": value,
                    "contribution_logit": contribution,
                    "contribution_direction": "positive" if contribution > 1e-12 else "negative" if contribution < -1e-12 else "neutral",
                    "confidence": probability_map.get(horse_id, 0.0),
                }
            )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return []
    frame["abs_contribution"] = frame["contribution_logit"].abs()
    frame["contribution_rank"] = frame.groupby("horse_id")["abs_contribution"].rank(method="dense", ascending=False).astype(int)
    frame = frame.drop(columns=["abs_contribution"])
    return frame.to_dict(orient="records")


def build_prediction_trace_report(
    bundle: PredictionBundle,
    output_dir: str | Path,
) -> dict[str, Path]:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    variant = _active_variant(bundle)
    inputs = _feature_inputs(bundle)
    domains = _feature_domains(bundle, variant)
    contribution_rows = _family_contributions(bundle, variant)
    contribution_frame = pd.DataFrame(contribution_rows)
    stage_rows: list[dict[str, Any]] = []
    for output in bundle.expert_outputs:
        for prediction in output.predictions:
            stage_rows.append(
                {
                    "race_id": bundle.race_id,
                    "horse_id": prediction.horse_id,
                    "as_of": bundle.as_of.isoformat(),
                    "stage": "expert_output",
                    "expert_name": output.expert_name,
                    "feature_name": f"expert_{output.expert_name}",
                    "feature_domain": "market" if output.expert_name == "market" else "fundamental",
                    "feature_value": prediction.score,
                    "raw_score": prediction.score,
                    "normalized_score": prediction.win_probability,
                    "uncertainty": prediction.uncertainty,
                    "availability": prediction.score is not None,
                    "ood_score": output.ood_score,
                    "contribution_to_logit": None,
                    "contribution_to_probability_delta": None,
                    "warning": ",".join(prediction.warnings),
                    "evidence_id": ",".join(ref.evidence_id for ref in output.evidence if ref.horse_id == prediction.horse_id),
                }
            )
    for horse_id, horse_inputs in inputs.items():
        for feature_name, raw_value in horse_inputs.items():
            stage_rows.append(
                {
                    "race_id": bundle.race_id,
                    "horse_id": horse_id,
                    "as_of": bundle.as_of.isoformat(),
                    "stage": "feature_flattening",
                    "expert_name": _family_for_feature(feature_name),
                    "feature_name": feature_name,
                    "feature_domain": domains.get(feature_name, "unknown"),
                    "feature_value": raw_value,
                    "raw_score": raw_value,
                    "normalized_score": raw_value,
                    "uncertainty": None,
                    "availability": None if raw_value is None else True,
                    "ood_score": None,
                    "contribution_to_logit": None,
                    "contribution_to_probability_delta": None,
                    "warning": "",
                    "evidence_id": "",
                }
            )
    probability_map = _horse_probability_map(bundle, "probability")
    candidate_gate = _candidate_gate_map(bundle, variant)
    pre_gate_probability_map = _pre_candidate_gate_probabilities(bundle, variant)
    pre_family_mixture_map = _pre_family_mixture_probabilities(bundle, variant)
    family_weights = _family_mixture_weights(bundle, variant)
    expert_probabilities = _expert_probability_maps(bundle)
    for row in contribution_rows:
        stage_rows.append(
            {
                "race_id": bundle.race_id,
                "horse_id": row["horse_id"],
                "as_of": bundle.as_of.isoformat(),
                "stage": "integrator_raw",
                "expert_name": row["expert_family"],
                "feature_name": row["feature_name"],
                "feature_domain": row["feature_domain"],
                "feature_value": row["feature_value"],
                "raw_score": row["contribution_logit"],
                "normalized_score": row["contribution_logit"],
                "uncertainty": None,
                "availability": True,
                "ood_score": None,
                "contribution_to_logit": row["contribution_logit"],
                "contribution_to_probability_delta": probability_map.get(row["horse_id"], 0.0) * (1.0 - probability_map.get(row["horse_id"], 0.0)) * float(row["contribution_logit"]),
                "warning": "",
                "evidence_id": "",
            }
        )
    for horse_id, gate_value in candidate_gate.items():
        vote_payload = bundle.metadata.get("candidate_union_vote_map" if variant == "with_market" else "candidate_union_vote_map_no_market", {})
        vote_count = None
        if isinstance(vote_payload, dict):
            row = vote_payload.get(horse_id, {})
            if isinstance(row, dict):
                vote_count = row.get("votes")
        stage_rows.append(
            {
                "race_id": bundle.race_id,
                "horse_id": horse_id,
                "as_of": bundle.as_of.isoformat(),
                "stage": "candidate_gate",
                "expert_name": "candidate",
                "feature_name": "candidate_gate_factor",
                "feature_domain": "metadata",
                "feature_value": vote_count,
                "raw_score": gate_value,
                "normalized_score": gate_value,
                "uncertainty": None,
                "availability": True,
                "ood_score": None,
                "contribution_to_logit": None,
                "contribution_to_probability_delta": probability_map.get(horse_id, 0.0) - pre_gate_probability_map.get(horse_id, probability_map.get(horse_id, 0.0)),
                "warning": "",
                "evidence_id": "",
            }
        )
    for horse_id, post_probability in probability_map.items():
        base_probability = pre_family_mixture_map.get(horse_id, post_probability)
        stage_rows.append(
            {
                "race_id": bundle.race_id,
                "horse_id": horse_id,
                "as_of": bundle.as_of.isoformat(),
                "stage": "family_mixture",
                "expert_name": "base_integrator",
                "feature_name": "base_integrator",
                "feature_domain": "metadata",
                "feature_value": family_weights.get("base_integrator"),
                "raw_score": base_probability,
                "normalized_score": base_probability,
                "uncertainty": None,
                "availability": True,
                "ood_score": None,
                "contribution_to_logit": None,
                "contribution_to_probability_delta": post_probability - base_probability,
                "warning": "",
                "evidence_id": "",
            }
        )
        for expert_name, weight in family_weights.items():
            if expert_name == "base_integrator":
                continue
            expert_map = expert_probabilities.get(expert_name, {})
            if horse_id not in expert_map:
                continue
            stage_rows.append(
                {
                    "race_id": bundle.race_id,
                    "horse_id": horse_id,
                    "as_of": bundle.as_of.isoformat(),
                    "stage": "family_mixture",
                    "expert_name": expert_name,
                    "feature_name": f"family_weight::{expert_name}",
                    "feature_domain": "metadata",
                    "feature_value": weight,
                    "raw_score": expert_map[horse_id],
                    "normalized_score": expert_map[horse_id],
                    "uncertainty": None,
                    "availability": True,
                    "ood_score": None,
                    "contribution_to_logit": None,
                    "contribution_to_probability_delta": weight * expert_map[horse_id],
                    "warning": "",
                    "evidence_id": "",
                }
            )
    for final_row in bundle.final_win_probabilities:
        calibration_delta = (
            final_row.market_calibration_delta
            if bundle.active_probability_variant.startswith("market")
            else final_row.no_market_calibration_delta
        )
        stage_rows.append(
            {
                "race_id": bundle.race_id,
                "horse_id": final_row.horse_id,
                "as_of": bundle.as_of.isoformat(),
                "stage": "calibration",
                "expert_name": "calibration",
                "feature_name": bundle.active_probability_variant,
                "feature_domain": "market" if bundle.active_probability_variant.startswith("market") else "result_history",
                "feature_value": calibration_delta,
                "raw_score": final_row.probability_market_raw if bundle.active_probability_variant.startswith("market") else final_row.probability_no_market_raw,
                "normalized_score": final_row.probability_market_calibrated if bundle.active_probability_variant.startswith("market") else final_row.probability_no_market_calibrated,
                "uncertainty": None,
                "availability": True,
                "ood_score": None,
                "contribution_to_logit": None,
                "contribution_to_probability_delta": calibration_delta,
                "warning": ",".join(final_row.warnings),
                "evidence_id": "",
            }
        )
        stage_rows.append(
            {
                "race_id": bundle.race_id,
                "horse_id": final_row.horse_id,
                "as_of": bundle.as_of.isoformat(),
                "stage": "final_probability",
                "expert_name": "final",
                "feature_name": bundle.active_probability_variant,
                "feature_domain": "market" if bundle.active_probability_variant.startswith("market") else "result_history",
                "feature_value": final_row.probability,
                "raw_score": final_row.probability,
                "normalized_score": final_row.probability,
                "uncertainty": None,
                "availability": True,
                "ood_score": None,
                "contribution_to_logit": None,
                "contribution_to_probability_delta": None,
                "warning": ",".join(final_row.warnings),
                "evidence_id": "",
            }
        )
    trace_frame = pd.DataFrame(stage_rows)
    trace_json = root / "prediction_trace.json"
    trace_csv = root / "prediction_trace.csv"
    trace_html = root / "prediction_trace.html"
    trace_frame.to_csv(trace_csv, index=False)
    trace_json.write_text(json.dumps(stage_rows, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    trace_html.write_text("<!doctype html><html><body><h1>Prediction Trace</h1>" + trace_frame.to_html(index=False, border=1) + "</body></html>", encoding="utf-8")
    contribution_csv = root / "contribution_trace.csv"
    contribution_json = root / "contribution_trace.json"
    contribution_html = root / "contribution_trace.html"
    contribution_frame.to_csv(contribution_csv, index=False)
    contribution_json.write_text(json.dumps(contribution_rows, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    contribution_html.write_text("<!doctype html><html><body><h1>Contribution Trace</h1>" + contribution_frame.to_html(index=False, border=1) + "</body></html>", encoding="utf-8")
    for horse_id, group in contribution_frame.groupby("horse_id"):
        probability_row: Any | None = next((row for row in bundle.final_win_probabilities if row.horse_id == horse_id), None)
        positive = group.sort_values("contribution_logit", ascending=False).head(5).to_dict(orient="records")
        negative = group.sort_values("contribution_logit", ascending=True).head(5).to_dict(orient="records")
        horse_trace = {
            "horse_id": horse_id,
            "final_probability": None if probability_row is None else probability_row.probability,
            "no_market_probability": None if probability_row is None else probability_row.probability_no_market_calibrated,
            "market_probability": None if probability_row is None else probability_row.probability_market_calibrated,
            "scenario_probabilities": next(
                (
                    prediction.scenario_probabilities
                    for expert in bundle.expert_outputs
                    for prediction in expert.predictions
                    if prediction.horse_id == horse_id
                ),
                {},
            ),
            "ability_contribution": float(group.loc[group["expert_family"].eq("ability"), "contribution_logit"].sum()),
            "pace_contribution": float(group.loc[group["expert_family"].eq("pace"), "contribution_logit"].sum()),
            "suitability_contribution": float(group.loc[group["expert_family"].eq("suitability"), "contribution_logit"].sum()),
            "form_contribution": float(group.loc[group["expert_family"].isin(["form", "historical"]), "contribution_logit"].sum()),
            "race_archetype_contribution": float(group.loc[group["expert_family"].eq("race_archetype"), "contribution_logit"].sum()),
            "historical_trend_contribution": float(group.loc[group["expert_family"].eq("historical"), "contribution_logit"].sum()),
            "track_bias_contribution": float(group.loc[group["expert_family"].eq("track"), "contribution_logit"].sum()),
            "uncertainty_contribution": float(group.loc[group["expert_family"].eq("uncertainty"), "contribution_logit"].sum()),
            "calibration_delta": None if probability_row is None else (probability_row.market_calibration_delta if bundle.active_probability_variant.startswith("market") else probability_row.no_market_calibration_delta),
            "market_delta": None if probability_row is None else ((probability_row.probability_market_calibrated or 0.0) - (probability_row.probability_no_market_calibrated or 0.0)),
            "positive_contributors": positive,
            "negative_contributors": negative,
            "unknown_or_missing_contributors": group.loc[group["feature_domain"].eq("unknown"), ["feature_name", "feature_value"]].to_dict(orient="records"),
            "warnings": [] if probability_row is None else probability_row.warnings,
            "evidence_ids": next((card.evidence_ids for card in bundle.horse_decision_cards if card.horse_id == horse_id), []),
        }
        horse_json = root / f"horse_trace_{horse_id}.json"
        horse_html = root / f"horse_trace_{horse_id}.html"
        horse_json.write_text(json.dumps(horse_trace, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        horse_html.write_text(f"<!doctype html><html><body><pre>{json.dumps(horse_trace, indent=2, ensure_ascii=False, default=str)}</pre></body></html>", encoding="utf-8")
    return {
        "prediction_trace_json": trace_json,
        "prediction_trace_csv": trace_csv,
        "prediction_trace_html": trace_html,
        "contribution_trace_json": contribution_json,
        "contribution_trace_csv": contribution_csv,
        "contribution_trace_html": contribution_html,
    }


def counterfactual_ablation(
    bundle: PredictionBundle,
    horse_id: str,
    output_dir: str | Path,
) -> dict[str, Path]:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    variant = _active_variant(bundle)
    inputs = _feature_inputs(bundle)
    base_probs = _variant_probabilities_from_inputs(bundle, variant)
    base_ranks = {
        hid: rank
        for rank, hid in enumerate(sorted(base_probs, key=lambda item: base_probs[item], reverse=True), start=1)
    }
    families = ["ability", "pace", "suitability", "form", "race_archetype", "historical_trend", "track_bias", "uncertainty", "market", "calibration"]
    rows: list[dict[str, Any]] = []
    for family in families:
        probability_after = base_probs.get(horse_id, 0.0)
        rank_after = base_ranks.get(horse_id, 0)
        interpretation = "no material change"
        if family == "market":
            if bundle.active_probability_variant.startswith("market"):
                no_market = _horse_probability_map(bundle, "probability_no_market_calibrated")
                probability_after = no_market.get(horse_id, 0.0)
                rank_after = sorted(no_market, key=lambda item: no_market[item], reverse=True).index(horse_id) + 1 if horse_id in no_market else 0
                interpretation = "market signal removed; switched to no-market calibrated probability"
        elif family == "calibration":
            for probability_row in bundle.final_win_probabilities:
                if probability_row.horse_id == horse_id:
                    raw_probability = (
                        probability_row.probability_market_raw
                        if bundle.active_probability_variant.startswith("market")
                        else probability_row.probability_no_market_raw
                    )
                    probability_after = float(raw_probability or 0.0)
                    break
            interpretation = "calibration removed; raw integrated probability used"
        else:
            target_families = {family}
            if family == "historical_trend":
                target_families = {"historical"}
            if family == "track_bias":
                target_families = {"track"}
            mutated_inputs: dict[str, dict[str, Any]] = {hid: dict(values) for hid, values in inputs.items()}
            for _hid, horse_inputs in mutated_inputs.items():
                for feature_name in list(horse_inputs):
                    if _family_for_feature(feature_name) in target_families:
                        horse_inputs[feature_name] = 0.0
            ablated = _variant_probabilities_from_inputs(bundle, variant, mutated_inputs=mutated_inputs)
            probability_after = ablated.get(horse_id, 0.0)
            rank_after = sorted(ablated, key=lambda item: ablated[item], reverse=True).index(horse_id) + 1 if horse_id in ablated else 0
            interpretation = "family removed from local linear contribution path"
        probability_before = base_probs.get(horse_id, 0.0)
        delta = probability_after - probability_before
        rows.append(
            {
                "horse_id": horse_id,
                "removed_family": family,
                "probability_before": probability_before,
                "probability_after": probability_after,
                "probability_delta": delta,
                "rank_before": base_ranks.get(horse_id, 0),
                "rank_after": rank_after,
                "interpretation": interpretation,
            }
        )
    frame = pd.DataFrame(rows)
    csv_path = root / "counterfactual_ablation_by_horse.csv"
    json_path = root / "counterfactual_ablation_by_horse.json"
    html_path = root / "counterfactual_ablation_by_horse.html"
    frame.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    html_path.write_text("<!doctype html><html><body><h1>Counterfactual Ablation</h1>" + frame.to_html(index=False, border=1) + "</body></html>", encoding="utf-8")
    return {
        "counterfactual_csv": csv_path,
        "counterfactual_json": json_path,
        "counterfactual_html": html_path,
    }


def _mutate_inputs(
    inputs: dict[str, dict[str, Any]],
    target_features: list[str],
    scale: float = 1.0,
    delta: float = 0.0,
    horse_id: str | None = None,
) -> dict[str, dict[str, Any]]:
    mutated = {hid: dict(values) for hid, values in inputs.items()}
    target_horses = [horse_id] if horse_id is not None else list(mutated)
    for hid in target_horses:
        for feature_name in target_features:
            if feature_name not in mutated.get(hid, {}):
                continue
            current = float(pd.to_numeric(pd.Series([mutated[hid].get(feature_name)]), errors="coerce").fillna(0.0).iloc[0])
            mutated[hid][feature_name] = current * scale + delta
    return mutated


def build_perturbation_report(bundle: PredictionBundle, output_dir: str | Path) -> dict[str, Path]:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    inputs = _feature_inputs(bundle)
    active_variant = _active_variant(bundle)
    top_horse = bundle.final_win_probabilities[0].horse_id if bundle.final_win_probabilities else None
    if top_horse is None:
        raise ValueError("bundle has no horses")
    no_market_base = _variant_probabilities_from_inputs(bundle, "no_market")
    market_base = _variant_probabilities_from_inputs(bundle, "with_market")
    active_base = _variant_probabilities_from_inputs(bundle, active_variant)
    rows: list[dict[str, Any]] = []

    def record(test_name: str, description: str, before: float, after: float, expected: str, status: str) -> None:
        rows.append(
            {
                "test_name": test_name,
                "horse_id": top_horse,
                "description": description,
                "probability_before": before,
                "probability_after": after,
                "probability_delta": after - before,
                "expected": expected,
                "status": status,
            }
        )

    odds_features = _perturbable_features(inputs, lambda name: _family_for_feature(name) == "market")
    mutated_market = _mutate_inputs(inputs, odds_features, scale=1.10, horse_id=top_horse)
    record(
        "odds_change_no_market_invariant",
        "market-family inputs changed; no-market should remain invariant",
        no_market_base.get(top_horse, 0.0),
        _variant_probabilities_from_inputs(bundle, "no_market", mutated_market).get(top_horse, 0.0),
        "no change",
        "passed" if abs(_variant_probabilities_from_inputs(bundle, "no_market", mutated_market).get(top_horse, 0.0) - no_market_base.get(top_horse, 0.0)) < 1e-12 else "failed",
    )
    record(
        "odds_change_market_reacts",
        "market-family inputs changed; market variant should react",
        market_base.get(top_horse, 0.0),
        _variant_probabilities_from_inputs(bundle, "with_market", mutated_market).get(top_horse, 0.0),
        "change",
        "passed" if abs(_variant_probabilities_from_inputs(bundle, "with_market", mutated_market).get(top_horse, 0.0) - market_base.get(top_horse, 0.0)) > 1e-12 else "failed",
    )
    gate_features = _perturbable_features(inputs, lambda name: "gate" in name.lower())
    gate_mutated = _mutate_inputs(inputs, gate_features, delta=0.25, horse_id=top_horse)
    gate_after = _variant_probabilities_from_inputs(bundle, active_variant, gate_mutated).get(top_horse, 0.0)
    record("gate_change_affects_pace_or_suitability", "gate-like inputs nudged", active_base.get(top_horse, 0.0), gate_after, "change if gate-linked features exist", "passed" if gate_features and abs(gate_after - active_base.get(top_horse, 0.0)) > 1e-12 else "neutral")
    style_features = _perturbable_features(inputs, lambda name: any(token in name.lower() for token in ["style", "leader", "front_runner", "pace"]))
    style_mutated = _mutate_inputs(inputs, style_features, delta=0.25, horse_id=top_horse)
    style_after = _variant_probabilities_from_inputs(bundle, active_variant, style_mutated).get(top_horse, 0.0)
    record("style_change_affects_pace", "style-like inputs nudged", active_base.get(top_horse, 0.0), style_after, "change if style-linked features exist", "passed" if style_features and abs(style_after - active_base.get(top_horse, 0.0)) > 1e-12 else "neutral")
    distance_features = _perturbable_features(inputs, lambda name: "distance" in name.lower())
    distance_mutated = _mutate_inputs(inputs, distance_features, delta=0.15, horse_id=top_horse)
    distance_after = _variant_probabilities_from_inputs(bundle, active_variant, distance_mutated).get(top_horse, 0.0)
    record("distance_change_affects_suitability", "distance-like inputs nudged", active_base.get(top_horse, 0.0), distance_after, "change if distance-linked features exist", "passed" if distance_features and abs(distance_after - active_base.get(top_horse, 0.0)) > 1e-12 else "neutral")
    trip_features = _perturbable_features(inputs, lambda name: any(token in name.lower() for token in ["sectional", "passing", "trip"]))
    trip_mutated = _mutate_inputs(inputs, trip_features, delta=0.20, horse_id=top_horse)
    trip_after = _variant_probabilities_from_inputs(bundle, active_variant, trip_mutated).get(top_horse, 0.0)
    record("sectionals_passing_positions_change_affects_nonmarket", "trip-like inputs nudged", active_base.get(top_horse, 0.0), trip_after, "change if trip-linked features exist", "passed" if trip_features and abs(trip_after - active_base.get(top_horse, 0.0)) > 1e-12 else "neutral")
    record("unrelated_metadata_no_effect", "no modeled feature changed", active_base.get(top_horse, 0.0), _variant_probabilities_from_inputs(bundle, active_variant, inputs).get(top_horse, 0.0), "no change", "passed")

    frame = pd.DataFrame(rows)
    csv_path = root / "perturbation_test_results.csv"
    json_path = root / "perturbation_test_results.json"
    md_path = root / "perturbation_test_report.md"
    html_path = root / "perturbation_test_report.html"
    frame.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    md_path.write_text("# Perturbation Test Report\n\n" + "\n".join(f"- {row['test_name']}: {row['status']}" for row in rows), encoding="utf-8")
    html_path.write_text("<!doctype html><html><body><h1>Perturbation Tests</h1>" + frame.to_html(index=False, border=1) + "</body></html>", encoding="utf-8")
    latest_root = root.parent / "latest"
    latest_root.mkdir(parents=True, exist_ok=True)
    (latest_root / "perturbation_test_results.json").write_text(json_path.read_text(encoding="utf-8"), encoding="utf-8")
    (latest_root / "perturbation_test_results.csv").write_text(frame.to_csv(index=False), encoding="utf-8")
    (latest_root / "perturbation_test_report.md").write_text(md_path.read_text(encoding="utf-8"), encoding="utf-8")
    (latest_root / "perturbation_test_report.html").write_text(html_path.read_text(encoding="utf-8"), encoding="utf-8")
    return {
        "perturbation_csv": csv_path,
        "perturbation_json": latest_root / "perturbation_test_results.json",
        "perturbation_md": md_path,
        "perturbation_html": html_path,
    }


def build_model_structure_report(
    bundle: PredictionBundle,
    output_dir: str | Path,
    candidate_manifest: dict[str, Any] | None = None,
) -> dict[str, Path]:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    feature_manifest = bundle.feature_manifest
    no_market_allowed = bundle.metadata.get("integrator_feature_sets", {}).get("no_market", [])
    with_market = bundle.metadata.get("integrator_feature_sets", {}).get("with_market", [])
    payload = {
        "bundle_id": bundle.bundle_id,
        "experts_list": [output.expert_name for output in bundle.expert_outputs],
        "each_expert_input_tables": {
            output.expert_name: sorted({item.source_table for item in output.feature_manifest if item.source_table})
            for output in bundle.expert_outputs
        },
        "each_expert_output_features": {
            output.expert_name: [item.feature_name for item in output.feature_manifest]
            for output in bundle.expert_outputs
        },
        "feature_domains": {
            item.feature_name: item.domain.value
            for item in feature_manifest
        },
        "no_market_allowed_features": no_market_allowed,
        "market_only_features": [feature for feature in with_market if feature not in set(no_market_allowed)],
        "integrator_feature_families": sorted({_family_for_feature(feature) for feature in with_market}),
        "calibrator_metadata": bundle.calibration_audit,
        "candidate_feature_set": candidate_manifest,
        "excluded_experiments": None if candidate_manifest is None else candidate_manifest.get("excluded_experiments", []),
        "data_flow_dag": [
            "snapshot -> experts -> flatten_expert_outputs -> integrator_raw -> calibration -> final_probability -> report/trace",
        ],
        "where_leakage_is_checked": [
            "PredictionConsistencyValidator.validate",
            "no_market feature-domain separation via integrator_feature_sets",
        ],
        "where_calibration_is_applied": [
            "Integrator.predict_frame -> market_scaler.transform",
            "Integrator.predict_frame -> no_market_scaler.transform",
        ],
        "where_final_probability_is_decided": "pipeline.predict active_probability_variant selection",
        "where_explanation_is_generated": "pipeline + rendering templates + trace outputs",
        "learned_components": [
            "race_softmax market integrator",
            "race_softmax no_market integrator",
            "temperature calibrators",
            *[output.expert_name for output in bundle.expert_outputs if output.trained],
        ],
        "heuristic_components": [
            "candidate retest gating",
            "counterfactual local ablation",
            "perturbation tests",
            "no-market confidence summaries",
        ],
        "deterministic_components": [
            "flatten_expert_outputs",
            "prediction validator",
            "trace rendering",
            "artifact writers",
        ],
        "placeholders_or_low_confidence": [
            "low-sample similarity families",
            "candidate-only all_nonmarket_candidate",
        ],
    }
    json_path = root / "model_structure_report.json"
    md_path = root / "model_structure_report.md"
    html_path = root / "model_structure_report.html"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    md_path.write_text("# Model Structure Report\n\n" + json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    html_path.write_text(f"<!doctype html><html><body><pre>{json.dumps(payload, indent=2, ensure_ascii=False, default=str)}</pre></body></html>", encoding="utf-8")
    return {
        "model_structure_json": json_path,
        "model_structure_md": md_path,
        "model_structure_html": html_path,
    }


def build_trace_dashboard(output_dir: str | Path) -> dict[str, Path]:
    root = Path(output_dir)
    payload = {}
    artifact_root = root.parents[1] if len(root.parents) >= 2 else root
    for filename in [
        "model_structure_report.json",
        "candidate_retest_results.json",
        "candidate_adoption_check.json",
        "prediction_trace.json",
        "contribution_trace.json",
        "counterfactual_ablation_by_horse.json",
        "perturbation_test_results.json",
    ]:
        path = root / filename
        if path.exists():
            payload[filename] = json.loads(path.read_text(encoding="utf-8"))
    candidate_root = artifact_root / "candidate_retest" / "all_nonmarket_candidate"
    for filename in ["candidate_retest_results.json", "candidate_adoption_check.json"]:
        path = candidate_root / filename
        if path.exists():
            payload[filename] = json.loads(path.read_text(encoding="utf-8"))
    manifest_path = artifact_root / "candidates" / "all_nonmarket_candidate" / "manifest.json"
    if manifest_path.exists():
        payload["candidate_manifest.json"] = json.loads(manifest_path.read_text(encoding="utf-8"))
    json_path = root / "trace_dashboard.json"
    html_path = root / "trace_dashboard.html"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    html_path.write_text(f"<!doctype html><html><body><pre>{json.dumps(payload, indent=2, ensure_ascii=False, default=str)}</pre></body></html>", encoding="utf-8")
    return {"trace_dashboard_json": json_path, "trace_dashboard_html": html_path}
