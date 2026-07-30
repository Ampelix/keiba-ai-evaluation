from __future__ import annotations

import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from keiba_intuition.db.repository import IntuitionRepository
from keiba_intuition.llm.local_client import LocalLLMClient
from keiba_intuition.llm.prompts import (
    corpus_reasoning_prompt,
    horse_digest_prompt,
    race_digest_prompt,
)


def build_race_digest(
    intuition_repo: IntuitionRepository,
    llm_client: LocalLLMClient,
    *,
    race_id: str,
    artifact_root: str | Path,
    job_id: str | None,
) -> tuple[dict[str, Any], Path]:
    observations = intuition_repo.observations_frame()
    race_observations = observations[observations["race_id"].astype(str).eq(str(race_id))].copy() if not observations.empty and "race_id" in observations.columns else pd.DataFrame()
    cases = intuition_repo.load_cases_frame()
    race_cases = cases[cases["race_id"].astype(str).eq(str(race_id))].copy() if not cases.empty and "race_id" in cases.columns else pd.DataFrame()
    reasoning_rows = [_merge_reasoning_row(dict(row)) for row in intuition_repo.reasoning_rows_for_race(race_id)]
    preference_rows = [dict(row) for row in intuition_repo.fetch_preference_pairs(race_id)]
    postmortem_rows = [dict(row) for row in intuition_repo.fetch_postmortems(race_id)]

    observation_types = (
        Counter(race_observations["observation_type"].astype(str).tolist()) if not race_observations.empty else Counter()
    )
    horse_cards = []
    for item in sorted(
        reasoning_rows,
        key=lambda row: (
            -float(row.get("adjusted_hidden_upside_score", row.get("hidden_upside_score", 0.0)) or 0.0),
            -float(row.get("adjusted_danger_favorite_score", row.get("danger_favorite_score", 0.0)) or 0.0),
        ),
    )[:10]:
        horse_id = str(item.get("target_horse_id", ""))
        horse_notes = race_observations[race_observations["horse_id"].astype(str).eq(horse_id)] if not race_observations.empty and "horse_id" in race_observations.columns else pd.DataFrame()
        horse_cards.append(
            {
                "horse_id": horse_id,
                "public_rank": item.get("public_rank"),
                "baseline_rank": item.get("baseline_rank"),
                "adjusted_hidden_upside_score": _round_float(item.get("adjusted_hidden_upside_score", item.get("hidden_upside_score", 0.0))),
                "adjusted_danger_favorite_score": _round_float(item.get("adjusted_danger_favorite_score", item.get("danger_favorite_score", 0.0))),
                "adjusted_fit_this_race_score": _round_float(item.get("adjusted_fit_this_race_score", item.get("fit_this_race_score", 0.0))),
                "adjusted_confidence": _round_float(item.get("adjusted_confidence", 0.0)),
                "disagreement_summary": str(item.get("disagreement_summary", "")),
                "feedback_adjustment_summary": str(item.get("feedback_adjustment_summary", "")),
                "latest_notes": horse_notes["observation_text"].astype(str).head(3).tolist() if not horse_notes.empty else [],
            }
        )

    top_upside_candidates: list[dict[str, Any]] = sorted(
        horse_cards,
        key=lambda item: -float(item.get("adjusted_hidden_upside_score", 0.0) or 0.0),
    )[:5]
    top_danger_candidates: list[dict[str, Any]] = sorted(
        horse_cards,
        key=lambda item: -float(item.get("adjusted_danger_favorite_score", 0.0) or 0.0),
    )[:5]
    human_review_flags: list[dict[str, Any]] = [card for card in horse_cards if card.get("disagreement_summary")][:5]
    context = {
        "race_id": race_id,
        "horse_count": int(race_cases["horse_id"].nunique()) if not race_cases.empty and "horse_id" in race_cases.columns else 0,
        "observation_count": int(len(race_observations)),
        "observation_type_counts": dict(observation_types.most_common()),
        "preference_pair_count": len(preference_rows),
        "postmortem_count": len(postmortem_rows),
        "top_upside_candidates": top_upside_candidates,
        "top_danger_candidates": top_danger_candidates,
        "human_review_flags": human_review_flags,
    }
    llm_digest = _run_digest_with_fallback(
        llm_client,
        prompt=race_digest_prompt(json.dumps(context, ensure_ascii=False)),
        job_id=job_id,
        default_payload={
            "digest_summary": f"{race_id} は観察 {len(race_observations)} 件、再確認点あり。",
            "signals": _default_signal_lines(top_upside_candidates, "latest_notes"),
            "risks": _default_risk_lines(top_danger_candidates),
            "review_points": _default_review_lines(human_review_flags),
            "confidence": 0.35,
        },
        required_list_keys=["signals", "risks", "review_points"],
    )
    digest = {
        "scope_type": "race",
        "scope_id": race_id,
        "created_at": datetime.now(UTC).isoformat(),
        "stats": {
            "horse_count": context["horse_count"],
            "observation_count": context["observation_count"],
            "preference_pair_count": context["preference_pair_count"],
            "postmortem_count": context["postmortem_count"],
            "observation_type_counts": context["observation_type_counts"],
        },
        "top_upside_candidates": context["top_upside_candidates"],
        "top_danger_candidates": context["top_danger_candidates"],
        "human_review_flags": context["human_review_flags"],
        "llm_digest": llm_digest,
    }
    intuition_repo.save_race_digest(race_id=race_id, digest=digest)
    output_path = _write_race_digest_markdown(digest, artifact_root=artifact_root)
    return digest, output_path


def build_horse_digest(
    intuition_repo: IntuitionRepository,
    llm_client: LocalLLMClient,
    *,
    horse_id: str,
    artifact_root: str | Path,
    job_id: str | None,
) -> tuple[dict[str, Any], Path]:
    observations = intuition_repo.observations_frame()
    horse_observations = observations[observations["horse_id"].astype(str).eq(str(horse_id))].copy() if not observations.empty and "horse_id" in observations.columns else pd.DataFrame()
    cases = intuition_repo.load_cases_frame()
    horse_cases = cases[cases["horse_id"].astype(str).eq(str(horse_id))].copy() if not cases.empty and "horse_id" in cases.columns else pd.DataFrame()
    reasoning_rows = [_merge_reasoning_row(dict(row)) for row in intuition_repo.reasoning_rows_for_horse(horse_id)]
    observation_types = (
        Counter(horse_observations["observation_type"].astype(str).tolist()) if not horse_observations.empty else Counter()
    )

    recent_cases: list[dict[str, Any]] = []
    if not horse_cases.empty:
        sorted_cases = horse_cases.sort_values("race_date", ascending=False)
        for item in sorted_cases.head(10).to_dict(orient="records"):
            recent_cases.append(
                {
                    "race_id": str(item.get("race_id")),
                    "race_date": str(item.get("race_date")),
                    "result_finish_position": item.get("result_finish_position"),
                    "result_popularity": item.get("result_popularity"),
                    "situation_text": str(item.get("situation_text", ""))[:120],
                }
            )

    reasoning_cards = []
    for item in reasoning_rows[:10]:
        reasoning_cards.append(
            {
                "race_id": str(item.get("target_race_id", "")),
                "adjusted_hidden_upside_score": _round_float(item.get("adjusted_hidden_upside_score", item.get("hidden_upside_score", 0.0))),
                "adjusted_danger_favorite_score": _round_float(item.get("adjusted_danger_favorite_score", item.get("danger_favorite_score", 0.0))),
                "adjusted_fit_this_race_score": _round_float(item.get("adjusted_fit_this_race_score", item.get("fit_this_race_score", 0.0))),
                "adjusted_confidence": _round_float(item.get("adjusted_confidence", 0.0)),
                "disagreement_summary": str(item.get("disagreement_summary", "")),
            }
        )

    latest_notes: list[str] = horse_observations["observation_text"].astype(str).head(5).tolist() if not horse_observations.empty else []
    context = {
        "horse_id": horse_id,
        "linked_race_count": int(horse_cases["race_id"].nunique()) if not horse_cases.empty and "race_id" in horse_cases.columns else 0,
        "observation_count": int(len(horse_observations)),
        "observation_type_counts": dict(observation_types.most_common()),
        "latest_notes": latest_notes,
        "recent_cases": recent_cases,
        "recent_reasoning": reasoning_cards,
    }
    llm_digest = _run_digest_with_fallback(
        llm_client,
        prompt=horse_digest_prompt(json.dumps(context, ensure_ascii=False)),
        job_id=job_id,
        default_payload={
            "digest_summary": f"{horse_id} は観察 {len(horse_observations)} 件の継続プロファイル。",
            "strengths": _default_signal_lines(reasoning_cards, "race_id"),
            "risks": _default_risk_lines(reasoning_cards),
            "watch_points": latest_notes[:3] or ["追加観察待ち"],
            "confidence": 0.35,
        },
        required_list_keys=["strengths", "risks", "watch_points"],
    )
    digest = {
        "scope_type": "horse",
        "scope_id": horse_id,
        "created_at": datetime.now(UTC).isoformat(),
        "stats": {
            "linked_race_count": context["linked_race_count"],
            "observation_count": context["observation_count"],
            "observation_type_counts": context["observation_type_counts"],
        },
        "recent_cases": recent_cases,
        "recent_reasoning": reasoning_cards,
        "latest_notes": context["latest_notes"],
        "llm_digest": llm_digest,
    }
    intuition_repo.save_horse_digest(horse_id=horse_id, digest=digest)
    output_path = _write_horse_digest_markdown(digest, artifact_root=artifact_root)
    return digest, output_path


def build_corpus_reasoning(
    intuition_repo: IntuitionRepository,
    llm_client: LocalLLMClient,
    *,
    scope_id: str,
    artifact_root: str | Path,
    job_id: str | None,
) -> tuple[dict[str, Any], Path]:
    observations = intuition_repo.observations_frame()
    observation_types = Counter(observations["observation_type"].astype(str).tolist()) if not observations.empty else Counter()
    race_digests = intuition_repo.list_race_digests()[:25]
    horse_digests = intuition_repo.list_horse_digests()[:25]

    recent_race_digests: list[dict[str, Any]] = [
        {
            "race_id": str(item.get("scope_id", "")),
            "digest_summary": str(_safe_dict(item.get("llm_digest")).get("digest_summary", "")),
            "signals": _safe_list(_safe_dict(item.get("llm_digest")).get("signals"))[:3],
            "risks": _safe_list(_safe_dict(item.get("llm_digest")).get("risks"))[:3],
        }
        for item in race_digests[:10]
    ]
    recent_horse_digests: list[dict[str, Any]] = [
        {
            "horse_id": str(item.get("scope_id", "")),
            "digest_summary": str(_safe_dict(item.get("llm_digest")).get("digest_summary", "")),
            "strengths": _safe_list(_safe_dict(item.get("llm_digest")).get("strengths"))[:3],
            "risks": _safe_list(_safe_dict(item.get("llm_digest")).get("risks"))[:3],
        }
        for item in horse_digests[:10]
    ]
    context = {
        "scope_id": scope_id,
        "document_count": len(intuition_repo.documents_frame()),
        "observation_count": len(observations),
        "case_count": len(intuition_repo.load_cases_frame()),
        "race_digest_count": len(race_digests),
        "horse_digest_count": len(horse_digests),
        "observation_type_counts": dict(observation_types.most_common(10)),
        "recent_race_digests": recent_race_digests,
        "recent_horse_digests": recent_horse_digests,
    }
    watchlist = [str(item.get("race_id", "")) for item in recent_race_digests[:3] if str(item.get("race_id", "")).strip()]
    llm_reasoning = _run_digest_with_fallback(
        llm_client,
        prompt=corpus_reasoning_prompt(json.dumps(context, ensure_ascii=False)),
        job_id=job_id,
        default_payload={
            "theses": ["条件替わり観察を優先"],
            "emerging_patterns": [f"{name} が {count} 件" for name, count in observation_types.most_common(3)] or ["観察蓄積待ち"],
            "watchlist": watchlist or ["追加レース待ち"],
            "review_points": ["人気と外部観察の乖離を確認"],
            "confidence": 0.3,
        },
        required_list_keys=["theses", "emerging_patterns", "watchlist", "review_points"],
    )
    reasoning = {
        "scope_type": "corpus",
        "scope_id": scope_id,
        "created_at": datetime.now(UTC).isoformat(),
        "stats": {
            "document_count": context["document_count"],
            "observation_count": context["observation_count"],
            "case_count": context["case_count"],
            "race_digest_count": context["race_digest_count"],
            "horse_digest_count": context["horse_digest_count"],
            "observation_type_counts": context["observation_type_counts"],
        },
        "recent_race_digests": context["recent_race_digests"],
        "recent_horse_digests": context["recent_horse_digests"],
        "llm_reasoning": llm_reasoning,
    }
    intuition_repo.save_corpus_reasoning(scope_type="corpus", scope_id=scope_id, reasoning=reasoning)
    output_path = _write_corpus_reasoning_markdown(reasoning, artifact_root=artifact_root)
    return reasoning, output_path


def _merge_reasoning_row(row: dict[str, Any]) -> dict[str, Any]:
    merged = dict(row)
    for key in ["similar_cases_json", "reasoning_json", "scores_json"]:
        payload = _safe_json_loads(row.get(key))
        if isinstance(payload, dict):
            merged.update(payload)
    return merged


def _run_digest_with_fallback(
    client: LocalLLMClient,
    *,
    prompt: str,
    job_id: str | None,
    default_payload: dict[str, Any],
    required_list_keys: list[str],
) -> dict[str, Any]:
    try:
        parsed = client.run_json(prompt=prompt, job_id=job_id)
    except Exception:
        return default_payload
    if not isinstance(parsed, dict):
        return default_payload
    normalized = dict(default_payload)
    for key, value in parsed.items():
        normalized[key] = value
    normalized["confidence"] = _round_float(normalized.get("confidence", default_payload.get("confidence", 0.3)))
    for key in required_list_keys:
        normalized[key] = _safe_list(normalized.get(key))[:5] or _safe_list(default_payload.get(key))[:5]
    if "digest_summary" in default_payload:
        normalized["digest_summary"] = str(normalized.get("digest_summary", default_payload.get("digest_summary", "")))[:120]
    return normalized


def _default_signal_lines(items: list[dict[str, Any]], notes_key: str) -> list[str]:
    lines: list[str] = []
    for item in items[:3]:
        label = str(item.get("horse_id") or item.get("race_id") or "")
        notes = item.get(notes_key)
        if isinstance(notes, list) and notes:
            lines.append(f"{label}:{str(notes[0])[:16]}")
        elif notes:
            lines.append(f"{label}:{str(notes)[:16]}")
    return lines or ["観察蓄積待ち"]


def _default_risk_lines(items: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    for item in items[:3]:
        label = str(item.get("horse_id") or item.get("race_id") or "")
        danger = float(item.get("adjusted_danger_favorite_score", 0.0) or 0.0)
        if label:
            lines.append(f"{label}:危険度{danger:.2f}")
    return lines or ["顕著な危険シグナルなし"]


def _default_review_lines(items: list[dict[str, Any]]) -> list[str]:
    lines = [str(item.get("disagreement_summary", ""))[:20] for item in items if str(item.get("disagreement_summary", "")).strip()]
    return lines[:3] or ["人間確認ポイントは少ない"]


def _safe_json_loads(value: object) -> dict[str, Any] | list[Any] | None:
    if isinstance(value, (dict, list)):
        return value
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return None
    if isinstance(parsed, (dict, list)):
        return parsed
    return None


def _safe_dict(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _safe_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value if str(item).strip()]


def _round_float(value: object) -> float:
    try:
        return round(float(str(value or 0.0)), 4)
    except (TypeError, ValueError):
        return 0.0


def _write_race_digest_markdown(digest: dict[str, Any], *, artifact_root: str | Path) -> Path:
    root = Path(artifact_root)
    root.mkdir(parents=True, exist_ok=True)
    race_id = str(digest["scope_id"])
    payload = _safe_dict(digest.get("llm_digest"))
    lines = [
        f"# Race Digest {race_id}",
        "",
        f"- digest_summary: {payload.get('digest_summary', '')}",
        f"- confidence: {payload.get('confidence', 0.0)}",
        "- signals:",
    ]
    lines.extend([f"  - {item}" for item in _safe_list(payload.get("signals"))] or ["  - none"])
    lines.append("- risks:")
    lines.extend([f"  - {item}" for item in _safe_list(payload.get("risks"))] or ["  - none"])
    lines.append("- review_points:")
    lines.extend([f"  - {item}" for item in _safe_list(payload.get("review_points"))] or ["  - none"])
    lines.append("- top_upside_candidates:")
    for item in digest.get("top_upside_candidates", [])[:5]:
        if isinstance(item, dict):
            lines.append(
                f"  - {item.get('horse_id')} upside={item.get('adjusted_hidden_upside_score')} fit={item.get('adjusted_fit_this_race_score')}"
            )
    lines.append("- top_danger_candidates:")
    for item in digest.get("top_danger_candidates", [])[:5]:
        if isinstance(item, dict):
            lines.append(
                f"  - {item.get('horse_id')} danger={item.get('adjusted_danger_favorite_score')} public_rank={item.get('public_rank')}"
            )
    output_path = root / f"race_digest_{race_id}.md"
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def _write_horse_digest_markdown(digest: dict[str, Any], *, artifact_root: str | Path) -> Path:
    root = Path(artifact_root)
    root.mkdir(parents=True, exist_ok=True)
    horse_id = str(digest["scope_id"])
    payload = _safe_dict(digest.get("llm_digest"))
    lines = [
        f"# Horse Digest {horse_id}",
        "",
        f"- digest_summary: {payload.get('digest_summary', '')}",
        f"- confidence: {payload.get('confidence', 0.0)}",
        "- strengths:",
    ]
    lines.extend([f"  - {item}" for item in _safe_list(payload.get("strengths"))] or ["  - none"])
    lines.append("- risks:")
    lines.extend([f"  - {item}" for item in _safe_list(payload.get("risks"))] or ["  - none"])
    lines.append("- watch_points:")
    lines.extend([f"  - {item}" for item in _safe_list(payload.get("watch_points"))] or ["  - none"])
    lines.append("- latest_notes:")
    lines.extend([f"  - {item}" for item in _safe_list(digest.get("latest_notes"))[:5]] or ["  - none"])
    output_path = root / f"horse_digest_{horse_id}.md"
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def _write_corpus_reasoning_markdown(reasoning: dict[str, Any], *, artifact_root: str | Path) -> Path:
    root = Path(artifact_root)
    root.mkdir(parents=True, exist_ok=True)
    payload = _safe_dict(reasoning.get("llm_reasoning"))
    lines = [
        f"# Corpus Reasoning {reasoning['scope_id']}",
        "",
        f"- confidence: {payload.get('confidence', 0.0)}",
        "- theses:",
    ]
    lines.extend([f"  - {item}" for item in _safe_list(payload.get("theses"))] or ["  - none"])
    lines.append("- emerging_patterns:")
    lines.extend([f"  - {item}" for item in _safe_list(payload.get("emerging_patterns"))] or ["  - none"])
    lines.append("- watchlist:")
    lines.extend([f"  - {item}" for item in _safe_list(payload.get("watchlist"))] or ["  - none"])
    lines.append("- review_points:")
    lines.extend([f"  - {item}" for item in _safe_list(payload.get("review_points"))] or ["  - none"])
    output_path = root / f"corpus_reasoning_{reasoning['scope_id']}.md"
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path
