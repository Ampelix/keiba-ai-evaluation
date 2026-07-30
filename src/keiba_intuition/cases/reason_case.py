from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pandas as pd

from keiba_ai.intuition.reasoner import (
    build_case_reasoning_for_race,
    retrieve_similar_cases_for_target,
)
from keiba_intuition.db.repository import IntuitionRepository


def reason_and_store_case(
    intuition_repo: IntuitionRepository,
    *,
    race_id: str,
    horse_id: str,
    top_k: int,
) -> dict[str, Any]:
    cases = intuition_repo.load_cases_frame()
    if cases.empty or "race_id" not in cases.columns or "horse_id" not in cases.columns:
        raise ValueError("no situation cases available")
    scores = _build_adjusted_scores(intuition_repo, cases=cases, race_id=race_id, top_k=top_k)
    if scores.empty:
        raise ValueError(f"no reasoning rows for race_id={race_id}")
    row = scores[scores["horse_id"].astype(str).eq(str(horse_id))]
    if row.empty:
        raise KeyError(f"target horse not found in reasoning rows: {race_id}/{horse_id}")
    similar = retrieve_similar_cases_for_target(cases, race_id=race_id, horse_id=horse_id, top_k=top_k)
    selected = row.iloc[0].to_dict()
    reasoning = {
        "disagreement_summary": selected.get("disagreement_summary"),
        "disagreement_flag": bool(selected.get("disagreement_flag", False)),
        "feedback_adjustment_summary": selected.get("feedback_adjustment_summary"),
    }
    intuition_repo.save_case_reasoning(
        target_race_id=race_id,
        target_horse_id=horse_id,
        similar_cases=similar.to_dict(orient="records"),
        reasoning=reasoning,
        scores=selected,
    )
    return selected


def generate_race_report(
    intuition_repo: IntuitionRepository,
    *,
    race_id: str,
    artifact_root: str | Path,
    top_k: int,
) -> tuple[Path, Path, Path]:
    root = Path(artifact_root)
    root.mkdir(parents=True, exist_ok=True)
    cases = intuition_repo.load_cases_frame()
    if cases.empty or "race_id" not in cases.columns or "horse_id" not in cases.columns:
        raise ValueError("no situation cases available")
    scores = _build_adjusted_scores(intuition_repo, cases=cases, race_id=race_id, top_k=top_k)
    if scores.empty:
        raise ValueError(f"no cases for race_id={race_id}")
    scores_path = root / f"case_reasoning_scores_{race_id}.csv"
    similar_path = root / f"similar_cases_{race_id}.csv"
    report_path = root / f"case_reasoning_report_{race_id}.md"
    scores.to_csv(scores_path, index=False)

    similar_rows: list[dict[str, Any]] = []
    preference_rows = intuition_repo.fetch_preference_pairs(race_id)
    postmortem_rows = intuition_repo.fetch_postmortems(race_id)
    report_lines = [f"# Case Reasoning Report {race_id}", ""]
    if preference_rows:
        report_lines.append("## Human Preference Pairs")
        for item in preference_rows[:10]:
            report_lines.append(
                f"- {item['horse_a_id']} vs {item['horse_b_id']} -> {item['selected_horse_id']} ({item['question_type']}) reason={item['reason_short']}"
            )
        report_lines.append("")
    if postmortem_rows:
        report_lines.append("## Postmortems")
        for item in postmortem_rows[:10]:
            report_lines.append(
                f"- horse={item['horse_id']} quality={item['judgement_quality']} missed={item['missed_factor']} lesson={item['lesson']}"
            )
        report_lines.append("")
    for row in scores.sort_values(
        ["adjusted_hidden_upside_score", "adjusted_danger_favorite_score"],
        ascending=[False, False],
    ).to_dict(orient="records"):
        horse_id = str(row["horse_id"])
        similar = retrieve_similar_cases_for_target(cases, race_id=race_id, horse_id=horse_id, top_k=top_k)
        case_row = cases[
            (cases["race_id"].astype(str) == str(race_id)) & (cases["horse_id"].astype(str) == horse_id)
        ].iloc[0]
        external = _safe_json_dict(case_row.get("external_observations"))
        notes = external.get("latest_notes", [])
        horse_postmortems = [item for item in postmortem_rows if str(item.get("horse_id") or "") == horse_id]
        report_lines.extend(
            [
                f"## Horse {horse_id}",
                f"- upside_candidate: {bool((row.get('public_rank') or 999) and (row.get('adjusted_hidden_upside_score', 0.0) >= 0.4))}",
                f"- danger_favorite: {bool((row.get('public_rank') or 999) and (row.get('adjusted_danger_favorite_score', 0.0) >= 0.4))}",
                f"- public_rank: {row.get('public_rank')}",
                f"- baseline_rank: {row.get('baseline_rank')}",
                f"- hidden_upside_score: {float(row.get('hidden_upside_score', 0.0)):.4f}",
                f"- adjusted_hidden_upside_score: {float(row.get('adjusted_hidden_upside_score', 0.0)):.4f}",
                f"- danger_favorite_score: {float(row.get('danger_favorite_score', 0.0)):.4f}",
                f"- adjusted_danger_favorite_score: {float(row.get('adjusted_danger_favorite_score', 0.0)):.4f}",
                f"- fit_this_race_score: {float(row.get('fit_this_race_score', 0.0)):.4f}",
                f"- adjusted_fit_this_race_score: {float(row.get('adjusted_fit_this_race_score', 0.0)):.4f}",
                f"- confidence: {float(row.get('adjusted_confidence', 0.0)):.4f}",
                f"- human_review_required: {row.get('disagreement_flag')}",
                f"- reasoning: {row.get('disagreement_summary')}",
                f"- feedback_adjustment_summary: {row.get('feedback_adjustment_summary')}",
                f"- prior_postmortems: {len(horse_postmortems)}",
                "- external_observations:",
            ]
        )
        if isinstance(notes, list) and notes:
            report_lines.extend([f"  - {str(note)}" for note in notes])
        else:
            report_lines.append("  - none")
        if horse_postmortems:
            report_lines.append("- related_postmortems:")
            for item in horse_postmortems[:3]:
                report_lines.append(
                    f"  - quality={item['judgement_quality']} missed={item['missed_factor']} lesson={item['lesson']}"
                )
        report_lines.append("- similar_cases:")
        for item in similar.to_dict(orient="records"):
            report_lines.append(
                f"  - {item['race_id']}:{item['horse_id']} sim={float(item['similarity']):.3f} finish={item.get('result_finish_position')} pop={item.get('result_popularity')}"
            )
            similar_rows.append(
                {
                    "target_race_id": race_id,
                    "target_horse_id": horse_id,
                    "similar_race_id": item["race_id"],
                    "similar_horse_id": item["horse_id"],
                    "similarity": item["similarity"],
                    "result_finish_position": item.get("result_finish_position"),
                    "result_popularity": item.get("result_popularity"),
                }
            )
        report_lines.append("")

    with similar_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "target_race_id",
                "target_horse_id",
                "similar_race_id",
                "similar_horse_id",
                "similarity",
                "result_finish_position",
                "result_popularity",
            ],
        )
        writer.writeheader()
        writer.writerows(similar_rows)
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    return report_path, scores_path, similar_path


def _build_adjusted_scores(
    intuition_repo: IntuitionRepository,
    *,
    cases: pd.DataFrame,
    race_id: str,
    top_k: int,
) -> pd.DataFrame:
    if cases.empty or "race_id" not in cases.columns:
        return pd.DataFrame()
    scores = build_case_reasoning_for_race(cases, race_id=race_id, top_k=top_k)
    if scores.empty:
        return scores
    preference_rows = intuition_repo.fetch_preference_pairs(race_id)
    postmortem_rows = intuition_repo.fetch_postmortems(race_id)
    social_rows = [dict(row) for row in intuition_repo.fetch_social_posts(race_id=race_id)]
    adjusted_rows = [
        _apply_feedback_adjustments(
            row=dict(item),
            preference_rows=preference_rows,
            postmortem_rows=postmortem_rows,
            social_rows=social_rows,
        )
        for item in scores.to_dict(orient="records")
    ]
    return pd.DataFrame(adjusted_rows)


def _apply_feedback_adjustments(
    *,
    row: dict[str, Any],
    preference_rows: list[dict[str, Any]] | list[Any],
    postmortem_rows: list[dict[str, Any]] | list[Any],
    social_rows: list[dict[str, Any]] | list[Any],
) -> dict[str, Any]:
    horse_id = str(row["horse_id"])
    hidden = float(row.get("hidden_upside_score", 0.0) or 0.0)
    danger = float(row.get("danger_favorite_score", 0.0) or 0.0)
    fit = float(row.get("fit_this_race_score", 0.0) or 0.0)
    adjustment_notes: list[str] = []

    for item in preference_rows:
        selected = str(item["selected_horse_id"])
        confidence = float(item.get("confidence", 0.0) or 0.0)
        question_type = str(item.get("question_type", ""))
        horse_a = str(item["horse_a_id"])
        horse_b = str(item["horse_b_id"])
        pair_contains = horse_id in {horse_a, horse_b}
        if not pair_contains:
            continue
        if selected == horse_id:
            if "upside" in question_type or "buyable" in question_type:
                delta = min(0.12, 0.08 * confidence)
                hidden += delta
                fit += delta * 0.5
                adjustment_notes.append(f"preference_support:+{delta:.3f}")
            else:
                fit += min(0.08, 0.05 * confidence)
                adjustment_notes.append("preference_fit_support")
        else:
            delta = min(0.12, 0.08 * confidence)
            danger += delta
            hidden = max(0.0, hidden - delta * 0.5)
            adjustment_notes.append(f"preference_opposed:+{delta:.3f}")

    for item in social_rows:
        linked_horse = str(item.get("horse_id") or "")
        if linked_horse and linked_horse != horse_id:
            continue
        raw_text = str(item.get("source_text", "")).lower()
        weight = _social_weight(item)
        handle = str(item.get("handle") or item.get("display_name") or "source")
        if any(token in raw_text for token in ["条件好転", "見直し", "買える", "上積み", "一変", "狙い"]):
            delta = min(0.15, 0.08 * weight)
            hidden += delta
            fit += delta * 0.7
            adjustment_notes.append(f"social_upside_{handle}:+{delta:.3f}")
        if any(token in raw_text for token in ["危険", "過剰人気", "人気先行", "消し", "疑問"]):
            delta = min(0.16, 0.10 * weight)
            danger += delta
            adjustment_notes.append(f"social_danger_{handle}:+{delta:.3f}")
        if any(token in raw_text for token in ["展開", "ハマる", "馬場", "条件替わり", "向く"]):
            delta = min(0.12, 0.06 * weight)
            fit += delta
            adjustment_notes.append(f"social_fit_{handle}:+{delta:.3f}")

    horse_postmortems = [item for item in postmortem_rows if str(item.get("horse_id") or "") == horse_id]
    for item in horse_postmortems:
        quality = str(item.get("judgement_quality", "unknown")).lower()
        missed = str(item.get("missed_factor", "")).lower()
        if quality in {"bad", "poor", "miss"}:
            delta = 0.08
            danger += delta
            adjustment_notes.append("postmortem_bad:+0.080")
        elif quality in {"good", "strong", "right"}:
            delta = 0.05
            fit += delta
            adjustment_notes.append("postmortem_good:+0.050")
        if any(token in missed for token in ["pace", "condition", "bias", "trip"]):
            delta = 0.04
            danger += delta
            adjustment_notes.append(f"missed_factor_{missed}:+0.040")

    adjusted_hidden = _clip01(hidden)
    adjusted_danger = _clip01(danger)
    adjusted_fit = _clip01(fit)
    adjusted_confidence = max(adjusted_hidden, adjusted_danger, adjusted_fit)
    updated = dict(row)
    updated["adjusted_hidden_upside_score"] = adjusted_hidden
    updated["adjusted_danger_favorite_score"] = adjusted_danger
    updated["adjusted_fit_this_race_score"] = adjusted_fit
    updated["adjusted_confidence"] = adjusted_confidence
    updated["feedback_adjustment_summary"] = ", ".join(adjustment_notes) if adjustment_notes else "none"
    return updated


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _social_weight(item: dict[str, Any] | Any) -> float:
    if not isinstance(item, dict):
        return 0.5
    base = float(item.get("source_weight", 0.5) or 0.5)
    trust_tier = str(item.get("trust_tier", "medium")).lower()
    tier_bonus = {
        "elite": 0.35,
        "high": 0.2,
        "medium": 0.0,
        "low": -0.15,
    }.get(trust_tier, 0.0)
    return max(0.1, min(1.5, base + tier_bonus))


def _safe_json_dict(value: object) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if not isinstance(value, str) or not value:
        return {}
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}
