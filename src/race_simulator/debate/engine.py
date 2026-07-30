from __future__ import annotations

from dataclasses import dataclass, field
from math import exp
from typing import Iterable

import numpy as np
import pandas as pd

from .claims import CLAIM_TYPES_HORSE, CLAIM_TYPES_RACE
from .evidence import Evidence
from .rules import add_derived_horse_features, horse_evidence_rows, race_evidence_rows
from .scenarios import Scenario, default_scenarios
from .summarizer import summarize_horse_debate, summarize_race_debate


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + exp(-float(x)))


@dataclass
class ClaimResult:
    claim_type: str
    support_score: float
    oppose_score: float
    base_claim_strength: float
    scenario_adjusted_strength: float
    final_claim_strength: float
    strongest_supporting_evidence: Evidence | None
    strongest_opposing_evidence: Evidence | None
    unresolved_conflicts: int
    required_scenario_for_claim: str | None
    conclusion_label: str
    evidences: list[Evidence] = field(default_factory=list)


@dataclass
class DebateReport:
    target_type: str
    target_id: str
    claim_results: dict[str, ClaimResult]
    debate_comment: str
    effective_score_adjustment: float = 0.0
    unresolved_conflict_count: int = 0
    summary_text: str = ""


def _label_claim(result: ClaimResult) -> str:
    if result.support_score <= 0 and result.oppose_score <= 0:
        return "unresolved"
    if result.final_claim_strength >= 0.75 and result.support_score > result.oppose_score:
        return "strongly_supported"
    if result.final_claim_strength >= 0.58 and result.support_score > result.oppose_score:
        return "weakly_supported"
    if result.final_claim_strength <= 0.25 and result.oppose_score > result.support_score:
        return "contradicted"
    if result.required_scenario_for_claim:
        return "scenario_dependent"
    if result.support_score < 0.25 and result.oppose_score < 0.25:
        return "unresolved"
    if result.strongest_supporting_evidence is None and result.strongest_opposing_evidence is None:
        return "data_insufficient"
    return "unresolved"


def _pick_strongest(evidences: list[Evidence], direction: str) -> Evidence | None:
    filtered = [e for e in evidences if e.direction == direction]
    if not filtered:
        return None
    return max(filtered, key=lambda e: e.weight * e.confidence)


def _scenario_effect(claim_type: str, scenario: Scenario, base_strength: float) -> float:
    return scenario.score_adjustments.get(claim_type, 0.0) + scenario.feasibility_relaxation - scenario.strictness + 0.05 * base_strength


def _evaluate_claim(
    claim_type: str,
    evidences: list[Evidence],
    scenarios: list[Scenario],
    target_type: str,
    target_id: str,
) -> ClaimResult:
    support_score = sum(e.weight * e.confidence for e in evidences if e.direction == "support")
    oppose_score = sum(abs(e.weight) * e.confidence for e in evidences if e.direction == "oppose")
    base = support_score - oppose_score
    scenario_effect = sum(scenario.probability * _scenario_effect(claim_type, scenario, base) for scenario in scenarios)
    adjusted = base + scenario_effect
    final_strength = sigmoid(adjusted)
    strongest_support = _pick_strongest(evidences, "support")
    strongest_oppose = _pick_strongest(evidences, "oppose")
    unresolved = int(bool(strongest_support and strongest_oppose and abs((strongest_support.weight * strongest_support.confidence) - (strongest_oppose.weight * strongest_oppose.confidence)) <= 0.15))

    required_scenario = None
    if final_strength < 0.5:
        scenario_scores = []
        for scenario in scenarios:
            score = sigmoid(base + _scenario_effect(claim_type, scenario, base))
            scenario_scores.append((score, scenario.scenario_id))
        if scenario_scores:
            scenario_scores.sort(reverse=True)
            best_score, best_id = scenario_scores[0]
            if best_score >= 0.5:
                required_scenario = best_id

    result = ClaimResult(
        claim_type=claim_type,
        support_score=float(support_score),
        oppose_score=float(oppose_score),
        base_claim_strength=float(base),
        scenario_adjusted_strength=float(adjusted),
        final_claim_strength=float(final_strength),
        strongest_supporting_evidence=strongest_support,
        strongest_opposing_evidence=strongest_oppose,
        unresolved_conflicts=unresolved,
        required_scenario_for_claim=required_scenario,
        conclusion_label="",
        evidences=evidences,
    )
    result.conclusion_label = _label_claim(result)
    return result


def _claim_strength(result: ClaimResult) -> float:
    return float(result.final_claim_strength)


def evaluate_race_debate_frame(
    df: pd.DataFrame,
    race_id: str,
    debate_weight: float = 0.2,
    scenarios: list[Scenario] | None = None,
) -> tuple[DebateReport, pd.DataFrame, pd.DataFrame]:
    if scenarios is None:
        scenarios = default_scenarios()
    race_df = df[df["race_id"].astype(str).eq(str(race_id))].copy()
    if race_df.empty:
        raise ValueError(f"race_id not found: {race_id}")
    race_df = add_derived_horse_features(race_df)

    horse_rows: list[dict[str, object]] = []
    horse_evidence_map: dict[str, list[Evidence]] = {}
    horse_claim_results: dict[str, dict[str, ClaimResult]] = {}
    horse_adjustments: dict[str, float] = {}

    for _, row in race_df.iterrows():
        horse_id = str(row.get("horse_id", ""))
        evidences = horse_evidence_rows(row, race_df, scenarios)
        horse_evidence_map[horse_id] = evidences
        claim_results: dict[str, ClaimResult] = {}
        for claim_type in CLAIM_TYPES_HORSE:
            claim_evidence = [e for e in evidences if e.claim_type == claim_type]
            claim_results[claim_type] = _evaluate_claim(claim_type, claim_evidence, scenarios, "horse", horse_id)
        horse_claim_results[horse_id] = claim_results

        top3_strength = _claim_strength(claim_results["top3_candidate"])
        win_strength = _claim_strength(claim_results["win_candidate"])
        longshot_strength = _claim_strength(claim_results["underpriced_longshot"])
        overbet_strength = _claim_strength(claim_results["overbet_favorite"])
        data_insufficient_strength = _claim_strength(claim_results["data_insufficient"])
        scenario_bonus = 0.0
        for scenario in scenarios:
            scenario_bonus += scenario.probability * (
                scenario.score_adjustments.get("top3_candidate", 0.0) * top3_strength
                + scenario.score_adjustments.get("win_candidate", 0.0) * win_strength
                + scenario.score_adjustments.get("underpriced_longshot", 0.0) * longshot_strength
                - scenario.score_adjustments.get("overbet_favorite", 0.0) * overbet_strength
                - scenario.score_adjustments.get("data_insufficient", 0.0) * data_insufficient_strength
            )
        effective_adjustment = (
            0.45 * top3_strength
            + 0.30 * win_strength
            + 0.12 * longshot_strength
            - 0.28 * overbet_strength
            - 0.35 * data_insufficient_strength
            + 0.10 * scenario_bonus
        )
        horse_adjustments[horse_id] = float(debate_weight * effective_adjustment)

        horse_rows.append(
            {
                "race_id": str(race_id),
                "horse_id": horse_id,
                "horse_name": row.get("horse_name", ""),
                "top3_claim_strength": top3_strength,
                "win_claim_strength": win_strength,
                "longshot_claim_strength": longshot_strength,
                "overbet_claim_strength": overbet_strength,
                "data_insufficient_claim_strength": _claim_strength(claim_results["data_insufficient"]),
                "conclusion_label": claim_results["top3_candidate"].conclusion_label,
                "strongest_supporting_evidence": claim_results["top3_candidate"].strongest_supporting_evidence.description if claim_results["top3_candidate"].strongest_supporting_evidence else "",
                "strongest_opposing_evidence": claim_results["top3_candidate"].strongest_opposing_evidence.description if claim_results["top3_candidate"].strongest_opposing_evidence else "",
                "required_scenario_for_claim": claim_results["top3_candidate"].required_scenario_for_claim or "",
                "debate_comment": summarize_horse_debate(
                    str(row.get("horse_name", "")),
                    top3_strength,
                    win_strength,
                    longshot_strength,
                    overbet_strength,
                    claim_results["top3_candidate"].conclusion_label,
                    claim_results["top3_candidate"].strongest_supporting_evidence,
                    claim_results["top3_candidate"].strongest_opposing_evidence,
                    claim_results["top3_candidate"].required_scenario_for_claim,
                ),
                "debate_adjustment": float(horse_adjustments[horse_id]),
            }
        )

    horse_report = pd.DataFrame(horse_rows)

    race_evidences = race_evidence_rows(race_df, race_id, scenarios)
    race_claim_results: dict[str, ClaimResult] = {}
    for claim_type in CLAIM_TYPES_RACE:
        claim_evidence = [e for e in race_evidences if e.claim_type == claim_type]
        race_claim_results[claim_type] = _evaluate_claim(claim_type, claim_evidence, scenarios, "race", str(race_id))

    unresolved_count = int(sum(result.unresolved_conflicts for result in race_claim_results.values()))
    race_comment = summarize_race_debate(
        str(race_df.get("race_name", pd.Series([""])).iloc[0] if "race_name" in race_df.columns else race_id),
        _claim_strength(race_claim_results["race_is_predictable"]),
        _claim_strength(race_claim_results["race_is_chaotic"]),
        _claim_strength(race_claim_results["race_should_skip"]),
        unresolved_count,
        _claim_strength(race_claim_results["race_has_value"]),
    )
    race_adjustment = float(
        debate_weight
        * (
            0.35 * _claim_strength(race_claim_results["race_is_predictable"])
            - 0.25 * _claim_strength(race_claim_results["race_is_chaotic"])
            - 0.30 * _claim_strength(race_claim_results["race_should_skip"])
            + 0.20 * _claim_strength(race_claim_results["race_has_value"])
            + 0.15 * _claim_strength(race_claim_results["race_is_front_survival"])
            - 0.15 * _claim_strength(race_claim_results["race_is_front_collapse"])
        )
    )

    race_report = DebateReport(
        target_type="race",
        target_id=str(race_id),
        claim_results=race_claim_results,
        debate_comment=race_comment,
        effective_score_adjustment=race_adjustment,
        unresolved_conflict_count=unresolved_count,
        summary_text=race_comment,
    )

    horse_report["effective_score_adjustment"] = horse_report["debate_adjustment"]
    return race_report, horse_report, pd.DataFrame(race_evidences)


class DebateEngine:
    def __init__(self, debate_weight: float = 0.2, scenarios: list[Scenario] | None = None):
        self.debate_weight = debate_weight
        self.scenarios = scenarios or default_scenarios()

    def evaluate(self, df: pd.DataFrame, race_id: str) -> tuple[DebateReport, pd.DataFrame, pd.DataFrame]:
        return evaluate_race_debate_frame(df, race_id, debate_weight=self.debate_weight, scenarios=self.scenarios)


def evaluate_race_debate(
    df: pd.DataFrame,
    race_id: str,
    debate_weight: float = 0.2,
    scenarios: list[Scenario] | None = None,
) -> tuple[DebateReport, pd.DataFrame, pd.DataFrame]:
    return evaluate_race_debate_frame(df, race_id, debate_weight=debate_weight, scenarios=scenarios)

