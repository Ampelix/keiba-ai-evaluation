from __future__ import annotations

from typing import Protocol

from keiba_ai.schemas.prediction import PredictionBundle


class NarrativeProvider(Protocol):
    def generate_explanation(self, bundle: PredictionBundle) -> str:
        ...

    def generate_critique(self, bundle: PredictionBundle) -> str:
        ...


class TemplateNarrativeProvider:
    def generate_explanation(self, bundle: PredictionBundle) -> str:
        top = bundle.final_win_probabilities[:3]
        similar = bundle.similar_races[:2]
        findings = bundle.critic_findings[:3]
        fundamental = bundle.market_comparison.market_vs_fundamental[:3]
        lines = [
            f"Race {bundle.race_id} as_of={bundle.as_of.isoformat()}",
            "Top win probabilities:",
        ]
        for top_item in top:
            lines.append(
                f"- {top_item.horse_id}: active={top_item.probability:.3f}, "
                f"no-market={top_item.probability_no_market_calibrated or 0.0:.3f}, "
                f"market={top_item.probability_market_calibrated or 0.0:.3f}"
            )
        if fundamental:
            lines.append("Market vs no-market fundamental:")
            for fundamental_item in fundamental:
                lines.append(
                    f"- {fundamental_item.horse_id}: market={fundamental_item.market_probability}, "
                    f"no-market={fundamental_item.fundamental_probability_no_market_calibrated}, "
                    f"delta={fundamental_item.fundamental_delta_calibrated}"
                )
        if bundle.pace_scenarios:
            lines.append("Pace scenarios:")
            for scenario in bundle.pace_scenarios:
                lines.append(f"- {scenario.scenario_id}: p={scenario.probability:.3f}, break={', '.join(scenario.break_conditions) or 'none'}")
        if similar:
            lines.append("Similar races:")
            for race in similar:
                lines.append(
                    f"- {race.race_id} sim={race.similarity:.3f}; similar={', '.join(race.similarities)}; different={', '.join(race.differences)}"
                )
        if findings:
            lines.append("Critic findings:")
            for finding in findings:
                lines.append(f"- [{finding.severity}] {finding.finding_type}: {finding.message} (evidence={', '.join(finding.evidence_ids)})")
        lines.append(f"Uncertainty: entropy={bundle.uncertainty_summary.active_entropy}, instability={bundle.uncertainty_summary.top_choice_instability}, ood={bundle.uncertainty_summary.ood_score}")
        evidence_ids = [
            evidence.evidence_id
            for output in bundle.expert_outputs
            for evidence in output.evidence[:2]
        ]
        if evidence_ids:
            lines.append(f"Evidence IDs: {', '.join(evidence_ids[:8])}")
        lines.append(f"Warnings: {', '.join(bundle.warnings) if bundle.warnings else 'none'}")
        return "\n".join(lines)

    def generate_critique(self, bundle: PredictionBundle) -> str:
        if not bundle.critic_findings:
            return "No material critic findings."
        return "\n".join(f"- {finding.finding_type}: {finding.message}" for finding in bundle.critic_findings)
