from __future__ import annotations

import math
from dataclasses import dataclass

from keiba_ai.schemas.feature import FeatureDomain
from keiba_ai.schemas.prediction import PredictionBundle


@dataclass
class ValidationIssue:
    code: str
    message: str


class PredictionConsistencyValidator:
    def __init__(self, strict: bool = True, tolerance: float = 1e-6) -> None:
        self.strict = strict
        self.tolerance = tolerance

    def validate(self, bundle: PredictionBundle) -> list[ValidationIssue]:
        issues: list[ValidationIssue] = []
        final_probs = {item.horse_id: float(item.probability) for item in bundle.final_win_probabilities}
        final_sum = sum(final_probs.values())
        if abs(final_sum - 1.0) > self.tolerance:
            issues.append(ValidationIssue("final_probability_sum", f"final probability sum={final_sum:.8f}"))
        for horse_id, value in final_probs.items():
            if value < -self.tolerance or not math.isfinite(value):
                issues.append(ValidationIssue("final_probability_invalid", f"{horse_id} probability={value}"))
        rank_map = {item.horse_id: item.rank_probabilities for item in bundle.final_rank_distribution}
        for horse_id, probs in rank_map.items():
            rank_one = float(probs.get("1", 0.0))
            if abs(rank_one - final_probs.get(horse_id, 0.0)) > self.tolerance:
                issues.append(ValidationIssue("rank_distribution_mismatch", f"{horse_id} rank1={rank_one:.8f} final={final_probs.get(horse_id, 0.0):.8f}"))
            row_sum = sum(float(value) for value in probs.values())
            if abs(row_sum - 1.0) > self.tolerance:
                issues.append(ValidationIssue("rank_row_sum", f"{horse_id} row_sum={row_sum:.8f}"))
            for rank, value in probs.items():
                if value < -self.tolerance or not math.isfinite(float(value)):
                    issues.append(ValidationIssue("rank_invalid", f"{horse_id} rank={rank} value={value}"))
        if bundle.final_rank_distribution:
            ranks = list(bundle.final_rank_distribution[0].rank_probabilities)
            for rank in ranks:
                column_sum = sum(float(item.rank_probabilities.get(rank, 0.0)) for item in bundle.final_rank_distribution)
                if abs(column_sum - 1.0) > self.tolerance:
                    issues.append(ValidationIssue("rank_column_sum", f"rank={rank} sum={column_sum:.8f}"))
        scenario_sum = sum(bundle.scenario_probability_summary.expert_scenario_probabilities.values())
        if bundle.scenario_probability_summary.expert_scenario_probabilities and abs(scenario_sum - 1.0) > self.tolerance:
            issues.append(ValidationIssue("scenario_probability_sum", f"scenario sum={scenario_sum:.8f}"))
        for scenario_id, probabilities in bundle.scenario_probability_summary.scenario_conditional_win_probabilities.items():
            conditional_sum = sum(float(value) for value in probabilities.values())
            if abs(conditional_sum - 1.0) > self.tolerance:
                issues.append(ValidationIssue("scenario_conditional_sum", f"{scenario_id} sum={conditional_sum:.8f}"))
        if not bundle.active_probability_variant:
            issues.append(ValidationIssue("active_variant_missing", "active probability variant missing"))
        for active_item in bundle.market_comparison.market_vs_active:
            if active_item.active_variant.startswith("market") and not active_item.comparison_is_circular:
                issues.append(ValidationIssue("market_active_circularity", f"{active_item.horse_id} missing circularity warning"))
        final_items = {final_item.horse_id: final_item for final_item in bundle.final_win_probabilities}
        for fundamental_item in bundle.market_comparison.market_vs_fundamental:
            expected = final_items.get(fundamental_item.horse_id)
            if expected is None:
                continue
            if fundamental_item.fundamental_probability_no_market_calibrated != expected.probability_no_market_calibrated:
                issues.append(ValidationIssue("fundamental_comparison_uses_active", f"{fundamental_item.horse_id} fundamental comparison is not using no-market calibrated probability"))
        if bundle.uncertainty_summary.entropy_source is None:
            issues.append(ValidationIssue("entropy_source_missing", "entropy source missing"))
        entropy_values: list[float | None] = [
            bundle.uncertainty_summary.active_normalized_entropy,
            bundle.uncertainty_summary.no_market_normalized_entropy,
            bundle.uncertainty_summary.market_normalized_entropy,
        ]
        for entropy_value in entropy_values:
            if entropy_value is not None and not (0.0 - self.tolerance <= entropy_value <= 1.0 + self.tolerance):
                issues.append(ValidationIssue("normalized_entropy_range", f"value={entropy_value}"))
        integrator_feature_sets = bundle.metadata.get("integrator_feature_sets", {})
        no_market_feature_names = integrator_feature_sets.get("no_market", [])
        if isinstance(no_market_feature_names, list):
            manifest_by_name = {item.feature_name: item for item in bundle.feature_manifest}
            offending = sorted(
                feature_name
                for feature_name in no_market_feature_names
                if manifest_by_name.get(feature_name) is not None and manifest_by_name[feature_name].domain == FeatureDomain.MARKET
            )
            if offending:
                issues.append(
                    ValidationIssue(
                        "no_market_feature_domain_violation",
                        f"no-market feature set contains market-domain features: {', '.join(offending)}",
                    )
                )
        if bundle.active_probability_variant.startswith("no_market"):
            for manifest_item in bundle.feature_manifest:
                if manifest_item.feature_name in {"expert_market", "expert_market_available", "expert_market_uncertainty", "expert_market_ood"} and manifest_item.domain == FeatureDomain.MARKET:
                    continue
            if "market" in bundle.explanation.lower():
                issues.append(ValidationIssue("explanation_market_reference", "no-market explanation references market"))
        if self.strict and issues:
            joined = "; ".join(f"{issue.code}: {issue.message}" for issue in issues)
            raise ValueError(joined)
        return issues
