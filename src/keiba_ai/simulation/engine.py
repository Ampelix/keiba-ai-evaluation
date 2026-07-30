from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from keiba_ai.features.base import normalize_probabilities
from keiba_ai.schemas.expert import ExpertOutput
from keiba_ai.simulation.plackett_luce import simulate_rankings


@dataclass
class SimulationResult:
    scenario_probabilities: dict[str, float]
    scenario_conditional_win_probabilities: dict[str, dict[str, float]]
    scenario_marginal_win_probabilities: dict[str, float]
    top3_probabilities: dict[str, float]
    scenario_conditional_rank_distributions: dict[str, dict[str, dict[str, float]]]
    scenario_rank_distributions: dict[str, dict[str, dict[str, float]]]
    rank_distribution: dict[str, dict[str, float]]
    scenario_sensitivity: dict[str, float]
    simulation_seed: int
    simulation_count: int


class SimulationEngine:
    def __init__(self, n_simulations: int = 512, random_seed: int = 42) -> None:
        self.n_simulations = n_simulations
        self.random_seed = random_seed

    def run(self, horse_ids: list[str], expert_outputs: list[ExpertOutput]) -> SimulationResult:
        pace_output = next((output for output in expert_outputs if output.expert_name == "pace"), None)
        scenario_probs = normalize_probabilities(
            {scenario.scenario_id: scenario.probability for scenario in (pace_output.scenarios if pace_output else [])}
        )
        if not scenario_probs:
            scenario_probs = {"normal_pace": 1.0}
        scenario_ids = list(scenario_probs)
        horse_index = {horse_id: idx for idx, horse_id in enumerate(horse_ids)}
        utilities = np.zeros((len(scenario_ids), len(horse_ids)), dtype=float)
        for output in expert_outputs:
            weight = 0.4 if output.expert_name == "ability" else 0.2 if output.expert_name in {"form", "suitability", "pace"} else 0.1
            for prediction in output.predictions:
                if prediction.horse_id not in horse_index:
                    continue
                if output.expert_name == "pace" and prediction.scenario_probabilities:
                    for scenario_idx, scenario_id in enumerate(scenario_ids):
                        utilities[scenario_idx, horse_index[prediction.horse_id]] += weight * float(
                            prediction.scenario_probabilities.get(scenario_id, prediction.score or 0.0)
                        )
                else:
                    utilities[:, horse_index[prediction.horse_id]] += weight * float(prediction.score or 0.0)
        rankings = simulate_rankings(utilities, self.n_simulations, self.random_seed)
        win_counts = np.zeros(len(horse_ids), dtype=float)
        top3_counts = np.zeros(len(horse_ids), dtype=float)
        rank_distribution = {horse_id: {str(rank): 0.0 for rank in range(1, len(horse_ids) + 1)} for horse_id in horse_ids}
        scenario_rank_distributions = {
            scenario_id: {horse_id: {str(rank): 0.0 for rank in range(1, len(horse_ids) + 1)} for horse_id in horse_ids}
            for scenario_id in scenario_ids
        }
        scenario_conditional = {scenario_id: {horse_id: 0.0 for horse_id in horse_ids} for scenario_id in scenario_ids}
        scenario_sensitivity = {horse_id: 0.0 for horse_id in horse_ids}
        for scenario_idx, scenario_id in enumerate(scenario_ids):
            ranks = rankings[scenario_idx]
            weights = scenario_probs[scenario_id] / self.n_simulations
            scenario_win_rates = (ranks == 1).mean(axis=0)
            scenario_conditional[scenario_id] = {
                horse_id: float(scenario_win_rates[horse_idx]) for horse_idx, horse_id in enumerate(horse_ids)
            }
            win_counts += (ranks == 1).sum(axis=0) * weights
            top3_counts += (ranks <= 3).sum(axis=0) * weights
            for horse_idx, horse_id in enumerate(horse_ids):
                for rank in range(1, len(horse_ids) + 1):
                    scenario_rank = float((ranks[:, horse_idx] == rank).mean())
                    scenario_rank_distributions[scenario_id][horse_id][str(rank)] = scenario_rank
                    rank_distribution[horse_id][str(rank)] += scenario_rank * scenario_probs[scenario_id]
                scenario_rate = float(scenario_win_rates[horse_idx])
                scenario_sensitivity[horse_id] += abs(scenario_rate - float(win_counts[horse_idx]))
        return SimulationResult(
            scenario_probabilities=scenario_probs,
            scenario_conditional_win_probabilities=scenario_conditional,
            scenario_marginal_win_probabilities={horse_id: float(win_counts[idx]) for horse_id, idx in horse_index.items()},
            top3_probabilities={horse_id: float(top3_counts[idx]) for horse_id, idx in horse_index.items()},
            scenario_conditional_rank_distributions=scenario_rank_distributions,
            scenario_rank_distributions=scenario_rank_distributions,
            rank_distribution=rank_distribution,
            scenario_sensitivity=scenario_sensitivity,
            simulation_seed=self.random_seed,
            simulation_count=self.n_simulations,
        )
