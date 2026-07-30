from __future__ import annotations

import numpy as np


def simulate_rankings(
    utilities: np.ndarray,
    n_simulations: int,
    random_seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(random_seed)
    utilities = np.asarray(utilities, dtype=float)
    if utilities.ndim != 2:
        raise ValueError("utilities must be 2D (scenarios x horses)")
    scenario_count, horse_count = utilities.shape
    outputs = np.empty((scenario_count, n_simulations, horse_count), dtype=int)
    for scenario_idx in range(scenario_count):
        scenario_scores = utilities[scenario_idx]
        for sim_idx in range(n_simulations):
            gumbel = rng.gumbel(size=horse_count)
            order = np.argsort(-(scenario_scores + gumbel))
            ranks = np.empty(horse_count, dtype=int)
            ranks[order] = np.arange(1, horse_count + 1)
            outputs[scenario_idx, sim_idx, :] = ranks
    return outputs
