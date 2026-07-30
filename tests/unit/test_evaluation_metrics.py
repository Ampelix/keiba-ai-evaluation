from __future__ import annotations

import pandas as pd

from keiba_ai.evaluation.metrics import winner_log_loss_mean, winner_log_loss_sum


def test_winner_log_loss_mean_and_sum_match_hand_calculation() -> None:
    frame = pd.DataFrame(
        {
            "race_id": ["R1", "R1", "R2", "R2"],
            "horse_id": ["H1", "H2", "H3", "H4"],
            "is_winner": [1, 0, 1, 0],
            "probability": [0.5, 0.5, 0.25, 0.75],
        }
    )
    expected_sum = -(__import__("math").log(0.5) + __import__("math").log(0.25))
    assert abs(winner_log_loss_sum(frame) - expected_sum) < 1e-9
    assert abs(winner_log_loss_mean(frame) - expected_sum / 2.0) < 1e-9

