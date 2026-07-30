from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from keiba_ai.features.base import softmax


def _numeric_matrix(frame: pd.DataFrame, feature_names: list[str]) -> np.ndarray:
    if not feature_names:
        return np.zeros((len(frame), 0), dtype=float)
    numeric = frame.reindex(columns=feature_names).apply(pd.to_numeric, errors="coerce").fillna(0.0)
    return numeric.to_numpy(dtype=float)


def _group_positions(frame: pd.DataFrame, race_id_col: str) -> list[np.ndarray]:
    return [np.asarray(indexes, dtype=int) for indexes in frame.groupby(race_id_col, sort=False).indices.values()]


@dataclass
class RaceSoftmaxModel:
    feature_names: list[str]
    coefficients: np.ndarray
    intercept: float

    def predict_logits(self, frame: pd.DataFrame) -> np.ndarray:
        matrix = _numeric_matrix(frame, self.feature_names)
        return matrix @ self.coefficients + self.intercept

    def predict_race_probabilities(self, frame: pd.DataFrame, race_id_col: str = "race_id") -> pd.Series:
        work = frame.reset_index(drop=True)
        logits = self.predict_logits(work)
        probs = np.zeros(len(work), dtype=float)
        for positions in _group_positions(work, race_id_col):
            probs[positions] = softmax(logits[positions])
        return pd.Series(probs, index=frame.index, dtype=float)


def fit_race_softmax(
    frame: pd.DataFrame,
    feature_names: list[str],
    label_col: str = "is_winner",
    race_id_col: str = "race_id",
    l2: float = 0.1,
) -> RaceSoftmaxModel:
    work = frame.reset_index(drop=True).copy()
    groups = _group_positions(work, race_id_col)
    x = _numeric_matrix(work, feature_names)
    y = pd.to_numeric(work[label_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)

    def objective(params: np.ndarray) -> float:
        coefficients = params[:-1]
        intercept = params[-1]
        logits = x @ coefficients + intercept
        loss = 0.0
        for idxs in groups:
            group_logits = logits[idxs]
            group_y = y[idxs]
            probs = softmax(group_logits)
            loss -= float(np.sum(group_y * np.log(np.clip(probs, 1e-8, 1.0))))
        penalty = l2 * float(np.sum(coefficients**2))
        return loss / max(len(groups), 1) + penalty

    initial = np.zeros(len(feature_names) + 1, dtype=float)
    result = minimize(objective, initial, method="L-BFGS-B")
    params = result.x if result.success else initial
    return RaceSoftmaxModel(feature_names=feature_names, coefficients=params[:-1], intercept=float(params[-1]))
