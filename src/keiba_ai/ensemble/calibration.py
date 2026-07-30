from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from keiba_ai.evaluation.calibration import expected_calibration_error
from keiba_ai.evaluation.metrics import winner_log_loss_mean
from keiba_ai.features.base import softmax


def _group_positions(frame: pd.DataFrame, race_id_col: str = "race_id") -> list[np.ndarray]:
    return [np.asarray(indexes, dtype=int) for indexes in frame.groupby(race_id_col, sort=False).indices.values()]


class TemperatureScaler:
    def __init__(self) -> None:
        self.calibrator_type = "temperature_scaling"
        self.temperature = 1.0
        self.calibration_training_start: str | None = None
        self.calibration_training_end: str | None = None
        self.calibration_n_races = 0
        self.calibration_before_log_loss: float | None = None
        self.calibration_after_log_loss: float | None = None
        self.calibration_before_ece: float | None = None
        self.calibration_after_ece: float | None = None
        self.worsened_log_loss = False
        self.worsened_ece = False
        self.calibration_delta_summary: dict[str, float | None] = {}
        self.warning_if_calibration_set_small: str | None = None
        self.warning_if_temperature_extreme: str | None = None
        self.warning_if_calibration_worsens_metrics: str | None = None

    def fit(
        self,
        logits: pd.Series,
        labels: pd.Series,
        race_ids: pd.Series,
        timestamps: pd.Series | None = None,
    ) -> TemperatureScaler:
        frame = pd.DataFrame(
            {
                "logit": pd.to_numeric(pd.Series(logits).reset_index(drop=True), errors="coerce").fillna(0.0).to_numpy(dtype=float),
                "label": pd.to_numeric(pd.Series(labels).reset_index(drop=True), errors="coerce").fillna(0.0).to_numpy(dtype=float),
                "race_id": pd.Series(race_ids).reset_index(drop=True).astype("string"),
            }
        )
        if timestamps is not None:
            ts = pd.to_datetime(pd.Series(timestamps).reset_index(drop=True), utc=True, errors="coerce")
            if ts.notna().any():
                self.calibration_training_start = ts.min().isoformat()
                self.calibration_training_end = ts.max().isoformat()
        self.calibration_n_races = int(frame["race_id"].nunique())

        def objective(temp: float) -> float:
            if temp <= 0:
                return 1e9
            loss = 0.0
            logits_array = frame["logit"].to_numpy(dtype=float)
            labels_array = frame["label"].to_numpy(dtype=float)
            for positions in _group_positions(frame):
                probs = softmax(logits_array[positions] / temp)
                loss -= float(np.sum(labels_array[positions] * np.log(np.clip(probs, 1e-8, 1.0))))
            return loss / max(frame["race_id"].nunique(), 1)

        result = minimize_scalar(objective, bounds=(0.5, 3.0), method="bounded")
        raw_frame = frame.copy()
        raw_outputs = np.zeros(len(raw_frame), dtype=float)
        raw_logits = raw_frame["logit"].to_numpy(dtype=float)
        for positions in _group_positions(raw_frame):
            raw_outputs[positions] = softmax(raw_logits[positions])
        raw_scored = pd.DataFrame(
            {"race_id": frame["race_id"], "probability": raw_outputs, "is_winner": frame["label"]}
        )
        self.calibration_before_log_loss = winner_log_loss_mean(raw_scored)
        self.calibration_before_ece = expected_calibration_error(raw_scored)
        if result.success:
            self.temperature = float(result.x)
        calibrated = self.transform(logits, race_ids)
        calibrated_scored = pd.DataFrame(
            {
                "race_id": frame["race_id"].to_numpy(copy=False),
                "probability": pd.to_numeric(pd.Series(calibrated).reset_index(drop=True), errors="coerce").fillna(0.0).to_numpy(dtype=float),
                "is_winner": frame["label"].to_numpy(copy=False),
            }
        )
        self.calibration_after_log_loss = winner_log_loss_mean(calibrated_scored)
        self.calibration_after_ece = expected_calibration_error(calibrated_scored)
        self.calibration_delta_summary = {
            "log_loss_delta": None if self.calibration_before_log_loss is None or self.calibration_after_log_loss is None else self.calibration_after_log_loss - self.calibration_before_log_loss,
            "ece_delta": None if self.calibration_before_ece is None or self.calibration_after_ece is None else self.calibration_after_ece - self.calibration_before_ece,
        }
        self.worsened_log_loss = bool(
            self.calibration_before_log_loss is not None
            and self.calibration_after_log_loss is not None
            and self.calibration_after_log_loss > self.calibration_before_log_loss + 1e-9
        )
        self.worsened_ece = bool(
            self.calibration_before_ece is not None
            and self.calibration_after_ece is not None
            and self.calibration_after_ece > self.calibration_before_ece + 1e-9
        )
        if self.calibration_n_races < 20:
            self.warning_if_calibration_set_small = "calibration sample size is small"
        if self.temperature < 0.67 or self.temperature > 2.5:
            self.warning_if_temperature_extreme = f"temperature={self.temperature:.3f} is extreme"
        worsening: list[str] = []
        if self.worsened_log_loss:
            worsening.append("log_loss")
        if self.worsened_ece:
            worsening.append("ece")
        self.warning_if_calibration_worsens_metrics = (
            None if not worsening else f"calibration worsened {', '.join(worsening)}"
        )
        return self

    def transform(self, logits: pd.Series, race_ids: pd.Series) -> pd.Series:
        frame = pd.DataFrame(
            {
                "logit": pd.to_numeric(pd.Series(logits).reset_index(drop=True), errors="coerce").fillna(0.0).to_numpy(dtype=float),
                "race_id": pd.Series(race_ids).reset_index(drop=True).astype("string"),
            }
        )
        outputs = np.zeros(len(frame), dtype=float)
        logits_array = frame["logit"].to_numpy(dtype=float)
        for positions in _group_positions(frame):
            outputs[positions] = softmax(logits_array[positions] / self.temperature)
        return pd.Series(outputs, index=logits.index, dtype=float)

    def metadata(self) -> dict[str, object]:
        return {
            "calibrator_type": self.calibrator_type,
            "temperature": self.temperature,
            "calibration_training_start": self.calibration_training_start,
            "calibration_training_end": self.calibration_training_end,
            "calibration_n_races": self.calibration_n_races,
            "calibration_before_log_loss": self.calibration_before_log_loss,
            "calibration_after_log_loss": self.calibration_after_log_loss,
            "calibration_before_ece": self.calibration_before_ece,
            "calibration_after_ece": self.calibration_after_ece,
            "worsened_log_loss": self.worsened_log_loss,
            "worsened_ece": self.worsened_ece,
            "calibration_delta_summary": self.calibration_delta_summary,
            "warning_if_calibration_set_small": self.warning_if_calibration_set_small,
            "warning_if_temperature_extreme": self.warning_if_temperature_extreme,
            "warning_if_calibration_worsens_metrics": self.warning_if_calibration_worsens_metrics,
        }
