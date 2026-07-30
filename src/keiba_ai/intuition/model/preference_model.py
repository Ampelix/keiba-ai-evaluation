from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression


@dataclass
class PreferenceModel:
    vectorizer: HashingVectorizer
    estimator: LogisticRegression
    constant_probability: float | None = None

    @classmethod
    def create(cls, n_features: int = 256) -> PreferenceModel:
        return cls(
            vectorizer=HashingVectorizer(n_features=n_features, alternate_sign=False),
            estimator=LogisticRegression(max_iter=500),
        )

    def fit(self, frame: pd.DataFrame) -> PreferenceModel:
        features = self._transform(frame)
        target = frame["preferred"].astype(int).to_numpy()
        unique = np.unique(target)
        if len(unique) < 2:
            self.constant_probability = float(unique[0])
            return self
        self.estimator.fit(features, target)
        self.constant_probability = None
        return self

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        if self.constant_probability is not None:
            return np.full(len(frame), self.constant_probability, dtype=float)
        features = self._transform(frame)
        return self.estimator.predict_proba(features)[:, 1]

    def _transform(self, frame: pd.DataFrame) -> object:
        left = self.vectorizer.transform(frame["context_a"].fillna("").astype(str))
        right = self.vectorizer.transform(frame["context_b"].fillna("").astype(str))
        return left - right
