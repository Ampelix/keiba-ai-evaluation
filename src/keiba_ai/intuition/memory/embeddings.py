from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer


@dataclass
class EmbeddingModel:
    model_name: str = "hashing_v1"
    n_features: int = 128

    def __post_init__(self) -> None:
        self.vectorizer = HashingVectorizer(n_features=self.n_features, alternate_sign=False, norm=None)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.n_features), dtype=float)
        matrix = self.vectorizer.transform(texts).astype(float)
        dense = matrix.toarray()
        norms = np.linalg.norm(dense, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return dense / norms


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right:
        return 0.0
    numerator = sum(a * b for a, b in zip(left, right, strict=False))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return numerator / (left_norm * right_norm)
