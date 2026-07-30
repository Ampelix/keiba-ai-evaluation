from __future__ import annotations

import pandas as pd

TRACK_BIAS_BUCKETS = ("inside+", "outside+", "front+", "closer+", "neutral")


def course_distance_similarity(course_a: str | None, course_b: str | None, distance_a: int | None, distance_b: int | None) -> float:
    course_score = 1.0 if course_a and course_b and course_a == course_b else 0.6
    if distance_a is None or distance_b is None:
        return float(course_score * 0.6)
    distance_score = max(0.0, 1.0 - abs(distance_a - distance_b) / 800.0)
    return float(course_score * distance_score)


def categorical_bias_score(values: pd.Series, positive_prefix: str, negative_prefix: str) -> float:
    positives = values.fillna("").astype(str).str.startswith(positive_prefix).mean()
    negatives = values.fillna("").astype(str).str.startswith(negative_prefix).mean()
    return float(positives - negatives)
