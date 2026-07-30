from __future__ import annotations

import argparse
from collections import defaultdict, deque
from pathlib import Path

import pandas as pd

from keiba_ai.review_ai.common import (
    distance_band,
    field_size_band,
    load_artifact_frame,
    review_root,
    save_artifact_frame,
)
from keiba_ai.review_ai.race_class_normalization import normalize_race_class


def _shrunk_rate(success: float, count: float, prior: float, strength: float = 8.0) -> float:
    return float((success + strength * prior) / (count + strength))


def _mean(values: deque[float]) -> float | None:
    if not values:
        return None
    return float(sum(values) / len(values))


def _mean_diff(values: deque[float]) -> float | None:
    if len(values) < 2:
        return None
    items = list(values)
    deltas = [items[idx] - items[idx - 1] for idx in range(1, len(items))]
    return float(sum(deltas) / len(deltas))


def build_horse_profile_features(output_dir: str | Path) -> pd.DataFrame:
    review = load_artifact_frame(output_dir, "review_dataset_v1", low_memory=False)
    review["race_id"] = review["race_id"].astype(str)
    review["horse_id"] = review["horse_id"].astype(str)
    review["race_date"] = pd.to_datetime(review["race_date"], utc=True, errors="coerce")
    races = pd.read_parquet("artifacts/keiba_ai/realdata_full/adapted/races.parquet").copy()
    results = pd.read_parquet("artifacts/keiba_ai/realdata_full/adapted/race_results.parquet").copy()
    races["race_id"] = races["race_id"].astype(str)
    results["race_id"] = results["race_id"].astype(str)
    results["horse_id"] = results["horse_id"].astype(str)
    history = results.merge(
        races[["race_id", "race_date", "course", "surface", "distance_m", "going", "field_size", "race_class"]],
        on="race_id",
        how="left",
    )
    history["race_date"] = pd.to_datetime(history["race_date"], utc=True, errors="coerce")
    history["distance_band"] = history["distance_m"].map(distance_band)
    history["field_size_band"] = history["field_size"].map(field_size_band)
    history["race_class_normalized"] = history.apply(
        lambda row: normalize_race_class(row["race_class"], None),
        axis=1,
    )
    finish_position = pd.to_numeric(history["finish_position"], errors="coerce")
    history["is_win"] = finish_position.eq(1).fillna(False).astype(int)
    history["is_top3"] = finish_position.le(3).fillna(False).astype(int)
    history["speed_proxy"] = -pd.to_numeric(history["finish_time"], errors="coerce") / pd.to_numeric(history["distance_m"], errors="coerce").clip(lower=1)
    history = history.sort_values(["horse_id", "race_date", "race_id"]).reset_index(drop=True)

    rows: list[dict[str, object]] = []
    global_top3_prior = float(history["is_top3"].mean()) if not history.empty else 0.2
    global_win_prior = float(history["is_win"].mean()) if not history.empty else 0.06
    for horse_id, group in history.groupby("horse_id", sort=False):
        total_count = 0
        total_top3 = 0
        total_win = 0
        last_date = None
        recent_finish: deque[float] = deque(maxlen=5)
        recent_speed: deque[float] = deque(maxlen=5)
        by_surface: defaultdict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
        by_distance: defaultdict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
        by_going: defaultdict[str, list[int]] = defaultdict(lambda: [0, 0])
        by_course: defaultdict[str, list[int]] = defaultdict(lambda: [0, 0])
        by_field: defaultdict[str, list[int]] = defaultdict(lambda: [0, 0])
        by_class: defaultdict[str, list[int]] = defaultdict(lambda: [0, 0])
        by_freshness: defaultdict[str, list[int]] = defaultdict(lambda: [0, 0])
        for row in group.itertuples(index=False):
            rotation_days: int | None = None if last_date is None or pd.isna(row.race_date) else int((row.race_date - last_date).days)
            if rotation_days is None:
                freshness_bucket = "first_start"
            elif rotation_days <= 21:
                freshness_bucket = "short"
            elif rotation_days <= 84:
                freshness_bucket = "normal"
            else:
                freshness_bucket = "fresh"
            surface_key = str(row.surface)
            distance_key = str(row.distance_band)
            going_key = str(row.going)
            course_key = str(row.course)
            field_key = str(row.field_size_band)
            class_key = str(row.race_class_normalized)
            surface_top3 = _shrunk_rate(by_surface[surface_key][0], by_surface[surface_key][1], global_top3_prior)
            surface_win = _shrunk_rate(by_surface[surface_key][2], by_surface[surface_key][1], global_win_prior)
            distance_top3 = _shrunk_rate(by_distance[distance_key][0], by_distance[distance_key][1], global_top3_prior)
            distance_win = _shrunk_rate(by_distance[distance_key][2], by_distance[distance_key][1], global_win_prior)
            going_top3 = _shrunk_rate(by_going[going_key][0], by_going[going_key][1], global_top3_prior)
            course_top3 = _shrunk_rate(by_course[course_key][0], by_course[course_key][1], global_top3_prior)
            field_top3 = _shrunk_rate(by_field[field_key][0], by_field[field_key][1], global_top3_prior)
            class_top3 = _shrunk_rate(by_class[class_key][0], by_class[class_key][1], global_top3_prior)
            freshness_top3 = _shrunk_rate(by_freshness[freshness_bucket][0], by_freshness[freshness_bucket][1], global_top3_prior)
            recent_form_trend = _mean_diff(recent_finish)
            recent_finish_mean = _mean(recent_finish)
            recent_speed_proxy_mean = _mean(recent_speed)
            seen_components = sum(
                int(key in mapping and mapping[key][1] > 0)
                for key, mapping in [
                    (surface_key, by_surface),
                    (distance_key, by_distance),
                    (going_key, by_going),
                    (course_key, by_course),
                    (field_key, by_field),
                    (class_key, by_class),
                ]
            )
            unseen_condition_score = float(1.0 - seen_components / 6.0)
            condition_match_score = float(
                pd.Series([surface_top3, distance_top3, going_top3, course_top3, field_top3, class_top3, freshness_top3]).mean()
            )
            rows.append(
                {
                    "race_id": str(row.race_id),
                    "horse_id": str(horse_id),
                    "horse_surface_win_rate_prior": surface_win,
                    "horse_surface_top3_rate_prior": surface_top3,
                    "horse_distance_band_win_rate_prior": distance_win,
                    "horse_distance_band_top3_rate_prior": distance_top3,
                    "horse_going_top3_rate_prior": going_top3,
                    "horse_course_top3_rate_prior": course_top3,
                    "horse_field_size_band_top3_rate_prior": field_top3,
                    "horse_class_level_top3_rate_prior": class_top3,
                    "horse_rotation_days": rotation_days,
                    "horse_freshness_bucket": freshness_bucket,
                    "horse_freshness_top3_rate_prior": freshness_top3,
                    "horse_recent_form_trend": recent_form_trend,
                    "horse_recent_finish_mean": recent_finish_mean,
                    "horse_recent_speed_proxy_mean": recent_speed_proxy_mean,
                    "horse_condition_match_score": condition_match_score,
                    "horse_unseen_condition_score": unseen_condition_score,
                    "horse_profile_sample_size": total_count,
                    "horse_profile_uncertainty": float(max(0.0, 1.0 - min(total_count, 12) / 12.0)),
                }
            )
            total_count += 1
            total_top3 += int(row.is_top3)
            total_win += int(row.is_win)
            by_surface[surface_key][0] += int(row.is_top3)
            by_surface[surface_key][1] += 1
            by_surface[surface_key][2] += int(row.is_win)
            by_distance[distance_key][0] += int(row.is_top3)
            by_distance[distance_key][1] += 1
            by_distance[distance_key][2] += int(row.is_win)
            by_going[going_key][0] += int(row.is_top3)
            by_going[going_key][1] += 1
            by_course[course_key][0] += int(row.is_top3)
            by_course[course_key][1] += 1
            by_field[field_key][0] += int(row.is_top3)
            by_field[field_key][1] += 1
            by_class[class_key][0] += int(row.is_top3)
            by_class[class_key][1] += 1
            by_freshness[freshness_bucket][0] += int(row.is_top3)
            by_freshness[freshness_bucket][1] += 1
            if pd.notna(row.finish_position):
                recent_finish.append(float(row.finish_position))
            if pd.notna(row.speed_proxy):
                recent_speed.append(float(row.speed_proxy))
            last_date = row.race_date
    profile = pd.DataFrame(rows)
    target = review[["race_id", "horse_id"]].drop_duplicates()
    profile = target.merge(profile, on=["race_id", "horse_id"], how="left")
    out_root = review_root(output_dir)
    save_artifact_frame(profile, out_root, "horse_profile_features_v1")
    return profile


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="artifacts/review_ai_v1")
    args = parser.parse_args()
    frame = build_horse_profile_features(args.output_dir)
    print({"rows": int(len(frame)), "coverage": float(frame["horse_condition_match_score"].notna().mean())})


if __name__ == "__main__":
    main()
