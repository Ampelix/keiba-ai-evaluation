from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from keiba_ai.data.repository import DataRepository


def load_observation_frame(path: str | Path | None) -> pd.DataFrame:
    if path is None:
        return pd.DataFrame()
    resolved = Path(path)
    if not resolved.exists():
        return pd.DataFrame()
    if resolved.suffix == ".parquet":
        frame = pd.read_parquet(resolved)
    else:
        frame = pd.read_csv(resolved, dtype={"race_id": str, "horse_id": str})
    if "race_id" in frame.columns:
        frame["race_id"] = frame["race_id"].astype(str)
    if "horse_id" in frame.columns:
        frame["horse_id"] = frame["horse_id"].astype(str)
    if "published_at" in frame.columns:
        frame["published_at"] = pd.to_datetime(frame["published_at"], utc=True, errors="coerce")
    return frame


def build_situation_cases(
    repository: DataRepository,
    *,
    from_date: str | None = None,
    to_date: str | None = None,
    observation_frame: pd.DataFrame | None = None,
    baseline_frame: pd.DataFrame | None = None,
) -> pd.DataFrame:
    races = repository.table("races")
    entries = repository.table("entries")
    past_runs = repository._prepared_tables.get("past_runs_enriched", repository.table("past_runs"))
    results = repository.table("race_results") if "race_results" in repository.tables else pd.DataFrame()
    odds = repository.table("odds_snapshots") if "odds_snapshots" in repository.tables else pd.DataFrame()

    if races.empty or entries.empty:
        return pd.DataFrame()

    races = races.copy()
    races["race_id"] = races["race_id"].astype(str)
    races["race_date"] = pd.to_datetime(races["race_date"], utc=True, errors="coerce")
    entries = entries.copy()
    entries["race_id"] = entries["race_id"].astype(str)
    entries["horse_id"] = entries["horse_id"].astype(str)
    if "declared_running_style" not in entries.columns:
        entries["declared_running_style"] = None

    if from_date is not None:
        races = races[races["race_date"].ge(pd.Timestamp(from_date, tz="UTC"))].copy()
    if to_date is not None:
        races = races[races["race_date"].le(pd.Timestamp(to_date, tz="UTC"))].copy()

    latest_odds = _latest_public_frame(odds)
    results_small = _results_frame(results)
    observations = observation_frame.copy() if observation_frame is not None else pd.DataFrame()
    baselines = baseline_frame.copy() if baseline_frame is not None else pd.DataFrame()
    if not baselines.empty:
        baselines["race_id"] = baselines["race_id"].astype(str)
        baselines["horse_id"] = baselines["horse_id"].astype(str)
        keep_cols = ["race_id", "horse_id"]
        for column in ["no_market_rank", "market_rank", "win_score", "baseline_model_name", "baseline_probability"]:
            if column in baselines.columns:
                keep_cols.append(column)
        baselines = baselines[keep_cols].drop_duplicates(subset=["race_id", "horse_id"], keep="first")

    merged = entries.merge(
        races[
            [
                "race_id",
                "race_date",
                "course",
                "surface",
                "distance_m",
                "going",
                "race_class",
                "field_size",
            ]
        ],
        on="race_id",
        how="inner",
    )
    if not latest_odds.empty:
        merged = merged.merge(latest_odds, on=["race_id", "horse_id"], how="left")
    if not results_small.empty:
        merged = merged.merge(results_small, on=["race_id", "horse_id"], how="left")
    if not baselines.empty:
        merged = merged.merge(baselines, on=["race_id", "horse_id"], how="left")

    rows: list[dict[str, object]] = []
    pace_by_race = _pace_context(entries)
    field_rank_lookup = _field_relative_lookup(merged)
    history = past_runs.copy()
    if not history.empty:
        history["horse_id"] = history["horse_id"].astype(str)
        history["race_id"] = history["race_id"].astype(str)
        history["race_date"] = pd.to_datetime(history["race_date"], utc=True, errors="coerce")

    for row in merged.to_dict(orient="records"):
        race_id = str(row["race_id"])
        horse_id = str(row["horse_id"])
        race_date = pd.Timestamp(row["race_date"])
        horse_history = history[history["horse_id"].eq(horse_id) & history["race_date"].lt(race_date)].sort_values("race_date", ascending=False).head(5) if not history.empty else pd.DataFrame()
        observation_slice = _observations_for_case(
            observations,
            race_id=race_id,
            horse_id=horse_id,
            race_date=race_date,
        )
        recent_features = _recent_runs_features(horse_history)
        external = _external_observation_features(observation_slice)
        field_relative = field_rank_lookup.get((race_id, horse_id), {})
        pace_context = pace_by_race.get(race_id, {})
        expected_position = {
            "declared_running_style": row.get("declared_running_style"),
            "front_count": pace_context.get("front_count"),
            "closer_count": pace_context.get("closer_count"),
        }
        current_features = {
            "surface": row.get("surface"),
            "distance_m": row.get("distance_m"),
            "going": row.get("going"),
            "course": row.get("course"),
            "field_size": row.get("field_size"),
            "race_class": row.get("race_class"),
            "age": row.get("age"),
            "sex": row.get("sex"),
        }
        class_context = {
            "race_class": row.get("race_class"),
            "recent_best_finish": recent_features.get("recent_best_finish"),
            "recent_avg_finish": recent_features.get("recent_avg_finish"),
        }
        rows.append(
            {
                "race_id": race_id,
                "horse_id": horse_id,
                "race_date": race_date,
                "current_race_features": json.dumps(current_features, ensure_ascii=False, default=str),
                "recent_runs_features": json.dumps(recent_features, ensure_ascii=False, default=str),
                "field_relative_features": json.dumps(field_relative, ensure_ascii=False, default=str),
                "expected_position_context": json.dumps(expected_position, ensure_ascii=False, default=str),
                "pace_context": json.dumps(pace_context, ensure_ascii=False, default=str),
                "class_strength_context": json.dumps(class_context, ensure_ascii=False, default=str),
                "popularity": row.get("public_rank"),
                "odds": row.get("odds"),
                "public_rank": row.get("public_rank"),
                "public_implied_prob": row.get("public_implied_prob"),
                "no_market_rank": row.get("no_market_rank"),
                "market_rank": row.get("market_rank"),
                "win_score": row.get("win_score"),
                "baseline_model_name": row.get("baseline_model_name"),
                "baseline_probability": row.get("baseline_probability"),
                "external_observations": json.dumps(external, ensure_ascii=False, default=str),
                "result_finish_position": row.get("finish_position"),
                "result_popularity": row.get("result_popularity"),
                "situation_text": _build_case_text(
                    horse_id=horse_id,
                    race_id=race_id,
                    current_features=current_features,
                    recent_features=recent_features,
                    field_relative=field_relative,
                    pace_context=pace_context,
                    external=external,
                ),
            }
        )
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame["race_id"] = frame["race_id"].astype(str)
        frame["horse_id"] = frame["horse_id"].astype(str)
    return frame


def save_situation_cases(frame: pd.DataFrame, output_path: str | Path) -> None:
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(target, index=False)


def _latest_public_frame(odds: pd.DataFrame) -> pd.DataFrame:
    if odds.empty:
        return pd.DataFrame(columns=["race_id", "horse_id", "odds", "public_rank", "public_implied_prob"])
    frame = odds.copy()
    frame["race_id"] = frame["race_id"].astype(str)
    frame["horse_id"] = frame["horse_id"].astype(str)
    if "odds_type" in frame.columns:
        frame = frame[frame["odds_type"].eq("win")].copy()
    frame["observed_at"] = pd.to_datetime(frame["observed_at"], utc=True, errors="coerce")
    frame = frame.sort_values(["race_id", "horse_id", "observed_at"])
    frame = frame.groupby(["race_id", "horse_id"], as_index=False).tail(1).copy()
    frame["odds"] = pd.to_numeric(frame["odds"], errors="coerce")
    frame["public_implied_prob"] = 1.0 / frame["odds"].clip(lower=1.01)
    frame["public_rank"] = frame.groupby("race_id")["odds"].rank(method="first", ascending=True)
    return frame[["race_id", "horse_id", "odds", "public_rank", "public_implied_prob"]]


def _results_frame(results: pd.DataFrame) -> pd.DataFrame:
    if results.empty:
        return pd.DataFrame(columns=["race_id", "horse_id", "finish_position"])
    frame = results.copy()
    frame["race_id"] = frame["race_id"].astype(str)
    frame["horse_id"] = frame["horse_id"].astype(str)
    frame["finish_position"] = pd.to_numeric(frame["finish_position"], errors="coerce")
    return frame[["race_id", "horse_id", "finish_position"]]


def _pace_context(entries: pd.DataFrame) -> dict[str, dict[str, object]]:
    output: dict[str, dict[str, object]] = {}
    for race_id, group in entries.groupby("race_id", sort=False):
        styles = group.get("declared_running_style")
        counter = Counter(styles.fillna("unknown").astype(str).tolist()) if styles is not None else Counter()
        output[str(race_id)] = {
            "front_count": int(counter.get("front", 0)),
            "stalk_count": int(counter.get("stalk", 0)),
            "mid_count": int(counter.get("mid", 0)),
            "closer_count": int(counter.get("closer", 0)),
            "style_entropy": float(_entropy(counter.values())),
        }
    return output


def _field_relative_lookup(frame: pd.DataFrame) -> dict[tuple[str, str], dict[str, object]]:
    lookup: dict[tuple[str, str], dict[str, object]] = {}
    for race_id, group in frame.groupby("race_id", sort=False):
        max_rank = pd.to_numeric(group.get("public_rank"), errors="coerce").max()
        for row in group.to_dict(orient="records"):
            popularity = row.get("public_rank")
            odds = row.get("odds")
            lookup[(str(race_id), str(row["horse_id"]))] = {
                "public_rank": popularity,
                "field_rank_pct": None if pd.isna(popularity) or pd.isna(max_rank) else float(popularity) / float(max_rank),
                "odds": odds,
            }
    return lookup


def _recent_runs_features(history: pd.DataFrame) -> dict[str, object]:
    if history.empty:
        return {
            "recent_run_count": 0,
            "recent_avg_finish": None,
            "recent_best_finish": None,
            "last_finish": None,
            "last_popularity": None,
            "distance_change_from_last": None,
        }
    finish = pd.to_numeric(history["finish_position"], errors="coerce")
    popularity = pd.to_numeric(history.get("popularity_rank"), errors="coerce")
    last = history.iloc[0]
    return {
        "recent_run_count": int(len(history)),
        "recent_avg_finish": float(finish.mean()) if finish.notna().any() else None,
        "recent_best_finish": float(finish.min()) if finish.notna().any() else None,
        "last_finish": None if pd.isna(last.get("finish_position")) else float(last["finish_position"]),
        "last_popularity": None if pd.isna(last.get("popularity_rank")) else float(last["popularity_rank"]),
        "recent_avg_popularity": float(popularity.mean()) if popularity.notna().any() else None,
        "last_course": last.get("course"),
        "last_surface": last.get("surface"),
        "last_distance_m": None if pd.isna(last.get("distance_m")) else int(last["distance_m"]),
        "recent_margin_mean": float(pd.to_numeric(history.get("margin"), errors="coerce").mean()) if "margin" in history.columns else None,
    }


def _observations_for_case(
    observations: pd.DataFrame,
    *,
    race_id: str,
    horse_id: str,
    race_date: pd.Timestamp,
) -> pd.DataFrame:
    if observations.empty:
        return observations
    frame = observations.copy()
    if "published_at" in frame.columns:
        published = pd.to_datetime(frame["published_at"], utc=True, errors="coerce")
        frame = frame[published.isna() | published.lt(race_date)].copy()
    race_match = frame["race_id"].astype(str).eq(race_id) if "race_id" in frame.columns else pd.Series(False, index=frame.index)
    horse_match = frame["horse_id"].astype(str).eq(horse_id) if "horse_id" in frame.columns else pd.Series(False, index=frame.index)
    validity = frame.get("time_validity")
    if validity is not None:
        validity_mask = validity.astype(str).isin(["pre_race", "timeless", "unknown"])
        frame = frame[validity_mask].copy()
    return frame[race_match | horse_match].copy()


def _external_observation_features(observations: pd.DataFrame) -> dict[str, object]:
    if observations.empty:
        return {"count": 0, "types": [], "latest_notes": []}
    type_counts = Counter(observations["observation_type"].astype(str).tolist())
    notes = observations.get("text", observations.get("observation_text")).astype(str).head(3).tolist()
    return {
        "count": int(len(observations)),
        "types": [{"type": key, "count": int(value)} for key, value in type_counts.items()],
        "latest_notes": notes,
    }


def _build_case_text(
    *,
    horse_id: str,
    race_id: str,
    current_features: dict[str, object],
    recent_features: dict[str, object],
    field_relative: dict[str, object],
    pace_context: dict[str, object],
    external: dict[str, object],
) -> str:
    parts = [
        f"horse={horse_id}",
        f"race={race_id}",
        f"surface={current_features.get('surface')}",
        f"distance={current_features.get('distance_m')}",
        f"course={current_features.get('course')}",
        f"class={current_features.get('race_class')}",
        f"field_size={current_features.get('field_size')}",
        f"public_rank={field_relative.get('public_rank')}",
        f"front_count={pace_context.get('front_count')}",
        f"closer_count={pace_context.get('closer_count')}",
        f"recent_avg_finish={recent_features.get('recent_avg_finish')}",
        f"last_finish={recent_features.get('last_finish')}",
        f"obs_count={external.get('count')}",
    ]
    latest_notes = external.get("latest_notes", [])
    if isinstance(latest_notes, list):
        parts.extend(str(note) for note in latest_notes[:2])
    return " ".join(str(part) for part in parts if part is not None)


def _entropy(values: Iterable[int]) -> float:
    import math

    counts = [value for value in values if value > 0]
    if not counts:
        return 0.0
    total = float(sum(counts))
    probs = [value / total for value in counts]
    return float(sum(-prob * math.log(prob) for prob in probs)) if probs else 0.0
