from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from keiba_ai.schemas.race import RaceSnapshot

STYLE_ORDER = ["front", "stalk", "mid", "closer"]


def _ability_lookup(past_runs: pd.DataFrame) -> pd.Series:
    if past_runs.empty:
        return pd.Series(dtype="float64")
    work = past_runs.copy()
    finish = pd.to_numeric(work["finish_position"], errors="coerce").clip(lower=1.0, upper=18.0)
    score = (12.0 - finish) / 12.0
    return score.groupby(work["horse_id"]).mean()


def build_race_signature_frame(training_data: dict[str, pd.DataFrame], include_market: bool) -> pd.DataFrame:
    races = training_data["races"].copy()
    entries = training_data["entries"].copy()
    past_runs = training_data.get("past_runs", pd.DataFrame()).copy()
    odds = training_data.get("odds_snapshots", pd.DataFrame()).copy()
    if races.empty or entries.empty:
        return pd.DataFrame()
    ability_lookup = _ability_lookup(past_runs)
    ability_mean = pd.to_numeric(ability_lookup, errors="coerce").dropna().mean()
    ability_default = float(ability_mean) if pd.notna(ability_mean) else 0.0
    entry_work = entries.copy()
    entry_work["ability_proxy"] = entry_work["horse_id"].map(ability_lookup).fillna(ability_default)
    grouped = entry_work.groupby("race_id").agg(
        entry_count=("horse_id", "count"),
        mean_ability=("ability_proxy", "mean"),
        ability_std=("ability_proxy", "std"),
        top_ability=("ability_proxy", "max"),
        front_count=("declared_running_style", lambda s: int((s == "front").sum())),
        stalk_count=("declared_running_style", lambda s: int((s == "stalk").sum())),
        closer_count=("declared_running_style", lambda s: int((s == "closer").sum())),
        gate_mean=("gate", "mean"),
        gate_std=("gate", "std"),
    )
    grouped["ability_std"] = grouped["ability_std"].fillna(0.0)
    grouped["gate_std"] = grouped["gate_std"].fillna(0.0)
    grouped["top_ability_share"] = grouped["top_ability"] / grouped["mean_ability"].replace(0.0, np.nan)
    grouped["pace_pressure"] = grouped["front_count"] / grouped["entry_count"].clip(lower=1)
    grouped["style_entropy"] = grouped.apply(
        lambda row: float(
            -sum(
                prob * np.log(max(prob, 1e-8))
                for prob in [
                    row["front_count"] / max(1, row["entry_count"]),
                    row["stalk_count"] / max(1, row["entry_count"]),
                    (row["entry_count"] - row["front_count"] - row["stalk_count"] - row["closer_count"]) / max(1, row["entry_count"]),
                    row["closer_count"] / max(1, row["entry_count"]),
                ]
                if prob > 0
            )
        ),
        axis=1,
    )
    frame = races.merge(grouped, on="race_id", how="left")
    frame["field_size"] = pd.to_numeric(frame["field_size"], errors="coerce").fillna(frame["entry_count"]).fillna(0)
    frame["mean_ability"] = frame["mean_ability"].fillna(0.0)
    frame["ability_std"] = frame["ability_std"].fillna(0.0)
    frame["top_ability_share"] = frame["top_ability_share"].replace([np.inf, -np.inf], np.nan).fillna(1.0)
    frame["pace_pressure"] = frame["pace_pressure"].fillna(0.0)
    frame["style_entropy"] = frame["style_entropy"].fillna(0.0)
    frame["gate_mean"] = frame["gate_mean"].fillna(0.0)
    frame["gate_std"] = frame["gate_std"].fillna(0.0)
    if include_market and not odds.empty:
        odds = odds.reset_index(drop=True)
        odds["_observed_sort_key"] = pd.to_datetime(odds["observed_at"], utc=True, errors="coerce").astype("int64")
        odds = odds.iloc[np.argsort(odds["_observed_sort_key"].to_numpy(copy=True), kind="stable")].reset_index(drop=True)
        latest = odds.drop_duplicates(subset=["race_id", "horse_id"], keep="last").drop(columns="_observed_sort_key", errors="ignore")
        latest["implied"] = 1.0 / pd.to_numeric(latest["odds"], errors="coerce").clip(lower=1.01)
        latest["prob"] = latest["implied"] / latest.groupby("race_id")["implied"].transform("sum")
        market_group = latest.groupby("race_id").agg(
            market_concentration=("prob", "std"),
            favorite_probability=("prob", "max"),
        )
        frame = frame.merge(market_group, on="race_id", how="left")
    else:
        frame["market_concentration"] = 0.0
        frame["favorite_probability"] = 0.0
    frame["market_concentration"] = frame["market_concentration"].fillna(0.0)
    frame["favorite_probability"] = frame["favorite_probability"].fillna(0.0)
    return frame


def build_snapshot_race_signature(
    race_snapshot: RaceSnapshot,
    ability_scores: dict[str, float],
    include_market: bool,
) -> dict[str, object]:
    styles = [entry.declared_running_style or "mid" for entry in race_snapshot.entries]
    style_counts = Counter(styles)
    ability_values = pd.Series([ability_scores.get(entry.horse_id, 0.0) for entry in race_snapshot.entries], dtype="float64")
    signature: dict[str, object] = {
        "course": race_snapshot.race.course,
        "surface": race_snapshot.race.surface,
        "distance_m": race_snapshot.race.distance_m,
        "going": race_snapshot.race.going or "unknown",
        "race_class": race_snapshot.race.race_class or "unknown",
        "field_size": len(race_snapshot.entries),
        "mean_ability": float(ability_values.mean()) if not ability_values.empty else 0.0,
        "ability_std": float(ability_values.std(skipna=True)) if len(ability_values) > 1 else 0.0,
        "top_ability_share": float(ability_values.max() / max(1e-6, ability_values.mean())) if not ability_values.empty else 1.0,
        "front_count": int(style_counts.get("front", 0)),
        "stalk_count": int(style_counts.get("stalk", 0)),
        "closer_count": int(style_counts.get("closer", 0)),
        "pace_pressure": float(style_counts.get("front", 0) / max(1, len(race_snapshot.entries))),
        "style_entropy": float(
            -sum(
                prob * np.log(max(prob, 1e-8))
                for prob in [count / max(1, len(race_snapshot.entries)) for count in style_counts.values()]
                if prob > 0
            )
        ),
        "gate_mean": float(pd.Series([entry.gate for entry in race_snapshot.entries], dtype="float64").mean(skipna=True) or 0.0),
        "gate_std": float(pd.Series([entry.gate for entry in race_snapshot.entries], dtype="float64").std(skipna=True) or 0.0),
    }
    if include_market:
        odds = pd.DataFrame(
            [
                {"horse_id": item.horse_id, "odds": item.odds, "observed_at": item.observed_at}
                for item in race_snapshot.odds_snapshots
                if item.odds_type == "win"
            ]
        )
        if odds.empty:
            signature["market_concentration"] = 0.0
            signature["favorite_probability"] = 0.0
        else:
            odds = odds.reset_index(drop=True)
            odds["_observed_sort_key"] = pd.to_datetime(odds["observed_at"], utc=True, errors="coerce").astype("int64")
            odds = odds.iloc[np.argsort(odds["_observed_sort_key"].to_numpy(copy=True), kind="stable")].reset_index(drop=True)
            odds = odds.drop_duplicates(subset=["horse_id"], keep="last").drop(columns="_observed_sort_key", errors="ignore")
            implied = 1.0 / pd.to_numeric(odds["odds"], errors="coerce").clip(lower=1.01)
            probs = implied / implied.sum()
            signature["market_concentration"] = float(probs.std(skipna=True))
            signature["favorite_probability"] = float(probs.max(skipna=True))
    return signature
