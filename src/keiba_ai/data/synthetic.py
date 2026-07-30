from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from keiba_ai.data.contracts import TABLE_COLUMNS, write_csv_examples


TOKYO = "Asia/Tokyo"
COURSES = ["Tokyo", "Nakayama", "Kyoto", "Hanshin"]
SURFACES = ["turf", "dirt"]
GOINGS = ["firm", "good", "yielding"]
STYLES = ["front", "stalk", "mid", "closer"]
RACE_NAMES = ["Spring Cup", "Autumn Mile", "River Stakes", "Sunset Handicap"]


@dataclass
class SyntheticDataset:
    tables: dict[str, pd.DataFrame]

    def write(self, base_dir: str | Path) -> None:
        root = Path(base_dir)
        root.mkdir(parents=True, exist_ok=True)
        for name, frame in self.tables.items():
            frame.to_csv(root / f"{name}.csv", index=False)
            frame.to_parquet(root / f"{name}.parquet", index=False)
        write_csv_examples(root / "contract_examples")


def _utc(ts: pd.Timestamp) -> pd.Timestamp:
    if ts.tzinfo is None:
        return ts.tz_localize(TOKYO).tz_convert("UTC")
    return ts.tz_convert("UTC")


def generate_synthetic_dataset(
    start_year: int = 2018,
    end_year: int = 2024,
    races_per_year: int = 18,
    horses_per_race: int = 12,
    seed: int = 42,
) -> SyntheticDataset:
    rng = np.random.default_rng(seed)
    horse_count = max(horses_per_race + 4, races_per_year * horses_per_race // 2)
    horse_ids = [f"H{idx:04d}" for idx in range(horse_count)]
    horse_latent = {
        horse_id: {
            "ability": float(rng.normal(0.0, 1.0)),
            "distance_pref": float(rng.choice([1200, 1600, 2000])),
            "surface_pref": str(rng.choice(SURFACES)),
            "style": str(rng.choice(STYLES, p=[0.2, 0.3, 0.3, 0.2])),
            "consistency": float(rng.uniform(0.3, 1.0)),
        }
        for horse_id in horse_ids
    }
    horses_rows: list[dict[str, object]] = []
    races_rows: list[dict[str, object]] = []
    entries_rows: list[dict[str, object]] = []
    past_runs_rows: list[dict[str, object]] = []
    sectionals_rows: list[dict[str, object]] = []
    odds_rows: list[dict[str, object]] = []
    track_rows: list[dict[str, object]] = []
    results_rows: list[dict[str, object]] = []
    race_history: list[dict[str, object]] = []

    for idx, horse_id in enumerate(horse_ids):
        birth = _utc(pd.Timestamp(f"{2014 + idx % 4}-03-{(idx % 27) + 1:02d} 09:00"))
        horses_rows.append(
            {
                "horse_id": horse_id,
                "birth_date": birth,
                "sex": "M" if idx % 2 == 0 else "F",
                "sire_id": f"S{idx % 20:03d}",
                "dam_id": f"D{idx % 25:03d}",
                "damsire_id": f"DS{idx % 30:03d}",
                "event_time": birth,
                "available_at": birth,
                "ingested_at": birth + pd.Timedelta(days=1),
                "source_id": "synthetic",
            }
        )

    for year in range(start_year, end_year + 1):
        for race_index in range(races_per_year):
            race_day = pd.Timestamp(year=year, month=(race_index % 11) + 1, day=((race_index * 3) % 24) + 1, hour=15, minute=35)
            post_time = _utc(race_day)
            race_id = f"R{year}{race_index + 1:04d}"
            course = str(rng.choice(COURSES))
            surface = str(rng.choice(SURFACES, p=[0.65, 0.35]))
            distance = int(rng.choice([1200, 1400, 1600, 1800, 2000]))
            going = str(rng.choice(GOINGS, p=[0.45, 0.35, 0.2]))
            field = horses_per_race + int(rng.integers(-2, 3))
            field = max(8, field)
            race_name = str(rng.choice(RACE_NAMES))
            available_at = post_time - pd.Timedelta(hours=12)
            selected = list(rng.choice(horse_ids, size=field, replace=False))
            pace_pressure = sum(1 for horse_id in selected if horse_latent[horse_id]["style"] == "front")
            track_bias = float(rng.normal(0.0, 0.2))
            races_rows.append(
                {
                    "race_id": race_id,
                    "race_name": race_name,
                    "race_date": post_time.normalize(),
                    "post_time": post_time,
                    "course": course,
                    "surface": surface,
                    "distance_m": distance,
                    "going": going,
                    "weather": str(rng.choice(["sunny", "cloudy", "rain"])),
                    "race_class": str(rng.choice(["G3", "Listed", "Open", "Allowance"])),
                    "age_condition": "3up",
                    "sex_condition": "open",
                    "weight_rule": "set_weight",
                    "field_size": field,
                    "event_time": post_time,
                    "available_at": available_at,
                    "ingested_at": available_at + pd.Timedelta(minutes=5),
                    "source_id": "synthetic",
                }
            )
            track_rows.append(
                {
                    "race_id": race_id,
                    "course": course,
                    "surface": surface,
                    "distance_m": distance,
                    "race_time": float(rng.normal(95.0 if surface == "turf" else 99.0, 3.0)),
                    "pace_features": "fast" if pace_pressure >= 3 else "normal",
                    "inside_outside_features": "inside+" if track_bias < -0.1 else "outside+" if track_bias > 0.1 else "neutral",
                    "front_closer_features": "front+" if pace_pressure <= 1 else "closer+" if pace_pressure >= 4 else "neutral",
                    "event_time": post_time - pd.Timedelta(minutes=20),
                    "available_at": post_time - pd.Timedelta(minutes=5),
                    "ingested_at": post_time - pd.Timedelta(minutes=4),
                    "source_id": "synthetic",
                }
            )
            scores: list[tuple[str, float]] = []
            for draw, horse_id in enumerate(selected, start=1):
                latent = horse_latent[horse_id]
                age = max(2, year - pd.Timestamp(latent.get("birth_year", 2017)).year if False else 3 + (draw % 4))
                style = str(latent["style"])
                ability_value = float(cast(float, latent["ability"]))
                surface_pref = str(latent["surface_pref"])
                distance_pref = float(cast(float, latent["distance_pref"]))
                surface_bonus = 0.6 if surface_pref == surface else -0.25
                distance_bonus = -abs(float(distance) - distance_pref) / 600.0
                pace_bonus = 0.35 if style == "front" and pace_pressure <= 1 else -0.35 if style == "front" and pace_pressure >= 4 else 0.2 if style == "closer" and pace_pressure >= 4 else 0.0
                form_bonus = float(rng.normal(0.0, 0.45))
                score = float(ability_value + surface_bonus + distance_bonus + pace_bonus + form_bonus)
                scores.append((horse_id, score))
                entries_rows.append(
                    {
                        "race_id": race_id,
                        "horse_id": horse_id,
                        "gate": int((draw - 1) // 2 + 1),
                        "horse_number": draw,
                        "carried_weight": 54.0 + (draw % 4),
                        "jockey_id": f"J{draw % 30:03d}",
                        "trainer_id": f"T{draw % 20:03d}",
                        "age": age,
                        "sex": "M" if draw % 2 == 0 else "F",
                        "declared_running_style": style,
                        "event_time": post_time,
                        "available_at": available_at,
                        "ingested_at": available_at + pd.Timedelta(minutes=5),
                        "source_id": "synthetic",
                    }
                )
                base_odds = max(1.2, 15.0 - score * 3.0 + float(rng.normal(0.0, 1.0)))
                for mins in [180, 30, 5, -10]:
                    observed = post_time - pd.Timedelta(minutes=mins)
                    odds_rows.append(
                        {
                            "race_id": race_id,
                            "horse_id": horse_id,
                            "odds_type": "win",
                            "odds": round(base_odds + float(rng.normal(0.0, 0.8)), 2),
                            "observed_at": observed,
                            "event_time": observed,
                            "available_at": observed + pd.Timedelta(minutes=1),
                            "ingested_at": observed + pd.Timedelta(minutes=2),
                            "source_id": "synthetic",
                        }
                    )
            ordering = sorted(scores, key=lambda item: item[1], reverse=True)
            for finish_position, (horse_id, score) in enumerate(ordering, start=1):
                finish_time = 94.0 + finish_position * 0.18 + float(rng.normal(0.0, 0.18))
                result_available = post_time + pd.Timedelta(minutes=8)
                results_rows.append(
                    {
                        "race_id": race_id,
                        "horse_id": horse_id,
                        "finish_position": finish_position,
                        "finish_time": round(finish_time, 3),
                        "disqualified": False,
                        "event_time": post_time,
                        "available_at": result_available,
                        "ingested_at": result_available + pd.Timedelta(minutes=1),
                        "source_id": "synthetic",
                    }
                )
                past_runs_rows.append(
                    {
                        "race_id": race_id,
                        "horse_id": horse_id,
                        "finish_position": finish_position,
                        "finish_time": round(finish_time, 3),
                        "margin": round((finish_position - 1) * 0.15, 3),
                        "final_odds": round(max(1.1, 15.0 - score * 2.5), 2),
                        "popularity_rank": min(finish_position + int(rng.integers(-2, 3)), field),
                        "carried_weight": 54.0 + (finish_position % 4),
                        "jockey_id": f"J{finish_position % 30:03d}",
                        "gate": int((finish_position - 1) // 2 + 1),
                        "passing_positions": f"{max(1, finish_position - 1)}-{finish_position}",
                        "event_time": post_time,
                        "available_at": result_available,
                        "ingested_at": result_available + pd.Timedelta(minutes=1),
                        "source_id": "synthetic",
                    }
                )
                if rng.random() > 0.12:
                    for split_index in range(1, 5):
                        sectionals_rows.append(
                            {
                                "race_id": race_id,
                                "horse_id": horse_id,
                                "split_index": split_index,
                                "split_distance_m": distance // 4,
                                "elapsed_time": round(22.0 * split_index + float(rng.normal(0.0, 0.2)), 3),
                                "split_time": round(22.0 + float(rng.normal(0.0, 0.2)), 3),
                                "position": min(field, max(1, finish_position + int(rng.integers(-2, 3)))),
                                "event_time": post_time,
                                "available_at": result_available,
                                "ingested_at": result_available + pd.Timedelta(minutes=1),
                                "source_id": "synthetic",
                            }
                        )
            race_history.append({"race_id": race_id, "post_time": post_time, "field_size": field})

    tables = {
        "races": pd.DataFrame(races_rows, columns=TABLE_COLUMNS["races"]),
        "entries": pd.DataFrame(entries_rows, columns=TABLE_COLUMNS["entries"]),
        "horses": pd.DataFrame(horses_rows, columns=TABLE_COLUMNS["horses"]),
        "past_runs": pd.DataFrame(past_runs_rows, columns=TABLE_COLUMNS["past_runs"]),
        "sectionals": pd.DataFrame(sectionals_rows, columns=TABLE_COLUMNS["sectionals"]),
        "odds_snapshots": pd.DataFrame(odds_rows, columns=TABLE_COLUMNS["odds_snapshots"]),
        "track_observations": pd.DataFrame(track_rows, columns=TABLE_COLUMNS["track_observations"]),
        "race_results": pd.DataFrame(results_rows, columns=TABLE_COLUMNS["race_results"]),
    }
    return SyntheticDataset(tables=tables)
