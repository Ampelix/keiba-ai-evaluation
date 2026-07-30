from __future__ import annotations

from pathlib import Path

import pandas as pd

from keiba_intuition.db.repository import IntuitionRepository


def build_preference_tasks(
    intuition_repo: IntuitionRepository,
    *,
    race_id: str,
    artifact_root: str | Path,
) -> Path:
    cases = intuition_repo.load_cases_frame()
    if cases.empty:
        raise ValueError("no situation cases available")
    race_cases = cases[cases["race_id"].astype(str).eq(str(race_id))].copy()
    if race_cases.empty:
        raise ValueError(f"no cases for race_id={race_id}")
    score_columns = ["public_rank", "baseline_probability", "baseline_rank", "public_implied_prob"]
    for column in score_columns:
        if column in race_cases.columns:
            race_cases[column] = pd.to_numeric(race_cases[column], errors="coerce")
    race_cases = race_cases.sort_values(["public_rank", "baseline_probability"], ascending=[True, False])
    rows: list[dict[str, object]] = []
    top = race_cases.head(min(6, len(race_cases)))
    for left_index in range(len(top)):
        for right_index in range(left_index + 1, len(top)):
            left = top.iloc[left_index]
            right = top.iloc[right_index]
            rows.append(
                {
                    "race_id": race_id,
                    "question_type": "buyable_upside_vs_danger",
                    "horse_a_id": left["horse_id"],
                    "horse_b_id": right["horse_id"],
                    "horse_a_public_rank": left.get("public_rank"),
                    "horse_b_public_rank": right.get("public_rank"),
                    "horse_a_observation_count": _observation_count(left),
                    "horse_b_observation_count": _observation_count(right),
                    "prompt": f"どちらをより買える/危険と感じるか: {left['horse_id']} vs {right['horse_id']}",
                }
            )
    output = Path(artifact_root) / f"preference_tasks_{race_id}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
    return output


def _observation_count(row: pd.Series) -> int:
    value = str(row.get("external_observations", ""))
    return value.count("latest_notes")
