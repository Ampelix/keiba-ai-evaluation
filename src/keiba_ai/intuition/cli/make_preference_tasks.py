from __future__ import annotations

from pathlib import Path

import pandas as pd


def run_make_preference_tasks(
    *,
    horse_context_csv: str,
    output_csv: str,
    question_type: str = "hidden_upside",
) -> int:
    frame = pd.read_csv(horse_context_csv, dtype={"race_id": str, "horse_id": str})
    rows: list[dict[str, object]] = []
    for race_id, group in frame.groupby("race_id", sort=False):
        ordered = group.sort_values(["popularity", "horse_id"])
        records = ordered.to_dict(orient="records")
        for index in range(len(records) - 1):
            rows.append(
                {
                    "race_id": str(race_id),
                    "question_type": question_type,
                    "horse_a_id": str(records[index]["horse_id"]),
                    "horse_b_id": str(records[index + 1]["horse_id"]),
                    "preferred": str(records[index]["horse_id"]),
                    "labeler": "heuristic",
                    "confidence": 0.55,
                    "memo": "seeded by popularity ordering for later human relabel",
                }
            )
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_csv, index=False)
    return len(rows)
