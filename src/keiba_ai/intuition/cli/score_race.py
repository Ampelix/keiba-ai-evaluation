from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from keiba_ai.intuition.model.score_intuition import score_race_dataframe, write_intuition_scores


def run_score_race(
    *,
    race_id: str,
    horse_context_csv: str,
    race_context_csv: str,
    output_path: str,
    memory_path: str | None = None,
    top_k: int = 10,
) -> int:
    horse_context = pd.read_csv(horse_context_csv, dtype={"race_id": str, "horse_id": str})
    race_context = pd.read_csv(race_context_csv, dtype={"race_id": str})
    horse_slice = horse_context[horse_context["race_id"].astype(str) == str(race_id)].copy()
    race_slice = race_context[race_context["race_id"].astype(str) == str(race_id)].copy()
    rows = score_race_dataframe(
        race_context=race_slice,
        horse_context=horse_slice,
        memory_path=memory_path,
        top_k=top_k,
    )
    write_intuition_scores(rows, output_path)
    summary_path = Path(output_path).with_suffix(".summary.json")
    summary_path.write_text(
        json.dumps(
            {
                "race_id": race_id,
                "rows": len(rows),
                "output_path": str(output_path),
                "memory_used": memory_path is not None,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return len(rows)
