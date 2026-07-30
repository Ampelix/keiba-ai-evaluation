from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from keiba_ai.intuition.model.train_embeddings import train_and_store_embeddings


def run_build_memory(
    *,
    horse_context_csv: str,
    race_context_csv: str,
    memory_path: str,
    output_summary: str,
) -> dict[str, int]:
    horse_context = pd.read_csv(horse_context_csv, dtype={"race_id": str, "horse_id": str})
    race_context = pd.read_csv(race_context_csv, dtype={"race_id": str})
    counts = train_and_store_embeddings(memory_path=memory_path, horse_context=horse_context, race_context=race_context)
    Path(output_summary).parent.mkdir(parents=True, exist_ok=True)
    Path(output_summary).write_text(json.dumps(counts, indent=2), encoding="utf-8")
    return counts
