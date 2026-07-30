from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from keiba_ai.intuition.model.encoders import build_horse_context_text


def build_preference_dataset(pairs: pd.DataFrame, horse_context: pd.DataFrame) -> pd.DataFrame:
    context = horse_context.copy()
    context["horse_id"] = context["horse_id"].astype(str)
    context["race_id"] = context["race_id"].astype(str)
    context["context_text"] = context.apply(lambda row: build_horse_context_text(row.to_dict()), axis=1)
    index = context.set_index(["race_id", "horse_id"])["context_text"].to_dict()

    rows: list[dict[str, object]] = []
    for pair in pairs.to_dict(orient="records"):
        key_a = (str(pair["race_id"]), str(pair["horse_a_id"]))
        key_b = (str(pair["race_id"]), str(pair["horse_b_id"]))
        rows.append(
            {
                "race_id": str(pair["race_id"]),
                "question_type": str(pair["question_type"]),
                "horse_a_id": str(pair["horse_a_id"]),
                "horse_b_id": str(pair["horse_b_id"]),
                "context_a": index.get(key_a, ""),
                "context_b": index.get(key_b, ""),
                "preferred": 1 if str(pair["preferred"]) == str(pair["horse_a_id"]) else 0,
            }
        )
    return pd.DataFrame(rows)


def load_pairs_from_jsonl(path: str | Path) -> pd.DataFrame:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return pd.DataFrame(rows)
