from __future__ import annotations

import pandas as pd


def summarize_race(sub: pd.DataFrame) -> dict[str, object]:
    return {
        "race_id": str(sub["target_race_id"].iloc[0]) if not sub.empty else "",
        "field_size": int(sub["horse_id"].nunique()) if "horse_id" in sub.columns else len(sub),
        "top_pure_score": float(pd.to_numeric(sub.get("pure_rank_score"), errors="coerce").max()) if not sub.empty else 0.0,
    }
