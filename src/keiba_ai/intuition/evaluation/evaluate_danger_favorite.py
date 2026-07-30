from __future__ import annotations

from pathlib import Path

import pandas as pd


def evaluate_danger_favorite(frame: pd.DataFrame, output_path: str | Path) -> pd.DataFrame:
    scored = frame.copy()
    scored["is_popular"] = pd.to_numeric(scored.get("popularity"), errors="coerce").fillna(99).le(4)
    scored["popular_bust"] = scored["is_popular"] & pd.to_numeric(scored.get("finish_position"), errors="coerce").fillna(99).gt(3)
    diagnosed = scored[scored["is_popular"]].sort_values("danger_favorite_score", ascending=False)
    top_slice = max(1, int(len(diagnosed) * 0.2)) if not diagnosed.empty else 0
    summary = pd.DataFrame(
        [
            {
                "rows": len(diagnosed),
                "top_quintile_rows": top_slice,
                "top_quintile_bust_rate": float(diagnosed.head(top_slice)["popular_bust"].mean()) if top_slice else 0.0,
                "overall_popular_bust_rate": float(diagnosed["popular_bust"].mean()) if not diagnosed.empty else 0.0,
            }
        ]
    )
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_path, index=False)
    return summary
