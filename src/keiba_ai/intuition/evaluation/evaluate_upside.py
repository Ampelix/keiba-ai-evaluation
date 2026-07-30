from __future__ import annotations

from pathlib import Path

import pandas as pd


def evaluate_hidden_upside(frame: pd.DataFrame, output_path: str | Path) -> pd.DataFrame:
    scored = frame.copy()
    scored["is_longshot_good_run"] = (
        pd.to_numeric(scored.get("popularity"), errors="coerce").fillna(99).ge(7)
        & pd.to_numeric(scored.get("finish_position"), errors="coerce").fillna(99).le(3)
    )
    scored = scored.sort_values("hidden_upside_score", ascending=False)
    top_slice = max(1, int(len(scored) * 0.1))
    summary = pd.DataFrame(
        [
            {
                "rows": len(scored),
                "top_decile_rows": top_slice,
                "top_decile_longshot_good_run_rate": float(scored.head(top_slice)["is_longshot_good_run"].mean()),
                "overall_longshot_good_run_rate": float(scored["is_longshot_good_run"].mean()),
            }
        ]
    )
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_path, index=False)
    return summary
