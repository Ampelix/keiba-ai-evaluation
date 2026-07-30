from __future__ import annotations

from pathlib import Path

import pandas as pd


def evaluate_retrieval(retrieval_rows: pd.DataFrame, output_path: str | Path) -> pd.DataFrame:
    summary = pd.DataFrame(
        [
            {
                "rows": len(retrieval_rows),
                "mean_similarity": float(pd.to_numeric(retrieval_rows.get("similarity"), errors="coerce").fillna(0.0).mean()),
                "max_similarity": float(pd.to_numeric(retrieval_rows.get("similarity"), errors="coerce").fillna(0.0).max()),
            }
        ]
    )
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_path, index=False)
    return summary
