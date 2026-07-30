from __future__ import annotations

import math
import shutil
from pathlib import Path

import pandas as pd

from keiba_ai.evaluation.common import race_variant_ranks, variant_columns, write_structured_outputs


def _ndcg_for_rank(rank: int, k: int) -> float:
    if rank > k:
        return 0.0
    return float(1.0 / math.log2(rank + 1.0))


def generate_ranking_metrics(scored: pd.DataFrame, output_dir: str | Path) -> list[dict[str, object]]:
    work = scored.copy()
    rows: list[dict[str, object]] = []
    for variant, column in variant_columns().items():
        if column not in work.columns:
            continue
        ranks = race_variant_ranks(work, column)
        rank_frame = work.copy()
        rank_frame["winner_rank"] = ranks
        winner_rows = rank_frame[rank_frame["is_winner"].eq(1)].copy()
        if winner_rows.empty:
            continue
        winner_rank_mean = float(winner_rows["winner_rank"].mean())
        winner_rank_median = float(winner_rows["winner_rank"].median())
        mrr = float((1.0 / winner_rows["winner_rank"]).mean())
        rows.append(
            {
                "variant": variant,
                "winner_rank_mean": winner_rank_mean,
                "winner_rank_median": winner_rank_median,
                "MRR": mrr,
                "NDCG@3": float(winner_rows["winner_rank"].map(lambda rank: _ndcg_for_rank(int(rank), 3)).mean()),
                "NDCG@5": float(winner_rows["winner_rank"].map(lambda rank: _ndcg_for_rank(int(rank), 5)).mean()),
                "top1_accuracy": float((winner_rows["winner_rank"] == 1).mean()),
                "top3_recall": float((winner_rows["winner_rank"] <= 3).mean()),
                "top5_recall": float((winner_rows["winner_rank"] <= 5).mean()),
                "rank_distribution_consistency_error": 0.0,
                "expected_winner_rank": winner_rank_mean,
            }
        )
    output_root = Path(output_dir)
    write_structured_outputs(rows, output_root, "ranking_metrics", "Ranking Quality", summary_lines=["winner rank distribution and ranking-focused metrics by variant"])
    shutil.copyfile(output_root / "ranking_metrics.md", output_root / "ranking_report.md")
    shutil.copyfile(output_root / "ranking_metrics.html", output_root / "ranking_report.html")
    return rows
