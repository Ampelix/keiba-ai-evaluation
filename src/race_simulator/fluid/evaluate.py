from __future__ import annotations

import math

import numpy as np
import pandas as pd


def evaluate_patterns(pattern_summary: pd.DataFrame, horse_states: pd.DataFrame, top_ordered_n: int = 10, top_unordered_n: int = 20) -> dict[str, object]:
    actual = horse_states.copy()
    if "actual_finish_position" not in actual.columns:
        return {"evaluated": False, "reason": "actual_finish_position is missing"}
    actual["actual_finish_position"] = pd.to_numeric(actual["actual_finish_position"], errors="coerce")
    actual = actual[actual["actual_finish_position"].notna()].sort_values("actual_finish_position")
    if len(actual) < 3:
        return {"evaluated": False, "reason": "actual top3 is unavailable"}

    actual_top3 = actual.head(3)["horse_number"].astype(int).astype(str).tolist()
    actual_top5 = actual.head(5)["horse_number"].astype(int).astype(str).tolist()
    ordered3 = "-".join(actual_top3)
    unordered3 = "-".join(sorted(actual_top3, key=lambda x: int(x)))
    unordered5 = "-".join(sorted(actual_top5, key=lambda x: int(x)))

    top3_ordered = pattern_summary[pattern_summary["pattern_type"].eq("top3_ordered")].head(top_ordered_n)
    top3_unordered = pattern_summary[pattern_summary["pattern_type"].eq("top3_unordered")].head(top_unordered_n)
    top5_unordered = pattern_summary[pattern_summary["pattern_type"].eq("top5_unordered")].head(top_unordered_n)

    actual_set = set(actual_top3)
    covered_horses = set()
    for pattern in top3_unordered["pattern"].astype(str):
        covered_horses.update(pattern.split("-"))
    longshots = actual.head(3)[pd.to_numeric(actual.head(3).get("popularity"), errors="coerce").fillna(99).ge(6)]
    longshot_numbers = set(longshots["horse_number"].astype(int).astype(str))

    return {
        "evaluated": True,
        "actual_top3_ordered": ordered3,
        "actual_top3_unordered": unordered3,
        "actual_top5_unordered": unordered5,
        "top10_ordered_contains_actual_trifecta": bool(top3_ordered["pattern"].eq(ordered3).any()),
        "top20_unordered_contains_actual_trio": bool(top3_unordered["pattern"].eq(unordered3).any()),
        "top20_unordered_contains_actual_top5": bool(top5_unordered["pattern"].eq(unordered5).any()) if len(actual_top5) >= 5 else False,
        "actual_top3_coverage": len(actual_set & covered_horses) / 3.0,
        "longshot_pickup_rate": (len(longshot_numbers & covered_horses) / len(longshot_numbers)) if longshot_numbers else math.nan,
        "roi_simulation": _proxy_roi(top3_ordered, top3_unordered, actual, ordered3, unordered3),
    }


def _proxy_roi(top3_ordered: pd.DataFrame, top3_unordered: pd.DataFrame, actual: pd.DataFrame, ordered3: str, unordered3: str) -> dict[str, float]:
    odds_map = {
        str(int(row["horse_number"])): float(row["odds"])
        for _, row in actual.iterrows()
        if pd.notna(row.get("odds")) and float(row.get("odds")) > 0
    }

    def pattern_odds(pattern: str, ordered: bool) -> float:
        nums = str(pattern).split("-")
        vals = [odds_map.get(n, np.nan) for n in nums]
        if any(pd.isna(v) for v in vals):
            return 0.0
        product = float(np.prod(vals))
        return min(product * (0.42 if ordered else 0.18), 5000.0)

    stake_ordered = len(top3_ordered) * 100.0
    stake_unordered = len(top3_unordered) * 100.0
    payout_ordered = pattern_odds(ordered3, True) * 100.0 if top3_ordered["pattern"].eq(ordered3).any() else 0.0
    payout_unordered = pattern_odds(unordered3, False) * 100.0 if top3_unordered["pattern"].eq(unordered3).any() else 0.0
    return {
        "ordered_stake": stake_ordered,
        "ordered_payout_proxy": payout_ordered,
        "ordered_roi_proxy": payout_ordered / stake_ordered if stake_ordered else 0.0,
        "unordered_stake": stake_unordered,
        "unordered_payout_proxy": payout_unordered,
        "unordered_roi_proxy": payout_unordered / stake_unordered if stake_unordered else 0.0,
    }
