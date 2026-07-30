from __future__ import annotations

from dataclasses import dataclass
from itertools import chain
import math
import random
import re
from typing import Iterable

import numpy as np
import pandas as pd


MAIN_BET_TYPES = ("単勝", "馬連", "ワイド", "3連複", "3連単")
SUPPORT_GROUPS = ("scenario_sets", "hedge_sets", "score_suppress_sets")


@dataclass(frozen=True)
class BetTuningRecipe:
    name: str
    main_bet_types: tuple[str, ...]
    main_ticket_limit: int
    main_conf_floor: float
    include_scenario: bool
    include_hedge: bool
    include_score: bool
    supp_ticket_limit: int
    supp_conf_floor: float
    stake_mode: str = "flat"
    skip_floor: float = 0.0
    objective_mode: str = "hit_first"


def _num(value: object, default: float = np.nan) -> float:
    try:
        if value is None or pd.isna(value):
            return float(default)
        return float(value)
    except Exception:
        return float(default)


def _parse_ticket(ticket: str) -> list[str]:
    return re.findall(r"\d+", str(ticket or ""))


def _geometric_mean(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if v is not None and np.isfinite(v) and v > 0]
    if not vals:
        return float("nan")
    return float(math.exp(sum(math.log(v) for v in vals) / len(vals)))


def _proxy_odds(bet_type: str, odds: list[float]) -> float | None:
    if not odds or any((not np.isfinite(v)) or v <= 0 for v in odds):
        return None
    base = _geometric_mean(odds)
    multipliers = {
        "単勝": 1.00,
        "馬連": 1.80,
        "ワイド": 1.10,
        "3連複": 4.20,
        "3連単": 8.80,
    }
    return float(max(1.0, base * multipliers.get(bet_type, 1.0)))


def _stake_amount(confidence_score: float, stake_mode: str) -> float:
    confidence_score = float(np.clip(confidence_score, 0.0, 1.0))
    stake_mode = str(stake_mode or "flat")
    if stake_mode == "flat":
        return 100.0
    if stake_mode == "cautious":
        if confidence_score >= 0.82:
            return 300.0
        if confidence_score >= 0.68:
            return 200.0
        return 100.0
    if stake_mode == "confidence_weighted":
        if confidence_score >= 0.88:
            return 700.0
        if confidence_score >= 0.76:
            return 500.0
        if confidence_score >= 0.62:
            return 300.0
        return 100.0
    if stake_mode == "aggressive":
        if confidence_score >= 0.90:
            return 1000.0
        if confidence_score >= 0.80:
            return 700.0
        if confidence_score >= 0.68:
            return 400.0
        return 100.0
    return 100.0


def _race_lookup(detail: pd.DataFrame, race_id: str) -> tuple[dict[str, pd.Series], dict[str, int]]:
    sub = detail[detail["race_id"].astype(str).eq(str(race_id))].copy()
    if sub.empty:
        return {}, {}
    sub["horse_no"] = sub["horse_no"].astype(str)
    sub["actual_finish_position"] = pd.to_numeric(sub.get("actual_finish_position"), errors="coerce")
    sub["odds"] = pd.to_numeric(sub.get("odds"), errors="coerce")
    lookup = {str(row["horse_no"]): row for _, row in sub.iterrows()}
    pos_lookup = {
        str(row["horse_no"]): int(row["actual_finish_position"])
        for _, row in sub.iterrows()
        if pd.notna(row["actual_finish_position"]) and float(row["actual_finish_position"]) > 0
    }
    return lookup, pos_lookup


def _evaluate_ticket(ticket_type: str, ticket: str, lookup: dict[str, pd.Series], pos_lookup: dict[str, int]) -> dict[str, object]:
    horses = _parse_ticket(ticket)
    if not horses:
        return {"included": False, "stake": 0.0, "gross_return": 0.0, "net_return": 0.0, "hit": False, "proxy_odds": None}

    odds: list[float] = []
    positions: list[int] = []
    for horse in horses:
        row = lookup.get(horse)
        pos = pos_lookup.get(horse)
        if row is None or pos is None:
            return {"included": False, "stake": 0.0, "gross_return": 0.0, "net_return": 0.0, "hit": False, "proxy_odds": None}
        odd = _num(row.get("odds"), np.nan)
        if not np.isfinite(odd) or odd <= 0:
            return {"included": False, "stake": 0.0, "gross_return": 0.0, "net_return": 0.0, "hit": False, "proxy_odds": None}
        odds.append(float(odd))
        positions.append(int(pos))

    ticket_type = str(ticket_type or "")
    hit = False
    if ticket_type == "単勝":
        hit = positions[0] == 1
    elif ticket_type == "馬連":
        hit = max(positions[:2]) <= 2 and len(set(horses[:2])) == 2
    elif ticket_type == "ワイド":
        hit = max(positions[:2]) <= 3 and len(set(horses[:2])) == 2
    elif ticket_type == "3連複":
        hit = max(positions[:3]) <= 3 and len(set(horses[:3])) == 3
    elif ticket_type == "3連単":
        hit = positions[:3] == [1, 2, 3]

    proxy_odds = _proxy_odds(ticket_type, odds)
    if proxy_odds is None:
        return {"included": False, "stake": 0.0, "gross_return": 0.0, "net_return": 0.0, "hit": False, "proxy_odds": None}
    stake = 100.0
    gross = float(proxy_odds * 100.0) if hit else 0.0
    return {
        "included": True,
        "stake": stake,
        "gross_return": gross,
        "net_return": gross - stake,
        "hit": hit,
        "proxy_odds": proxy_odds,
    }


def _evaluate_single_layer(ticket: str, lookup: dict[str, pd.Series], pos_lookup: dict[str, int]) -> dict[str, object]:
    horse = str(ticket or "").strip()
    row = lookup.get(horse)
    pos = pos_lookup.get(horse)
    odd = _num(row.get("odds"), np.nan) if row is not None else np.nan
    if row is None or pos is None or not np.isfinite(odd) or odd <= 0:
        return {"included": False, "stake": 0.0, "gross_return": 0.0, "net_return": 0.0, "hit": False, "proxy_odds": None}
    stake = 100.0
    hit = pos == 1
    gross = float(odd * 100.0) if hit else 0.0
    return {
        "included": True,
        "stake": stake,
        "gross_return": gross,
        "net_return": gross - stake,
        "hit": hit,
        "proxy_odds": float(odd),
    }


def sample_recipe(rng: random.Random, trial_index: int, objective_mode: str = "hit_first") -> BetTuningRecipe:
    main_combos = [
        ("単勝",),
        ("単勝", "馬連"),
        ("単勝", "ワイド"),
        ("単勝", "馬連", "ワイド"),
        ("馬連", "ワイド"),
        ("単勝", "馬連", "ワイド", "3連複"),
        ("単勝", "馬連", "ワイド", "3連複", "3連単"),
        ("単勝", "3連複"),
        ("ワイド", "3連複"),
    ]
    main_bet_types = rng.choice(main_combos)
    if rng.random() < 0.30 and len(main_bet_types) > 1:
        main_bet_types = tuple(rng.sample(list(main_bet_types), k=rng.randint(1, len(main_bet_types))))
    main_bet_types = tuple(dict.fromkeys(main_bet_types))
    main_ticket_limit = rng.randint(1, 3)
    main_conf_floor = rng.choice([0.0, 0.10, 0.20, 0.30, 0.40, 0.50])
    include_scenario = rng.random() < 0.60
    include_hedge = rng.random() < 0.50
    include_score = rng.random() < 0.45
    supp_ticket_limit = rng.randint(1, 4)
    supp_conf_floor = rng.choice([0.0, 0.15, 0.25, 0.35, 0.45, 0.55])
    stake_mode = rng.choice(["flat", "cautious", "confidence_weighted", "aggressive"])
    skip_floor = rng.choice([0.0, 0.20, 0.30, 0.40, 0.50])
    return BetTuningRecipe(
        name=f"trial_{trial_index:03d}",
        main_bet_types=main_bet_types,
        main_ticket_limit=main_ticket_limit,
        main_conf_floor=main_conf_floor,
        include_scenario=include_scenario,
        include_hedge=include_hedge,
        include_score=include_score,
        supp_ticket_limit=supp_ticket_limit,
        supp_conf_floor=supp_conf_floor,
        stake_mode=stake_mode,
        skip_floor=skip_floor,
        objective_mode=objective_mode,
    )


def recipe_to_label(recipe: BetTuningRecipe) -> str:
    groups = []
    if recipe.include_scenario:
        groups.append("scenario")
    if recipe.include_hedge:
        groups.append("hedge")
    if recipe.include_score:
        groups.append("score")
    group_text = "+".join(groups) if groups else "main"
    return (
        f"{recipe.name} main={','.join(recipe.main_bet_types)} "
        f"main_floor={recipe.main_conf_floor:.2f} main_limit={recipe.main_ticket_limit} "
        f"supp={group_text} supp_floor={recipe.supp_conf_floor:.2f} supp_limit={recipe.supp_ticket_limit} "
        f"stake={recipe.stake_mode} skip={recipe.skip_floor:.2f} "
        f"mode={recipe.objective_mode}"
    )


def select_bet_records(plan, detail: pd.DataFrame, recipe: BetTuningRecipe) -> list[dict[str, object]]:
    lookup, pos_lookup = _race_lookup(detail, plan.race_id)
    if not lookup:
        return []

    records: list[dict[str, object]] = []

    def add_record(group: str, bet_type: str, title: str, ticket: str, confidence_score: float, rationale: str) -> None:
        if confidence_score < recipe.skip_floor:
            return
        if bet_type in MAIN_BET_TYPES:
            result = _evaluate_ticket(bet_type, ticket, lookup, pos_lookup)
        else:
            result = _evaluate_single_layer(ticket, lookup, pos_lookup)
        stake = _stake_amount(confidence_score, recipe.stake_mode) if result["included"] else 0.0
        gross = float(result["proxy_odds"] * stake) if result["hit"] and stake > 0 else 0.0
        records.append(
            {
                "race_id": plan.race_id,
                "race_label": plan.race_label,
                "race_type": plan.race_type,
                "recommendation": plan.recommendation,
                "group": group,
                "bet_type": bet_type,
                "title": title,
                "ticket": ticket,
                "included": result["included"],
                "stake": stake,
                "gross_return": gross,
                "net_return": gross - stake,
                "hit": result["hit"],
                "proxy_odds": result["proxy_odds"],
                "confidence_score": confidence_score,
                "rationale": rationale,
                "stake_mode": recipe.stake_mode,
                "skip_floor": recipe.skip_floor,
            }
        )

    for ticket_set in plan.ticket_sets:
        if ticket_set.bet_type not in recipe.main_bet_types:
            continue
        if ticket_set.confidence_score < recipe.main_conf_floor:
            continue
        for ticket in ticket_set.tickets[: recipe.main_ticket_limit]:
            add_record("main", ticket_set.bet_type, ticket_set.title, ticket, ticket_set.confidence_score, ticket_set.rationale)

    def include_group(flag: bool, group_name: str, sets: list) -> None:
        if not flag:
            return
        for ticket_set in sets:
            if ticket_set.confidence_score < recipe.supp_conf_floor:
                continue
            for ticket in ticket_set.tickets[: recipe.supp_ticket_limit]:
                add_record(group_name, "単勝", ticket_set.title, ticket, ticket_set.confidence_score, ticket_set.rationale)

    include_group(recipe.include_scenario, "scenario_layer", plan.scenario_sets)
    include_group(recipe.include_hedge, "hedge_layer", plan.hedge_sets)
    include_group(recipe.include_score, "score_layer", plan.score_suppress_sets)
    return records


def summarize_records(records_df: pd.DataFrame) -> dict[str, float]:
    if records_df.empty:
        return {
            "bets": 0.0,
            "included_bets": 0.0,
            "hit_bets": 0.0,
            "stake": 0.0,
            "gross_return": 0.0,
            "net_return": 0.0,
            "hit_rate": float("nan"),
            "roi": float("nan"),
            "profit_per_bet": float("nan"),
            "mean_proxy_odds": float("nan"),
            "avg_stake": float("nan"),
        }
    stake = float(records_df["stake"].sum())
    gross = float(records_df["gross_return"].sum())
    net = float(records_df["net_return"].sum())
    included = float(records_df["included"].sum())
    hits = float(records_df["hit"].sum())
    return {
        "bets": float(len(records_df)),
        "included_bets": included,
        "hit_bets": hits,
        "stake": stake,
        "gross_return": gross,
        "net_return": net,
        "hit_rate": float(records_df["hit"].mean()) if len(records_df) else float("nan"),
        "roi": float(gross / stake) if stake > 0 else float("nan"),
        "profit_per_bet": float(net / included) if included > 0 else float("nan"),
        "mean_proxy_odds": float(records_df["proxy_odds"].dropna().mean()) if records_df["proxy_odds"].notna().any() else float("nan"),
        "avg_stake": float(records_df["stake"].mean()) if len(records_df) else float("nan"),
    }


def score_trial(metrics: dict[str, float], mode: str = "hit_first") -> float:
    hit_rate = float(metrics.get("hit_rate", float("nan")))
    roi = float(metrics.get("roi", float("nan")))
    net_return = float(metrics.get("net_return", float("nan")))
    bets = float(metrics.get("bets", 0.0))
    if not np.isfinite(hit_rate):
        hit_rate = 0.0
    if not np.isfinite(roi):
        roi = 0.0
    if not np.isfinite(net_return):
        net_return = 0.0
    if mode == "roi_first":
        return 100.0 * roi + 0.02 * hit_rate + 0.001 * net_return - 0.03 * bets
    if mode == "balanced":
        return 80.0 * hit_rate + 40.0 * roi + 0.001 * net_return - 0.02 * bets
    return 120.0 * hit_rate + 25.0 * roi + 0.001 * net_return - 0.05 * bets
