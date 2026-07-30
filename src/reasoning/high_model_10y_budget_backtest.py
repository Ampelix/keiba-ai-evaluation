from __future__ import annotations

import argparse
from functools import reduce
from operator import mul
from pathlib import Path

import numpy as np
import pandas as pd

from .high_model_budget_compression import BUDGETS, RANK_CUM_PRIOR
from .pre_only_switch_policy import OUT


ROOT = Path(__file__).resolve().parents[2]
RUNNER_DEFAULT = ROOT / "outputs/win5_lower_pop_rescue_10y/lower_pop_rescue_scores_2016_2025.csv"
PAYOUT_DEFAULT = ROOT / "outputs/backtest/win5_payouts_from_jvlink_wf.csv"
SCORE_CANDIDATES = [
    "p_rf",
    "p_condition_ai_10y",
    "p_gb",
    "p_logistic",
    "odds_score",
    "popularity_score",
    "raw_condition_strength_score",
]


def product(values: list[int]) -> int:
    return int(reduce(mul, [int(v) for v in values], 1))


def boolish(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s
    return s.astype(str).str.lower().isin(["true", "1", "yes"])


def load_payouts(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    out = pd.DataFrame()
    out["race_date"] = pd.to_datetime(df["set_date"], errors="coerce").dt.date.astype(str)
    out["win5_payout_yen"] = pd.to_numeric(df["payout_yen"], errors="coerce")
    for c in ["hit_votes", "sold_votes", "sold_amount_yen"]:
        if c in df.columns:
            out[c] = pd.to_numeric(df[c], errors="coerce")
    return out.dropna(subset=["race_date"]).drop_duplicates("race_date")


def prepare_runners(path: Path, score_column: str = "auto") -> tuple[pd.DataFrame, pd.DataFrame, str]:
    df = pd.read_csv(path, dtype={"race_id": str, "horse_id": str}, low_memory=False)
    df["race_date"] = pd.to_datetime(df["race_date"], errors="coerce").dt.date.astype(str)
    df["year"] = pd.to_datetime(df["race_date"], errors="coerce").dt.year.astype(int)
    df["is_winner"] = boolish(df["is_winner"])
    candidates = [c for c in SCORE_CANDIDATES if c in df.columns]
    if score_column == "auto":
        perf = evaluate_score_candidates(df, candidates)
        selected = str(perf.iloc[0]["score_column"])
    else:
        selected = score_column if score_column in df.columns else candidates[0]
        perf = evaluate_score_candidates(df, [selected])
    parts = []
    for _, g in df.groupby("race_id", sort=False):
        w = g.sort_values(selected, ascending=False).copy()
        w["high_model_score"] = pd.to_numeric(w[selected], errors="coerce")
        w["high_model_rank"] = np.arange(1, len(w) + 1)
        vals = w["high_model_score"].astype(float).tolist()
        w["score_gap_from_top5"] = score_at(vals, 5) - w["high_model_score"] if len(vals) >= 5 else np.nan
        w["score_gap_from_top8"] = score_at(vals, 8) - w["high_model_score"] if len(vals) >= 8 else np.nan
        parts.append(w)
    ranked = pd.concat(parts, ignore_index=True)
    ranked = add_proxy_reasoning_features(ranked)
    return ranked, perf, selected


def evaluate_score_candidates(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = []
    for col in cols:
        race_rows = []
        for _, g in df.groupby("race_id", sort=False):
            w = g.sort_values(col, ascending=False)
            ids = w["horse_id"].astype(str).tolist()
            winners = w.loc[w["is_winner"].astype(bool), "horse_id"].astype(str).tolist()
            if not winners:
                continue
            winner = winners[0]
            race_rows.append(
                {
                    "race_date": w["race_date"].iloc[0],
                    "year": int(w["year"].iloc[0]),
                    "top1": winner in ids[:1],
                    "top3": winner in ids[:3],
                    "top5": winner in ids[:5],
                    "top7": winner in ids[:7],
                    "top8": winner in ids[:8],
                }
            )
        rd = pd.DataFrame(race_rows)
        rows.append(
            {
                "score_column": col,
                "races": int(len(rd)),
                "top1_hit_rate": float(rd["top1"].mean()),
                "top3_hit_rate": float(rd["top3"].mean()),
                "top5_hit_rate": float(rd["top5"].mean()),
                "top7_hit_rate": float(rd["top7"].mean()),
                "top8_hit_rate": float(rd["top8"].mean()),
            }
        )
    return pd.DataFrame(rows).sort_values(["top5_hit_rate", "top7_hit_rate"], ascending=False)


def score_at(vals: list[float], rank: int) -> float:
    if len(vals) < rank:
        return np.nan
    return float(vals[rank - 1])


def add_proxy_reasoning_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    for c in [
        "condition_fit_score",
        "late_score",
        "clock_score",
        "front_sustain_score",
        "form_score",
        "freshness_score",
        "condition_fit_rank",
        "late_rank",
        "clock_rank",
        "front_rank",
        "form_rank",
        "popularity",
        "odds",
    ]:
        d[c] = pd.to_numeric(d.get(c), errors="coerce")
    d["scenario_fit_score"] = (
        d[["condition_fit_score", "late_score", "clock_score", "front_sustain_score", "form_score"]]
        .fillna(0.0)
        .rank(pct=True)
        .mean(axis=1)
    )
    d["win_path_count"] = (
        d["condition_fit_rank"].le(3).fillna(False).astype(int)
        + d["late_rank"].le(3).fillna(False).astype(int)
        + d["clock_rank"].le(3).fillna(False).astype(int)
        + d["front_rank"].le(3).fillna(False).astype(int)
        + d["form_rank"].le(3).fillna(False).astype(int)
    )
    d["fragility_score"] = (
        d["popularity"].le(3).fillna(False).astype(float) * 0.08
        + d["win_path_count"].le(1).astype(float) * 0.08
        + d["high_model_rank"].ge(7).astype(float) * 0.04
    ).clip(0.0, 0.24)
    d["reasoning_score"] = d["scenario_fit_score"] + d["win_path_count"] * 0.08 - d["fragility_score"]
    d["no_major_lose_path"] = d["fragility_score"].le(0.10)
    d["final_decision"] = np.where(d["high_model_rank"].le(3), "core", np.where(d["win_path_count"].ge(3), "backup", "watch"))
    d["marginal_value"] = d.apply(candidate_value, axis=1)
    return d


def candidate_value(r: pd.Series) -> float:
    rank = int(r.get("high_model_rank", 99) or 99)
    rank_prior = {1: 3.0, 2: 1.25, 3: 1.05, 4: 0.82, 5: 0.70, 6: 0.62, 7: 0.56, 8: 0.50}.get(rank, 0.0)
    return float(
        rank_prior
        + float(r.get("scenario_fit_score", 0) or 0) * 0.45
        + float(r.get("win_path_count", 0) or 0) * 0.13
        - float(r.get("fragility_score", 0) or 0) * 0.35
        + (0.16 if str(r.get("final_decision", "")) in {"core", "backup"} else 0.0)
    )


def build_race_features(ranked: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for race_id, g in ranked.groupby("race_id", sort=False):
        g = g.sort_values("high_model_rank")
        vals = g["high_model_score"].astype(float).tolist()
        tail = g[g["high_model_rank"].between(6, 8)]
        winner_rank = int(g.loc[g["is_winner"].astype(bool), "high_model_rank"].iloc[0]) if g["is_winner"].any() else 999
        top1_top5_gap = score_at(vals, 1) - score_at(vals, 5)
        top5_top8_gap = score_at(vals, 5) - score_at(vals, 8)
        risk = float((0.22 - min(max(top1_top5_gap, 0), 0.22)) * 4.0 + tail["scenario_fit_score"].max() * 0.8)
        rows.append(
            {
                "race_date": g["race_date"].iloc[0],
                "year": int(g["year"].iloc[0]),
                "race_id": race_id,
                "race_name": g["race_name"].iloc[0],
                "winner_rank": winner_rank,
                "top5_hit": winner_rank <= 5,
                "top7_hit": winner_rank <= 7,
                "top8_hit": winner_rank <= 8,
                "race_risk_score": risk,
                "top5_top8_gap": top5_top8_gap,
                "rank6_8_max_scenario_fit": float(tail["scenario_fit_score"].max()),
                "rank6_8_max_win_path_count": float(tail["win_path_count"].max()),
                "rank8_value_score": float(tail[tail["high_model_rank"].eq(8)]["marginal_value"].max()) if not tail.empty else 0.0,
                "solid_anchor_flag": bool(top1_top5_gap > 0.18 and risk < 1.0),
                "volatile_remaining_flag": bool(risk >= 1.4 or tail["win_path_count"].max() >= 4),
            }
        )
    return pd.DataFrame(rows)


def prune_loss(h: pd.Series, rank: int) -> float:
    prev_prior = RANK_CUM_PRIOR.get(max(1, rank - 1), RANK_CUM_PRIOR[1])
    current_prior = RANK_CUM_PRIOR.get(rank, RANK_CUM_PRIOR[8])
    loss = max(current_prior - prev_prior, 0.005) * 5.5
    loss += float(h.get("marginal_value", 0) or 0) * 0.10
    loss += float(h.get("scenario_fit_score", 0) or 0) * 0.18
    loss += float(h.get("win_path_count", 0) or 0) * 0.055
    loss -= float(h.get("fragility_score", 0) or 0) * 0.10
    if rank >= 8 and (float(h.get("scenario_fit_score", 0) or 0) >= 0.70 or float(h.get("win_path_count", 0) or 0) >= 4):
        loss += 0.45
    return float(max(loss, 0.001))


def allocate_tail_prune(day: pd.DataFrame, budget: int) -> dict[str, int]:
    return allocate_tail_prune_many(day, [budget])[budget]


def allocate_tail_prune_many(day: pd.DataFrame, budgets: list[int]) -> dict[int, dict[str, int]]:
    race_ids = sorted(day["race_id"].astype(str).unique())
    groups = {rid: day[day["race_id"].astype(str).eq(rid)].sort_values("high_model_rank") for rid in race_ids}
    loss_by_race_rank: dict[tuple[str, int], float] = {}
    for rid, rg in groups.items():
        for _, h in rg.iterrows():
            rank = int(h["high_model_rank"])
            if 1 <= rank <= 8:
                loss_by_race_rank[(rid, rank)] = prune_loss(h, rank)
    floors = {int(b): 3 if int(b) >= 1000 else 2 if int(b) >= 300 else 1 for b in budgets}
    out: dict[int, dict[str, int]] = {}
    for budget in sorted(int(b) for b in budgets):
        counts = {rid: 8 for rid in race_ids}
        floor = floors[budget]
        while product(list(counts.values())) > budget:
            current = product(list(counts.values()))
            candidates = []
            for rid in race_ids:
                count = counts[rid]
                if count <= 1:
                    continue
                if count <= floor and any(c > floor for c in counts.values()):
                    continue
                loss = loss_by_race_rank.get((rid, count), 0.001)
                saving = current - (current // count * (count - 1))
                candidates.append((loss / max(saving, 1), rid, count))
            if not candidates:
                break
            _, rid, _ = sorted(candidates)[0]
            counts[rid] -= 1
        out[budget] = counts
    return out


def allocate_tail_prune_old(day: pd.DataFrame, budget: int) -> dict[str, int]:
    race_ids = sorted(day["race_id"].astype(str).unique())
    groups = {rid: day[day["race_id"].astype(str).eq(rid)].sort_values("high_model_rank") for rid in race_ids}
    counts = {rid: 8 for rid in race_ids}
    floor = 3 if budget >= 1000 else 2 if budget >= 300 else 1
    while product(list(counts.values())) > budget:
        current = product(list(counts.values()))
        candidates = []
        for rid in race_ids:
            count = counts[rid]
            if count <= 1:
                continue
            if count <= floor and any(c > floor for c in counts.values()):
                continue
            h = groups[rid][groups[rid]["high_model_rank"].eq(count)]
            loss = prune_loss(h.iloc[0], count) if not h.empty else 0.001
            saving = current - (current // count * (count - 1))
            candidates.append((loss / max(saving, 1), rid, count))
        if not candidates:
            break
        _, rid, _ = sorted(candidates)[0]
        counts[rid] -= 1
    return counts


def build_fixed_daily(ranked: pd.DataFrame, race_features: pd.DataFrame, payouts: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for date, day in ranked.groupby("race_date", sort=True):
        race_ids = sorted(day["race_id"].astype(str).unique())
        if len(race_ids) != 5:
            continue
        allocations = allocate_tail_prune_many(day, BUDGETS)
        for budget in BUDGETS:
            counts = allocations[int(budget)]
            hit = True
            pattern = []
            for rid in race_ids:
                rg = day[day["race_id"].astype(str).eq(rid)]
                winner_rank = int(rg.loc[rg["is_winner"].astype(bool), "high_model_rank"].iloc[0]) if rg["is_winner"].any() else 999
                count = counts[rid]
                pattern.append(str(count))
                hit = hit and winner_rank <= count
            tickets = product([counts[rid] for rid in race_ids])
            rows.append(
                {
                    "race_date": date,
                    "year": int(pd.to_datetime(date).year),
                    "budget_points": budget,
                    "ticket_count": tickets,
                    "stake_yen": tickets * 100.0,
                    "hit_day": bool(hit),
                    "selected_count_pattern": "|".join(pattern),
                }
            )
    out = pd.DataFrame(rows).merge(payouts, on="race_date", how="left")
    out["return_yen"] = np.where(out["hit_day"], out["win5_payout_yen"].fillna(0.0), 0.0)
    out["profit_yen"] = out["return_yen"] - out["stake_yen"]
    out["actual_roi"] = np.where(out["stake_yen"].gt(0), out["return_yen"] / out["stake_yen"], np.nan)
    return out


def normalize(s: pd.Series) -> pd.Series:
    x = pd.to_numeric(s, errors="coerce").fillna(0.0)
    lo, hi = float(x.quantile(0.05)), float(x.quantile(0.95))
    if hi <= lo:
        return pd.Series(0.0, index=s.index)
    return ((x - lo) / (hi - lo)).clip(0, 1)


def build_day_features(race_features: pd.DataFrame, fixed: pd.DataFrame) -> pd.DataFrame:
    day = race_features.groupby("race_date").agg(
        year=("year", "first"),
        race_risk_score_max=("race_risk_score", "max"),
        race_risk_score_mean=("race_risk_score", "mean"),
        rank6_8_max_scenario_fit=("rank6_8_max_scenario_fit", "max"),
        rank6_8_max_win_path_count=("rank6_8_max_win_path_count", "max"),
        rank8_value_score_max=("rank8_value_score", "max"),
        top5_top8_gap_min=("top5_top8_gap", "min"),
        solid_anchor_race_count=("solid_anchor_flag", "sum"),
        volatile_remaining_race_count=("volatile_remaining_flag", "sum"),
    ).reset_index()
    day["tail_day_score"] = (
        normalize(day["race_risk_score_max"]) * 0.18
        + normalize(day["race_risk_score_mean"]) * 0.12
        + normalize(day["rank6_8_max_scenario_fit"]) * 0.17
        + normalize(day["rank6_8_max_win_path_count"]) * 0.16
        + normalize(day["rank8_value_score_max"]) * 0.17
        + normalize(-day["top5_top8_gap_min"]) * 0.08
        + normalize(day["volatile_remaining_race_count"]) * 0.14
        - normalize(day["solid_anchor_race_count"]) * 0.06
    ).clip(0, 1)
    day["tail_bucket"] = pd.cut(day["tail_day_score"], [-0.001, 0.35, 0.50, 0.65, 0.80, 1.001], labels=["very_low", "low", "medium", "high", "very_high"]).astype(str)
    return day


def choose_budget(row: pd.Series, past_features: pd.DataFrame, fixed: pd.DataFrame) -> tuple[int, str]:
    score = float(row["tail_day_score"])
    fallback = 10000 if score >= 0.82 else 5000 if score >= 0.68 else 1000 if score >= 0.52 else 300 if score >= 0.35 else 100
    if len(past_features) < 45:
        return fallback, f"heuristic score={score:.3f}"
    similar = past_features[past_features["tail_day_score"].sub(score).abs().le(0.10)]
    if len(similar) < 18:
        similar = past_features[past_features["tail_bucket"].eq(row["tail_bucket"])]
    if len(similar) < 18:
        similar = past_features
    dates = set(similar["race_date"].astype(str))
    best_budget, best_utility = 0, 0.0
    for budget in [0] + BUDGETS:
        if budget == 0:
            utility = 0.0
        else:
            g = fixed[fixed["budget_points"].eq(budget) & fixed["race_date"].astype(str).isin(dates)]
            if len(g) < 10:
                continue
            stake = pd.to_numeric(g["stake_yen"], errors="coerce").mean()
            ret = pd.to_numeric(g["return_yen"], errors="coerce").mean()
            tail_prob = (pd.to_numeric(g["actual_roi"], errors="coerce") > 3.0).mean()
            tail_payout = pd.to_numeric(g.loc[pd.to_numeric(g["actual_roi"], errors="coerce") > 3.0, "win5_payout_yen"], errors="coerce").median()
            utility = ret - stake * 0.72 + (0 if pd.isna(tail_payout) else tail_prob * tail_payout * 0.15)
            if score >= 0.75 and budget >= 5000:
                utility += stake * 0.12
            if score < 0.40 and budget >= 1000:
                utility -= stake * 0.18
        if utility > best_utility:
            best_budget, best_utility = budget, float(utility)
    if score >= 0.82:
        best_budget = max(best_budget, 10000)
    elif score >= 0.68:
        best_budget = max(best_budget, 5000)
    elif score >= 0.54 and best_budget == 0:
        best_budget = 300
    return int(best_budget), f"rolling similar={len(similar)} score={score:.3f} utility={best_utility:.1f}"


def choose_budget_base1000(row: pd.Series, aggressive: bool = False) -> tuple[int, str]:
    score = float(row.get("tail_day_score", 0) or 0)
    risk_max = float(row.get("race_risk_score_max", 0) or 0)
    tail_fit = float(row.get("rank6_8_max_scenario_fit", 0) or 0)
    tail_paths = float(row.get("rank6_8_max_win_path_count", 0) or 0)
    rank8_value = float(row.get("rank8_value_score_max", 0) or 0)
    gap = float(row.get("top5_top8_gap_min", 999) or 999)
    anchors = int(row.get("solid_anchor_race_count", 0) or 0)
    volatile = int(row.get("volatile_remaining_race_count", 0) or 0)
    tail_signal = (
        score >= 0.68
        or risk_max >= 1.35
        or tail_paths >= 4
        or rank8_value >= 1.35
        or (tail_fit >= 0.70 and gap <= 0.12)
        or volatile >= 3
    )
    very_tail = (
        score >= 0.82
        or (tail_paths >= 5 and rank8_value >= 1.45)
        or (risk_max >= 1.55 and volatile >= 3)
    )
    low_ev = score < 0.18 and anchors >= 4 and volatile == 0
    if aggressive:
        if very_tail:
            return 10000, f"base1000_tail_up=10000 score={score:.3f}; very_tail"
        if tail_signal and (score >= 0.56 or volatile >= 2):
            return 5000, f"base1000_tail_up=5000 score={score:.3f}; tail_signal"
        if score >= 0.44 or tail_fit >= 0.62:
            return 3000, f"base1000_tail_up=3000 score={score:.3f}; moderate_tail"
    else:
        if very_tail:
            return 5000, f"base1000=5000 score={score:.3f}; very_tail"
        if tail_signal and (score >= 0.58 or volatile >= 2):
            return 3000, f"base1000=3000 score={score:.3f}; tail_signal"
    if low_ev:
        return 500, f"base1000=500 score={score:.3f}; low_ev"
    return 1000, f"base1000=1000 score={score:.3f}; default"


def choose_budget_base5000_tail_down(row: pd.Series) -> tuple[int, str]:
    score = float(row.get("tail_day_score", 0) or 0)
    risk_max = float(row.get("race_risk_score_max", 0) or 0)
    tail_paths = float(row.get("rank6_8_max_win_path_count", 0) or 0)
    rank8_value = float(row.get("rank8_value_score_max", 0) or 0)
    anchors = int(row.get("solid_anchor_race_count", 0) or 0)
    volatile = int(row.get("volatile_remaining_race_count", 0) or 0)
    if score >= 0.84 or (risk_max >= 1.55 and tail_paths >= 4 and rank8_value >= 1.35):
        return 10000, f"base5000_tail_down=10000 score={score:.3f}; extreme_tail"
    if score < 0.18 and anchors >= 4 and volatile == 0:
        return 500, f"base5000_tail_down=500 score={score:.3f}; clear_low_ev"
    if score < 0.34 and anchors >= 3 and volatile <= 1:
        return 1000, f"base5000_tail_down=1000 score={score:.3f}; low_tail"
    if score < 0.48 and anchors >= 2:
        return 3000, f"base5000_tail_down=3000 score={score:.3f}; mild_tail"
    return 5000, f"base5000_tail_down=5000 score={score:.3f}; default"


def build_variable_daily(features: pd.DataFrame, fixed: pd.DataFrame, policy: str = "tail_score") -> pd.DataFrame:
    rows = []
    fmap = {(str(r["race_date"]), int(r["budget_points"])): r for _, r in fixed.iterrows()}
    features = features.sort_values("race_date").reset_index(drop=True)
    for idx, r in features.iterrows():
        if policy == "base1000":
            budget, reason = choose_budget_base1000(r, aggressive=False)
        elif policy == "base1000_tail_up":
            budget, reason = choose_budget_base1000(r, aggressive=True)
        elif policy == "base5000_tail_down":
            budget, reason = choose_budget_base5000_tail_down(r)
        else:
            budget, reason = choose_budget(r, features.iloc[:idx], fixed)
        if budget == 0:
            any_row = fixed[fixed["race_date"].astype(str).eq(str(r["race_date"]))].iloc[0]
            row = {"race_date": r["race_date"], "year": int(r["year"]), "budget_points": 0, "ticket_count": 0, "stake_yen": 0.0, "hit_day": False, "return_yen": 0.0, "profit_yen": 0.0, "actual_roi": np.nan, "selected_count_pattern": "NO_BET", "win5_payout_yen": any_row["win5_payout_yen"]}
        else:
            src = fmap[(str(r["race_date"]), budget)]
            row = src.to_dict()
        row.update(r.to_dict())
        row["budget_decision_reason"] = reason
        rows.append(row)
    return pd.DataFrame(rows)


def max_drawdown(profits: pd.Series) -> float:
    equity = pd.to_numeric(profits, errors="coerce").fillna(0.0).cumsum()
    dd = equity - equity.cummax()
    return float(dd.min()) if len(dd) else 0.0


def longest_losing_streak(day: pd.DataFrame) -> int:
    longest = current = 0
    for _, r in day.sort_values("race_date").iterrows():
        if float(r.get("profit_yen", 0) or 0) < 0:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return int(longest)


def roi_excluding_top_payouts(day: pd.DataFrame, n: int) -> float:
    stake = float(pd.to_numeric(day["stake_yen"], errors="coerce").fillna(0.0).sum())
    if stake <= 0:
        return np.nan
    hit_idx = (
        day[pd.to_numeric(day["return_yen"], errors="coerce").fillna(0.0).gt(0)]
        .sort_values("return_yen", ascending=False)
        .head(n)
        .index
    )
    ret = float(pd.to_numeric(day.drop(index=hit_idx)["return_yen"], errors="coerce").fillna(0.0).sum())
    return 100.0 * ret / stake


def summary_row(day: pd.DataFrame, variant: str, high_dates: set[str]) -> dict[str, object]:
    stake = float(pd.to_numeric(day["stake_yen"], errors="coerce").sum())
    ret = float(pd.to_numeric(day["return_yen"], errors="coerce").sum())
    hit = boolish(day["hit_day"])
    hit_dates = set(day.loc[hit, "race_date"].astype(str))
    return {
        "variant": variant,
        "win5_days": int(len(day)),
        "buy_days": int((pd.to_numeric(day["stake_yen"], errors="coerce") > 0).sum()),
        "hit_days": int(hit.sum()),
        "hit_day_rate": float(hit.mean()),
        "avg_ticket_count": float(pd.to_numeric(day.loc[pd.to_numeric(day["stake_yen"], errors="coerce") > 0, "ticket_count"], errors="coerce").mean()),
        "total_stake_yen": stake,
        "total_return_yen": ret,
        "net_profit_yen": ret - stake,
        "roi_percent": 100.0 * ret / stake if stake else np.nan,
        "roi_ex_top1_payout_percent": roi_excluding_top_payouts(day, 1),
        "roi_ex_top3_payout_percent": roi_excluding_top_payouts(day, 3),
        "roi_ex_top5_payout_percent": roi_excluding_top_payouts(day, 5),
        "kept_high_payout_hit_days": len(high_dates & hit_dates),
        "skipped_high_payout_hit_days": len(high_dates - hit_dates),
        "max_drawdown_yen": max_drawdown(day.sort_values("race_date")["profit_yen"]),
        "longest_losing_streak": longest_losing_streak(day),
    }


def summarize(fixed: pd.DataFrame, variables: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    no_cap = fixed[fixed["budget_points"].eq(10000)].copy()
    high_dates = set(no_cap[boolish(no_cap["hit_day"]) & pd.to_numeric(no_cap["actual_roi"], errors="coerce").gt(1.0)]["race_date"].astype(str))
    rows = []
    for budget, g in fixed.groupby("budget_points"):
        rows.append(summary_row(g, f"fixed_{int(budget)}", high_dates))
    for name, src in variables.items():
        rows.append(summary_row(src, name, high_dates))
    overall = pd.DataFrame(rows)
    yearly_rows = []
    for variant in overall["variant"]:
        if variant.startswith("fixed_"):
            b = int(variant.split("_")[1])
            src = fixed[fixed["budget_points"].eq(b)]
        else:
            src = variables[variant]
        for year, g in src.groupby("year"):
            yearly_rows.append({"year": int(year), **summary_row(g, variant, high_dates)})
    return overall, pd.DataFrame(yearly_rows)


def render_report(perf: pd.DataFrame, selected: str, overall: pd.DataFrame, yearly: pd.DataFrame, availability: pd.DataFrame) -> str:
    return "\n".join(
        [
            "# High Model 10Y Budget Backtest",
            "",
            "## Scope",
            "",
            "- Uses 2016-2025 runner-score artifact: `outputs/win5_lower_pop_rescue_10y/lower_pop_rescue_scores_2016_2025.csv`.",
            "- This is a 10-year proxy backtest, not the exact 2023-2025 `active_model_score + full reasoning_report` stack.",
            "- Selected score is chosen by race-level top5 capture among available 10Y score columns.",
            "",
            "## Selected Score",
            "",
            f"selected_score: `{selected}`",
            "",
            perf.to_markdown(index=False),
            "",
            "## Data Availability",
            "",
            availability.to_markdown(index=False),
            "",
            "## Overall",
            "",
            overall.to_markdown(index=False),
            "",
            "## By Year",
            "",
            yearly.to_markdown(index=False),
            "",
            "## Judgment",
            "",
            "- 10Y evaluation is possible with the available proxy high_model score set.",
            "- Exact current reasoning-layer features only exist for 2023-2025, so 10Y numbers should be treated separately from the current high_model_reasoning_builder results.",
        ]
    ) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="10-year high-model proxy budget backtest.")
    parser.add_argument("--runner-scores", default=str(RUNNER_DEFAULT))
    parser.add_argument("--payouts", default=str(PAYOUT_DEFAULT))
    parser.add_argument("--score-column", default="auto")
    parser.add_argument("--output-dir", default=str(OUT))
    args = parser.parse_args(argv)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    ranked, perf, selected = prepare_runners(Path(args.runner_scores), args.score_column)
    payouts = load_payouts(Path(args.payouts))
    race_features = build_race_features(ranked)
    fixed = build_fixed_daily(ranked, race_features, payouts)
    features = build_day_features(race_features, fixed)
    variables = {
        "variable_budget_tail_score_10y": build_variable_daily(features, fixed, "tail_score"),
        "variable_budget_base1000": build_variable_daily(features, fixed, "base1000"),
        "variable_budget_base1000_tail_up": build_variable_daily(features, fixed, "base1000_tail_up"),
        "variable_budget_base5000_tail_down": build_variable_daily(features, fixed, "base5000_tail_down"),
    }
    overall, yearly = summarize(fixed, variables)
    availability = ranked.groupby("year").agg(
        horse_rows=("horse_id", "count"),
        races=("race_id", "nunique"),
        win5_dates=("race_date", "nunique"),
    ).reset_index()
    availability = availability.merge(payouts.assign(year=pd.to_datetime(payouts["race_date"]).dt.year).groupby("year").size().rename("payout_days").reset_index(), on="year", how="left")

    ranked.to_csv(out / "high_model_10y_ranked_runners.csv", index=False)
    race_features.to_csv(out / "high_model_10y_race_features.csv", index=False)
    fixed.to_csv(out / "high_model_10y_fixed_budget_daily.csv", index=False)
    variables["variable_budget_tail_score_10y"].to_csv(out / "high_model_10y_variable_budget_daily.csv", index=False)
    for name, df in variables.items():
        df.to_csv(out / f"high_model_10y_{name}_daily.csv", index=False)
    features.to_csv(out / "high_model_10y_tail_day_score.csv", index=False)
    overall.to_csv(out / "high_model_10y_budget_summary.csv", index=False)
    yearly.to_csv(out / "high_model_10y_budget_yearly_summary.csv", index=False)
    availability.to_csv(out / "high_model_10y_data_availability.csv", index=False)
    (out / "high_model_10y_budget_backtest.md").write_text(render_report(perf, selected, overall, yearly, availability), encoding="utf-8")
    print(out / "high_model_10y_budget_backtest.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
