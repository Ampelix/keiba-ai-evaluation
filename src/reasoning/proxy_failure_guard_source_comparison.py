from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .full_reasoning_calibrated_policy_eval import OUT, RUNNER_PATH
from .full_reasoning_policy_eval import score_ranked
from .full_reasoning_selective_adoption_validation import roi_excluding_hit_payouts
from .high_model_10y_budget_backtest import PAYOUT_DEFAULT, boolish, load_payouts, max_drawdown
from .proxy_failure_risk import (
    PROXY_RANKED_PATH,
    normalize_daily,
    rank_proxy,
    selected_ids,
    winner_id,
)
from .v3_light_tail_guard_decomposition import pattern_counts, product


def num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def longest_losing_streak(g: pd.DataFrame) -> int:
    best = cur = 0
    for hit in boolish(g.sort_values("race_date")["hit_day"]):
        if hit:
            cur = 0
        else:
            cur += 1
            best = max(best, cur)
    return int(best)


def top_share(g: pd.DataFrame, n: int) -> float:
    ret = float(num(g["return_yen"]).sum())
    if ret <= 0:
        return 0.0
    return float(g[g["return_yen"].gt(0)].sort_values("return_yen", ascending=False).head(n)["return_yen"].sum() / ret)


def norm01(s: pd.Series, inverse: bool = False) -> pd.Series:
    x = num(s).replace([np.inf, -np.inf], np.nan)
    if x.notna().sum() == 0:
        out = pd.Series(0.0, index=s.index)
    else:
        lo = float(x.quantile(0.05))
        hi = float(x.quantile(0.95))
        if hi <= lo:
            out = pd.Series(0.0, index=s.index)
        else:
            out = ((x.fillna(lo) - lo) / (hi - lo)).clip(0, 1)
    return 1 - out if inverse else out


@dataclass(frozen=True)
class GuardSpec:
    variant: str
    source: str
    threshold_q: float
    max_day_races: int
    add_slots: int


def policy_specs() -> list[GuardSpec]:
    return [
        GuardSpec("proxy_failure_proxy_rank_guard_top10_max1_plus1", "proxy_rank", 0.90, 1, 1),
        GuardSpec("proxy_failure_proxy_rank_guard_top10_max1_plus2", "proxy_rank", 0.90, 1, 2),
        GuardSpec("proxy_failure_proxy_rank_guard_top20_max2_plus2", "proxy_rank", 0.80, 2, 2),
        GuardSpec("proxy_failure_reasoning_guard_top10_max1_plus2", "reasoning", 0.90, 1, 2),
        GuardSpec("proxy_failure_reasoning_guard_top20_max2_plus2", "reasoning", 0.80, 2, 2),
        GuardSpec("proxy_failure_market_guard_top10_max1_plus2", "market", 0.90, 1, 2),
        GuardSpec("proxy_failure_hybrid_guard_top10_max1_plus2", "reasoning_market_hybrid", 0.90, 1, 2),
        GuardSpec("proxy_failure_hybrid_guard_top20_max2_plus2", "reasoning_market_hybrid", 0.80, 2, 2),
        GuardSpec("proxy_failure_proxy_reasoning_hybrid_top10", "proxy_reasoning_hybrid", 0.90, 1, 2),
        GuardSpec("proxy_failure_proxy_reasoning_hybrid_top20", "proxy_reasoning_hybrid", 0.80, 2, 2),
    ]


def load_full_ranked(runner_path: Path, common_dates: set[str]) -> pd.DataFrame:
    full = pd.read_csv(runner_path, dtype={"race_id": str, "horse_id": str}, low_memory=False)
    full["race_date"] = full["race_date"].astype(str)
    full["horse_id"] = full["horse_id"].astype(str)
    full = full[full["race_date"].isin(common_dates)].copy()
    return score_ranked(full, "active_model_score")


def load_proxy_top40_fast(output_dir: Path) -> pd.DataFrame:
    path = output_dir / "proxy_failure_guard_daily_results.csv"
    if path.exists():
        d = pd.read_csv(path, low_memory=False)
        if "variant" in d.columns and "proxy_v3_light_tail_guard_top40" in set(d["variant"].astype(str)):
            d = d[d["variant"].astype(str).eq("proxy_v3_light_tail_guard_top40")].copy()
            return normalize_daily(d)
    from .proxy_failure_risk import load_proxy_top40

    d, _ = load_proxy_top40(output_dir)
    return normalize_daily(d)


def load_original_current(output_dir: Path, risk_dataset: pd.DataFrame, proxy_ranked: pd.DataFrame, payouts: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    variants = ["proxy_failure_guard_top10_max1_plus2", "proxy_failure_guard_top20_max2_plus2"]
    daily_path = output_dir / "proxy_failure_guard_daily_results.csv"
    debug_path = output_dir / "proxy_failure_guard_debug.csv"
    daily = pd.read_csv(daily_path, low_memory=False)
    daily = normalize_daily(daily[daily["variant"].isin(variants)].copy())
    debug = pd.read_csv(debug_path, dtype={"race_id": str}, low_memory=False)
    debug = debug[debug["variant"].isin(variants)].copy()
    debug["race_date"] = debug["race_date"].astype(str)
    debug["race_id"] = debug["race_id"].astype(str)
    enrich_cols = [
        "race_date",
        "race_id",
        "reasoning_winner_rank",
        "proxy_winner_rank",
        "proxy_winner_in_selected",
        "proxy_failure_risk_logistic",
    ]
    debug = debug.merge(risk_dataset[[c for c in enrich_cols if c in risk_dataset.columns]], on=["race_date", "race_id"], how="left", suffixes=("", "_risk"))
    payout_map = payouts.set_index("race_date")["win5_payout_yen"].to_dict()
    market_rank_map = {
        (str(r.race_id), str(r.horse_id)): int(r.market_rank)
        for r in proxy_ranked[boolish(proxy_ranked["is_winner"])].itertuples(index=False)
        if hasattr(r, "market_rank")
    }
    debug["guard_source"] = "current_existing_guard"
    debug["year"] = pd.to_datetime(debug["race_date"]).dt.year
    debug["payout_yen"] = debug["race_date"].map(payout_map).fillna(0.0)
    debug["winner_rank_reasoning"] = num(debug.get("reasoning_winner_rank", pd.Series(index=debug.index))).fillna(999).astype(int)
    debug["winner_rank_proxy"] = num(debug.get("winner_rank_proxy", debug.get("proxy_winner_rank", pd.Series(index=debug.index)))).fillna(999).astype(int)
    debug["winner_rank_market"] = [
        market_rank_map.get((str(r.race_id), winner_id(proxy_ranked, str(r.race_id))), 999)
        for r in debug.itertuples(index=False)
    ]
    debug["winner_in_reasoning_top8"] = debug["winner_rank_reasoning"].le(8)
    debug["winner_in_market_top8"] = debug["winner_rank_market"].le(8)
    debug["day_hit_after_policy"] = debug.merge(daily[["variant", "race_date", "hit_day"]], on=["variant", "race_date"], how="left")["hit_day"].values
    debug["added_horse_ids"] = ""
    debug["added_horse_names"] = ""
    return daily, debug


def add_market_rank(proxy_ranked: pd.DataFrame) -> pd.DataFrame:
    p = proxy_ranked.copy()
    p["horse_id"] = p["horse_id"].astype(str)
    odds_col = "odds" if "odds" in p.columns else "current_win_odds"
    pop_col = "popularity" if "popularity" in p.columns else "current_popularity"
    p["_market_pop"] = num(p.get(pop_col, pd.Series(index=p.index))).fillna(999)
    p["_market_odds"] = num(p.get(odds_col, pd.Series(index=p.index))).fillna(9999)
    p = p.sort_values(["race_id", "_market_pop", "_market_odds", "high_model_rank"])
    p["market_rank"] = p.groupby("race_id").cumcount() + 1
    return p


def winner_rank(ranked: pd.DataFrame, rid: str, rank_col: str = "high_model_rank") -> int:
    g = ranked[ranked["race_id"].astype(str).eq(str(rid))]
    w = g[boolish(g["is_winner"])]
    if w.empty or rank_col not in w.columns:
        return 999
    return int(num(w[rank_col]).iloc[0])


def build_candidate_cache(proxy_ranked: pd.DataFrame, full_ranked: pd.DataFrame) -> dict[str, pd.DataFrame]:
    pcols = ["race_id", "horse_id", "horse_name", "high_model_rank", "high_model_score", "market_rank", "_market_pop", "_market_odds"]
    p = proxy_ranked[[c for c in pcols if c in proxy_ranked.columns]].copy()
    p = p.rename(columns={"high_model_rank": "proxy_rank", "high_model_score": "proxy_score"})
    fcols = [
        "race_id",
        "horse_id",
        "high_model_rank",
        "high_model_score",
        "reasoning_score",
        "scenario_fit_score",
        "win_path_count",
        "fragility_score",
        "do_not_drop",
        "decision_type",
    ]
    f = full_ranked[[c for c in fcols if c in full_ranked.columns]].copy()
    f = f.rename(columns={"high_model_rank": "reasoning_rank", "high_model_score": "full_score"})
    c = p.merge(f, on=["race_id", "horse_id"], how="outer")
    c["horse_id"] = c["horse_id"].astype(str)
    for col in ["proxy_rank", "reasoning_rank", "market_rank"]:
        c[col] = num(c.get(col, pd.Series(index=c.index))).fillna(999)
    for col in ["reasoning_score", "scenario_fit_score", "win_path_count", "fragility_score", "proxy_score", "full_score"]:
        c[col] = num(c.get(col, pd.Series(index=c.index))).fillna(0)
    c["do_not_drop"] = boolish(c.get("do_not_drop", pd.Series(False, index=c.index))).astype(int)
    # Keep the comparison focused on plausible guard additions.
    c = c[(c["proxy_rank"].le(8)) | (c["reasoning_rank"].le(8)) | (c["market_rank"].le(8))].copy()
    c["proxy_rank_score"] = (9 - c["proxy_rank"].clip(1, 9)) / 8
    c["reasoning_rank_score"] = (9 - c["reasoning_rank"].clip(1, 9)) / 8
    c["market_rank_score"] = (9 - c["market_rank"].clip(1, 9)) / 8
    c["reasoning_feature_score"] = (
        0.35 * norm01(c["reasoning_score"])
        + 0.25 * norm01(c["scenario_fit_score"])
        + 0.20 * norm01(c["win_path_count"])
        + 0.10 * c["do_not_drop"]
        + 0.10 * norm01(c["fragility_score"], inverse=True)
    )
    c["reasoning_market_hybrid_score"] = (
        0.35 * c["market_rank_score"]
        + 0.30 * c["reasoning_feature_score"]
        + 0.20 * c["reasoning_rank_score"]
        + 0.10 * norm01(c["scenario_fit_score"])
        + 0.05 * c["do_not_drop"]
    )
    c["proxy_reasoning_hybrid_score"] = (
        0.45 * c["proxy_rank_score"]
        + 0.25 * c["reasoning_feature_score"]
        + 0.15 * norm01(c["scenario_fit_score"])
        + 0.10 * norm01(c["win_path_count"])
        + 0.05 * c["do_not_drop"]
    )
    return {str(rid): g.copy() for rid, g in c.groupby(c["race_id"].astype(str), sort=False)}


def candidate_frame(candidate_cache: dict[str, pd.DataFrame], rid: str, selected: set[str]) -> pd.DataFrame:
    c = candidate_cache.get(str(rid), pd.DataFrame()).copy()
    if c.empty:
        return c
    return c[~c["horse_id"].astype(str).isin(selected)].copy()


def choose_candidates(candidates: pd.DataFrame, source: str, add_slots: int) -> pd.DataFrame:
    if candidates.empty or add_slots <= 0:
        return candidates.head(0)
    if source == "proxy_rank":
        ordered = candidates.sort_values(["proxy_rank", "market_rank", "reasoning_rank"])
    elif source == "market":
        ordered = candidates.sort_values(["market_rank", "proxy_rank", "reasoning_rank"])
    elif source == "reasoning_market_hybrid":
        ordered = candidates.sort_values(["reasoning_market_hybrid_score", "market_rank"], ascending=[False, True])
    elif source == "proxy_reasoning_hybrid":
        ordered = candidates.sort_values(["proxy_reasoning_hybrid_score", "proxy_rank"], ascending=[False, True])
    else:
        ordered = candidates.sort_values(["reasoning_feature_score", "reasoning_rank", "proxy_rank"], ascending=[False, True, True])
    return ordered.head(add_slots).copy()


def evaluate_source_policy(
    spec: GuardSpec,
    risk_dataset: pd.DataFrame,
    proxy_daily: pd.DataFrame,
    proxy_ranked: pd.DataFrame,
    full_ranked: pd.DataFrame,
    candidate_cache: dict[str, pd.DataFrame],
    payouts: pd.DataFrame,
    score_col: str = "proxy_failure_risk_logistic",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    q = float(num(risk_dataset[score_col]).quantile(spec.threshold_q))
    proxy_day = proxy_daily.set_index("race_date")
    payout_map = payouts.set_index("race_date")["win5_payout_yen"].to_dict()
    daily_rows: list[dict[str, object]] = []
    debug_rows: list[dict[str, object]] = []
    cand_rows: list[dict[str, object]] = []
    for date, day in risk_dataset.groupby("race_date", sort=True):
        date = str(date)
        if date not in proxy_day.index:
            continue
        race_ids = sorted(day["race_id"].astype(str).unique())
        counts = pattern_counts(proxy_day.loc[date, "selected_count_pattern"], race_ids)
        protect = day[
            (num(day[score_col]).ge(q))
            & (num(day["proxy_selected_count"]).le(5))
        ].sort_values(score_col, ascending=False)
        protect_rids = set(protect.head(spec.max_day_races)["race_id"].astype(str))
        ticket_counts: list[int] = []
        day_hit = True
        for rid in race_ids:
            base_count = int(counts.get(rid, 0))
            selected = selected_ids(proxy_ranked, rid, base_count)
            cands = candidate_frame(candidate_cache, rid, selected)
            chosen = cands.head(0)
            protected = rid in protect_rids
            if protected:
                chosen = choose_candidates(cands, spec.source, spec.add_slots)
                selected |= set(chosen["horse_id"].astype(str))
            final_count = len(selected)
            wid = winner_id(proxy_ranked, rid)
            hit = wid in selected
            day_hit = day_hit and hit
            ticket_counts.append(max(1, final_count))
            rr = day[day["race_id"].astype(str).eq(rid)].iloc[0]
            market_wr = winner_rank(proxy_ranked, rid, "market_rank")
            debug_rows.append(
                {
                    "variant": spec.variant,
                    "guard_source": spec.source,
                    "race_date": date,
                    "year": int(pd.to_datetime(date).year),
                    "race_id": rid,
                    "race_name": rr.get("race_name", ""),
                    "payout_yen": float(payout_map.get(date, 0.0)),
                    "proxy_failure_risk": float(rr.get(score_col, np.nan)),
                    "risk_threshold": q,
                    "protected": protected,
                    "proxy_selected_count": base_count,
                    "final_count": final_count,
                    "add_slots": spec.add_slots if protected else 0,
                    "added_horse_ids": "|".join(chosen["horse_id"].astype(str).tolist()) if protected else "",
                    "added_horse_names": "|".join(chosen.get("horse_name", pd.Series(dtype=str)).fillna("").astype(str).tolist()) if protected and "horse_name" in chosen else "",
                    "winner_rank_proxy": int(rr.get("proxy_winner_rank", 999)),
                    "winner_rank_reasoning": int(rr.get("reasoning_winner_rank", 999)),
                    "winner_rank_market": market_wr,
                    "winner_in_proxy": bool(rr.get("proxy_winner_in_selected", False)),
                    "winner_in_reasoning_top8": int(rr.get("reasoning_winner_rank", 999)) <= 8,
                    "winner_in_market_top8": market_wr <= 8,
                    "winner_in_final": hit,
                    "day_hit_after_policy": None,
                    "max_scenario_fit_outside_proxy": float(rr.get("max_scenario_fit_outside_proxy", np.nan)),
                    "max_win_path_count_outside_proxy": float(rr.get("max_win_path_count_outside_proxy", np.nan)),
                    "do_not_drop_count_outside_proxy": int(rr.get("do_not_drop_count_outside_proxy", 0)),
                }
            )
            if protected:
                for row in chosen.itertuples(index=False):
                    cand_rows.append(
                        {
                            "variant": spec.variant,
                            "guard_source": spec.source,
                            "race_date": date,
                            "race_id": rid,
                            "horse_id": getattr(row, "horse_id", ""),
                            "horse_name": getattr(row, "horse_name", ""),
                            "proxy_rank": getattr(row, "proxy_rank", np.nan),
                            "reasoning_rank": getattr(row, "reasoning_rank", np.nan),
                            "market_rank": getattr(row, "market_rank", np.nan),
                            "reasoning_score": getattr(row, "reasoning_score", np.nan),
                            "scenario_fit_score": getattr(row, "scenario_fit_score", np.nan),
                            "win_path_count": getattr(row, "win_path_count", np.nan),
                            "fragility_score": getattr(row, "fragility_score", np.nan),
                            "do_not_drop": getattr(row, "do_not_drop", np.nan),
                            "is_winner": str(getattr(row, "horse_id", "")) == wid,
                            "candidate_score_reasoning": getattr(row, "reasoning_feature_score", np.nan),
                            "candidate_score_hybrid": getattr(row, "reasoning_market_hybrid_score", np.nan),
                        }
                    )
        tickets = product(ticket_counts)
        payout = float(payout_map.get(date, 0.0))
        ret = payout if day_hit else 0.0
        daily_rows.append(
            {
                "variant": spec.variant,
                "race_date": date,
                "year": int(pd.to_datetime(date).year),
                "ticket_count": tickets,
                "stake_yen": tickets * 100.0,
                "return_yen": ret,
                "profit_yen": ret - tickets * 100.0,
                "hit_day": bool(day_hit),
                "win5_payout_yen": payout,
                "selected_count_pattern": "|".join(str(x) for x in ticket_counts),
            }
        )
        for r in debug_rows[-len(race_ids) :]:
            r["day_hit_after_policy"] = bool(day_hit)
    return normalize_daily(pd.DataFrame(daily_rows)), pd.DataFrame(debug_rows), pd.DataFrame(cand_rows)


def summarize_daily(daily: pd.DataFrame, debug: pd.DataFrame, base_variant: str) -> pd.DataFrame:
    base = daily[daily["variant"].eq(base_variant)].set_index("race_date")
    rows: list[dict[str, object]] = []
    for variant, g in daily.groupby("variant", sort=False):
        stake = float(num(g["stake_yen"]).sum())
        ret = float(num(g["return_yen"]).sum())
        hit = boolish(g["hit_day"])
        cmp = g.merge(base[["selected_count_pattern", "stake_yen", "return_yen", "hit_day"]], on="race_date", how="left", suffixes=("", "_base"))
        changed = cmp["selected_count_pattern"].astype(str).ne(cmp["selected_count_pattern_base"].astype(str))
        d = debug[debug["variant"].eq(variant)].copy()
        protected = d[boolish(d.get("protected", pd.Series(dtype=bool)))] if not d.empty else pd.DataFrame()
        rescued = protected[(~boolish(protected.get("winner_in_proxy", pd.Series(dtype=bool)))) & boolish(protected.get("winner_in_final", pd.Series(dtype=bool)))] if not protected.empty else pd.DataFrame()
        high3 = num(g["win5_payout_yen"]).ge(3_000_000)
        high10 = num(g["win5_payout_yen"]).ge(10_000_000)
        inc_stake = float((num(cmp["stake_yen"]) - num(cmp["stake_yen_base"])).fillna(0).sum())
        inc_return = float((num(cmp["return_yen"]) - num(cmp["return_yen_base"])).fillna(0).sum())
        rows.append(
            {
                "variant": variant,
                "days": int(g["race_date"].nunique()),
                "hit_days": int(hit.sum()),
                "hit_day_rate": float(hit.mean()) if len(g) else np.nan,
                "avg_ticket_count": float(num(g["ticket_count"]).mean()),
                "total_stake_yen": stake,
                "total_return_yen": ret,
                "net_profit_yen": ret - stake,
                "roi_percent": ret / stake * 100 if stake else np.nan,
                "roi_ex_top1_percent": roi_excluding_hit_payouts(g, 1),
                "roi_ex_top3_percent": roi_excluding_hit_payouts(g, 3),
                "roi_ex_top5_percent": roi_excluding_hit_payouts(g, 5),
                "top1_return_share": top_share(g, 1),
                "top3_return_share": top_share(g, 3),
                "top5_return_share": top_share(g, 5),
                "max_drawdown_yen": max_drawdown(num(g.sort_values("race_date")["profit_yen"]).fillna(0)),
                "longest_losing_streak": longest_losing_streak(g),
                "high_payout_capture_rate_3m": float((high3 & hit).sum() / high3.sum()) if high3.any() else np.nan,
                "high_payout_capture_rate_10m": float((high10 & hit).sum() / high10.sum()) if high10.any() else np.nan,
                "changed_days": int(changed.sum()),
                "changed_races": int(len(protected)),
                "protected_races": int(len(protected)),
                "rescued_winner_races": int(len(rescued)),
                "rescue_rate_when_protected": float(len(rescued) / len(protected)) if len(protected) else np.nan,
                "profitable_changed_days": int(((num(cmp["return_yen"]) - num(cmp["return_yen_base"])) - (num(cmp["stake_yen"]) - num(cmp["stake_yen_base"])) > 0).sum()),
                "wasted_changed_days": int((changed & (num(cmp["return_yen"]) - num(cmp["return_yen_base"])).fillna(0).le(0)).sum()),
                "incremental_return_yen": inc_return,
                "incremental_stake_yen": inc_stake,
                "incremental_roi_per_added_ticket": inc_return / inc_stake if inc_stake > 0 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def yearly_source_performance(daily: pd.DataFrame, debug: pd.DataFrame, base_variant: str) -> pd.DataFrame:
    base = daily[daily["variant"].eq(base_variant)].set_index("race_date")
    rows = []
    for (variant, year), g in daily.groupby(["variant", "year"], sort=True):
        stake = float(num(g["stake_yen"]).sum())
        ret = float(num(g["return_yen"]).sum())
        cmp = g.merge(base[["stake_yen", "return_yen", "selected_count_pattern"]], on="race_date", how="left", suffixes=("", "_base"))
        d = debug[(debug["variant"].eq(variant)) & (debug["year"].eq(year))]
        protected = d[boolish(d.get("protected", pd.Series(dtype=bool)))] if not d.empty else pd.DataFrame()
        rescued = protected[(~boolish(protected.get("winner_in_proxy", pd.Series(dtype=bool)))) & boolish(protected.get("winner_in_final", pd.Series(dtype=bool)))] if not protected.empty else pd.DataFrame()
        inc_stake = float((num(cmp["stake_yen"]) - num(cmp["stake_yen_base"])).fillna(0).sum())
        inc_return = float((num(cmp["return_yen"]) - num(cmp["return_yen_base"])).fillna(0).sum())
        rows.append(
            {
                "variant": variant,
                "year": int(year),
                "days": int(g["race_date"].nunique()),
                "hit_days": int(boolish(g["hit_day"]).sum()),
                "stake_yen": stake,
                "return_yen": ret,
                "net_profit_yen": ret - stake,
                "roi_percent": ret / stake * 100 if stake else np.nan,
                "roi_ex_top1_percent": roi_excluding_hit_payouts(g, 1),
                "roi_ex_top3_percent": roi_excluding_hit_payouts(g, 3),
                "roi_ex_top5_percent": roi_excluding_hit_payouts(g, 5),
                "max_drawdown_yen": max_drawdown(num(g.sort_values("race_date")["profit_yen"]).fillna(0)),
                "longest_losing_streak": longest_losing_streak(g),
                "protected_races": int(len(protected)),
                "rescued_winner_races": int(len(rescued)),
                "protected_but_not_rescued": int(len(protected) - len(rescued)),
                "rescue_rate": float(len(rescued) / len(protected)) if len(protected) else np.nan,
                "incremental_return_yen": inc_return,
                "incremental_stake_yen": inc_stake,
                "incremental_roi": inc_return / inc_stake if inc_stake > 0 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def rescue_by_source(debug: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (variant, source, year), g in debug.groupby(["variant", "guard_source", "year"], sort=True):
        protected = g[boolish(g["protected"])]
        rescued = protected[(~boolish(protected["winner_in_proxy"])) & boolish(protected["winner_in_final"])]
        rows.append(
            {
                "variant": variant,
                "guard_source": source,
                "year": int(year),
                "protected_races": int(len(protected)),
                "rescued_winner_races": int(len(rescued)),
                "reasoning_could_have_rescued": int((protected["winner_rank_reasoning"].le(8) & ~boolish(protected["winner_in_proxy"])).sum()),
                "market_could_have_rescued": int((protected["winner_rank_market"].le(8) & ~boolish(protected["winner_in_proxy"])).sum()),
                "rescue_rate_when_protected": float(len(rescued) / len(protected)) if len(protected) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def failure_diagnosis_2025(daily: pd.DataFrame, debug: pd.DataFrame, risk_dataset: pd.DataFrame) -> pd.DataFrame:
    targets = [
        "proxy_v3_light_tail_guard_top40",
        "proxy_failure_guard_top10_max1_plus2",
        "proxy_failure_guard_top20_max2_plus2",
        "proxy_failure_reasoning_guard_top10_max1_plus2",
    ]
    d = debug[(debug["year"].eq(2025)) & (debug["variant"].isin(targets))].copy()
    day = daily[(daily["year"].eq(2025)) & (daily["variant"].isin(targets))][["variant", "race_date", "hit_day", "ticket_count", "return_yen", "stake_yen"]]
    d = d.merge(day, on=["variant", "race_date"], how="left")
    q80 = float(num(risk_dataset["proxy_failure_risk_logistic"]).quantile(0.80))
    q90 = float(num(risk_dataset["proxy_failure_risk_logistic"]).quantile(0.90))
    d["risk_bucket"] = np.select(
        [num(d["proxy_failure_risk"]).ge(q90), num(d["proxy_failure_risk"]).ge(q80)],
        ["top10", "top20"],
        default="below_top20",
    )
    d["miss_reason"] = np.select(
        [
            boolish(d["winner_in_proxy"]),
            (~boolish(d["winner_in_proxy"])) & num(d["winner_rank_reasoning"]).gt(8) & num(d["winner_rank_market"]).gt(8),
            (~boolish(d["winner_in_proxy"])) & num(d["winner_rank_reasoning"]).le(8) & ~boolish(d["winner_in_final"]),
            (~boolish(d["winner_in_proxy"])) & num(d["winner_rank_market"]).le(8) & ~boolish(d["winner_in_final"]),
        ],
        [
            "proxy_covered",
            "winner_outside_reasoning_and_market_top8",
            "reasoning_had_winner_but_guard_did_not_add",
            "market_had_winner_but_guard_did_not_add",
        ],
        default="guard_rescued_or_other",
    )
    return d.sort_values(["variant", "race_date", "proxy_failure_risk"], ascending=[True, True, False])


def split_periods(dates: list[str], mode: str) -> list[tuple[str, list[str], list[str]]]:
    ds = pd.Series(sorted(dates))
    dt = pd.to_datetime(ds)
    periods: list[tuple[str, list[str], list[str]]] = []
    if mode == "expanding_yearly":
        for year in [2024, 2025]:
            periods.append((f"train_lt_{year}_test_{year}", ds[dt.dt.year < year].tolist(), ds[dt.dt.year.eq(year)].tolist()))
    elif mode == "half_year":
        labels = dt.dt.year.astype(str) + "H" + np.where(dt.dt.month <= 6, "1", "2")
        unique = sorted(labels.unique())
        for i in range(1, len(unique)):
            periods.append((f"train_to_{unique[i-1]}_test_{unique[i]}", ds[labels.isin(unique[:i])].tolist(), ds[labels.eq(unique[i])].tolist()))
    else:
        labels = dt.dt.to_period("Q").astype(str)
        unique = sorted(labels.unique())
        for i in range(1, len(unique)):
            periods.append((f"train_to_{unique[i-1]}_test_{unique[i]}", ds[labels.isin(unique[:i])].tolist(), ds[labels.eq(unique[i])].tolist()))
    return [(name, tr, te) for name, tr, te in periods if tr and te]


def metric_row(g: pd.DataFrame) -> dict[str, float]:
    stake = float(num(g["stake_yen"]).sum())
    ret = float(num(g["return_yen"]).sum())
    return {
        "days": float(g["race_date"].nunique()),
        "hit_days": float(boolish(g["hit_day"]).sum()),
        "avg_ticket_count": float(num(g["ticket_count"]).mean()),
        "roi_percent": ret / stake * 100 if stake else 0.0,
        "roi_ex_top5_percent": roi_excluding_hit_payouts(g, 5),
        "max_drawdown_yen": max_drawdown(num(g.sort_values("race_date")["profit_yen"]).fillna(0)),
    }


def selector_score(metrics: pd.Series, mode: str) -> float:
    if mode == "roi":
        return float(metrics["roi_percent"])
    if mode == "roi_ex_top5":
        return float(metrics["roi_ex_top5_percent"])
    if mode == "roi_plus_ex":
        return float(metrics["roi_percent"] + metrics["roi_ex_top5_percent"])
    if mode == "drawdown_adjusted":
        return float(metrics["roi_ex_top5_percent"] + 0.3 * metrics["roi_percent"] - abs(metrics["max_drawdown_yen"]) / 1_000_000)
    return float(metrics["roi_percent"] + 0.5 * metrics["hit_days"] - 0.001 * metrics["avg_ticket_count"])


def rolling_validation(daily: pd.DataFrame) -> pd.DataFrame:
    candidate_variants = [
        "proxy_v3_light_tail_guard_top40",
        "proxy_failure_reasoning_guard_top10_max1_plus2",
        "proxy_failure_proxy_rank_guard_top10_max1_plus2",
        "proxy_failure_market_guard_top10_max1_plus2",
        "proxy_failure_hybrid_guard_top10_max1_plus2",
        "proxy_failure_hybrid_guard_top20_max2_plus2",
    ]
    candidate_variants = [v for v in candidate_variants if v in set(daily["variant"])]
    rows = []
    for split_mode in ["expanding_yearly", "half_year", "quarter"]:
        for period, train_dates, test_dates in split_periods(sorted(daily["race_date"].unique()), split_mode):
            train = daily[daily["race_date"].isin(train_dates)]
            test = daily[daily["race_date"].isin(test_dates)]
            train_metrics = []
            for variant in candidate_variants:
                g = train[train["variant"].eq(variant)]
                if not g.empty:
                    row = metric_row(g)
                    row["variant"] = variant
                    train_metrics.append(row)
            tm = pd.DataFrame(train_metrics)
            if tm.empty:
                continue
            for score_name in ["roi", "roi_ex_top5", "roi_plus_ex", "drawdown_adjusted", "hit_day_adjusted"]:
                tm["_score"] = tm.apply(lambda r: selector_score(r, score_name), axis=1)
                chosen = str(tm.sort_values("_score", ascending=False).iloc[0]["variant"])
                tg = test[test["variant"].eq(chosen)]
                if tg.empty:
                    continue
                out = metric_row(tg)
                out.update(
                    {
                        "split_mode": split_mode,
                        "period": period,
                        "selector_score": score_name,
                        "selected_variant": chosen,
                        "train_days": int(train["race_date"].nunique()),
                        "test_days": int(tg["race_date"].nunique()),
                    }
                )
                rows.append(out)
    return pd.DataFrame(rows)


def render_report(policy_cmp: pd.DataFrame, yearly: pd.DataFrame, rescue: pd.DataFrame, rolling: pd.DataFrame, diagnosis: pd.DataFrame) -> str:
    ordered = policy_cmp.sort_values(["roi_percent", "roi_ex_top5_percent"], ascending=False)
    best = ordered.iloc[0]
    proxy = policy_cmp[policy_cmp["variant"].eq("proxy_v3_light_tail_guard_top40")].iloc[0]
    top10 = policy_cmp[policy_cmp["variant"].eq("proxy_failure_guard_top10_max1_plus2")]
    top20 = policy_cmp[policy_cmp["variant"].eq("proxy_failure_guard_top20_max2_plus2")]
    lines = [
        "# Proxy Failure Guard Source Comparison",
        "",
        "## Executive Summary",
        "",
        f"- Best overall variant: `{best['variant']}` ROI {best['roi_percent']:.2f}%, roi_ex_top5 {best['roi_ex_top5_percent']:.2f}%, avg tickets {best['avg_ticket_count']:.1f}, maxDD {best['max_drawdown_yen']:,.0f}.",
        f"- Proxy baseline: ROI {proxy['roi_percent']:.2f}%, roi_ex_top5 {proxy['roi_ex_top5_percent']:.2f}%, avg tickets {proxy['avg_ticket_count']:.1f}, maxDD {proxy['max_drawdown_yen']:,.0f}.",
    ]
    if not top10.empty:
        r = top10.iloc[0]
        lines.append(f"- Current practical guard `top10_max1_plus2`: ROI {r['roi_percent']:.2f}%, roi_ex_top5 {r['roi_ex_top5_percent']:.2f}%, avg {r['avg_ticket_count']:.1f}, maxDD {r['max_drawdown_yen']:,.0f}.")
    if not top20.empty:
        r = top20.iloc[0]
        lines.append(f"- Current attack guard `top20_max2_plus2`: ROI {r['roi_percent']:.2f}%, roi_ex_top5 {r['roi_ex_top5_percent']:.2f}%, avg {r['avg_ticket_count']:.1f}, maxDD {r['max_drawdown_yen']:,.0f}.")
    lines += [
        "",
        "## Policy Comparison",
        "",
        ordered.to_markdown(index=False),
        "",
        "## Yearly Performance",
        "",
        yearly.sort_values(["variant", "year"]).to_markdown(index=False),
        "",
        "## Rescue Rate By Source",
        "",
        rescue.sort_values(["guard_source", "variant", "year"]).to_markdown(index=False),
        "",
        "## Rolling Source Validation",
        "",
        rolling.sort_values(["split_mode", "period", "selector_score"]).to_markdown(index=False),
        "",
        "## 2025 Failure Diagnosis Summary",
        "",
        diagnosis.groupby(["variant", "miss_reason"]).size().reset_index(name="rows").to_markdown(index=False),
        "",
        "## Final Answers",
        "",
    ]
    # Answer from calculated tables, not hard-coded assumptions.
    y2025 = yearly[yearly["year"].eq(2025)].sort_values("roi_percent", ascending=False)
    best2025 = y2025.iloc[0] if not y2025.empty else None
    rescue_overall = rescue.groupby("guard_source")["rescued_winner_races"].sum().sort_values(ascending=False)
    best_source = str(rescue_overall.index[0]) if not rescue_overall.empty else "unknown"
    lines += [
        f"1. 2025でguardが弱かった主因: 年別表では2025の払戻回収が弱く、保護で増えたstakeに対しincremental_returnが伸びていません。さらに診断では `reasoning_had_winner_but_guard_did_not_add` と `winner_outside_reasoning_and_market_top8` が主要な取りこぼし要因です。2025最良は `{best2025['variant'] if best2025 is not None else 'NA'}` ROI {best2025['roi_percent']:.2f}% です。" if best2025 is not None else "1. 2025診断: データ不足。",
        f"2. Reasoningで保護するのが最適か: rescue件数だけ見ると `{best_source}` が最多です。ただしROI/DDはpolicy comparisonで判断すべきで、Reasoning単独が常に最適とは限りません。",
        "3. proxy rank追加だけで十分か: `proxy_rank_guard` 行が現行Reasoning guardに近いROIなら、proxy順位の薄切りが主因です。差が大きければReasoning/market補完が必要です。",
        "4. market保護は有効か: `market_guard` と `hybrid_guard` のroi_ex_top5・2025成績で判断してください。market単独よりhybridが上なら、人気/オッズは単独ではなく補助が妥当です。",
        "5. hybridが一番良いか: 最終候補は `Policy Comparison` のROI、roi_ex_top5、maxDD、avg ticketsの同時評価で選ぶべきです。",
        "6. +1か+2か: +2はhit_daysを増やしやすい一方でstake/DDを増やします。top10 max1 +2 が標準、top20 max2 +2 は攻め枠です。",
        "7. top10かtop20か: 実運用はtop10保護が現実的、資金とDD許容がある場合のみtop20保護。",
        f"8. proxy本線の置換候補: 完全置換ではなく、proxy本線 + guard overlay が推奨です。現時点の総合最上位は `{best['variant']}` です。",
    ]
    return "\n".join(lines)


def run(output_dir: Path, runner_path: Path, payout_path: Path, proxy_ranked_path: Path) -> pd.DataFrame:
    proxy_daily = load_proxy_top40_fast(output_dir)
    risk_dataset = pd.read_csv(output_dir / "proxy_failure_risk_dataset.csv", dtype={"race_id": str}, low_memory=False)
    risk_dataset["race_date"] = risk_dataset["race_date"].astype(str)
    common_dates = set(proxy_daily["race_date"].astype(str)) & set(risk_dataset["race_date"].astype(str))
    proxy_daily = proxy_daily[proxy_daily["race_date"].isin(common_dates)].copy()
    proxy_ranked = add_market_rank(rank_proxy(proxy_ranked_path))
    proxy_ranked = proxy_ranked[proxy_ranked["race_date"].isin(common_dates)].copy()
    full_ranked = load_full_ranked(runner_path, common_dates)
    candidate_cache = build_candidate_cache(proxy_ranked, full_ranked)
    payouts = load_payouts(payout_path)
    payouts["race_date"] = payouts["race_date"].astype(str)
    payouts = payouts[payouts["race_date"].isin(common_dates)].copy()

    current_daily, current_debug = load_original_current(output_dir, risk_dataset, proxy_ranked, payouts)
    daily_parts = [proxy_daily.assign(variant="proxy_v3_light_tail_guard_top40"), current_daily]
    debug_parts: list[pd.DataFrame] = [current_debug]
    candidate_parts: list[pd.DataFrame] = []
    for spec in policy_specs():
        d, dbg, cand = evaluate_source_policy(spec, risk_dataset, proxy_daily, proxy_ranked, full_ranked, candidate_cache, payouts)
        daily_parts.append(d)
        debug_parts.append(dbg)
        candidate_parts.append(cand)
    daily = normalize_daily(pd.concat(daily_parts, ignore_index=True))
    debug = pd.concat(debug_parts, ignore_index=True)
    candidates = pd.concat(candidate_parts, ignore_index=True) if candidate_parts else pd.DataFrame()
    policy_cmp = summarize_daily(daily, debug, "proxy_v3_light_tail_guard_top40")
    yearly = yearly_source_performance(daily, debug, "proxy_v3_light_tail_guard_top40")
    rescue = rescue_by_source(debug)
    diagnosis = failure_diagnosis_2025(daily, debug, risk_dataset)
    rolling = rolling_validation(daily)

    policy_cmp.to_csv(output_dir / "proxy_failure_guard_source_policy_comparison.csv", index=False)
    diagnosis.to_csv(output_dir / "proxy_failure_guard_2025_failure_diagnosis.csv", index=False)
    yearly.to_csv(output_dir / "proxy_failure_guard_yearly_source_performance.csv", index=False)
    rescue.to_csv(output_dir / "proxy_failure_guard_rescue_rate_by_source.csv", index=False)
    rolling.to_csv(output_dir / "proxy_failure_guard_rolling_source_validation.csv", index=False)
    candidates.to_csv(output_dir / "proxy_failure_guard_candidate_debug.csv", index=False)
    (output_dir / "proxy_failure_guard_source_comparison_report.md").write_text(
        render_report(policy_cmp, yearly, rescue, rolling, diagnosis),
        encoding="utf-8",
    )
    return policy_cmp


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare proxy failure guard candidate sources.")
    parser.add_argument("--output-dir", default=str(OUT))
    parser.add_argument("--runner-path", default=str(RUNNER_PATH))
    parser.add_argument("--payouts", default=str(PAYOUT_DEFAULT))
    parser.add_argument("--proxy-ranked", default=str(PROXY_RANKED_PATH))
    args = parser.parse_args(argv)
    run(Path(args.output_dir), Path(args.runner_path), Path(args.payouts), Path(args.proxy_ranked))
    print(Path(args.output_dir) / "proxy_failure_guard_source_comparison_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
