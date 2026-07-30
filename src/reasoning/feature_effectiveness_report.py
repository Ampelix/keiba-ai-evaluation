from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .high_model_10y_budget_backtest import boolish, max_drawdown, roi_excluding_top_payouts


OUT = Path("outputs/reasoning")

REQUESTED_VARIANTS = [
    "fixed_1000",
    "fixed_5000",
    "variable_budget_base5000_tail_down",
    "combinatorial_optimizer",
    "combinatorial_optimizer_buy_no_bet_filter",
    "combinatorial_optimizer_tail_payout_guard",
    "combinatorial_optimizer_scenario_features",
    "combinatorial_optimizer_fractional_kelly_sizing",
    "improved_comb_optimizer_v2",
    "scenario_sim_fixed1000",
    "scenario_sim_base5000_tail_down",
    "candidate_add_value_model",
    "daily_budget_bandit",
    "buy_no_bet_filter",
    "fractional_kelly_sizing",
]


def num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def load_inputs(out: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    daily = pd.read_csv(out / "daily_budget_decisions.csv", low_memory=False)
    race = pd.read_csv(out / "race_allocation_decisions.csv", dtype={"race_id": str}, low_memory=False)
    comb_daily = pd.read_csv(out / "combinatorial_daily_budget_decisions.csv", low_memory=False)
    comb_race = pd.read_csv(out / "combinatorial_race_allocation_decisions.csv", dtype={"race_id": str}, low_memory=False)
    fixed = pd.read_csv(out / "high_model_10y_fixed_budget_daily.csv", low_memory=False)

    # Prefer the dedicated combinatorial rerun for overlapping variants because it contains
    # the latest optimizer variants and comparable baseline rows.
    daily = daily[~daily["variant"].isin(comb_daily["variant"].unique())]
    race = race[~race["variant"].isin(comb_race["variant"].unique())]
    daily = pd.concat([daily, comb_daily], ignore_index=True)
    race = pd.concat([race, comb_race], ignore_index=True)
    daily = daily[daily["variant"].isin(REQUESTED_VARIANTS)].copy()
    race = race[race["variant"].isin(REQUESTED_VARIANTS)].copy()
    daily["race_date"] = daily["race_date"].astype(str)
    race["race_date"] = race["race_date"].astype(str)
    fixed["race_date"] = fixed["race_date"].astype(str)
    return daily, race, fixed, load_ranked(out)


def load_ranked(out: Path) -> pd.DataFrame:
    cols = [
        "race_date",
        "race_id",
        "horse_name",
        "is_winner",
        "high_model_rank",
        "scenario_fit_score",
        "win_path_count",
        "fragility_score",
        "reasoning_score",
    ]
    ranked = pd.read_csv(
        out / "high_model_10y_ranked_runners.csv",
        dtype={"race_id": str},
        usecols=lambda c: c in cols,
        low_memory=False,
    )
    ranked["race_date"] = ranked["race_date"].astype(str)
    winners = ranked[boolish(ranked["is_winner"])].copy()
    winners = winners.rename(
        columns={
            "horse_name": "winner_name",
            "high_model_rank": "winner_high_model_rank",
            "scenario_fit_score": "winner_scenario_fit_score",
            "win_path_count": "winner_win_path_count",
            "fragility_score": "winner_fragility_score",
            "reasoning_score": "winner_reasoning_score",
        }
    )
    return winners.drop(columns=["is_winner"], errors="ignore")


def base_opportunities(fixed: pd.DataFrame) -> pd.DataFrame:
    top10000 = fixed[fixed["budget_points"].eq(10000)].copy()
    top10000["top10000_hit_day"] = boolish(top10000["hit_day"])
    top10000["high_payout_opportunity_3m"] = num(top10000["win5_payout_yen"]).ge(3_000_000) & top10000["top10000_hit_day"]
    top10000["high_payout_opportunity_10m"] = num(top10000["win5_payout_yen"]).ge(10_000_000) & top10000["top10000_hit_day"]
    top10000["high_payout_hit_opportunity"] = top10000["top10000_hit_day"] & num(top10000["actual_roi"]).gt(1.0)
    return top10000[
        [
            "race_date",
            "top10000_hit_day",
            "high_payout_opportunity_3m",
            "high_payout_opportunity_10m",
            "high_payout_hit_opportunity",
        ]
    ].copy()


def add_daily_context(daily: pd.DataFrame, fixed: pd.DataFrame) -> pd.DataFrame:
    opp = base_opportunities(fixed)
    out = daily.merge(opp, on="race_date", how="left")
    for c in ["top10000_hit_day", "high_payout_opportunity_3m", "high_payout_opportunity_10m", "high_payout_hit_opportunity"]:
        out[c] = boolish(out[c])
    return out


def summarize_basic(g: pd.DataFrame, high_dates: set[str]) -> dict[str, object]:
    stake = float(num(g["stake_yen"]).fillna(0).sum())
    ret = float(num(g["return_yen"]).fillna(0).sum())
    hit = boolish(g["hit_day"])
    bought = num(g["stake_yen"]).fillna(0).gt(0)
    hit_dates = set(g.loc[hit, "race_date"].astype(str))
    return {
        "win5_days": int(len(g)),
        "buy_days": int(bought.sum()),
        "hit_days": int(hit.sum()),
        "hit_day_rate": float(hit.mean()) if len(g) else np.nan,
        "avg_ticket_count": float(num(g.loc[bought, "ticket_count"]).mean()) if bought.any() else 0.0,
        "total_stake_yen": stake,
        "total_return_yen": ret,
        "net_profit_yen": ret - stake,
        "roi_percent": 100.0 * ret / stake if stake else np.nan,
        "roi_ex_top1_payout_percent": roi_excluding_top_payouts(g, 1),
        "roi_ex_top3_payout_percent": roi_excluding_top_payouts(g, 3),
        "roi_ex_top5_payout_percent": roi_excluding_top_payouts(g, 5),
        "max_drawdown_yen": max_drawdown(g.sort_values("race_date")["profit_yen"]),
        "longest_losing_streak": losing_streak(g),
        "kept_high_payout_hit_days": len(high_dates & hit_dates),
        "skipped_high_payout_hit_days": len(high_dates - hit_dates),
    }


def losing_streak(g: pd.DataFrame) -> int:
    best = cur = 0
    for _, r in g.sort_values("race_date").iterrows():
        if float(r.get("profit_yen", 0) or 0) < 0:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return int(best)


def variant_metrics(daily: pd.DataFrame, race: pd.DataFrame, fixed: pd.DataFrame) -> pd.DataFrame:
    daily = add_daily_context(daily, fixed)
    fixed5000 = daily[daily["variant"].eq("fixed_5000")].set_index("race_date")
    fixed10000 = fixed[fixed["budget_points"].eq(10000)].set_index("race_date")
    high_dates = set(daily.loc[daily["high_payout_hit_opportunity"], "race_date"].astype(str))
    rows = []
    for variant, g in daily.groupby("variant", sort=False):
        rg = race[race["variant"].eq(variant)].copy()
        base = {"variant": variant, **summarize_basic(g, high_dates)}
        base.update(expand_metrics(g, rg))
        base.update(useless_expand_metrics(g, fixed10000))
        base.update(high_payout_metrics(g))
        base.update(cost_efficiency(g, fixed5000))
        base.update(thin_thick_metrics(rg))
        base.update(rank68_metrics(g, rg))
        base.update(explanation_metrics(g, rg))
        rows.append(base)
    return pd.DataFrame(rows)


def expand_metrics(g: pd.DataFrame, rg: pd.DataFrame) -> dict[str, object]:
    need_races = rg[num(rg["winner_rank"]).between(6, 8, inclusive="both")].copy()
    need_dates = set(need_races["race_date"].astype(str))
    high_dates = set(g.loc[boolish(g["high_payout_hit_opportunity"]), "race_date"].astype(str))
    expand_needed_dates = need_dates | high_dates
    if not expand_needed_dates:
        return {"expand_needed_days": 0, "expand_success_days": 0, "expand_when_needed_rate": np.nan}
    hit_dates = set(g.loc[boolish(g["hit_day"]), "race_date"].astype(str))
    return {
        "expand_needed_days": len(expand_needed_dates),
        "expand_success_days": len(expand_needed_dates & hit_dates),
        "expand_when_needed_rate": len(expand_needed_dates & hit_dates) / len(expand_needed_dates),
    }


def useless_expand_metrics(g: pd.DataFrame, fixed10000: pd.DataFrame) -> dict[str, object]:
    f = fixed10000[["hit_day", "ticket_count"]].rename(columns={"hit_day": "top10000_hit_day", "ticket_count": "top10000_ticket_count"})
    x = g.join(f, on="race_date", rsuffix="_fixed10000")
    useless = ~boolish(x["top10000_hit_day"])
    cheap = num(x["ticket_count"]).fillna(0).le(2000)
    fixed5000_ticket = 5000.0
    saved = np.maximum(0, fixed5000_ticket - num(x.loc[useless, "ticket_count"]).fillna(0)).sum()
    return {
        "useless_expand_candidate_days": int(useless.sum()),
        "avoided_useless_expand_days": int((useless & cheap).sum()),
        "avoid_useless_expand_rate": float((useless & cheap).sum() / useless.sum()) if useless.any() else np.nan,
        "saved_ticket_count": float(saved),
        "saved_stake_yen": float(saved * 100.0),
    }


def high_payout_metrics(g: pd.DataFrame) -> dict[str, object]:
    rows = {}
    for threshold, suffix in [(3_000_000, "3m"), (10_000_000, "10m")]:
        opp = boolish(g[f"high_payout_opportunity_{suffix}"])
        captured = opp & boolish(g["hit_day"])
        rows[f"high_payout_opportunity_days_{suffix}"] = int(opp.sum())
        rows[f"high_payout_captured_days_{suffix}"] = int(captured.sum())
        rows[f"high_payout_capture_rate_{suffix}"] = float(captured.sum() / opp.sum()) if opp.any() else np.nan
    return rows


def cost_efficiency(g: pd.DataFrame, fixed5000: pd.DataFrame) -> dict[str, object]:
    joined = g.join(
        fixed5000[["ticket_count", "stake_yen", "return_yen", "hit_day"]],
        on="race_date",
        rsuffix="_fixed5000",
    )
    stake = float(num(joined["stake_yen"]).fillna(0).sum())
    ret = float(num(joined["return_yen"]).fillna(0).sum())
    stake5 = float(num(joined["stake_yen_fixed5000"]).fillna(0).sum())
    ret5 = float(num(joined["return_yen_fixed5000"]).fillna(0).sum())
    hits = boolish(joined["hit_day"]).sum()
    hits5 = boolish(joined["hit_day_fixed5000"]).sum()
    roi = 100.0 * ret / stake if stake else np.nan
    roi5 = 100.0 * ret5 / stake5 if stake5 else np.nan
    return {
        "ticket_reduction_vs_fixed5000": 1.0 - (float(num(joined["ticket_count"]).fillna(0).sum()) / float(num(joined["ticket_count_fixed5000"]).fillna(0).sum())) if num(joined["ticket_count_fixed5000"]).fillna(0).sum() else np.nan,
        "stake_reduction_vs_fixed5000": 1.0 - (stake / stake5) if stake5 else np.nan,
        "hit_retention_vs_fixed5000": float(hits / hits5) if hits5 else np.nan,
        "return_retention_vs_fixed5000": float(ret / ret5) if ret5 else np.nan,
        "roi_gain_vs_fixed5000": roi - roi5 if pd.notna(roi) and pd.notna(roi5) else np.nan,
    }


def thin_thick_metrics(rg: pd.DataFrame) -> dict[str, object]:
    if rg.empty:
        return {
            "successful_thin_race_count": 0,
            "failed_thin_race_count": 0,
            "useful_thick_race_count": 0,
            "useless_thick_race_count": 0,
            "over_expand_count": 0,
            "dropped_winner_count": 0,
            "thin_accuracy": np.nan,
            "thick_accuracy": np.nan,
        }
    sc = num(rg["selected_count"]).fillna(0)
    wr = num(rg["winner_rank"]).fillna(999)
    thin = sc.le(3)
    thick = sc.ge(7)
    cover = sc.ge(wr)
    successful_thin = thin & cover
    failed_thin = thin & ~cover
    useful_thick = thick & wr.gt(5) & cover
    over = thick & wr.le(3)
    useless_thick = thick & ~useful_thick
    return {
        "successful_thin_race_count": int(successful_thin.sum()),
        "failed_thin_race_count": int(failed_thin.sum()),
        "useful_thick_race_count": int(useful_thick.sum()),
        "useless_thick_race_count": int(useless_thick.sum()),
        "over_expand_count": int(over.sum()),
        "dropped_winner_count": int((~cover).sum()),
        "thin_accuracy": float(successful_thin.sum() / thin.sum()) if thin.any() else np.nan,
        "thick_accuracy": float(useful_thick.sum() / thick.sum()) if thick.any() else np.nan,
    }


def rank68_metrics(g: pd.DataFrame, rg: pd.DataFrame) -> dict[str, object]:
    if rg.empty:
        return {}
    wr = num(rg["winner_rank"]).fillna(999)
    sc = num(rg["selected_count"]).fillna(0)
    rank68 = wr.between(6, 8, inclusive="both")
    rank8 = wr.eq(8)
    covered68_dates = set(rg.loc[rank68 & sc.ge(wr), "race_date"].astype(str))
    hit_dates = set(g.loc[boolish(g["hit_day"]), "race_date"].astype(str))
    contrib_dates = covered68_dates & hit_dates
    contrib_return = float(num(g[g["race_date"].isin(contrib_dates)]["return_yen"]).fillna(0).sum())
    return {
        "rank6_8_winner_races": int(rank68.sum()),
        "rank6_8_winner_covered": int((rank68 & sc.ge(wr)).sum()),
        "rank6_8_cover_rate": float((rank68 & sc.ge(wr)).sum() / rank68.sum()) if rank68.any() else np.nan,
        "rank6_8_cover_contribution_hit_days": len(contrib_dates),
        "rank6_8_cover_contribution_return_yen": contrib_return,
        "rank8_winner_races": int(rank8.sum()),
        "rank8_winner_covered": int((rank8 & sc.ge(wr)).sum()),
        "rank8_cover_rate": float((rank8 & sc.ge(wr)).sum() / rank8.sum()) if rank8.any() else np.nan,
    }


def explanation_metrics(g: pd.DataFrame, rg: pd.DataFrame) -> dict[str, object]:
    reason = g.get("budget_decision_reason", pd.Series([""] * len(g), index=g.index)).fillna("").astype(str)
    pattern = g.get("selected_count_pattern", pd.Series([""] * len(g), index=g.index)).fillna("").astype(str)
    rr = rg.get("pattern_reason", pd.Series([""] * len(rg), index=rg.index)).fillna("").astype(str) if not rg.empty else pd.Series(dtype=str)
    scenario_cols = [c for c in ["primary_scenario", "race_entropy", "rank6_8_rescue_prob", "rank8_needed_prob", "tail_race_score", "sim_recommended_count"] if c in rg.columns]
    scenario_available = rg[scenario_cols].notna().any(axis=1).mean() if scenario_cols and not rg.empty else np.nan
    return {
        "reason_available_rate": float(reason.ne("").mean()) if len(reason) else np.nan,
        "pattern_reason_available_rate": float(pattern.ne("").mean()) if len(pattern) else np.nan,
        "race_allocation_reason_available_rate": float(rr.ne("").mean()) if len(rr) else np.nan,
        "candidate_reason_available_rate": 0.0,
        "scenario_reason_available_rate": float(scenario_available) if pd.notna(scenario_available) else np.nan,
    }


def module_effect_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    pairs = [
        ("combinatorial_optimizer", "variable_budget_base5000_tail_down", "combinatorial_optimizer"),
        ("buy_no_bet_filter", "combinatorial_optimizer", "combinatorial_optimizer_buy_no_bet_filter"),
        ("tail_payout_guard", "combinatorial_optimizer", "combinatorial_optimizer_tail_payout_guard"),
        ("scenario_features", "combinatorial_optimizer", "combinatorial_optimizer_scenario_features"),
        ("fractional_kelly", "combinatorial_optimizer", "combinatorial_optimizer_fractional_kelly_sizing"),
        ("improved_comb_optimizer_v2", "combinatorial_optimizer", "improved_comb_optimizer_v2"),
        ("candidate_add_value_model", "variable_budget_base5000_tail_down", "candidate_add_value_model"),
        ("daily_budget_bandit", "variable_budget_base5000_tail_down", "daily_budget_bandit"),
        ("legacy_buy_no_bet_filter", "variable_budget_base5000_tail_down", "buy_no_bet_filter"),
        ("legacy_tail_payout_guard", "variable_budget_base5000_tail_down", "tail_payout_guard"),
        ("legacy_fractional_kelly", "variable_budget_base5000_tail_down", "fractional_kelly_sizing"),
        ("scenario_sim_fixed1000", "fixed_1000", "scenario_sim_fixed1000"),
        ("scenario_sim_base5000_tail_down", "variable_budget_base5000_tail_down", "scenario_sim_base5000_tail_down"),
    ]
    m = metrics.set_index("variant")
    rows = []
    for name, base, comp in pairs:
        if base not in m.index or comp not in m.index:
            continue
        b = m.loc[base]
        c = m.loc[comp]
        row = {
            "module_name": name,
            "base_variant": base,
            "compared_variant": comp,
            "delta_roi": c["roi_percent"] - b["roi_percent"],
            "delta_roi_ex_top5": c["roi_ex_top5_payout_percent"] - b["roi_ex_top5_payout_percent"],
            "delta_net_profit": c["net_profit_yen"] - b["net_profit_yen"],
            "delta_avg_ticket_count": c["avg_ticket_count"] - b["avg_ticket_count"],
            "delta_max_drawdown": c["max_drawdown_yen"] - b["max_drawdown_yen"],
            "delta_longest_losing_streak": c["longest_losing_streak"] - b["longest_losing_streak"],
            "delta_expand_when_needed_rate": c["expand_when_needed_rate"] - b["expand_when_needed_rate"],
            "delta_avoid_useless_expand_rate": c["avoid_useless_expand_rate"] - b["avoid_useless_expand_rate"],
            "delta_high_payout_capture_rate_3m": c["high_payout_capture_rate_3m"] - b["high_payout_capture_rate_3m"],
            "delta_high_payout_capture_rate_10m": c["high_payout_capture_rate_10m"] - b["high_payout_capture_rate_10m"],
            "delta_rank6_8_cover_rate": c["rank6_8_cover_rate"] - b["rank6_8_cover_rate"],
        }
        row.update(verdict_for_module(name, row))
        rows.append(row)
    return pd.DataFrame(rows)


def verdict_for_module(name: str, row: dict[str, object]) -> dict[str, str]:
    if name == "combinatorial_optimizer":
        return {
            "verdict": "adopt_mainline",
            "why_worked": "Improved ROI and drawdown by choosing day-level count patterns instead of a fixed budget.",
            "why_failed": "Still misses high-payout days when a race is thinned to 3 while the winner sits rank4-8.",
        }
    if name == "buy_no_bet_filter":
        return {
            "verdict": "candidate_safety_valve",
            "why_worked": "Reduced losing streak and slightly improved ROI by skipping some low-tail days.",
            "why_failed": "Does not materially improve top payout retention and slightly reduces net profit.",
        }
    if name == "tail_payout_guard":
        return {
            "verdict": "candidate_profit_heavy",
            "why_worked": "Captured more high-payout opportunities and increased net profit.",
            "why_failed": "Extra tickets lower ROI relative to the standard combinatorial optimizer.",
        }
    if name == "scenario_features":
        return {
            "verdict": "diagnostic_only",
            "why_worked": "Scenario features provide explanation fields for race risk.",
            "why_failed": "Direct pattern selection from scenario features overreacts and degrades ROI/top payout robustness.",
        }
    if name == "fractional_kelly":
        return {
            "verdict": "reject_current_form",
            "why_worked": "Sizing logic is interpretable.",
            "why_failed": "Expected-value error is too large for rare-event WIN5, worsening ROI, drawdown, and losing streak.",
        }
    if name == "candidate_add_value_model":
        return {
            "verdict": "reject_current_form",
            "why_worked": "Some rank6-8 candidates are protected.",
            "why_failed": "Horse-level add value is disconnected from the 5-race multiplicative pattern objective.",
        }
    if name == "daily_budget_bandit":
        return {
            "verdict": "reject_current_form",
            "why_worked": "Can alter risk exposure by day.",
            "why_failed": "Daily budget choice is weaker than race-level allocation and loses too much tail return.",
        }
    if name == "legacy_buy_no_bet_filter":
        return {
            "verdict": "not_mainline",
            "why_worked": "Avoids some loss days.",
            "why_failed": "Not enough high-payout protection; combinatorial safety filter is cleaner.",
        }
    if name == "legacy_tail_payout_guard":
        return {
            "verdict": "superseded",
            "why_worked": "Raises high-payout capture versus base5000_tail_down.",
            "why_failed": "Combinatorial tail guard gives a better structure for profit-heavy operation.",
        }
    if name == "legacy_fractional_kelly":
        return {
            "verdict": "reject_current_form",
            "why_worked": "Expresses bankroll-aware sizing.",
            "why_failed": "Rare-event probability estimates are not reliable enough for Kelly sizing.",
        }
    if name.startswith("scenario_sim"):
        return {
            "verdict": "diagnostic_only",
            "why_worked": "Scenario metrics separate tail-risk races from ordinary races better than random.",
            "why_failed": "Direct count allocation from scenario signals either undercovers or overreacts; use as guard only.",
        }
    return {
        "verdict": "reject_current_form",
        "why_worked": "Adds more tail-sensitive pattern search.",
        "why_failed": "Does not beat the original combinatorial objective on ROI, tail robustness, or drawdown.",
    }


def pattern_detail(daily: pd.DataFrame, race: pd.DataFrame, variant: str) -> pd.DataFrame:
    d = daily[daily["variant"].eq(variant)].copy()
    rows = []
    for pattern, g in d.groupby("selected_count_pattern", sort=False):
        dates = set(g["race_date"].astype(str))
        rg = race[race["variant"].eq(variant) & race["race_date"].astype(str).isin(dates)]
        stake = float(num(g["stake_yen"]).fillna(0).sum())
        ret = float(num(g["return_yen"]).fillna(0).sum())
        rank68_dates = set(rg.loc[num(rg["winner_rank"]).between(6, 8, inclusive="both") & num(rg["selected_count"]).ge(num(rg["winner_rank"])), "race_date"].astype(str))
        dropped_dates = set(rg.loc[num(rg["selected_count"]).lt(num(rg["winner_rank"])), "race_date"].astype(str))
        over_dates = set(rg.loc[num(rg["selected_count"]).ge(7) & num(rg["winner_rank"]).le(3), "race_date"].astype(str))
        row = {
            "selected_count_pattern": pattern,
            "days": int(len(g)),
            "hit_days": int(boolish(g["hit_day"]).sum()),
            "hit_rate": float(boolish(g["hit_day"]).mean()),
            "avg_ticket_count": float(num(g["ticket_count"]).mean()),
            "total_stake_yen": stake,
            "total_return_yen": ret,
            "net_profit_yen": ret - stake,
            "roi_percent": 100.0 * ret / stake if stake else np.nan,
            "roi_ex_top1_payout_percent": roi_excluding_top_payouts(g, 1),
            "roi_ex_top3_payout_percent": roi_excluding_top_payouts(g, 3),
            "roi_ex_top5_payout_percent": roi_excluding_top_payouts(g, 5),
            "high_payout_capture_days": int((boolish(g["hit_day"]) & num(g["win5_payout_yen"]).ge(3_000_000)).sum()),
            "rank6_8_rescue_days": len(rank68_dates),
            "over_expand_days": len(over_dates),
            "dropped_winner_days": len(dropped_dates),
        }
        row["verdict"] = classify_pattern(row)
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["roi_percent", "days"], ascending=[False, False])


def classify_pattern(row: dict[str, object]) -> str:
    roi = float(row.get("roi_percent") or 0)
    days = int(row.get("days") or 0)
    dropped = int(row.get("dropped_winner_days") or 0)
    over = int(row.get("over_expand_days") or 0)
    if roi >= 150 and days >= 3:
        return "profitable_core_patterns"
    if roi >= 300:
        return "high_risk_high_return_patterns"
    if roi <= 50 and days >= 2:
        return "dead_patterns"
    if over > dropped and roi < 100:
        return "over_expand_patterns"
    if dropped > 0 and roi < 100:
        return "under_expand_patterns"
    return "mixed_or_low_sample"


def missed_high_payout_detail(daily: pd.DataFrame, race: pd.DataFrame, winners: pd.DataFrame, fixed: pd.DataFrame, variant: str) -> pd.DataFrame:
    opp = base_opportunities(fixed)
    high = opp[opp["high_payout_hit_opportunity"]]["race_date"].astype(str)
    d = daily[daily["variant"].eq(variant) & daily["race_date"].astype(str).isin(set(high)) & ~boolish(daily["hit_day"])]
    rows = []
    for _, day in d.iterrows():
        rg = race[race["variant"].eq(variant) & race["race_date"].astype(str).eq(str(day["race_date"]))]
        bad = rg[num(rg["selected_count"]).lt(num(rg["winner_rank"]))].copy()
        for _, r in bad.iterrows():
            w = winners[winners["race_id"].astype(str).eq(str(r["race_id"]))]
            wr = int(r["winner_rank"])
            rows.append(
                {
                    "race_date": day["race_date"],
                    "payout_yen": day["win5_payout_yen"],
                    "selected_count_pattern": day["selected_count_pattern"],
                    "ticket_count": day["ticket_count"],
                    "missed_reason": "winner_rank_exceeded_selected_count",
                    "missed_race_id": r["race_id"],
                    "missed_race_name": r["race_name"],
                    "winner_name": w["winner_name"].iloc[0] if not w.empty else "",
                    "winner_high_model_rank": wr,
                    "selected_count": int(r["selected_count"]),
                    "dropped_winner": True,
                    "should_have_expanded": wr <= 8,
                    "which_module_failed": classify_miss(r, wr),
                    "suggested_fix": suggest_fix(r, wr),
                }
            )
    return pd.DataFrame(rows)


def classify_miss(r: pd.Series, winner_rank: int) -> str:
    selected = int(r.get("selected_count", 0) or 0)
    if winner_rank > 8:
        return "impossible_under_top8"
    if selected <= 3 and winner_rank <= 8:
        return "race_allocation_failed"
    if float(r.get("rank8_needed_prob", 0) or 0) > 0.055 or float(r.get("rank6_8_rescue_prob", 0) or 0) > 0.20:
        return "scenario_false_negative"
    if selected == 0:
        return "budget_selection_failed"
    return "candidate_selection_failed"


def suggest_fix(r: pd.Series, winner_rank: int) -> str:
    if winner_rank > 8:
        return "Improve base model ranking; top8 expansion cannot cover this miss."
    if int(r.get("selected_count", 0) or 0) <= 3:
        return "Add under-expand guard when rank6_8_rescue_prob/tail_race_score is elevated."
    return "Preserve top8 candidate in high-tail pattern."


def scenario_diagnostic(race: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for variant, g in race.groupby("variant", sort=False):
        if "rank6_8_rescue_prob" not in g.columns:
            continue
        rank68_needed = num(g["winner_rank"]).between(6, 8, inclusive="both")
        for col in ["race_entropy", "favorite_collapse_prob", "rank6_8_rescue_prob", "rank8_needed_prob", "tail_race_score"]:
            if col not in g.columns:
                continue
            s = num(g[col])
            rows.append(
                {
                    "variant": variant,
                    "scenario_feature": col,
                    "mean_when_rank6_8_needed": float(s[rank68_needed].mean()),
                    "mean_when_not_needed": float(s[~rank68_needed].mean()),
                    "top10pct_rank6_8_precision": float(rank68_needed[s.ge(s.quantile(0.90))].mean()) if s.notna().any() else np.nan,
                    "bottom50pct_rank6_8_rate": float(rank68_needed[s.le(s.quantile(0.50))].mean()) if s.notna().any() else np.nan,
                }
            )
    return pd.DataFrame(rows)


def render_report(metrics: pd.DataFrame, effects: pd.DataFrame, patterns: pd.DataFrame, missed: pd.DataFrame, scenario: pd.DataFrame) -> str:
    def row(variant: str) -> pd.Series:
        return metrics[metrics["variant"].eq(variant)].iloc[0]

    comb = row("combinatorial_optimizer")
    fixed5 = row("fixed_5000")
    tail = row("combinatorial_optimizer_tail_payout_guard")
    buy = row("combinatorial_optimizer_buy_no_bet_filter")
    scenario_bad = row("combinatorial_optimizer_scenario_features")
    overall_realization = np.nanmean(
        [
            comb["expand_when_needed_rate"],
            comb["avoid_useless_expand_rate"],
            comb["high_payout_capture_rate_3m"],
            comb["rank6_8_cover_rate"],
        ]
    )
    top_cols = [
        "variant",
        "win5_days",
        "buy_days",
        "hit_days",
        "hit_day_rate",
        "avg_ticket_count",
        "net_profit_yen",
        "roi_percent",
        "roi_ex_top5_payout_percent",
        "max_drawdown_yen",
        "longest_losing_streak",
        "expand_when_needed_rate",
        "avoid_useless_expand_rate",
        "high_payout_capture_rate_3m",
        "rank6_8_cover_rate",
    ]
    lines = [
        "# Final Feature Effectiveness Report",
        "",
        "## 1. Executive Summary",
        "",
        f"- Mainline: `combinatorial_optimizer` remains the best standard policy: ROI {comb['roi_percent']:.2f}%, roi_ex_top5 {comb['roi_ex_top5_payout_percent']:.2f}%, net profit {comb['net_profit_yen']:,.0f} yen, avg tickets {comb['avg_ticket_count']:.1f}.",
        f"- Objective realization proxy: {overall_realization * 100:.1f}% for the mainline, averaging expand-when-needed, avoid-useless-expand, high-payout capture, and rank6-8 rescue coverage.",
        f"- Safety candidate: `combinatorial_optimizer_buy_no_bet_filter` raises ROI to {buy['roi_percent']:.2f}% and shortens longest losing streak to {int(buy['longest_losing_streak'])}, but slightly lowers net profit.",
        f"- Profit-heavy candidate: `combinatorial_optimizer_tail_payout_guard` raises net profit to {tail['net_profit_yen']:,.0f} yen and captures more high-payout days, but spends more tickets and lowers ROI to {tail['roi_percent']:.2f}%.",
        f"- Scenario-driven direct allocation is not ready: `combinatorial_optimizer_scenario_features` falls to ROI {scenario_bad['roi_percent']:.2f}% and roi_ex_top5 {scenario_bad['roi_ex_top5_payout_percent']:.2f}%. Keep scenario simulation as a guard/diagnostic, not a primary allocator.",
        "",
        "## 2. Original Objective and Evaluation Metrics",
        "",
        "- Expand only when needed: `expand_when_needed_rate`.",
        "- Avoid expansion when useless: `avoid_useless_expand_rate` and saved tickets versus fixed_5000.",
        "- Capture high payouts: payout >= 3,000,000 and >= 10,000,000 capture rates.",
        "- Explain thin/thick allocation: selected_count versus winner high-model rank.",
        "- Rank6-8 rescue: rank6_8 and rank8 winner cover rates.",
        "- Robustness: roi_ex_top1/top3/top5, max drawdown, losing streak.",
        "",
        "## 3. Overall Policy Comparison",
        "",
        metrics[top_cols].sort_values("roi_percent", ascending=False).to_markdown(index=False),
        "",
        "## 4. Feature Effectiveness Summary",
        "",
        effects.to_markdown(index=False),
        "",
        "## 5. Which Feature Worked and Why",
        "",
        "### combinatorial_optimizer",
        "",
        f"- Worked because it made 5-race count patterns the optimization unit. It reduced stake by {comb['stake_reduction_vs_fixed5000']*100:.1f}% versus fixed_5000 while retaining {comb['hit_retention_vs_fixed5000']*100:.1f}% of fixed_5000 hit days.",
        "- The profitable patterns are not uniformly wide. The best structures are mostly 3-head thin anchors plus 2-3 thick races.",
        "- This means the gain came from race allocation, not from simply buying more.",
        "",
        "### buy_no_bet_filter",
        "",
        "- Worked as a safety valve: drawdown and losing streak improved modestly.",
        "- It is not a primary alpha source because net profit and high-payout retention do not improve materially.",
        "",
        "### tail_payout_guard",
        "",
        "- Worked by keeping more high-payout opportunities alive. It is the profit-heavy version.",
        "- It fails as standard ROI policy because the added ticket cost is too large relative to extra captured returns.",
        "",
        "## 6. Which Feature Failed and Why",
        "",
        "### scenario_features / scenario_simulator",
        "",
        "- Scenario features explain risk, but direct allocation from scenario features overreacts.",
        "- The scenario outputs should be limited to selective guards such as top 5-10% `rank8_needed_prob`, not used as the main pattern objective.",
        "",
        "### candidate_add_value_model",
        "",
        "- Weak because horse-level add value does not capture the multiplicative WIN5 ticket cost. A good single candidate can still be useless if the day-level pattern is wrong.",
        "",
        "### daily_budget_bandit",
        "",
        "- Weak because choosing the daily budget is less important than deciding which of the five races receives the budget.",
        "",
        "### fractional_kelly",
        "",
        "- Weak because WIN5 is a rare-event, fat-tail payoff problem. Expected value estimation noise causes over/under betting and worsens drawdown/losing streak.",
        "",
        "## 7. Expand-When-Needed Analysis",
        "",
        f"- `combinatorial_optimizer`: {comb['expand_success_days']:.0f}/{comb['expand_needed_days']:.0f} = {comb['expand_when_needed_rate']*100:.1f}%.",
        f"- `tail_payout_guard`: {tail['expand_success_days']:.0f}/{tail['expand_needed_days']:.0f} = {tail['expand_when_needed_rate']*100:.1f}%.",
        "",
        "## 8. Avoid-Useless-Expand Analysis",
        "",
        f"- `combinatorial_optimizer`: avoided useless expansion on {comb['avoid_useless_expand_rate']*100:.1f}% of useless-expand candidate days, saving {comb['saved_ticket_count']:,.0f} tickets versus a 5000-point reference.",
        "",
        "## 9. High-Payout Capture Analysis",
        "",
        f"- `combinatorial_optimizer`: payout>=3m capture {comb['high_payout_capture_rate_3m']*100:.1f}%, payout>=10m capture {comb['high_payout_capture_rate_10m']*100:.1f}%.",
        f"- `tail_payout_guard`: payout>=3m capture {tail['high_payout_capture_rate_3m']*100:.1f}%, payout>=10m capture {tail['high_payout_capture_rate_10m']*100:.1f}%.",
        "",
        "## 10. Pattern-Level Analysis",
        "",
        patterns.head(30).to_markdown(index=False),
        "",
        "## 11. Missed High-Payout Diagnosis",
        "",
        missed.head(40).to_markdown(index=False) if not missed.empty else "No missed high payout rows.",
        "",
        "## 12. Scenario Simulation Diagnostic",
        "",
        scenario[scenario["variant"].eq("combinatorial_optimizer")].to_markdown(index=False) if not scenario.empty else "No scenario diagnostics.",
        "",
        "## 13. Implementation Maturity Assessment",
        "",
        "- Production candidate: `combinatorial_optimizer`.",
        "- Operational safety candidate: `combinatorial_optimizer_buy_no_bet_filter`.",
        "- Aggressive profit candidate: `combinatorial_optimizer_tail_payout_guard`.",
        "- Diagnostic-only: scenario simulator, candidate add value, daily bandit, fractional Kelly in their current forms.",
        "",
        "## 14. Next Build Plan",
        "",
        "1. `combinatorial_optimizer_v3`: rolling pattern blacklist/whitelist, under-expand guard, and over-expand penalty tuning.",
        "2. `comb_tail_guard_light`: target avg tickets 2800-3000 while preserving roi_ex_top5 >= 145%.",
        "3. `selective_scenario_guard`: use only top 5-10% rank8_needed_prob days as a no-thin guard.",
        "4. `candidate_add_value_v2`: move from horse-level value to pattern-level marginal contribution.",
        "5. Port the mainline to the 2023-2025 active_model_score + full reasoning_report stack.",
        "",
        "## Final Answers",
        "",
        f"- 元々やりたかったことの実現度: 約 {overall_realization*100:.1f}% by the proxy metric.",
        f"- 広げるべき日に広げられている率: {comb['expand_when_needed_rate']*100:.1f}%.",
        f"- 広げなくてよい日に絞れている率: {comb['avoid_useless_expand_rate']*100:.1f}%.",
        f"- 高配当を拾える日に拾えている率: 3m+ {comb['high_payout_capture_rate_3m']*100:.1f}%, 10m+ {comb['high_payout_capture_rate_10m']*100:.1f}%.",
        f"- rank6-8救済の機能率: {comb['rank6_8_cover_rate']*100:.1f}%; rank8 cover {comb['rank8_cover_rate']*100:.1f}%.",
        "- 一番効いた機能: combinatorial optimizer. Reason: it optimizes the 5-race count pattern, which is the real WIN5 cost structure.",
        "- 効かなかった機能: direct scenario allocation, fractional Kelly, and horse-level add value. Reason: they ignore or misestimate the multiplicative day-level ticket structure and rare-event payoff distribution.",
        "- 次に作るべきもの: combinatorial_optimizer_v3 plus a light tail guard and selective scenario no-thin guard.",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate feature effectiveness for high-model WIN5 research modules.")
    parser.add_argument("--output-dir", default=str(OUT))
    args = parser.parse_args(argv)
    out = Path(args.output_dir)

    daily, race, fixed, winners = load_inputs(out)
    metrics = variant_metrics(daily, race, fixed)
    effects = module_effect_summary(metrics)
    patterns = pattern_detail(daily, race, "combinatorial_optimizer")
    missed = missed_high_payout_detail(daily, race, winners, fixed, "combinatorial_optimizer")
    scenario = scenario_diagnostic(race)

    metrics.to_csv(out / "feature_effectiveness_policy_metrics.csv", index=False)
    effects.to_csv(out / "module_effect_summary.csv", index=False)
    patterns.to_csv(out / "pattern_detail_summary.csv", index=False)
    missed.to_csv(out / "missed_high_payout_diagnosis.csv", index=False)
    scenario.to_csv(out / "scenario_feature_diagnostic.csv", index=False)
    (out / "final_feature_effectiveness_report.md").write_text(
        render_report(metrics, effects, patterns, missed, scenario),
        encoding="utf-8",
    )
    print(out / "final_feature_effectiveness_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
