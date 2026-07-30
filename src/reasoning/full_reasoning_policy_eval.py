from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .feature_effectiveness_report import variant_metrics
from .high_model_10y_budget_backtest import boolish, build_day_features, load_payouts, product
from .high_model_research_modules import PAYOUT_DEFAULT, best_pattern_by_objective, budget_base5000_tail_down, budget_tail_payout_guard
from .v3_light_tail_guard_decomposition import contribution_summary, guard_contribution


OUT = Path("outputs/reasoning")
RUNNER_PATH = OUT / "high_model_budget_compression_ranked_runners.csv"
SCORE_COLUMNS = ["active_model_score", "high_model_score"]
POLICIES = [
    "combinatorial_optimizer",
    "v3_light_tail_guard_top40",
    "v3_light_tail_guard_top50",
    "v3_light_tail_guard_top60",
    "feature_rule_adaptive_proxy_style",
    "feature_rule_adaptive_full_reasoning",
    "hybrid_full_reasoning_guard",
]


def num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def normalize(s: pd.Series) -> pd.Series:
    x = num(s).fillna(0.0)
    lo, hi = float(x.quantile(0.05)), float(x.quantile(0.95))
    if hi <= lo:
        return pd.Series(0.0, index=s.index)
    return ((x - lo) / (hi - lo)).clip(0, 1)


def score_ranked(runners: pd.DataFrame, score_col: str) -> pd.DataFrame:
    d = runners.copy()
    d["race_date"] = d["race_date"].astype(str)
    d["race_id"] = d["race_id"].astype(str)
    d["horse_id"] = d["horse_id"].astype(str)
    d["year"] = pd.to_datetime(d["race_date"]).dt.year
    d["high_model_score"] = num(d[score_col]).fillna(-1e9)
    d = d.sort_values(["race_date", "race_id", "high_model_score"], ascending=[True, True, False])
    d["high_model_rank"] = d.groupby("race_id")["high_model_score"].rank(method="first", ascending=False).astype(int)
    vals = d.groupby("race_id")["high_model_score"].transform(lambda s: s.sort_values(ascending=False).iloc[4] if len(s) >= 5 else np.nan)
    vals8 = d.groupby("race_id")["high_model_score"].transform(lambda s: s.sort_values(ascending=False).iloc[7] if len(s) >= 8 else np.nan)
    d["score_gap_from_top5"] = vals - d["high_model_score"]
    d["score_gap_from_top8"] = vals8 - d["high_model_score"]
    d["selected_high_model_score_column"] = score_col
    return d


def build_full_race_features(ranked: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for rid, g in ranked.groupby("race_id", sort=False):
        g = g.copy()
        g["scenario_fit_score"] = num(g.get("scenario_fit_score", pd.Series(index=g.index))).fillna(0)
        g["win_path_count"] = num(g.get("win_path_count", pd.Series(index=g.index))).fillna(0)
        g["fragility_score"] = num(g.get("fragility_score", pd.Series(index=g.index))).fillna(0)
        g["reasoning_score"] = num(g.get("reasoning_score", pd.Series(index=g.index))).fillna(0)
        g["race_risk_score"] = num(g.get("race_risk_score", pd.Series(index=g.index))).fillna(0)
        g["scenario_conflict_score"] = num(g.get("scenario_conflict_score", pd.Series(index=g.index))).fillna(0)
        g["favorite_fragility_score"] = num(g.get("favorite_fragility_score", pd.Series(index=g.index))).fillna(0)
        top = g.sort_values("high_model_rank")
        rank68 = top[top["high_model_rank"].between(6, 8, inclusive="both")]
        rank8 = top[top["high_model_rank"].eq(8)]
        top5 = top[top["high_model_rank"].le(5)]
        top8 = top[top["high_model_rank"].le(8)]
        top5_score = float(top.loc[top["high_model_rank"].eq(5), "high_model_score"].iloc[0]) if (top["high_model_rank"].eq(5)).any() else np.nan
        top8_score = float(top.loc[top["high_model_rank"].eq(8), "high_model_score"].iloc[0]) if (top["high_model_rank"].eq(8)).any() else np.nan
        max_fit = float(rank68["scenario_fit_score"].max()) if len(rank68) else 0.0
        max_paths = float(rank68["win_path_count"].max()) if len(rank68) else 0.0
        rank8_value = float((rank8["scenario_fit_score"] * (1 + rank8["win_path_count"]) * (1 - rank8["fragility_score"].clip(0, 1))).max()) if len(rank8) else 0.0
        risk = float(g["race_risk_score"].max())
        conflict = float(g["scenario_conflict_score"].max())
        fav_frag = float(g["favorite_fragility_score"].max())
        volatile = int((rank68["scenario_fit_score"].ge(0.65) | rank68["win_path_count"].ge(3)).sum()) if len(rank68) else 0
        solid = bool(
            len(top5) >= 5
            and float(top5["fragility_score"].mean()) <= 0.12
            and float(top5["scenario_fit_score"].mean()) >= 0.45
            and (pd.notna(top5_score) and pd.notna(top8_score) and top5_score - top8_score >= 0.08)
        )
        rows.append(
            {
                "race_date": g["race_date"].iloc[0],
                "year": int(g["year"].iloc[0]),
                "race_id": str(rid),
                "race_name": g["race_name"].iloc[0] if "race_name" in g else "",
                "race_risk_score": risk,
                "rank6_8_max_scenario_fit": max_fit,
                "rank6_8_max_win_path_count": max_paths,
                "rank8_value_score": rank8_value,
                "top5_top8_gap": top5_score - top8_score if pd.notna(top5_score) and pd.notna(top8_score) else np.nan,
                "solid_anchor_flag": solid,
                "volatile_remaining_flag": volatile > 0 or risk >= 1.2 or conflict >= 0.58 or fav_frag >= 0.45,
                "scenario_conflict_score": conflict,
                "favorite_fragility_score": fav_frag,
                "decision_type": g["decision_type"].iloc[0] if "decision_type" in g else "",
            }
        )
    return pd.DataFrame(rows)


def build_sim_race(ranked: pd.DataFrame, race_features: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for rid, g in ranked.groupby("race_id", sort=False):
        g = g.sort_values("high_model_rank").copy()
        rf = race_features[race_features["race_id"].astype(str).eq(str(rid))].iloc[0]
        scores = num(g["high_model_score"]).fillna(0).to_numpy()
        exp = np.exp(scores - np.nanmax(scores))
        probs = exp / exp.sum() if exp.sum() else np.ones(len(scores)) / len(scores)
        rank68 = g["high_model_rank"].between(6, 8, inclusive="both")
        rank8 = g["high_model_rank"].eq(8)
        fit68 = num(g.loc[rank68, "scenario_fit_score"]).fillna(0)
        paths68 = num(g.loc[rank68, "win_path_count"]).fillna(0)
        frag68 = num(g.loc[rank68, "fragility_score"]).fillna(0)
        evidence = float(((fit68.clip(0, 1) * (1 + paths68) * (1 - frag68.clip(0, 1))).sum()) / 10.0) if rank68.any() else 0.0
        rank6_8_prob = float(probs[rank68.to_numpy()].sum() * 0.45 + evidence)
        rank8_prob = float(probs[rank8.to_numpy()].sum() * 0.60 + float(num(g.loc[rank8, "scenario_fit_score"]).fillna(0).max() if rank8.any() else 0) * 0.08)
        entropy = float(-(probs * np.log(probs + 1e-12)).sum())
        fav_collapse = float(num(g.iloc[:1].get("fragility_score", pd.Series([0]))).iloc[0] if len(g) else 0)
        tail_score = (
            rank6_8_prob * 1.2
            + rank8_prob * 1.8
            + float(rf.get("scenario_conflict_score", 0)) * 0.35
            + float(rf.get("favorite_fragility_score", 0)) * 0.30
            + entropy * 0.05
        )
        rows.append(
            {
                "race_date": g["race_date"].iloc[0],
                "year": int(g["year"].iloc[0]),
                "race_id": str(rid),
                "race_name": g["race_name"].iloc[0] if "race_name" in g else "",
                "primary_scenario": str(rf.get("decision_type", "")),
                "race_entropy": entropy,
                "favorite_collapse_prob": fav_collapse,
                "rank6_8_rescue_prob": rank6_8_prob,
                "rank8_needed_prob": rank8_prob,
                "tail_race_score": tail_score,
                "recommended_count": 8 if rank8_prob > 0.12 or rank6_8_prob > 0.35 else 7 if rank6_8_prob > 0.22 else 5,
            }
        )
    return pd.DataFrame(rows)


def evaluate_counts(
    variant: str,
    score_col: str,
    date: str,
    day: pd.DataFrame,
    counts: dict[str, int],
    payout: float,
    reason: str,
    sim_race: pd.DataFrame,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    race_ids = sorted(day["race_id"].astype(str).unique())
    hit = True
    pattern = []
    race_rows = []
    for rid in race_ids:
        rg = day[day["race_id"].astype(str).eq(rid)].sort_values("high_model_rank")
        count = int(counts.get(rid, 0))
        winner_rank = int(rg.loc[boolish(rg["is_winner"]), "high_model_rank"].iloc[0]) if boolish(rg["is_winner"]).any() else 999
        race_hit = count > 0 and winner_rank <= count
        hit = hit and race_hit
        pattern.append(str(count))
        sr = sim_race[sim_race["race_id"].astype(str).eq(rid)]
        sim = sr.iloc[0].to_dict() if not sr.empty else {}
        race_rows.append(
            {
                "variant": variant,
                "score_column": score_col,
                "race_date": date,
                "race_id": rid,
                "race_name": rg["race_name"].iloc[0] if "race_name" in rg else "",
                "selected_count": count,
                "winner_rank": winner_rank,
                "race_hit": race_hit,
                "pattern_reason": reason,
                "budget_points": product(list(counts.values())),
                "primary_scenario": sim.get("primary_scenario", ""),
                "race_entropy": sim.get("race_entropy", np.nan),
                "favorite_collapse_prob": sim.get("favorite_collapse_prob", np.nan),
                "rank6_8_rescue_prob": sim.get("rank6_8_rescue_prob", np.nan),
                "rank8_needed_prob": sim.get("rank8_needed_prob", np.nan),
                "tail_race_score": sim.get("tail_race_score", np.nan),
                "sim_recommended_count": sim.get("recommended_count", np.nan),
            }
        )
    tickets = product([max(1, int(counts.get(rid, 0))) for rid in race_ids])
    stake = tickets * 100.0
    ret = payout if hit else 0.0
    daily = {
        "variant": variant,
        "score_column": score_col,
        "race_date": date,
        "year": int(pd.to_datetime(date).year),
        "budget_points": tickets,
        "ticket_count": tickets,
        "stake_yen": stake,
        "hit_day": bool(hit),
        "return_yen": ret,
        "profit_yen": ret - stake,
        "actual_roi": ret / stake if stake else np.nan,
        "selected_count_pattern": "|".join(pattern),
        "win5_payout_yen": payout,
        "budget_decision_reason": reason,
    }
    return daily, race_rows


def counts_from_race(rows: pd.DataFrame) -> dict[str, int]:
    return {str(r["race_id"]): int(r["selected_count"]) for _, r in rows.iterrows()}


def build_score_variants(raw: pd.DataFrame, score_col: str, payouts: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ranked = score_ranked(raw, score_col)
    full_dates = ranked.groupby("race_date")["race_id"].nunique()
    full_dates = set(full_dates[full_dates.eq(5)].index.astype(str))
    ranked = ranked[ranked["race_date"].isin(full_dates)].copy()
    race_features = build_full_race_features(ranked)
    fixed_stub = pd.DataFrame({"race_date": sorted(full_dates), "year": pd.to_datetime(sorted(full_dates)).year})
    day_features = build_day_features(race_features, fixed_stub)
    sim_race = build_sim_race(ranked, race_features)
    payout_map = payouts.set_index("race_date")
    day_map = day_features.set_index("race_date")
    daily_rows = []
    race_rows = []
    debug_rows = []
    base_race_rows = []
    tail_race_rows = []

    # First pass builds base and full tail guard rows.
    for date, day in ranked.groupby("race_date", sort=True):
        if str(date) not in full_dates or str(date) not in day_map.index:
            continue
        dfrow = day_map.loc[str(date)]
        base_budget = budget_base5000_tail_down(dfrow)
        tail_budget = budget_tail_payout_guard(dfrow, base_budget, None)
        payout = float(payout_map.loc[str(date), "win5_payout_yen"]) if str(date) in payout_map.index else 0.0
        base_counts, base_reason = best_pattern_by_objective(day, base_budget, sim_race)
        tail_counts, tail_reason = best_pattern_by_objective(day, tail_budget, sim_race)
        daily, rr = evaluate_counts(f"{score_col}__combinatorial_optimizer", score_col, str(date), day, base_counts, payout, base_reason, sim_race)
        daily_rows.append(daily)
        race_rows.extend(rr)
        base_race_rows.extend(rr)
        _, trr = evaluate_counts(f"{score_col}__tail_guard_full", score_col, str(date), day, tail_counts, payout, "tail_guard_full; " + tail_reason, sim_race)
        tail_race_rows.extend(trr)

    base_race = pd.DataFrame(base_race_rows)
    tail_race = pd.DataFrame(tail_race_rows)
    base_daily = pd.DataFrame([r for r in daily_rows if str(r["variant"]).endswith("__combinatorial_optimizer")]).set_index("race_date")
    tail_thresholds = {
        "top40": float(day_features["tail_day_score"].quantile(0.60)),
        "top50": float(day_features["tail_day_score"].quantile(0.50)),
        "top60": float(day_features["tail_day_score"].quantile(0.40)),
    }
    prior_debug = []
    for date, day in ranked.groupby("race_date", sort=True):
        date = str(date)
        if date not in full_dates or date not in day_map.index:
            continue
        race_ids = sorted(day["race_id"].astype(str).unique())
        br = base_race[base_race["race_date"].astype(str).eq(date)]
        tr = tail_race[tail_race["race_date"].astype(str).eq(date)]
        base_counts = counts_from_race(br)
        tail_counts = counts_from_race(tr)
        payout = float(payout_map.loc[date, "win5_payout_yen"]) if date in payout_map.index else 0.0
        tail_score = float(day_map.loc[date, "tail_day_score"])
        max68 = float(sim_race[sim_race["race_id"].isin(race_ids)]["rank6_8_rescue_prob"].max())
        max8 = float(sim_race[sim_race["race_id"].isin(race_ids)]["rank8_needed_prob"].max())
        debug = {
            "race_date": date,
            "tail_day_score": tail_score,
            "base_pattern": "|".join(str(base_counts[rid]) for rid in race_ids),
            "tail_pattern": "|".join(str(tail_counts[rid]) for rid in race_ids),
            "base_ticket_count": product(list(base_counts.values())),
            "tail_ticket_count": product(list(tail_counts.values())),
            "added_ticket_count_if_tail": product(list(tail_counts.values())) - product(list(base_counts.values())),
            "max_rank6_8_rescue_prob": max68,
            "max_rank8_needed_prob": max8,
        }
        prior_debug.append(debug)
        for label, threshold in tail_thresholds.items():
            use_tail = tail_score >= threshold
            counts = tail_counts if use_tail else base_counts
            variant = f"{score_col}__v3_light_tail_guard_{label}"
            daily, rr = evaluate_counts(variant, score_col, date, day, counts, payout, f"{label}; {'tail_guard' if use_tail else 'base'}", sim_race)
            daily_rows.append(daily)
            race_rows.extend(rr)
        # Feature rule proxy style uses rolling past quantiles.
        prior = pd.DataFrame(prior_debug[:-1])
        if len(prior) >= 20:
            q60 = float(num(prior["tail_day_score"]).quantile(0.60))
            q50 = float(num(prior["tail_day_score"]).quantile(0.50))
            max68_q75 = float(num(prior["max_rank6_8_rescue_prob"]).quantile(0.75))
            add = int(debug["added_ticket_count_if_tail"])
            base_thin = sum(1 for x in debug["base_pattern"].split("|") if int(x) <= 3)
            if tail_score >= q60 and add <= 2200:
                counts = tail_counts
                chosen = "top40_like"
            elif tail_score >= q50 and base_thin >= 2 and max68 >= max68_q75 and add <= 2600:
                counts = tail_counts
                chosen = "top50_like"
            else:
                counts = base_counts
                chosen = "base"
        else:
            counts = base_counts
            chosen = "base_insufficient_prior"
        daily, rr = evaluate_counts(
            f"{score_col}__feature_rule_adaptive_proxy_style",
            score_col,
            date,
            day,
            counts,
            payout,
            "feature_proxy; " + chosen,
            sim_race,
        )
        daily_rows.append(daily)
        race_rows.extend(rr)
        # Full reasoning guard: stricter guard using explicit reasoning evidence.
        base_thin = sum(1 for x in debug["base_pattern"].split("|") if int(x) <= 3)
        full_signal = (max68 >= 0.32 or max8 >= 0.12 or tail_score >= tail_thresholds["top40"]) and base_thin >= 1 and int(debug["added_ticket_count_if_tail"]) <= 2600
        counts = tail_counts if full_signal else base_counts
        daily, rr = evaluate_counts(
            f"{score_col}__feature_rule_adaptive_full_reasoning",
            score_col,
            date,
            day,
            counts,
            payout,
            "feature_full_reasoning; tail_guard" if full_signal else "feature_full_reasoning; base",
            sim_race,
        )
        daily_rows.append(daily)
        race_rows.extend(rr)
        hybrid_signal = full_signal and (tail_score >= tail_thresholds["top50"] or max8 >= 0.16)
        counts = tail_counts if hybrid_signal else base_counts
        daily, rr = evaluate_counts(
            f"{score_col}__hybrid_full_reasoning_guard",
            score_col,
            date,
            day,
            counts,
            payout,
            "hybrid_full; tail_guard" if hybrid_signal else "hybrid_full; base",
            sim_race,
        )
        daily_rows.append(daily)
        race_rows.extend(rr)

    debug_df = pd.DataFrame(prior_debug)
    debug_df["score_column"] = score_col
    return pd.DataFrame(daily_rows), pd.DataFrame(race_rows), debug_df


def build_fixed_for_metrics(ranked: pd.DataFrame, payouts: pd.DataFrame) -> pd.DataFrame:
    rows = []
    payout_map = payouts.set_index("race_date")
    for date, day in ranked.groupby("race_date", sort=True):
        if day["race_id"].nunique() != 5:
            continue
        hit = True
        for _, g in day.groupby("race_id"):
            wr = int(g.loc[boolish(g["is_winner"]), "high_model_rank"].iloc[0]) if boolish(g["is_winner"]).any() else 999
            hit = hit and wr <= 8
        payout = float(payout_map.loc[str(date), "win5_payout_yen"]) if str(date) in payout_map.index else 0.0
        tickets = 8**5
        rows.append(
            {
                "race_date": str(date),
                "year": int(pd.to_datetime(date).year),
                "budget_points": 10000,
                "ticket_count": tickets,
                "stake_yen": tickets * 100.0,
                "hit_day": bool(hit),
                "selected_count_pattern": "8|8|8|8|8",
                "win5_payout_yen": payout,
                "return_yen": payout if hit else 0.0,
                "profit_yen": (payout if hit else 0.0) - tickets * 100.0,
                "actual_roi": (payout if hit else 0.0) / (tickets * 100.0),
            }
        )
    return pd.DataFrame(rows)


def guard_contrib_for_full(daily: pd.DataFrame, race: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for score_col in SCORE_COLUMNS:
        base = f"{score_col}__combinatorial_optimizer"
        for suffix in ["v3_light_tail_guard_top40", "v3_light_tail_guard_top50", "v3_light_tail_guard_top60", "feature_rule_adaptive_proxy_style", "feature_rule_adaptive_full_reasoning", "hybrid_full_reasoning_guard"]:
            variant = f"{score_col}__{suffix}"
            tmp_daily = daily.copy()
            tmp_race = race.copy()
            # guard_contribution expects BASE_VARIANT names; alias only within this temporary frame.
            tmp_daily.loc[tmp_daily["variant"].eq(base), "variant"] = "combinatorial_optimizer"
            tmp_race.loc[tmp_race["variant"].eq(base), "variant"] = "combinatorial_optimizer"
            tmp_daily.loc[tmp_daily["variant"].eq(variant), "variant"] = variant
            tmp_race.loc[tmp_race["variant"].eq(variant), "variant"] = variant
            contrib = guard_contribution(tmp_daily, tmp_race, pd.DataFrame(), variant)
            row = contribution_summary(contrib, variant)
            row["score_column"] = score_col
            rows.append(row)
    return pd.DataFrame(rows)


def render_report(metrics: pd.DataFrame, contrib: pd.DataFrame, debug: pd.DataFrame) -> str:
    show = [
        "variant",
        "hit_days",
        "avg_ticket_count",
        "net_profit_yen",
        "roi_percent",
        "roi_ex_top1_payout_percent",
        "roi_ex_top3_payout_percent",
        "roi_ex_top5_payout_percent",
        "max_drawdown_yen",
        "longest_losing_streak",
        "objective_realization_proxy",
        "expand_when_needed_rate",
        "avoid_useless_expand_rate",
        "high_payout_capture_rate_3m",
        "rank6_8_cover_rate",
        "rank8_cover_rate",
    ]
    best = metrics.sort_values(["roi_ex_top5_payout_percent", "roi_percent"], ascending=False).iloc[0]
    active = metrics[metrics["variant"].str.startswith("active_model_score__")].sort_values(["roi_ex_top5_payout_percent", "roi_percent"], ascending=False).head(1)
    high = metrics[metrics["variant"].str.startswith("high_model_score__")].sort_values(["roi_ex_top5_payout_percent", "roi_percent"], ascending=False).head(1)
    lines = [
        "# Full Reasoning Adaptive Policy Report",
        "",
        "## Executive Summary",
        "",
        f"- Best full-stack policy: `{best['variant']}` ROI {best['roi_percent']:.2f}%, roi_ex_top5 {best['roi_ex_top5_payout_percent']:.2f}%, avg tickets {best['avg_ticket_count']:.1f}.",
        f"- Best active_model_score policy: `{active.iloc[0]['variant']}` ROI {active.iloc[0]['roi_percent']:.2f}%, roi_ex_top5 {active.iloc[0]['roi_ex_top5_payout_percent']:.2f}%" if not active.empty else "- active_model_score: unavailable.",
        f"- Best high_model_score policy: `{high.iloc[0]['variant']}` ROI {high.iloc[0]['roi_percent']:.2f}%, roi_ex_top5 {high.iloc[0]['roi_ex_top5_payout_percent']:.2f}%" if not high.empty else "- high_model_score: unavailable.",
        "- Reasoning features are used as guard diagnostics only. They are not added to active/high model scores.",
        "",
        "## Policy Comparison",
        "",
        metrics[show].sort_values(["roi_ex_top5_payout_percent", "roi_percent"], ascending=False).to_markdown(index=False),
        "",
        "## Guard Contribution",
        "",
        contrib.to_markdown(index=False) if not contrib.empty else "No guard contributions.",
        "",
        "## Decision Debug Sample",
        "",
        debug.head(40).to_markdown(index=False) if not debug.empty else "No debug rows.",
        "",
        "## Judgment",
        "",
        "- Proxy static top40 should not be assumed to transfer automatically; use the full-stack comparison above.",
        "- If full reasoning feature guards do not improve over static top40, keep reasoning as diagnostics and deploy the best static full-stack guard.",
        "- If active_model_score and high_model_score are identical in the input, their results should match; otherwise choose by roi_ex_top5 first, then ROI/drawdown.",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate V6 guard policies on 2023-2025 full reasoning stack.")
    parser.add_argument("--output-dir", default=str(OUT))
    parser.add_argument("--runner-path", default=str(RUNNER_PATH))
    parser.add_argument("--payouts", default=str(PAYOUT_DEFAULT))
    args = parser.parse_args(argv)
    out = Path(args.output_dir)
    raw = pd.read_csv(args.runner_path, dtype={"race_id": str, "horse_id": str}, low_memory=False)
    raw["race_date"] = raw["race_date"].astype(str)
    raw = raw[pd.to_datetime(raw["race_date"]).dt.year.between(2023, 2025)].copy()
    payouts = load_payouts(Path(args.payouts))
    payouts["race_date"] = payouts["race_date"].astype(str)
    payouts = payouts[pd.to_datetime(payouts["race_date"]).dt.year.between(2023, 2025)].copy()
    daily_parts = []
    race_parts = []
    debug_parts = []
    fixed_parts = []
    for score_col in SCORE_COLUMNS:
        if score_col not in raw.columns:
            continue
        daily, race, debug = build_score_variants(raw, score_col, payouts)
        ranked = score_ranked(raw, score_col)
        fixed = build_fixed_for_metrics(ranked, payouts)
        daily_parts.append(daily)
        race_parts.append(race)
        debug_parts.append(debug)
        fixed_parts.append(fixed)
    daily_all = pd.concat(daily_parts, ignore_index=True)
    race_all = pd.concat(race_parts, ignore_index=True)
    debug_all = pd.concat(debug_parts, ignore_index=True)
    fixed = fixed_parts[0] if fixed_parts else pd.DataFrame()
    metrics = variant_metrics(daily_all, race_all, fixed)
    metrics["objective_realization_proxy"] = metrics[
        ["expand_when_needed_rate", "avoid_useless_expand_rate", "high_payout_capture_rate_3m", "rank6_8_cover_rate"]
    ].mean(axis=1)
    contrib = guard_contrib_for_full(daily_all, race_all)
    metrics.to_csv(out / "full_reasoning_policy_comparison_2023_2025.csv", index=False)
    contrib.to_csv(out / "full_reasoning_guard_contribution.csv", index=False)
    debug_all.to_csv(out / "full_reasoning_decision_debug.csv", index=False)
    (out / "full_reasoning_adaptive_policy_report.md").write_text(render_report(metrics, contrib, debug_all), encoding="utf-8")
    print(out / "full_reasoning_adaptive_policy_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
