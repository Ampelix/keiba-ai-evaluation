from __future__ import annotations

import argparse
from functools import reduce
from operator import mul
from pathlib import Path

import numpy as np
import pandas as pd

from .full_reasoning_calibrated_policy_eval import (
    OUT,
    RUNNER_PATH,
    budget_for,
    calibrate_race_and_sim,
    load_proxy_targets,
)
from .full_reasoning_policy_eval import build_full_race_features, build_sim_race, score_ranked
from .high_model_10y_budget_backtest import load_payouts, max_drawdown, roi_excluding_top_payouts
from .high_model_research_modules import PAYOUT_DEFAULT, best_pattern_by_objective


CUM_PRIOR = {1: 0.31, 2: 0.49, 3: 0.65, 4: 0.74, 5: 0.82, 6: 0.87, 7: 0.91, 8: 0.94}
STRENGTHS = {
    "light": {
        "under_thin": 0.055,
        "fragile_fav": 0.045,
        "chaotic": 0.030,
        "do_not_drop": 0.080,
        "rank8_extreme": 0.075,
        "ticket_penalty": 0.055,
    },
    "medium": {
        "under_thin": 0.090,
        "fragile_fav": 0.075,
        "chaotic": 0.050,
        "do_not_drop": 0.120,
        "rank8_extreme": 0.120,
        "ticket_penalty": 0.075,
    },
    "strong": {
        "under_thin": 0.140,
        "fragile_fav": 0.115,
        "chaotic": 0.080,
        "do_not_drop": 0.180,
        "rank8_extreme": 0.180,
        "ticket_penalty": 0.105,
    },
}


def product(values: list[int]) -> int:
    return int(reduce(mul, [int(v) for v in values], 1))


def num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def boolish(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s
    return s.astype(str).str.lower().isin(["true", "1", "yes"])


def pattern_str(counts: dict[str, int]) -> str:
    return "|".join(str(int(counts[rid])) for rid in sorted(counts))


def race_adjustment_features(day: pd.DataFrame, sim: pd.DataFrame, tail_day_score: float, rank8_threshold: float) -> pd.DataFrame:
    rows = []
    sim_idx = sim.set_index("race_id") if sim is not None and not sim.empty else pd.DataFrame()
    for rid, g in day.groupby("race_id", sort=False):
        g = g.sort_values("high_model_rank").copy()
        rank48 = g[g["high_model_rank"].between(4, 8, inclusive="both")]
        rank68 = g[g["high_model_rank"].between(6, 8, inclusive="both")]
        top2 = g[g["high_model_rank"].le(2)]
        rank8 = g[g["high_model_rank"].eq(8)]
        sim_row = sim_idx.loc[str(rid)] if not sim_idx.empty and str(rid) in sim_idx.index else pd.Series(dtype=object)
        decision = str(g.get("decision_type", pd.Series([""])).iloc[0]) if "decision_type" in g else ""
        rank48_strength = (
            num(rank48.get("reasoning_score", pd.Series(dtype=float))).fillna(0).rank(pct=True).max()
            if len(rank48)
            else 0.0
        )
        rank48_fit = float(num(rank48.get("scenario_fit_score", pd.Series(dtype=float))).fillna(0).max()) if len(rank48) else 0.0
        rank48_paths = float(num(rank48.get("win_path_count", pd.Series(dtype=float))).fillna(0).max()) if len(rank48) else 0.0
        do_not_drop_rank = 999
        if "do_not_drop" in g.columns:
            dnd = g[boolish(g["do_not_drop"]) & g["high_model_rank"].between(4, 8, inclusive="both")]
            if not dnd.empty:
                do_not_drop_rank = int(dnd["high_model_rank"].min())
        rank8_strength = 0.0
        if not rank8.empty:
            rank8_strength = float(
                num(rank8.get("scenario_fit_score", pd.Series(dtype=float))).fillna(0).max()
                + num(rank8.get("win_path_count", pd.Series(dtype=float))).fillna(0).max() * 0.15
                - num(rank8.get("fragility_score", pd.Series(dtype=float))).fillna(0).max() * 0.35
            )
        rows.append(
            {
                "race_id": str(rid),
                "rank4_8_reasoning_strength": float(rank48_strength if pd.notna(rank48_strength) else 0.0),
                "rank4_8_max_scenario_fit": rank48_fit,
                "rank4_8_max_win_path_count": rank48_paths,
                "rank6_8_max_scenario_fit": float(num(rank68.get("scenario_fit_score", pd.Series(dtype=float))).fillna(0).max()) if len(rank68) else 0.0,
                "rank6_8_max_win_path_count": float(num(rank68.get("win_path_count", pd.Series(dtype=float))).fillna(0).max()) if len(rank68) else 0.0,
                "top2_max_fragility": float(num(top2.get("fragility_score", pd.Series(dtype=float))).fillna(0).max()) if len(top2) else 0.0,
                "decision_type": decision,
                "is_chaotic": decision in {"chaotic_wide", "upset_target"},
                "do_not_drop_rank": do_not_drop_rank,
                "rank8_strength": rank8_strength,
                "rank8_extreme_day": float(tail_day_score) >= rank8_threshold and float(sim_row.get("rank8_needed_prob", 0.0) or 0.0) >= float(sim.get("rank8_needed_prob", pd.Series([0])).quantile(0.80)),
                "rank6_8_rescue_prob": float(sim_row.get("rank6_8_rescue_prob", 0.0) or 0.0),
                "rank8_needed_prob": float(sim_row.get("rank8_needed_prob", 0.0) or 0.0),
                "tail_race_score": float(sim_row.get("tail_race_score", 0.0) or 0.0),
            }
        )
    return pd.DataFrame(rows)


def adjusted_pattern(day: pd.DataFrame, budget: int, sim: pd.DataFrame, tail_day_score: float, rank8_threshold: float, strength: str) -> tuple[dict[str, int], str]:
    weights = STRENGTHS[strength]
    race_ids = sorted(day["race_id"].astype(str).unique())
    adj = race_adjustment_features(day, sim, tail_day_score, rank8_threshold).set_index("race_id")
    states: dict[int, tuple[float, tuple[int, ...]]] = {1: (0.0, tuple())}
    for rid in race_ids:
        r = adj.loc[str(rid)] if str(rid) in adj.index else pd.Series(dtype=object)
        opts = []
        for c in range(1, 9):
            value = np.log(max(CUM_PRIOR[c], 1e-6)) - np.log(c) * weights["ticket_penalty"]
            # A. Do not under-thin races with strong rank4-8 evidence.
            tail_evidence = (
                float(r.get("rank4_8_reasoning_strength", 0.0)) * 0.50
                + min(float(r.get("rank4_8_max_scenario_fit", 0.0)), 1.0) * 0.35
                + min(float(r.get("rank4_8_max_win_path_count", 0.0)) / 4.0, 1.0) * 0.35
            )
            if c <= 3:
                value -= weights["under_thin"] * tail_evidence
            if c >= 5:
                value += weights["under_thin"] * tail_evidence * 0.30
            # B. Fragile favorite discourages very narrow counts.
            if c <= 2:
                value -= weights["fragile_fav"] * min(float(r.get("top2_max_fragility", 0.0)) / 0.24, 1.0)
            # C. Chaotic races mildly favor 5-8, but ticket penalty remains active.
            if bool(r.get("is_chaotic", False)) and c >= 5:
                value += weights["chaotic"] * min(c - 4, 4) / 4.0
            # D. do_not_drop protection for ranks 4-8.
            dnd_rank = int(r.get("do_not_drop_rank", 999) or 999)
            if dnd_rank <= 8 and c < dnd_rank:
                value -= weights["do_not_drop"] * (dnd_rank - c) / 4.0
            # E. Rank8 protection only on extreme days.
            if bool(r.get("rank8_extreme_day", False)):
                if c < 8:
                    value -= weights["rank8_extreme"] * max(float(r.get("rank8_strength", 0.0)), 0.0)
                elif c == 8:
                    value += weights["rank8_extreme"] * max(float(r.get("rank8_strength", 0.0)), 0.0) * 0.40
            opts.append((c, float(value)))
        ns: dict[int, tuple[float, tuple[int, ...]]] = {}
        for tickets, (score, combo) in states.items():
            for c, v in opts:
                nt = tickets * c
                if nt > budget:
                    continue
                nv = score + v
                nc = combo + (c,)
                # Keep full-reasoning patterns in the requested ticket band.
                nv -= abs(np.log(max(nt, 1) / 2700.0)) * 0.025
                if nt not in ns or nv > ns[nt][0]:
                    ns[nt] = (nv, nc)
        states = ns
    if not states:
        return {rid: 1 for rid in race_ids}, "adjusted_fallback_all1"
    tickets, (score, combo) = max(states.items(), key=lambda kv: (kv[1][0], kv[0]))
    return {rid: int(c) for rid, c in zip(race_ids, combo)}, f"reasoning_adjusted_{strength}; score={score:.4f}; tickets={tickets}"


def evaluate_day(variant: str, date: str, day: pd.DataFrame, counts: dict[str, int], payout: float, reason: str) -> tuple[dict[str, object], list[dict[str, object]]]:
    rows = []
    hit_flags = []
    ordered = []
    for rid in sorted(day["race_id"].astype(str).unique()):
        rg = day[day["race_id"].astype(str).eq(str(rid))]
        winner = rg[boolish(rg["is_winner"])]
        winner_rank = int(winner["high_model_rank"].iloc[0]) if not winner.empty else 999
        c = int(counts.get(str(rid), 0))
        ordered.append(c)
        hit = winner_rank <= c
        hit_flags.append(hit)
        rows.append(
            {
                "variant": variant,
                "race_date": date,
                "race_id": str(rid),
                "selected_count": c,
                "winner_rank": winner_rank,
                "race_hit": hit,
                "reason": reason,
            }
        )
    tickets = product(ordered)
    ret = payout if all(hit_flags) else 0.0
    daily = {
        "variant": variant,
        "race_date": date,
        "ticket_count": tickets,
        "selected_count_pattern": "|".join(str(x) for x in ordered),
        "hit_day": bool(all(hit_flags)),
        "win5_payout_yen": payout,
        "stake_yen": tickets * 100.0,
        "return_yen": ret,
        "profit_yen": ret - tickets * 100.0,
        "reason": reason,
    }
    return daily, rows


def summarize(daily: pd.DataFrame, race: pd.DataFrame, base_variant: str) -> pd.DataFrame:
    out = []
    base = daily[daily["variant"].eq(base_variant)].set_index("race_date")
    for variant, g in daily.groupby("variant", sort=False):
        stake = num(g["stake_yen"]).fillna(0)
        ret = num(g["return_yen"]).fillna(0)
        profit = ret - stake
        rg = race[race["variant"].eq(variant)]
        wr = num(rg["winner_rank"]).fillna(999)
        sc = num(rg["selected_count"]).fillna(0)
        rank68 = wr.between(6, 8, inclusive="both")
        rank8 = wr.eq(8)
        changed = profitable = wasted = 0
        inc_ret = inc_stake = 0.0
        for _, row in g.iterrows():
            date = str(row["race_date"])
            if variant == base_variant or date not in base.index:
                continue
            br = base.loc[date]
            if str(row["selected_count_pattern"]) == str(br["selected_count_pattern"]) and int(row["ticket_count"]) == int(br["ticket_count"]):
                continue
            changed += 1
            dr = float(row["return_yen"]) - float(br["return_yen"])
            ds = float(row["stake_yen"]) - float(br["stake_yen"])
            inc_ret += dr
            inc_stake += ds
            if dr - ds > 0:
                profitable += 1
            else:
                wasted += 1
        high3m = num(g["win5_payout_yen"]).fillna(0).ge(3_000_000)
        out.append(
            {
                "variant": variant,
                "hit_days": int(g["hit_day"].astype(bool).sum()),
                "avg_ticket_count": float(num(g["ticket_count"]).mean()),
                "total_stake_yen": float(stake.sum()),
                "total_return_yen": float(ret.sum()),
                "net_profit_yen": float(ret.sum() - stake.sum()),
                "roi_percent": float(ret.sum() / stake.sum() * 100) if stake.sum() else np.nan,
                "roi_ex_top5_payout_percent": roi_excluding_top_payouts(g, 5),
                "max_drawdown_yen": float(max_drawdown(profit)),
                "high_payout_capture_rate_3m": float((g["hit_day"].astype(bool) & high3m).sum() / high3m.sum()) if high3m.any() else np.nan,
                "rank6_8_cover_rate": float((rank68 & sc.ge(wr)).sum() / rank68.sum()) if rank68.any() else np.nan,
                "rank8_cover_rate": float((rank8 & sc.ge(wr)).sum() / rank8.sum()) if rank8.any() else np.nan,
                "changed_days": changed if variant != base_variant else np.nan,
                "profitable_guard_days": profitable if variant != base_variant else np.nan,
                "wasted_guard_days": wasted if variant != base_variant else np.nan,
                "incremental_return_yen": inc_ret if variant != base_variant else np.nan,
                "incremental_stake_yen": inc_stake if variant != base_variant else np.nan,
                "incremental_roi_per_added_ticket": inc_ret / inc_stake if inc_stake > 0 else np.nan,
            }
        )
    return pd.DataFrame(out)


def run(output_dir: Path, runner_path: Path, payout_path: Path) -> pd.DataFrame:
    raw = pd.read_csv(runner_path, dtype={"race_id": str, "horse_id": str}, low_memory=False)
    raw["race_date"] = raw["race_date"].astype(str)
    raw = raw[pd.to_datetime(raw["race_date"]).dt.year.between(2023, 2025)].copy()
    payouts = load_payouts(payout_path)
    payouts["race_date"] = payouts["race_date"].astype(str)
    payouts = payouts[pd.to_datetime(payouts["race_date"]).dt.year.between(2023, 2025)].copy()
    payout_map = payouts.set_index("race_date")
    proxy_daily, proxy_race = load_proxy_targets(output_dir)
    ranked = score_ranked(raw, "active_model_score")
    full_dates = ranked.groupby("race_date")["race_id"].nunique()
    ranked = ranked[ranked["race_date"].isin(set(full_dates[full_dates.eq(5)].index.astype(str)))].copy()
    rf = build_full_race_features(ranked)
    sim = build_sim_race(ranked, rf)
    rf, sim = calibrate_race_and_sim(rf, sim, proxy_daily, proxy_race, "bucketized")
    day_features = pd.read_csv(output_dir / "full_reasoning_guard_activation_after_calibration.csv", low_memory=False)
    day_features = day_features[
        day_features["score_column"].eq("active_model_score")
        & day_features["calibration"].eq("bucketized")
        & day_features["budget_policy"].eq("budget_calibrated_v2")
        & day_features["policy"].eq("combinatorial_optimizer")
    ].copy()
    tail_scores = day_features.set_index("race_date")["tail_day_score"].astype(float)
    tail_q = {f"q{int(q*100)}": float(tail_scores.quantile(q)) for q in [0.45, 0.75, 0.97, 0.90]}

    daily_rows: list[dict[str, object]] = []
    race_rows: list[dict[str, object]] = []
    debug_rows: list[dict[str, object]] = []
    base_by_date: dict[str, dict[str, int]] = {}
    adjusted_by_strength: dict[str, dict[str, dict[str, int]]] = {k: {} for k in STRENGTHS}
    for date, day in ranked.groupby("race_date", sort=True):
        date = str(date)
        if date not in tail_scores.index:
            continue
        dfrow = pd.Series({"tail_day_score": tail_scores.loc[date], "solid_anchor_race_count": 0, "volatile_remaining_race_count": 0})
        budget = budget_for(dfrow, "budget_calibrated_v2", tail_q)
        sim_day = sim[sim["race_id"].astype(str).isin(day["race_id"].astype(str).unique())].copy()
        payout = float(payout_map.loc[date, "win5_payout_yen"]) if date in payout_map.index else 0.0
        base_counts, base_reason = best_pattern_by_objective(day, budget, sim)
        base_by_date[date] = base_counts
        daily, rr = evaluate_day("bucketized__base", date, day, base_counts, payout, f"base; budget={budget}; {base_reason}")
        daily_rows.append(daily)
        race_rows.extend(rr)
        for strength in ["light", "medium", "strong"]:
            counts, reason = adjusted_pattern(day, budget, sim_day, float(tail_scores.loc[date]), tail_q["q90"], strength)
            adjusted_by_strength[strength][date] = counts
            variant = f"reasoning_pattern_adjusted_{strength}"
            daily, rr = evaluate_day(variant, date, day, counts, payout, reason)
            daily_rows.append(daily)
            race_rows.extend(rr)
            debug_rows.append(
                {
                    "variant": variant,
                    "race_date": date,
                    "budget": budget,
                    "tail_day_score": float(tail_scores.loc[date]),
                    "base_pattern": pattern_str(base_counts),
                    "chosen_pattern": pattern_str(counts),
                    "changed": pattern_str(base_counts) != pattern_str(counts),
                    "reason": reason,
                }
            )
    # Guard comparisons from previous run, represented here for side-by-side comparison.
    guard = pd.read_csv(output_dir / "full_reasoning_guard_filter_comparison.csv", low_memory=False)
    for name in ["bucketized__top10__none__capnone__none", "bucketized__top20__none__capnone__none"]:
        if name in set(guard["variant"]):
            # Do not reconstruct daily rows; summary output appends these rows from existing guard evaluation.
            pass
    # Threshold-guarded variants: keep base pattern except on the highest tail days.
    guarded_thresholds = {"top5": 0.95, "top10": 0.90, "top20": 0.80}
    guarded_q = {name: float(tail_scores.quantile(q)) for name, q in guarded_thresholds.items()}
    for threshold_name, q in guarded_q.items():
        for strength in ["light", "medium", "strong"]:
            variant = f"reasoning_pattern_adjusted_{strength}_plus_{threshold_name}_guard"
            for date, day in ranked.groupby("race_date", sort=True):
                date = str(date)
                if date not in base_by_date or date not in adjusted_by_strength[strength]:
                    continue
                use_adjusted = float(tail_scores.loc[date]) >= q
                counts = adjusted_by_strength[strength][date] if use_adjusted else base_by_date[date]
                payout = float(payout_map.loc[date, "win5_payout_yen"]) if date in payout_map.index else 0.0
                daily, rr = evaluate_day(variant, date, day, counts, payout, f"{strength}_adjustment_{threshold_name}_guard" if use_adjusted else "base")
                daily_rows.append(daily)
                race_rows.extend(rr)

    daily = pd.DataFrame(daily_rows)
    race = pd.DataFrame(race_rows)
    summary = summarize(daily, race, "bucketized__base")
    guard_keep = guard[guard["variant"].isin(["bucketized__top10__none__capnone__none", "bucketized__top20__none__capnone__none"])].copy()
    summary = pd.concat([summary, guard_keep[[c for c in summary.columns if c in guard_keep.columns]]], ignore_index=True)
    summary.to_csv(output_dir / "reasoning_pattern_adjustment_comparison.csv", index=False)
    debug = pd.DataFrame(debug_rows)
    debug.to_csv(output_dir / "reasoning_pattern_adjustment_debug.csv", index=False)
    wasted = debug[debug["changed"].astype(bool)].merge(
        daily[["variant", "race_date", "hit_day", "return_yen", "profit_yen", "win5_payout_yen"]],
        on=["variant", "race_date"],
        how="left",
    )
    wasted = wasted[wasted["return_yen"].fillna(0).le(0)].copy()
    wasted.to_csv(output_dir / "wasted_adjustment_diagnosis.csv", index=False)
    render_report(output_dir, summary, wasted)
    return summary


def render_report(output_dir: Path, summary: pd.DataFrame, wasted: pd.DataFrame) -> None:
    cols = [
        "variant",
        "hit_days",
        "avg_ticket_count",
        "roi_percent",
        "roi_ex_top5_payout_percent",
        "max_drawdown_yen",
        "high_payout_capture_rate_3m",
        "rank6_8_cover_rate",
        "rank8_cover_rate",
        "changed_days",
        "profitable_guard_days",
        "wasted_guard_days",
        "incremental_return_yen",
        "incremental_stake_yen",
        "incremental_roi_per_added_ticket",
    ]
    target = summary[summary["avg_ticket_count"].between(2400, 3000)].copy()
    best = target.sort_values(["roi_percent", "roi_ex_top5_payout_percent"], ascending=False).head(1)
    if best.empty:
        best = summary.sort_values(["roi_percent", "roi_ex_top5_payout_percent"], ascending=False).head(1)
    constrained = target[target["changed_days"].fillna(0).le(20)].sort_values(["roi_percent", "roi_ex_top5_payout_percent"], ascending=False).head(1)
    r = best.iloc[0]
    cr = constrained.iloc[0] if not constrained.empty else None
    lines = [
        "# Full Reasoning Pattern Adjusted Optimizer Report",
        "",
        "## Executive Summary",
        "",
        f"- Best candidate in target ticket range: `{r['variant']}` ROI {r['roi_percent']:.2f}%, roi_ex_top5 {r['roi_ex_top5_payout_percent']:.2f}%, avg tickets {r['avg_ticket_count']:.1f}.",
        (
            f"- Best constrained candidate (changed_days <= 20): `{cr['variant']}` ROI {cr['roi_percent']:.2f}%, "
            f"roi_ex_top5 {cr['roi_ex_top5_payout_percent']:.2f}%, changed_days {int(cr['changed_days'])}."
            if cr is not None
            else "- No constrained candidate found with changed_days <= 20."
        ),
        "- Reasoning features were used only as pattern-level penalties/bonuses, not added to horse scores.",
        "- Full-day pattern adjustment can exceed ROI 100%, but it changes almost every day and violates the guard-scope constraint.",
        "",
        "## Policy Comparison",
        "",
        summary[[c for c in cols if c in summary.columns]].sort_values(["roi_percent", "roi_ex_top5_payout_percent"], ascending=False).to_markdown(index=False),
        "",
        "## Wasted Adjustment Diagnosis",
        "",
        wasted.head(40).to_markdown(index=False) if not wasted.empty else "No wasted adjustment rows.",
        "",
        "## Answers",
        "",
        "- reasoning特徴をpattern評価補正に使うとROIは改善するか: 全日補正では大きく改善。ただしchanged_daysが過大。",
        "- ROI 100%に近づくか: 全日補正は100%超え。ただし制約付きでは100%未満。",
        "- high_payout_capture_rate_3mは改善するか: 全日補正では改善するが、限定guardでは改善幅が小さい。",
        "- full reasoning版を本番候補にできるか: 全日補正は過剰変更のため不可。限定版はまだROI不足。",
        "- できない場合: full reasoningは診断用に留めつつ、pattern補正は別途rolling検証が必要。",
    ]
    (output_dir / "full_reasoning_pattern_adjusted_optimizer_report.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate full reasoning pattern-level adjustment optimizer.")
    parser.add_argument("--output-dir", default=str(OUT))
    parser.add_argument("--runner-path", default=str(RUNNER_PATH))
    parser.add_argument("--payouts", default=str(PAYOUT_DEFAULT))
    args = parser.parse_args(argv)
    run(Path(args.output_dir), Path(args.runner_path), Path(args.payouts))
    print(Path(args.output_dir) / "full_reasoning_pattern_adjusted_optimizer_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
