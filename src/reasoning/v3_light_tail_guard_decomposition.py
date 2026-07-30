from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .feature_effectiveness_report import variant_metrics
from .high_model_10y_budget_backtest import boolish, product


OUT = Path("outputs/reasoning")
BASE_VARIANT = "combinatorial_optimizer"
TAIL_VARIANT = "combinatorial_optimizer_tail_payout_guard"
LIGHT_VARIANT = "combinatorial_optimizer_v3_light_tail_guard"
THRESHOLD_SPECS = [
    ("v3_light_tail_guard_top30", 0.70, "top30"),
    ("v3_light_tail_guard_top40", 0.60, "top40"),
    ("v3_light_tail_guard_top50", 0.50, "top50"),
    ("v3_light_tail_guard_top60", 0.40, "top60"),
    ("v3_light_tail_guard_top70", 0.30, "top70"),
]


def num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def pattern_counts(pattern: str, race_ids: list[str]) -> dict[str, int]:
    vals = [int(float(x)) for x in str(pattern).split("|") if str(x) != ""]
    return {rid: vals[i] if i < len(vals) else 0 for i, rid in enumerate(race_ids)}


def race_counts(rows: pd.DataFrame) -> dict[str, int]:
    return {str(r["race_id"]): int(r["selected_count"]) for _, r in rows.iterrows()}


def choose_counts(
    date: str,
    race_ids: list[str],
    base_daily: pd.DataFrame,
    tail_daily: pd.DataFrame,
    base_race: pd.DataFrame,
    tail_race: pd.DataFrame,
    tail_scores: pd.DataFrame,
    threshold: float,
    label: str,
    trimmed: bool = False,
) -> tuple[dict[str, int], str, dict[str, object]]:
    bd = base_daily.loc[date]
    td = tail_daily.loc[date]
    br = base_race[base_race["race_date"].astype(str).eq(date)]
    tr = tail_race[tail_race["race_date"].astype(str).eq(date)]
    base_counts = race_counts(br) if len(br) == len(race_ids) else pattern_counts(bd["selected_count_pattern"], race_ids)
    tail_counts = race_counts(tr) if len(tr) == len(race_ids) else pattern_counts(td["selected_count_pattern"], race_ids)
    tail_score = float(tail_scores.loc[date, "tail_day_score"]) if date in tail_scores.index else 0.0
    use_tail = tail_score >= threshold and len(tr) == len(race_ids)
    trim_reason = ""
    top40_threshold = float(tail_scores["tail_day_score"].quantile(0.60))
    rank68_q75 = float(num(tail_race["rank6_8_rescue_prob"]).quantile(0.75)) if "rank6_8_rescue_prob" in tail_race else np.inf
    rank8_q75 = float(num(tail_race["rank8_needed_prob"]).quantile(0.75)) if "rank8_needed_prob" in tail_race else np.inf
    max_rank68 = float(num(tr.get("rank6_8_rescue_prob", pd.Series(dtype=float))).max()) if len(tr) else 0.0
    max_rank8 = float(num(tr.get("rank8_needed_prob", pd.Series(dtype=float))).max()) if len(tr) else 0.0
    added_tickets = int(product(list(tail_counts.values())) - product(list(base_counts.values())))
    if trimmed and use_tail:
        keep_tail = (
            tail_score >= top40_threshold
            or added_tickets <= 700
            or max_rank68 >= rank68_q75
            or max_rank8 >= rank8_q75
        )
        tickets_after = product(list(tail_counts.values()))
        if tickets_after > 4608 and tail_score < top40_threshold:
            keep_tail = False
            trim_reason = "reject_large_ticket_low_tail_score"
        elif not keep_tail:
            trim_reason = "reject_low_efficiency_tail_switch"
        if not keep_tail:
            use_tail = False
    counts = tail_counts if use_tail else base_counts
    reason = f"{label}; tail_guard" if use_tail else f"{label}; base_comb"
    if trim_reason:
        reason += f"; {trim_reason}"
    debug = {
        "race_date": date,
        "tail_day_score": tail_score,
        "tail_threshold": threshold,
        "use_tail_guard": bool(use_tail),
        "base_pattern": "|".join(str(base_counts[rid]) for rid in race_ids),
        "tail_pattern": "|".join(str(tail_counts[rid]) for rid in race_ids),
        "chosen_pattern": "|".join(str(counts[rid]) for rid in race_ids),
        "base_ticket_count": product(list(base_counts.values())),
        "tail_ticket_count": product(list(tail_counts.values())),
        "added_ticket_count_if_tail": added_tickets,
        "max_rank6_8_rescue_prob": max_rank68,
        "max_rank8_needed_prob": max_rank8,
        "trim_reason": trim_reason,
    }
    return counts, reason, debug


def evaluate_counts(
    variant: str,
    date: str,
    ranked_day: pd.DataFrame,
    counts: dict[str, int],
    payout: float,
    reason: str,
    sim_race: pd.DataFrame,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    race_ids = sorted(ranked_day["race_id"].astype(str).unique())
    hit = True
    pattern = []
    race_rows: list[dict[str, object]] = []
    for rid in race_ids:
        rg = ranked_day[ranked_day["race_id"].astype(str).eq(rid)].sort_values("high_model_rank")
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
                "race_date": date,
                "race_id": rid,
                "race_name": rg["race_name"].iloc[0] if "race_name" in rg.columns else "",
                "selected_count": count,
                "winner_rank": winner_rank,
                "race_hit": race_hit,
                "pattern_reason": reason,
                "budget_points": product([max(1, int(v)) for v in counts.values()]),
                "primary_scenario": sim.get("primary_scenario", ""),
                "race_entropy": sim.get("race_entropy", np.nan),
                "favorite_collapse_prob": sim.get("favorite_collapse_prob", np.nan),
                "rank6_8_rescue_prob": sim.get("rank6_8_rescue_prob", np.nan),
                "rank8_needed_prob": sim.get("rank8_needed_prob", np.nan),
                "tail_race_score": sim.get("tail_race_score", np.nan),
                "sim_recommended_count": sim.get("recommended_count", np.nan),
            }
        )
    tickets = product([max(1, int(v)) for v in counts.values()])
    stake = float(tickets * 100)
    ret = float(payout if hit else 0.0)
    daily = {
        "variant": variant,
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


def build_threshold_variants(out: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ranked = pd.read_csv(out / "high_model_10y_ranked_runners.csv", dtype={"race_id": str}, low_memory=False)
    fixed = pd.read_csv(out / "high_model_10y_fixed_budget_daily.csv", low_memory=False)
    sim_race = pd.read_csv(out / "scenario_simulation_race_metrics.csv", dtype={"race_id": str}, low_memory=False)
    comb_daily = pd.read_csv(out / "combinatorial_daily_budget_decisions.csv", low_memory=False)
    comb_race = pd.read_csv(out / "combinatorial_race_allocation_decisions.csv", dtype={"race_id": str}, low_memory=False)
    for df in [ranked, fixed, sim_race, comb_daily, comb_race]:
        if "race_date" in df.columns:
            df["race_date"] = df["race_date"].astype(str)

    base_daily_raw = comb_daily[comb_daily["variant"].eq(BASE_VARIANT)].copy()
    tail_daily_raw = comb_daily[comb_daily["variant"].eq(TAIL_VARIANT)].copy()
    base_race = comb_race[comb_race["variant"].eq(BASE_VARIANT)].copy()
    tail_race = comb_race[comb_race["variant"].eq(TAIL_VARIANT)].copy()
    base_daily = base_daily_raw.set_index("race_date")
    tail_daily = tail_daily_raw.set_index("race_date")
    tail_scores = base_daily_raw[["race_date", "tail_day_score"]].copy()
    tail_scores["tail_day_score"] = num(tail_scores["tail_day_score"]).fillna(0)
    tail_scores = tail_scores.set_index("race_date")

    fixed_payout = fixed[["race_date", "win5_payout_yen"]].drop_duplicates("race_date").set_index("race_date")
    daily_rows: list[dict[str, object]] = []
    race_rows: list[dict[str, object]] = []
    debug_rows: list[dict[str, object]] = []

    specs = THRESHOLD_SPECS + [("v3_light_tail_guard_trimmed", 0.40, "top60_trimmed")]
    for date, day in ranked.groupby("race_date", sort=True):
        date = str(date)
        race_ids = sorted(day["race_id"].astype(str).unique())
        if len(race_ids) != 5 or date not in base_daily.index or date not in tail_daily.index:
            continue
        payout = float(fixed_payout.loc[date, "win5_payout_yen"]) if date in fixed_payout.index else 0.0
        for variant, q, label in specs:
            threshold = float(tail_scores["tail_day_score"].quantile(q))
            counts, reason, debug = choose_counts(
                date,
                race_ids,
                base_daily,
                tail_daily,
                base_race,
                tail_race,
                tail_scores,
                threshold,
                label,
                trimmed=variant.endswith("_trimmed"),
            )
            daily, rr = evaluate_counts(variant, date, day, counts, payout, reason, sim_race)
            daily_rows.append(daily)
            race_rows.extend(rr)
            debug["variant"] = variant
            debug_rows.append(debug)

    daily = pd.concat([base_daily_raw, pd.DataFrame(daily_rows)], ignore_index=True)
    race = pd.concat([base_race, pd.DataFrame(race_rows)], ignore_index=True)
    return daily, race, pd.DataFrame(debug_rows)


def guard_contribution(daily: pd.DataFrame, race: pd.DataFrame, debug: pd.DataFrame, variant: str) -> pd.DataFrame:
    base_d = daily[daily["variant"].eq(BASE_VARIANT)].set_index("race_date")
    var_d = daily[daily["variant"].eq(variant)].set_index("race_date")
    base_r = race[race["variant"].eq(BASE_VARIANT)].copy()
    var_r = race[race["variant"].eq(variant)].copy()
    rows = []
    for date, vd in var_d.iterrows():
        if date not in base_d.index:
            continue
        bd = base_d.loc[date]
        if str(vd["selected_count_pattern"]) == str(bd["selected_count_pattern"]) and int(vd["ticket_count"]) == int(bd["ticket_count"]):
            continue
        vr = var_r[var_r["race_date"].astype(str).eq(str(date))].set_index("race_id")
        br = base_r[base_r["race_date"].astype(str).eq(str(date))].set_index("race_id")
        changed = []
        covered_by_guard = []
        dropped_by_guard = []
        winner_ranks = []
        for rid, rr in vr.iterrows():
            if rid not in br.index:
                continue
            before = int(br.loc[rid, "selected_count"])
            after = int(rr["selected_count"])
            wr = int(rr["winner_rank"])
            winner_ranks.append(str(wr))
            if before != after:
                changed.append(f"{rr.get('race_name','')}:{before}->{after}:winner_rank={wr}")
            if before < wr <= after:
                covered_by_guard.append(f"{rr.get('race_name','')} rank{wr}")
            if after < wr <= before:
                dropped_by_guard.append(f"{rr.get('race_name','')} rank{wr}")
        inc_return = float(vd["return_yen"]) - float(bd["return_yen"])
        added_tickets = int(vd["ticket_count"]) - int(bd["ticket_count"])
        inc_stake = added_tickets * 100.0
        dbg = debug[(debug["variant"].eq(variant)) & (debug["race_date"].astype(str).eq(str(date)))]
        drow = dbg.iloc[0].to_dict() if not dbg.empty else {}
        rows.append(
            {
                "variant": variant,
                "race_date": date,
                "base_pattern": bd["selected_count_pattern"],
                "chosen_pattern": vd["selected_count_pattern"],
                "base_ticket_count": int(bd["ticket_count"]),
                "chosen_ticket_count": int(vd["ticket_count"]),
                "added_ticket_count": added_tickets,
                "payout_yen": float(vd["win5_payout_yen"]),
                "base_hit": bool(bd["hit_day"]),
                "chosen_hit": bool(vd["hit_day"]),
                "incremental_return": inc_return,
                "incremental_stake_yen": inc_stake,
                "incremental_profit_yen": inc_return - inc_stake,
                "winner_ranks_per_race": "|".join(winner_ranks),
                "changed_races": "; ".join(changed),
                "contributing_expansions": "; ".join(covered_by_guard),
                "harmful_reductions": "; ".join(dropped_by_guard),
                "tail_day_score": drow.get("tail_day_score", np.nan),
                "use_tail_guard": drow.get("use_tail_guard", np.nan),
                "max_rank6_8_rescue_prob": drow.get("max_rank6_8_rescue_prob", np.nan),
                "max_rank8_needed_prob": drow.get("max_rank8_needed_prob", np.nan),
            }
        )
    return pd.DataFrame(rows)


def contribution_summary(contrib: pd.DataFrame, variant: str) -> dict[str, object]:
    if contrib.empty:
        return {
            "variant": variant,
            "changed_days": 0,
            "profitable_guard_days": 0,
            "wasted_guard_days": 0,
            "guard_hit_contribution_days": 0,
            "guard_high_payout_contribution_days": 0,
            "incremental_return_yen": 0.0,
            "incremental_stake_yen": 0.0,
            "incremental_profit_yen": 0.0,
            "incremental_roi_per_added_ticket": np.nan,
        }
    added = num(contrib["added_ticket_count"]).clip(lower=0).sum()
    inc_return = float(num(contrib["incremental_return"]).fillna(0).sum())
    inc_stake = float((num(contrib["added_ticket_count"]).clip(lower=0) * 100).sum())
    profitable = num(contrib["incremental_profit_yen"]).gt(0)
    wasted = num(contrib["added_ticket_count"]).gt(0) & num(contrib["incremental_return"]).le(0)
    hit_contrib = (~boolish(contrib["base_hit"])) & boolish(contrib["chosen_hit"])
    high_contrib = hit_contrib & num(contrib["payout_yen"]).ge(3_000_000)
    return {
        "variant": variant,
        "changed_days": int(len(contrib)),
        "profitable_guard_days": int(profitable.sum()),
        "wasted_guard_days": int(wasted.sum()),
        "guard_hit_contribution_days": int(hit_contrib.sum()),
        "guard_high_payout_contribution_days": int(high_contrib.sum()),
        "incremental_return_yen": inc_return,
        "incremental_stake_yen": inc_stake,
        "incremental_profit_yen": inc_return - inc_stake,
        "incremental_roi_per_added_ticket": inc_return / (added * 100.0) if added > 0 else np.nan,
    }


def wasted_diagnosis(contrib: pd.DataFrame) -> pd.DataFrame:
    if contrib.empty:
        return contrib
    x = contrib[num(contrib["added_ticket_count"]).gt(0) & num(contrib["incremental_return"]).le(0)].copy()
    if x.empty:
        return x
    x["tail_score_band"] = pd.qcut(num(x["tail_day_score"]).rank(method="first"), 5, labels=["lowest", "low", "mid", "high", "highest"])
    return x.sort_values(["added_ticket_count", "tail_day_score"], ascending=[False, True])


def render_report(metrics: pd.DataFrame, contrib_summary: pd.DataFrame, guard_days: pd.DataFrame, wasted: pd.DataFrame) -> str:
    show = [
        "variant",
        "hit_days",
        "avg_ticket_count",
        "net_profit_yen",
        "roi_percent",
        "roi_ex_top5_payout_percent",
        "max_drawdown_yen",
        "high_payout_capture_rate_3m",
        "rank6_8_cover_rate",
        "rank8_cover_rate",
        "avoid_useless_expand_rate",
    ]
    best_robust = metrics.sort_values(["roi_ex_top5_payout_percent", "roi_percent"], ascending=False).iloc[0]
    best_roi = metrics.sort_values("roi_percent", ascending=False).iloc[0]
    lines = [
        "# V3 Light Tail Guard Decomposition",
        "",
        "## Summary",
        "",
        f"- Best ROI: `{best_roi['variant']}` ROI {best_roi['roi_percent']:.2f}%, roi_ex_top5 {best_roi['roi_ex_top5_payout_percent']:.2f}%, avg tickets {best_roi['avg_ticket_count']:.1f}.",
        f"- Best robust ROI: `{best_robust['variant']}` roi_ex_top5 {best_robust['roi_ex_top5_payout_percent']:.2f}%, ROI {best_robust['roi_percent']:.2f}%.",
        "- The light tail guard works by switching from the base combinatorial pattern to the heavier tail-guard pattern only on elevated `tail_day_score` days.",
        "- Scenario/candidate efficiency rechecks remain excluded here; this report isolates the V3 light-tail mechanism.",
        "",
        "## Tail Threshold Comparison",
        "",
        metrics[show].sort_values("variant").to_markdown(index=False),
        "",
        "## Guard Contribution Summary",
        "",
        contrib_summary.to_markdown(index=False),
        "",
        "## Changed Days Sample",
        "",
        guard_days.sort_values(["incremental_profit_yen", "payout_yen"], ascending=[False, False]).head(30).to_markdown(index=False)
        if not guard_days.empty
        else "No changed days.",
        "",
        "## Wasted Guard Diagnosis",
        "",
        wasted.head(40).to_markdown(index=False) if not wasted.empty else "No wasted guard days.",
        "",
        "## Recommendation",
        "",
        "- Reject additional scenario/candidate rechecks for now because V5 showed zero incremental return.",
        "- Prefer the threshold that keeps `roi_ex_top5 >= 150%`, average tickets under 2800, and drawdown under -7,000,000 yen.",
        "- If the top60 variant remains the best robust option, keep it as V6 baseline. If top50/top40 is close on profit with lower tickets, use it as the conservative budget profile.",
        "- Trimmed policy is only a candidate if it preserves hit/high-payout contribution while reducing wasted guard days.",
    ]
    return "\n".join(lines)


def render_recommendation(metrics: pd.DataFrame, summary: pd.DataFrame) -> str:
    eligible = metrics[
        (num(metrics["roi_ex_top5_payout_percent"]).ge(150))
        & (num(metrics["avg_ticket_count"]).le(2800))
        & (num(metrics["max_drawdown_yen"]).ge(-7_000_000))
    ].copy()
    pick = eligible.sort_values(["roi_ex_top5_payout_percent", "roi_percent"], ascending=False).head(1)
    if pick.empty:
        pick = metrics.sort_values(["roi_ex_top5_payout_percent", "roi_percent"], ascending=False).head(1)
    r = pick.iloc[0]
    lines = [
        "# Recommended V6 Policy",
        "",
        f"- Recommended policy: `{r['variant']}`",
        f"- ROI: {r['roi_percent']:.2f}%",
        f"- roi_ex_top5: {r['roi_ex_top5_payout_percent']:.2f}%",
        f"- avg_ticket_count: {r['avg_ticket_count']:.1f}",
        f"- max_drawdown_yen: {r['max_drawdown_yen']:,.0f}",
        "",
        "## Rationale",
        "",
        "- Additional V5 scenario/candidate rechecks are not included.",
        "- Selection prioritizes robust ROI after removing top five payouts, then gross ROI, while respecting ticket and drawdown constraints.",
        "- Use lower threshold variants only as budget-conservative profiles if their roi_ex_top5 remains above 150%.",
        "",
        "## Guard Efficiency",
        "",
        summary.to_markdown(index=False) if not summary.empty else "No guard changes.",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Decompose V3 light tail guard thresholds and contribution.")
    parser.add_argument("--output-dir", default=str(OUT))
    args = parser.parse_args(argv)
    out = Path(args.output_dir)

    daily, race, debug = build_threshold_variants(out)
    fixed = pd.read_csv(out / "high_model_10y_fixed_budget_daily.csv", low_memory=False)
    fixed["race_date"] = fixed["race_date"].astype(str)
    metrics = variant_metrics(daily, race, fixed)
    metrics["objective_realization_proxy"] = metrics[
        ["expand_when_needed_rate", "avoid_useless_expand_rate", "high_payout_capture_rate_3m", "rank6_8_cover_rate"]
    ].mean(axis=1)
    top60_alias = metrics[metrics["variant"].eq("v3_light_tail_guard_top60")].copy()
    if not top60_alias.empty:
        top60_alias["variant"] = LIGHT_VARIANT
        metrics = pd.concat([metrics, top60_alias], ignore_index=True)
    threshold_variants = [BASE_VARIANT, LIGHT_VARIANT] + [v for v, _, _ in THRESHOLD_SPECS] + ["v3_light_tail_guard_trimmed"]
    metrics = metrics[metrics["variant"].isin(threshold_variants)].copy()

    all_contrib = []
    summaries = []
    for variant in [v for v, _, _ in THRESHOLD_SPECS] + ["v3_light_tail_guard_trimmed"]:
        contrib = guard_contribution(daily, race, debug, variant)
        all_contrib.append(contrib)
        summaries.append(contribution_summary(contrib, variant))
        if variant == "v3_light_tail_guard_top60":
            alias_summary = dict(summaries[-1])
            alias_summary["variant"] = LIGHT_VARIANT
            summaries.append(alias_summary)
    guard_days = pd.concat(all_contrib, ignore_index=True) if all_contrib else pd.DataFrame()
    contrib_summary_df = pd.DataFrame(summaries)
    wasted = wasted_diagnosis(guard_days)

    metrics.to_csv(out / "tail_threshold_comparison.csv", index=False)
    guard_days.to_csv(out / "guard_day_contribution.csv", index=False)
    wasted.to_csv(out / "wasted_guard_diagnosis.csv", index=False)
    (out / "v3_light_tail_guard_decomposition_report.md").write_text(
        render_report(metrics, contrib_summary_df, guard_days, wasted),
        encoding="utf-8",
    )
    (out / "recommended_v6_policy.md").write_text(render_recommendation(metrics, contrib_summary_df), encoding="utf-8")
    print(out / "v3_light_tail_guard_decomposition_report.md")
    print(out / "recommended_v6_policy.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
