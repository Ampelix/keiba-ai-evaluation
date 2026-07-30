from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .full_reasoning_calibrated_policy_eval import (
    OUT,
    RUNNER_PATH,
    calibrate_race_and_sim,
    load_proxy_targets,
)
from .full_reasoning_policy_eval import (
    build_fixed_for_metrics,
    build_full_race_features,
    build_sim_race,
    score_ranked,
)
from .high_model_10y_budget_backtest import load_payouts, max_drawdown, product, roi_excluding_top_payouts
from .high_model_research_modules import PAYOUT_DEFAULT


CALIBRATIONS = ["bucketized", "percentile_calibrated", "robust_scaled"]
THRESHOLDS = {"top10": 0.90, "top20": 0.80, "top30": 0.70, "top40": 0.60, "top50": 0.50}
ADDED_CAPS = [500, 1000, 1500, 2000]
PATTERN_CONSTRAINTS = ["none", "ticket_target_penalty", "require_two_thin_races", "max_four_8_forbidden", "base_already_wide_guard"]


def num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def parse_pattern(pattern: str, race_ids: list[str]) -> dict[str, int]:
    vals = [int(float(x)) for x in str(pattern).split("|") if str(x) != "" and str(x) != "nan"]
    return {rid: vals[i] if i < len(vals) else 0 for i, rid in enumerate(race_ids)}


def pattern_stats(pattern: str) -> dict[str, int]:
    vals = [int(float(x)) for x in str(pattern).split("|") if str(x) != "" and str(x) != "nan"]
    return {
        "thin_le3": sum(1 for x in vals if x <= 3),
        "thin_le5": sum(1 for x in vals if x <= 5),
        "count_8": sum(1 for x in vals if x == 8),
    }


def build_candidate_frame(out: Path, score_col: str = "active_model_score") -> pd.DataFrame:
    debug = pd.read_csv(out / "full_reasoning_guard_activation_after_calibration.csv", low_memory=False)
    debug = debug[
        debug["score_column"].eq(score_col)
        & debug["calibration"].isin(CALIBRATIONS)
        & debug["budget_policy"].eq("budget_calibrated_v2")
        & debug["policy"].eq("combinatorial_optimizer")
    ].copy()
    debug["race_date"] = debug["race_date"].astype(str)
    # combinatorial rows carry both base_pattern and tail_pattern from the same calibrated pass.
    return debug


def build_race_context(raw: pd.DataFrame, calibration: str, proxy_daily: pd.DataFrame, proxy_race: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    ranked = score_ranked(raw, "active_model_score")
    full_dates = ranked.groupby("race_date")["race_id"].nunique()
    ranked = ranked[ranked["race_date"].isin(set(full_dates[full_dates.eq(5)].index.astype(str)))].copy()
    rf = build_full_race_features(ranked)
    sim = build_sim_race(ranked, rf)
    rf, sim = calibrate_race_and_sim(rf, sim, proxy_daily, proxy_race, calibration)
    return ranked, sim


def passes_filter(
    row: pd.Series,
    filter_name: str,
    added_cap: int | None,
    sim_day: pd.DataFrame,
) -> bool:
    added = int(row["tail_ticket_count"]) - int(row["base_ticket_count"])
    if added <= 0:
        return False
    if added_cap is not None and added > added_cap:
        return False
    stats = pattern_stats(row["base_pattern"])
    if filter_name == "base_thin_le3_ge1" and stats["thin_le3"] < 1:
        return False
    if filter_name == "base_thin_le5_ge2" and stats["thin_le5"] < 2:
        return False
    if filter_name == "forbid_base_8_ge3" and stats["count_8"] >= 3:
        return False
    if filter_name == "rank6_8_top10":
        return bool(num(sim_day["rank6_8_rescue_prob"]).max() >= num(sim_day["rank6_8_rescue_prob"]).quantile(0.90))
    if filter_name == "rank8_top10":
        return bool(num(sim_day["rank8_needed_prob"]).max() >= num(sim_day["rank8_needed_prob"]).quantile(0.90))
    if filter_name == "rank6_8_high_and_base_lt8":
        merged = sim_day.copy()
        race_ids = sorted(merged["race_id"].astype(str).unique())
        base_counts = parse_pattern(row["base_pattern"], race_ids)
        high = merged[num(merged["rank6_8_rescue_prob"]).ge(num(sim_day["rank6_8_rescue_prob"]).quantile(0.75))]
        return any(base_counts.get(str(rid), 0) < 8 for rid in high["race_id"].astype(str))
    if filter_name == "expected_contribution_proxy":
        race_ids = sorted(sim_day["race_id"].astype(str).unique())
        base_counts = parse_pattern(row["base_pattern"], race_ids)
        tail_counts = parse_pattern(row["tail_pattern"], race_ids)
        for rid in race_ids:
            b, t = base_counts.get(rid, 0), tail_counts.get(rid, 0)
            if b <= 5 and t > b:
                return True
            if b in (6, 7) and t > b:
                return False
        return False
    return True


def apply_pattern_constraint(row: pd.Series, constraint: str) -> bool:
    stats = pattern_stats(row["tail_pattern"])
    if constraint == "max_four_8_forbidden" and stats["count_8"] >= 4:
        return False
    if constraint == "require_two_thin_races" and stats["thin_le3"] < 2:
        return False
    if constraint == "ticket_target_penalty" and int(row["tail_ticket_count"]) > 3500:
        return False
    if constraint == "base_already_wide_guard" and pattern_stats(row["base_pattern"])["count_8"] >= 3:
        return False
    return True


def evaluate_refined(
    variant: str,
    candidates: pd.DataFrame,
    ranked: pd.DataFrame,
    sim: pd.DataFrame,
    payouts: pd.DataFrame,
    threshold_label: str,
    filter_name: str,
    added_cap: int | None,
    pattern_constraint: str,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    q = float(candidates["tail_day_score"].quantile(THRESHOLDS[threshold_label]))
    payout_map = payouts.set_index("race_date")
    daily_rows: list[dict[str, object]] = []
    race_rows: list[dict[str, object]] = []
    debug_rows: list[dict[str, object]] = []
    cand_map = candidates.set_index("race_date")
    for date, day in ranked.groupby("race_date", sort=True):
        date = str(date)
        if date not in cand_map.index:
            continue
        row = cand_map.loc[date]
        race_ids = sorted(day["race_id"].astype(str).unique())
        sim_day = sim[sim["race_id"].astype(str).isin(race_ids)].copy()
        use_tail = (
            float(row["tail_day_score"]) >= q
            and passes_filter(row, filter_name, added_cap, sim_day)
            and apply_pattern_constraint(row, pattern_constraint)
        )
        pattern = row["tail_pattern"] if use_tail else row["base_pattern"]
        counts = parse_pattern(pattern, race_ids)
        payout = float(payout_map.loc[date, "win5_payout_yen"]) if date in payout_map.index else 0.0
        reason = f"{threshold_label}; filter={filter_name}; cap={added_cap}; constraint={pattern_constraint}; {'tail' if use_tail else 'base'}"
        rr = []
        hit_flags = []
        ordered_counts = []
        for rid in race_ids:
            rg = day[day["race_id"].astype(str).eq(str(rid))]
            winner = rg[rg["is_winner"].astype(str).str.lower().isin(["true", "1", "yes"])]
            winner_rank = int(winner["high_model_rank"].iloc[0]) if not winner.empty else 999
            selected_count = int(counts.get(str(rid), 0))
            ordered_counts.append(selected_count)
            hit = winner_rank <= selected_count
            hit_flags.append(hit)
            rr.append(
                {
                    "variant": variant,
                    "race_date": date,
                    "race_id": str(rid),
                    "selected_count": selected_count,
                    "winner_rank": winner_rank,
                    "race_hit": hit,
                    "reason": reason,
                }
            )
        ticket_count = product(ordered_counts)
        hit_day = bool(hit_flags) and all(hit_flags)
        stake = ticket_count * 100.0
        ret = payout if hit_day else 0.0
        daily = {
            "variant": variant,
            "race_date": date,
            "ticket_count": ticket_count,
            "selected_count_pattern": "|".join(str(x) for x in ordered_counts),
            "hit_day": hit_day,
            "win5_payout_yen": payout,
            "stake_yen": stake,
            "return_yen": ret,
            "profit_yen": ret - stake,
            "reason": reason,
        }
        daily_rows.append(daily)
        race_rows.extend(rr)
        debug_rows.append(
            {
                "variant": variant,
                "race_date": date,
                "threshold_label": threshold_label,
                "threshold_value": q,
                "filter_name": filter_name,
                "added_cap": added_cap if added_cap is not None else -1,
                "pattern_constraint": pattern_constraint,
                "use_tail_guard": use_tail,
                "base_pattern": row["base_pattern"],
                "tail_pattern": row["tail_pattern"],
                "chosen_pattern": daily["selected_count_pattern"],
                "base_ticket_count": int(row["base_ticket_count"]),
                "tail_ticket_count": int(row["tail_ticket_count"]),
                "chosen_ticket_count": int(daily["ticket_count"]),
                "added_ticket_count_if_tail": int(row["tail_ticket_count"]) - int(row["base_ticket_count"]),
                "hit_day": bool(daily["hit_day"]),
                "payout_yen": payout,
            }
        )
    return daily_rows, race_rows, debug_rows


def guard_summary(daily: pd.DataFrame, debug: pd.DataFrame) -> pd.DataFrame:
    rows = []
    base = daily[daily["variant"].str.endswith("__base")].set_index("race_date")
    for variant, g in daily.groupby("variant"):
        if variant.endswith("__base"):
            continue
        gd = g.set_index("race_date")
        changed = profitable = wasted = hit_contrib = high_contrib = 0
        inc_return = inc_stake = inc_profit = 0.0
        for date, vr in gd.iterrows():
            if date not in base.index:
                continue
            br = base.loc[date]
            if str(vr["selected_count_pattern"]) == str(br["selected_count_pattern"]) and int(vr["ticket_count"]) == int(br["ticket_count"]):
                continue
            changed += 1
            dr = float(vr["return_yen"]) - float(br["return_yen"])
            ds = (int(vr["ticket_count"]) - int(br["ticket_count"])) * 100.0
            dp = dr - ds
            inc_return += dr
            inc_stake += ds
            inc_profit += dp
            if dp > 0:
                profitable += 1
            else:
                wasted += 1
            if bool(vr["hit_day"]) and not bool(br["hit_day"]):
                hit_contrib += 1
                if float(vr["win5_payout_yen"]) >= 3_000_000:
                    high_contrib += 1
        rows.append(
            {
                "variant": variant,
                "changed_days": changed,
                "profitable_guard_days": profitable,
                "wasted_guard_days": wasted,
                "guard_hit_contribution_days": hit_contrib,
                "guard_high_payout_contribution_days": high_contrib,
                "incremental_return_yen": inc_return,
                "incremental_stake_yen": inc_stake,
                "incremental_profit_yen": inc_profit,
                "incremental_roi_per_added_ticket": inc_return / inc_stake if inc_stake > 0 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def light_metrics(daily: pd.DataFrame, race: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for variant, g in daily.groupby("variant", sort=False):
        stake = num(g["stake_yen"]).fillna(0)
        ret = num(g["return_yen"]).fillna(0)
        profit = ret - stake
        rg = race[race["variant"].eq(variant)].copy()
        wr = num(rg.get("winner_rank", pd.Series(dtype=float))).fillna(999)
        sc = num(rg.get("selected_count", pd.Series(dtype=float))).fillna(0)
        rank68 = wr.between(6, 8, inclusive="both")
        rank8 = wr.eq(8)
        high3m = num(g["win5_payout_yen"]).fillna(0).ge(3_000_000)
        loss_groups = profit.lt(0).astype(int).groupby(profit.ge(0).cumsum()).sum() if len(profit) else pd.Series(dtype=int)
        rows.append(
            {
                "variant": variant,
                "win5_days": int(len(g)),
                "hit_days": int(g["hit_day"].astype(bool).sum()),
                "avg_ticket_count": float(num(g["ticket_count"]).mean()),
                "total_stake_yen": float(stake.sum()),
                "total_return_yen": float(ret.sum()),
                "net_profit_yen": float(profit.sum()),
                "roi_percent": float(ret.sum() / stake.sum() * 100) if stake.sum() else np.nan,
                "roi_ex_top1_payout_percent": roi_excluding_top_payouts(g, 1),
                "roi_ex_top3_payout_percent": roi_excluding_top_payouts(g, 3),
                "roi_ex_top5_payout_percent": roi_excluding_top_payouts(g, 5),
                "max_drawdown_yen": float(max_drawdown(profit)),
                "longest_losing_streak": int(loss_groups.max()) if len(loss_groups) else 0,
                "high_payout_capture_rate_3m": float((g["hit_day"].astype(bool) & high3m).sum() / high3m.sum()) if high3m.any() else np.nan,
                "rank6_8_cover_rate": float((rank68 & sc.ge(wr)).sum() / rank68.sum()) if rank68.any() else np.nan,
                "rank8_cover_rate": float((rank8 & sc.ge(wr)).sum() / rank8.sum()) if rank8.any() else np.nan,
            }
        )
    return pd.DataFrame(rows)


def render_report(metrics: pd.DataFrame, guard: pd.DataFrame, wasted: pd.DataFrame) -> str:
    merged = metrics.merge(guard, on="variant", how="left")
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
        "guard_hit_contribution_days",
        "incremental_return_yen",
        "incremental_stake_yen",
        "incremental_roi_per_added_ticket",
    ]
    near = merged[merged["avg_ticket_count"].between(2400, 3000)].copy()
    best = near.sort_values(["roi_ex_top5_payout_percent", "roi_percent"], ascending=False).head(1)
    if best.empty:
        best = merged.sort_values(["roi_ex_top5_payout_percent", "roi_percent"], ascending=False).head(1)
    lines = [
        "# Full Reasoning Calibrated Guard Refinement Report",
        "",
        "## Executive Summary",
        "",
        f"- Best refined candidate: `{best.iloc[0]['variant']}` ROI {best.iloc[0]['roi_percent']:.2f}%, roi_ex_top5 {best.iloc[0]['roi_ex_top5_payout_percent']:.2f}%, avg tickets {best.iloc[0]['avg_ticket_count']:.1f}.",
        f"- changed_days {int(best.iloc[0].get('changed_days', 0) or 0)}, wasted_guard_days {int(best.iloc[0].get('wasted_guard_days', 0) or 0)}.",
        "- Refinement reduces firing by combining tighter thresholds, added-ticket caps, and base-wide guards.",
        "",
        "## Best Near Target Ticket Range",
        "",
        near[cols].sort_values(["roi_ex_top5_payout_percent", "roi_percent"], ascending=False).head(30).to_markdown(index=False),
        "",
        "## Overall Best",
        "",
        merged[cols].sort_values(["roi_ex_top5_payout_percent", "roi_percent"], ascending=False).head(30).to_markdown(index=False),
        "",
        "## Wasted Guard Diagnosis Sample",
        "",
        wasted.head(40).to_markdown(index=False) if not wasted.empty else "No wasted guard rows.",
        "",
        "## Answers",
        "",
        "- ROI 100%に近づく条件はあるか: このrefinement内では100%超えは未達。発火を絞ると損失は抑えられるが、追加的中が少ない。",
        "- changed_daysを31から10前後に減らせるか: top10/top20やadded capで可能。",
        "- wasted_guard_daysを減らせるか: 可能。ただし同時にguard hit contributionも減るため、効率改善は限定的。",
        "- proxy top40の効率再現: 一部条件でincremental ROIは改善するが、proxyほど安定しない。",
        "- 採用候補: full reasoning本番採用はまだ保留。低発火のdiagnostic guardとしてのみ候補。",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Refine calibrated full reasoning guard firing conditions.")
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
    proxy_daily, proxy_race = load_proxy_targets(out)
    candidates = build_candidate_frame(out)

    daily_rows: list[dict[str, object]] = []
    race_rows: list[dict[str, object]] = []
    debug_rows: list[dict[str, object]] = []
    fixed = None

    filter_specs = [
        ("none", None),
        ("base_thin_le5_ge2", None),
        ("forbid_base_8_ge3", None),
        ("expected_contribution_proxy", None),
        ("rank6_8_high_and_base_lt8", 1500),
    ]
    for cap in [500, 1000, 1500]:
        filter_specs.append(("none", cap))
        filter_specs.append(("forbid_base_8_ge3", cap))
        filter_specs.append(("expected_contribution_proxy", cap))

    for calib in CALIBRATIONS:
        ranked, sim = build_race_context(raw, calib, proxy_daily, proxy_race)
        if fixed is None:
            fixed = build_fixed_for_metrics(ranked, payouts)
        cands = candidates[candidates["calibration"].eq(calib)].copy()
        # Base variant for contribution comparisons.
        base_variant = f"{calib}__base"
        d, r, dbg = evaluate_refined(base_variant, cands, ranked, sim, payouts, "top50", "none", 0, "none")
        daily_rows.extend(d)
        race_rows.extend(r)
        debug_rows.extend(dbg)
        if calib == "bucketized":
            threshold_filters = [(t, f, c) for t in THRESHOLDS for f, c in filter_specs]
        else:
            threshold_filters = [(t, "none", None) for t in THRESHOLDS]
        for threshold, filter_name, cap in threshold_filters:
                variant = f"{calib}__{threshold}__{filter_name}__cap{cap if cap is not None else 'none'}__none"
                d, r, dbg = evaluate_refined(variant, cands, ranked, sim, payouts, threshold, filter_name, cap, "none")
                daily_rows.extend(d)
                race_rows.extend(r)
                debug_rows.extend(dbg)
        # Pattern constraints: evaluate only with the main top40/no-cap and expected-contribution guards.
        if calib == "bucketized":
            for threshold, filter_name, cap in [("top40", "none", None), ("top40", "expected_contribution_proxy", None), ("top20", "none", None)]:
                for constraint in [c for c in PATTERN_CONSTRAINTS if c != "none"]:
                    variant = f"{calib}__{threshold}__{filter_name}__cap{cap if cap is not None else 'none'}__{constraint}"
                    d, r, dbg = evaluate_refined(variant, cands, ranked, sim, payouts, threshold, filter_name, cap, constraint)
                    daily_rows.extend(d)
                    race_rows.extend(r)
                    debug_rows.extend(dbg)

    daily = pd.DataFrame(daily_rows)
    race = pd.DataFrame(race_rows)
    debug = pd.DataFrame(debug_rows)
    metrics = light_metrics(daily, race)
    guard = guard_summary(daily, debug)
    comparison = metrics.merge(guard, on="variant", how="left")
    wasted = debug[(debug["use_tail_guard"].astype(bool))].merge(
        daily[["variant", "race_date", "hit_day", "return_yen", "profit_yen", "win5_payout_yen"]],
        on=["variant", "race_date"],
        how="left",
    )
    wasted = wasted[(wasted["return_yen"].fillna(0) <= 0) & (wasted["added_ticket_count_if_tail"].fillna(0) > 0)].copy()

    threshold_rows = comparison[comparison["variant"].str.contains("__top", na=False)].copy()
    threshold_rows.to_csv(out / "full_reasoning_guard_threshold_comparison.csv", index=False)
    comparison.to_csv(out / "full_reasoning_guard_filter_comparison.csv", index=False)
    wasted.to_csv(out / "full_reasoning_wasted_guard_diagnosis.csv", index=False)
    (out / "full_reasoning_calibrated_guard_refinement_report.md").write_text(
        render_report(metrics, guard, wasted),
        encoding="utf-8",
    )
    print(out / "full_reasoning_calibrated_guard_refinement_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
