from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .feature_effectiveness_report import variant_metrics
from .full_reasoning_policy_eval import (
    OUT,
    RUNNER_PATH,
    SCORE_COLUMNS,
    build_fixed_for_metrics,
    build_full_race_features,
    build_sim_race,
    evaluate_counts,
    score_ranked,
)
from .high_model_10y_budget_backtest import load_payouts, product
from .high_model_research_modules import PAYOUT_DEFAULT, best_pattern_by_objective
from .v3_light_tail_guard_decomposition import contribution_summary, guard_contribution


PROXY_BASE = "combinatorial_optimizer"
PROXY_GUARDS = [
    "v3_light_tail_guard_top40",
    "v3_light_tail_guard_top50",
    "v3_light_tail_guard_top60",
]


def num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def proxy_caps(out: Path, years: tuple[int, int] = (2023, 2025)) -> pd.DataFrame:
    daily = pd.read_csv(out / "combinatorial_daily_budget_decisions.csv", low_memory=False)
    daily["race_date"] = daily["race_date"].astype(str)
    daily["year"] = pd.to_datetime(daily["race_date"]).dt.year
    base = daily[daily["variant"].eq(PROXY_BASE) & daily["year"].between(*years)].copy()
    base = base[["race_date", "budget_points", "ticket_count", "selected_count_pattern", "tail_day_score"]].rename(
        columns={
            "budget_points": "proxy_base_budget_points",
            "ticket_count": "proxy_base_ticket_cap",
            "selected_count_pattern": "proxy_base_pattern",
            "tail_day_score": "proxy_tail_day_score",
        }
    )
    guard = pd.read_csv(out / "guard_day_contribution.csv", low_memory=False)
    guard["race_date"] = guard["race_date"].astype(str)
    guard["year"] = pd.to_datetime(guard["race_date"]).dt.year
    guard = guard[guard["year"].between(*years)].copy()
    for v in PROXY_GUARDS:
        base[f"{v}_ticket_cap"] = base["proxy_base_ticket_cap"]
        base[f"{v}_pattern"] = base["proxy_base_pattern"]
        changed = guard[guard["variant"].eq(v)][["race_date", "chosen_ticket_count", "chosen_pattern"]].copy()
        if changed.empty:
            continue
        cmap = changed.set_index("race_date")
        mask = base["race_date"].isin(cmap.index)
        base.loc[mask, f"{v}_ticket_cap"] = base.loc[mask, "race_date"].map(cmap["chosen_ticket_count"]).astype(float)
        base.loc[mask, f"{v}_pattern"] = base.loc[mask, "race_date"].map(cmap["chosen_pattern"])
    return base


def build_recalibrated_variants(
    raw: pd.DataFrame,
    score_col: str,
    payouts: pd.DataFrame,
    caps: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ranked = score_ranked(raw, score_col)
    full_dates = ranked.groupby("race_date")["race_id"].nunique()
    full_dates = set(full_dates[full_dates.eq(5)].index.astype(str))
    cap_dates = set(caps["race_date"].astype(str))
    ranked = ranked[ranked["race_date"].isin(full_dates & cap_dates)].copy()
    race_features = build_full_race_features(ranked)
    sim_race = build_sim_race(ranked, race_features)
    payout_map = payouts.set_index("race_date")
    cap_map = caps.set_index("race_date")

    daily_rows: list[dict[str, object]] = []
    race_rows: list[dict[str, object]] = []
    debug_rows: list[dict[str, object]] = []

    for date, day in ranked.groupby("race_date", sort=True):
        date = str(date)
        if date not in cap_map.index:
            continue
        race_ids = sorted(day["race_id"].astype(str).unique())
        payout = float(payout_map.loc[date, "win5_payout_yen"]) if date in payout_map.index else 0.0
        crow = cap_map.loc[date]
        variants = {
            "proxy_ticket_cap_base": int(float(crow["proxy_base_ticket_cap"])),
            "proxy_budget_cap_base": int(float(crow["proxy_base_budget_points"])),
        }
        for g in PROXY_GUARDS:
            variants[f"proxy_ticket_cap_{g}"] = int(float(crow[f"{g}_ticket_cap"]))

        base_counts: dict[str, int] | None = None
        for suffix, cap in variants.items():
            counts, reason = best_pattern_by_objective(day, max(1, cap), sim_race)
            if suffix == "proxy_ticket_cap_base":
                base_counts = counts
            variant = f"{score_col}__full_recalibrated_{suffix}"
            daily, rr = evaluate_counts(variant, score_col, date, day, counts, payout, f"{suffix}; proxy_cap={cap}; {reason}", sim_race)
            daily_rows.append(daily)
            race_rows.extend(rr)
            debug_rows.append(
                {
                    "variant": variant,
                    "score_column": score_col,
                    "race_date": date,
                    "variant_suffix": suffix,
                    "proxy_cap": cap,
                    "selected_pattern": "|".join(str(counts[rid]) for rid in race_ids),
                    "ticket_count": product(list(counts.values())),
                    "proxy_base_pattern": crow.get("proxy_base_pattern", ""),
                    "proxy_top40_pattern": crow.get("v3_light_tail_guard_top40_pattern", ""),
                    "proxy_tail_day_score": crow.get("proxy_tail_day_score", np.nan),
                    "changed_vs_base": bool(base_counts is not None and counts != base_counts),
                    "winner_ranks": "|".join(
                        str(
                            int(
                                day[day["race_id"].astype(str).eq(rid)]
                                .loc[lambda x: x["is_winner"].astype(bool), "high_model_rank"]
                                .iloc[0]
                            )
                            if day[day["race_id"].astype(str).eq(rid)]["is_winner"].astype(bool).any()
                            else 999
                        )
                        for rid in race_ids
                    ),
                    "hit_day": daily["hit_day"],
                    "payout_yen": payout,
                    "reason": reason,
                }
            )
    return pd.DataFrame(daily_rows), pd.DataFrame(race_rows), pd.DataFrame(debug_rows)


def guard_contrib_recalibrated(daily: pd.DataFrame, race: pd.DataFrame, debug: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for score_col in SCORE_COLUMNS:
        base = f"{score_col}__full_recalibrated_proxy_ticket_cap_base"
        for suffix in PROXY_GUARDS:
            variant = f"{score_col}__full_recalibrated_proxy_ticket_cap_{suffix}"
            tmp_daily = daily.copy()
            tmp_race = race.copy()
            tmp_daily.loc[tmp_daily["variant"].eq(base), "variant"] = "combinatorial_optimizer"
            tmp_race.loc[tmp_race["variant"].eq(base), "variant"] = "combinatorial_optimizer"
            tmp_daily.loc[tmp_daily["variant"].eq(variant), "variant"] = variant
            tmp_race.loc[tmp_race["variant"].eq(variant), "variant"] = variant
            contrib = guard_contribution(tmp_daily, tmp_race, debug, variant)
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
        "expand_when_needed_rate",
        "high_payout_capture_rate_3m",
        "rank6_8_cover_rate",
        "rank8_cover_rate",
    ]
    lines = [
        "# Full Reasoning Recalibrated Evaluation",
        "",
        "## Purpose",
        "",
        "This rerun keeps the full reasoning runner/rank table, but uses proxy-era ticket caps for each same WIN5 date.",
        "It separates feature/ranking transfer from the previous full-stack budget saturation problem.",
        "",
        "## Policy Comparison",
        "",
        metrics[show].sort_values(["roi_ex_top5_payout_percent", "roi_percent"], ascending=False).to_markdown(index=False),
        "",
        "## Guard Contribution",
        "",
        contrib.to_markdown(index=False) if not contrib.empty else "No guard contribution rows.",
        "",
        "## Activation Summary",
        "",
        debug.groupby(["score_column", "variant_suffix"], dropna=False)
        .agg(
            days=("race_date", "nunique"),
            avg_ticket_count=("ticket_count", "mean"),
            changed_days=("changed_vs_base", "sum"),
            hit_days=("hit_day", "sum"),
        )
        .reset_index()
        .to_markdown(index=False),
        "",
        "## Judgment",
        "",
        "- If these rows differ from the raw full-stack report, the earlier identical-policy result was a budget/constraint porting issue.",
        "- The proxy-ticket-cap variants are diagnostic, not final production policies. A production full-stack policy should learn equivalent budget calibration from full-stack features without reading proxy outputs.",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Re-evaluate full reasoning stack under proxy-equivalent ticket caps.")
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
    caps = proxy_caps(out)

    daily_parts = []
    race_parts = []
    debug_parts = []
    fixed_parts = []
    for score_col in SCORE_COLUMNS:
        if score_col not in raw.columns:
            continue
        daily, race, debug = build_recalibrated_variants(raw, score_col, payouts, caps)
        daily_parts.append(daily)
        race_parts.append(race)
        debug_parts.append(debug)
        fixed_parts.append(build_fixed_for_metrics(score_ranked(raw, score_col), payouts))
    daily_all = pd.concat(daily_parts, ignore_index=True)
    race_all = pd.concat(race_parts, ignore_index=True)
    debug_all = pd.concat(debug_parts, ignore_index=True)
    fixed = fixed_parts[0] if fixed_parts else pd.DataFrame()
    metrics = variant_metrics(daily_all, race_all, fixed)
    contrib = guard_contrib_recalibrated(daily_all, race_all, debug_all)

    metrics.to_csv(out / "full_reasoning_recalibrated_policy_comparison_2023_2025.csv", index=False)
    contrib.to_csv(out / "full_reasoning_recalibrated_guard_contribution.csv", index=False)
    debug_all.to_csv(out / "full_reasoning_recalibrated_decision_debug.csv", index=False)
    (out / "full_reasoning_recalibrated_policy_report.md").write_text(render_report(metrics, contrib, debug_all), encoding="utf-8")
    print(out / "full_reasoning_recalibrated_policy_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
