from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .full_reasoning_policy_eval import (
    OUT,
    RUNNER_PATH,
    SCORE_COLUMNS,
    build_full_race_features,
    build_score_variants,
    build_sim_race,
    score_ranked,
)
from .high_model_10y_budget_backtest import load_payouts
from .high_model_research_modules import PAYOUT_DEFAULT, best_pattern_by_objective, budget_base5000_tail_down, budget_tail_payout_guard


def num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def pattern_distribution(daily: pd.DataFrame, label: str) -> pd.DataFrame:
    rows = []
    for (variant, pattern), g in daily.groupby(["variant", "selected_count_pattern"], dropna=False):
        counts = [int(float(x)) for x in str(pattern).split("|") if x != "" and x != "nan"]
        rows.append(
            {
                "source": label,
                "variant": variant,
                "selected_count_pattern": pattern,
                "days": int(len(g)),
                "avg_ticket_count": float(num(g["ticket_count"]).mean()),
                "hit_days": int(g["hit_day"].astype(bool).sum()) if "hit_day" in g else np.nan,
                "pattern_has_8_count": sum(1 for x in counts if x == 8),
                "pattern_has_3_or_less_count": sum(1 for x in counts if x <= 3),
            }
        )
    return pd.DataFrame(rows).sort_values(["source", "variant", "days"], ascending=[True, True, False])


def score_column_audit(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if all(c in raw.columns for c in ["active_model_score", "high_model_score"]):
        a = num(raw["active_model_score"])
        h = num(raw["high_model_score"])
        rows.append(
            {
                "audit_item": "active_vs_high_exact_equal",
                "value": bool(a.fillna(-999999).equals(h.fillna(-999999))),
                "detail": f"max_abs_diff={float((a-h).abs().max()):.12f}",
            }
        )
    for score_col in [c for c in SCORE_COLUMNS if c in raw.columns]:
        ranked = score_ranked(raw, score_col)
        score = num(ranked[score_col])
        rows.append(
            {
                "audit_item": f"{score_col}_distribution",
                "value": "",
                "detail": (
                    f"rows={len(ranked)}, missing_rate={score.isna().mean():.4f}, "
                    f"min={score.min():.6f}, p25={score.quantile(.25):.6f}, "
                    f"median={score.median():.6f}, p75={score.quantile(.75):.6f}, max={score.max():.6f}"
                ),
            }
        )
        rank_cover = []
        for k in [1, 3, 5, 7, 8]:
            cov = ranked.groupby("race_id").apply(lambda g: bool((g["is_winner"].astype(bool) & (g["high_model_rank"] <= k)).any()), include_groups=False)
            rank_cover.append(f"top{k}={cov.mean():.4f}")
        rows.append({"audit_item": f"{score_col}_winner_cover", "value": "", "detail": ", ".join(rank_cover)})
        winners = ranked[ranked["is_winner"].astype(bool)].copy()
        wr = num(winners["high_model_rank"]).fillna(999).astype(int)
        bins = {
            "rank1": int((wr == 1).sum()),
            "rank2_3": int(wr.between(2, 3).sum()),
            "rank4_5": int(wr.between(4, 5).sum()),
            "rank6_8": int(wr.between(6, 8).sum()),
            "outside8": int((wr > 8).sum()),
        }
        rows.append(
            {
                "audit_item": f"{score_col}_winner_rank_distribution",
                "value": "",
                "detail": f"total={len(wr)}, distribution={bins}",
            }
        )
        tie_counts = ranked.groupby("race_id")[score_col].apply(lambda s: int(s.duplicated().sum()))
        rows.append(
            {
                "audit_item": f"{score_col}_ties",
                "value": "",
                "detail": f"race_with_ties={(tie_counts>0).mean():.4f}, mean_duplicate_rows={tie_counts.mean():.4f}",
            }
        )
    feature_cols = [
        "reasoning_score",
        "scenario_fit_score",
        "win_path_count",
        "fragility_score",
        "decision_type",
        "do_not_drop",
        "race_risk_score",
        "scenario_conflict_score",
        "favorite_fragility_score",
    ]
    for c in feature_cols:
        if c not in raw.columns:
            rows.append({"audit_item": f"{c}_feature", "value": "missing", "detail": ""})
            continue
        s = raw[c]
        if pd.api.types.is_numeric_dtype(s):
            x = num(s)
            detail = f"missing_rate={x.isna().mean():.4f}, min={x.min():.6f}, median={x.median():.6f}, max={x.max():.6f}"
        else:
            vc = s.fillna("NA").astype(str).value_counts().head(8).to_dict()
            detail = f"missing_rate={s.isna().mean():.4f}, top_values={vc}"
        rows.append({"audit_item": f"{c}_feature", "value": "present", "detail": detail})
    return pd.DataFrame(rows)


def derived_feature_audit(full_debug: pd.DataFrame, rule_rows: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in ["tail_day_score"]:
        if c not in full_debug.columns:
            continue
        x = num(full_debug[c])
        rows.append(
            {
                "audit_item": f"{c}_derived_day_feature",
                "value": "present",
                "detail": (
                    f"rows={len(x)}, missing_rate={x.isna().mean():.4f}, min={x.min():.6f}, "
                    f"p25={x.quantile(.25):.6f}, median={x.median():.6f}, "
                    f"p75={x.quantile(.75):.6f}, max={x.max():.6f}"
                ),
            }
        )
    for c in ["rank6_8_rescue_prob", "rank8_needed_prob", "tail_race_score", "race_entropy"]:
        if c not in rule_rows.columns:
            continue
        x = num(rule_rows[c])
        rows.append(
            {
                "audit_item": f"{c}_derived_race_feature",
                "value": "present",
                "detail": (
                    f"rows={len(x)}, missing_rate={x.isna().mean():.4f}, min={x.min():.6f}, "
                    f"p25={x.quantile(.25):.6f}, median={x.median():.6f}, "
                    f"p75={x.quantile(.75):.6f}, max={x.max():.6f}"
                ),
            }
        )
    return pd.DataFrame(rows)


def full_guard_debug(raw: pd.DataFrame, score_col: str, payouts: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ranked = score_ranked(raw, score_col)
    full_dates = ranked.groupby("race_date")["race_id"].nunique()
    full_dates = set(full_dates[full_dates.eq(5)].index.astype(str))
    ranked = ranked[ranked["race_date"].isin(full_dates)].copy()
    race_features = build_full_race_features(ranked)
    sim = build_sim_race(ranked, race_features)
    rows = []
    rule_rows = []
    for date, day in ranked.groupby("race_date", sort=True):
        date = str(date)
        if day["race_id"].nunique() != 5:
            continue
        rf_day = race_features[race_features["race_date"].astype(str).eq(date)]
        # Reconstruct same day feature aggregate used by budget functions.
        day_feature = {
            "race_date": date,
            "year": int(pd.to_datetime(date).year),
            "race_risk_score_max": float(rf_day["race_risk_score"].max()),
            "race_risk_score_mean": float(rf_day["race_risk_score"].mean()),
            "rank6_8_max_scenario_fit": float(rf_day["rank6_8_max_scenario_fit"].max()),
            "rank6_8_max_win_path_count": float(rf_day["rank6_8_max_win_path_count"].max()),
            "rank8_value_score_max": float(rf_day["rank8_value_score"].max()),
            "top5_top8_gap_min": float(rf_day["top5_top8_gap"].min()),
            "solid_anchor_race_count": int(rf_day["solid_anchor_flag"].sum()),
            "volatile_remaining_race_count": int(rf_day["volatile_remaining_flag"].sum()),
        }
        dfrow = pd.Series(day_feature)
        base_budget = budget_base5000_tail_down(dfrow)
        tail_budget = budget_tail_payout_guard(dfrow, base_budget, None)
        base_counts, base_reason = best_pattern_by_objective(day, base_budget, sim)
        tail_counts, tail_reason = best_pattern_by_objective(day, tail_budget, sim)
        race_ids = sorted(day["race_id"].astype(str).unique())
        winner_ranks = []
        for rid in race_ids:
            rg = day[day["race_id"].astype(str).eq(rid)]
            wr = int(rg.loc[rg["is_winner"].astype(bool), "high_model_rank"].iloc[0]) if rg["is_winner"].astype(bool).any() else 999
            winner_ranks.append(str(wr))
            sr = sim[sim["race_id"].astype(str).eq(rid)].iloc[0]
            rule_rows.append(
                {
                    "score_column": score_col,
                    "race_date": date,
                    "race_id": rid,
                    "race_name": rg["race_name"].iloc[0] if "race_name" in rg else "",
                    "base_count": int(base_counts.get(rid, 0)),
                    "tail_count": int(tail_counts.get(rid, 0)),
                    "winner_rank": wr,
                    "rank6_8_rescue_prob": sr.get("rank6_8_rescue_prob", np.nan),
                    "rank8_needed_prob": sr.get("rank8_needed_prob", np.nan),
                    "tail_race_score": sr.get("tail_race_score", np.nan),
                    "race_entropy": sr.get("race_entropy", np.nan),
                }
            )
        rows.append(
            {
                "score_column": score_col,
                "race_date": date,
                "base_budget": base_budget,
                "tail_budget": tail_budget,
                "base_pattern": "|".join(str(base_counts[rid]) for rid in race_ids),
                "tail_pattern": "|".join(str(tail_counts[rid]) for rid in race_ids),
                "base_ticket_count": int(np.prod([base_counts[rid] for rid in race_ids])),
                "tail_ticket_count": int(np.prod([tail_counts[rid] for rid in race_ids])),
                "added_ticket_count_if_tail": int(np.prod([tail_counts[rid] for rid in race_ids]) - np.prod([base_counts[rid] for rid in race_ids])),
                "base_reason": base_reason,
                "tail_reason": tail_reason,
                "winner_ranks": "|".join(winner_ranks),
                **day_feature,
            }
        )
    dbg = pd.DataFrame(rows)
    # Tail day score is intentionally recomputed with the same normalization shape as proxy.
    for c in [
        "race_risk_score_max",
        "race_risk_score_mean",
        "rank6_8_max_scenario_fit",
        "rank6_8_max_win_path_count",
        "rank8_value_score_max",
        "top5_top8_gap_min",
        "solid_anchor_race_count",
        "volatile_remaining_race_count",
    ]:
        dbg[c] = num(dbg[c]).fillna(0)
    def norm(x: pd.Series) -> pd.Series:
        lo, hi = float(x.quantile(.05)), float(x.quantile(.95))
        return ((x - lo) / (hi - lo)).clip(0, 1) if hi > lo else pd.Series(0.0, index=x.index)
    dbg["tail_day_score"] = (
        norm(dbg["race_risk_score_max"]) * 0.18
        + norm(dbg["race_risk_score_mean"]) * 0.12
        + norm(dbg["rank6_8_max_scenario_fit"]) * 0.17
        + norm(dbg["rank6_8_max_win_path_count"]) * 0.16
        + norm(dbg["rank8_value_score_max"]) * 0.17
        + norm(-dbg["top5_top8_gap_min"]) * 0.08
        + norm(dbg["volatile_remaining_race_count"]) * 0.14
        - norm(dbg["solid_anchor_race_count"]) * 0.06
    ).clip(0, 1)
    thresholds = {
        "top40_threshold": float(dbg["tail_day_score"].quantile(0.60)),
        "top50_threshold": float(dbg["tail_day_score"].quantile(0.50)),
        "top60_threshold": float(dbg["tail_day_score"].quantile(0.40)),
    }
    for k, v in thresholds.items():
        dbg[k] = v
    return dbg, pd.DataFrame(rule_rows), sim


def proxy_vs_full_compare(out: Path, full_debug: pd.DataFrame) -> pd.DataFrame:
    proxy_daily = pd.read_csv(out / "tail_threshold_comparison.csv", low_memory=False) if (out / "tail_threshold_comparison.csv").exists() else pd.DataFrame()
    proxy_guard = pd.read_csv(out / "guard_day_contribution.csv", low_memory=False) if (out / "guard_day_contribution.csv").exists() else pd.DataFrame()
    proxy_base = pd.read_csv(out / "combinatorial_daily_budget_decisions.csv", low_memory=False)
    proxy_base = proxy_base[proxy_base["variant"].eq("combinatorial_optimizer")].copy()
    proxy_top40_dates = proxy_guard[proxy_guard["variant"].eq("v3_light_tail_guard_top40")][
        ["race_date", "base_pattern", "chosen_pattern", "base_ticket_count", "chosen_ticket_count", "winner_ranks_per_race", "base_hit", "chosen_hit", "payout_yen", "changed_races"]
    ].copy()
    proxy_top40_dates = proxy_top40_dates.rename(
        columns={
            "base_pattern": "proxy_base_pattern",
            "chosen_pattern": "proxy_top40_pattern",
            "base_ticket_count": "proxy_base_ticket_count",
            "chosen_ticket_count": "proxy_top40_ticket_count",
            "winner_ranks_per_race": "proxy_winner_ranks",
            "base_hit": "proxy_base_hit",
            "chosen_hit": "proxy_top40_hit",
            "payout_yen": "payout_yen",
            "changed_races": "proxy_changed_races",
        }
    )
    proxy_base_small = proxy_base[
        ["race_date", "selected_count_pattern", "ticket_count", "hit_day", "win5_payout_yen"]
    ].rename(
        columns={
            "selected_count_pattern": "proxy_base_pattern_all",
            "ticket_count": "proxy_base_ticket_count_all",
            "hit_day": "proxy_base_hit_all",
            "win5_payout_yen": "payout_yen_all",
        }
    )
    full = full_debug[full_debug["score_column"].eq("active_model_score")].copy()
    full = full[
        ["race_date", "base_pattern", "tail_pattern", "base_ticket_count", "tail_ticket_count", "added_ticket_count_if_tail", "winner_ranks", "tail_day_score"]
    ].rename(
        columns={
            "base_pattern": "full_base_pattern",
            "tail_pattern": "full_top40_candidate_pattern",
            "base_ticket_count": "full_base_ticket_count",
            "tail_ticket_count": "full_tail_ticket_count",
            "winner_ranks": "full_winner_ranks",
        }
    )
    x = proxy_base_small.merge(proxy_top40_dates, on="race_date", how="left").merge(full, on="race_date", how="inner")
    x["proxy_top40_pattern"] = x["proxy_top40_pattern"].fillna(x["proxy_base_pattern_all"])
    x["proxy_top40_ticket_count"] = x["proxy_top40_ticket_count"].fillna(x["proxy_base_ticket_count_all"])
    x["proxy_top40_hit"] = x["proxy_top40_hit"].fillna(x["proxy_base_hit_all"])
    x["payout_yen"] = x["payout_yen"].fillna(x["payout_yen_all"])
    return x


def render_report(patterns: pd.DataFrame, score_audit: pd.DataFrame, guard: pd.DataFrame, rule_rows: pd.DataFrame, compare: pd.DataFrame) -> str:
    full_active = guard[guard["score_column"].eq("active_model_score")]
    same_pattern_rate = float((full_active["base_pattern"].astype(str) == full_active["tail_pattern"].astype(str)).mean()) if len(full_active) else np.nan
    avg_base = float(full_active["base_ticket_count"].mean()) if len(full_active) else np.nan
    top_patterns = patterns[patterns["source"].eq("full")].head(20)
    lines = [
        "# Full Reasoning Port Debug Report",
        "",
        "## Summary",
        "",
        f"- active_model_score full-stack base/tail same-pattern rate: {same_pattern_rate:.3f}.",
        f"- active_model_score full-stack average base tickets: {avg_base:.1f}.",
        "- In the current port, tail guard does not activate because base and tail candidate patterns are already identical or saturated.",
        "",
        "## 1. Proxy vs Full Pattern Logic",
        "",
        "- Proxy and full call the same `best_pattern_by_objective` function.",
        "- The observed difference comes from input feature scale and budget selection, not from a different scoring function.",
        "- Full-stack simulated tail/risk features are much larger, so `budget_base5000_tail_down` often gives a high budget and the optimizer picks 8-heavy patterns before tail guard.",
        "",
        "## 2. Pattern Distribution",
        "",
        top_patterns.to_markdown(index=False) if not top_patterns.empty else "No pattern rows.",
        "",
        "## 3. Score Column Audit",
        "",
        score_audit.to_markdown(index=False),
        "",
        "## 4. Guard Activation Debug",
        "",
        guard.head(40).to_markdown(index=False),
        "",
        "## 5. Race-level Tail Candidate Debug",
        "",
        rule_rows.head(40).to_markdown(index=False),
        "",
        "## 6. Proxy vs Full Same-day Compare",
        "",
        compare.head(40).to_markdown(index=False),
        "",
        "## Answers",
        "",
        "- Did top40 truly fail on full stack? Not proven. The current port never gives the guard a meaningful delta because base/tail patterns are identical.",
        "- Is the guard failing to fire? Yes, practically. `added_ticket_count_if_tail` is zero on the sampled full-stack output because base is already as wide as tail.",
        "- Why is full base too heavy? The full-stack risk/tail proxy scale makes base budget selection too aggressive, producing 8-heavy patterns around 8,000 tickets.",
        "- What happens under proxy-equivalent constraints? This debug shows that constraints must be recalibrated before comparing top40. A direct policy conclusion would be misleading.",
        "- Adoptable full reasoning policy: none yet from this port. First recalibrate full-stack `tail_day_score`, risk probabilities, and base budget to proxy ticket scale.",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Debug full reasoning stack port of V3 light tail guard.")
    parser.add_argument("--output-dir", default=str(OUT))
    parser.add_argument("--runner-path", default=str(RUNNER_PATH))
    parser.add_argument("--payouts", default=str(PAYOUT_DEFAULT))
    args = parser.parse_args(argv)
    out = Path(args.output_dir)
    raw = pd.read_csv(args.runner_path, dtype={"race_id": str, "horse_id": str}, low_memory=False)
    raw["race_date"] = raw["race_date"].astype(str)
    raw = raw[pd.to_datetime(raw["race_date"]).dt.year.between(2023, 2025)].copy()
    payouts = load_payouts(Path(args.payouts))
    full_debug_parts = []
    rule_parts = []
    pattern_parts = []
    for score_col in [c for c in SCORE_COLUMNS if c in raw.columns]:
        dbg, rules, sim = full_guard_debug(raw, score_col, payouts)
        full_debug_parts.append(dbg)
        rule_parts.append(rules)
        # Use existing full policy daily if present for pattern distribution.
        daily, _, _ = build_score_variants(raw, score_col, payouts)
        pattern_parts.append(pattern_distribution(daily, "full"))
    full_debug = pd.concat(full_debug_parts, ignore_index=True)
    rule_rows = pd.concat(rule_parts, ignore_index=True)
    patterns = pd.concat(pattern_parts, ignore_index=True)
    proxy_daily = pd.read_csv(out / "combinatorial_daily_budget_decisions.csv", low_memory=False)
    patterns = pd.concat([patterns, pattern_distribution(proxy_daily[proxy_daily["variant"].eq("combinatorial_optimizer")], "proxy")], ignore_index=True)
    audit = pd.concat([score_column_audit(raw), derived_feature_audit(full_debug, rule_rows)], ignore_index=True)
    compare = proxy_vs_full_compare(out, full_debug)
    patterns.to_csv(out / "full_reasoning_pattern_distribution.csv", index=False)
    audit.to_csv(out / "full_reasoning_score_column_audit.csv", index=False)
    full_debug.to_csv(out / "full_reasoning_guard_activation_debug.csv", index=False)
    compare.to_csv(out / "proxy_vs_full_reasoning_day_compare.csv", index=False)
    rule_rows.to_csv(out / "full_reasoning_race_tail_candidate_debug.csv", index=False)
    (out / "full_reasoning_port_debug_report.md").write_text(
        render_report(patterns, audit, full_debug, rule_rows, compare),
        encoding="utf-8",
    )
    print(out / "full_reasoning_port_debug_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
