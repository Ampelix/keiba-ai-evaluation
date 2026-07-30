from __future__ import annotations

import argparse
from functools import reduce
from operator import mul
from pathlib import Path

import numpy as np
import pandas as pd

from .pre_only_switch_policy import OUT
from .high_market_model_analysis import main as rebuild_high_model


RACE_DETAIL = OUT / "high_model_failure_mode_analysis.csv"
DND_DETAIL = OUT / "high_model_do_not_drop_analysis.csv"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Selective high-model top5 -> top7/top8 expansion analysis.")
    parser.add_argument("--output-dir", default=str(OUT))
    parser.add_argument("--rebuild-high-model", action="store_true")
    args = parser.parse_args(argv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.rebuild_high_model or not RACE_DETAIL.exists() or not DND_DETAIL.exists():
        rebuild_high_model(["--output-dir", str(out_dir)])

    race = pd.read_csv(RACE_DETAIL, dtype={"race_id": str, "winner_horse_id": str}, low_memory=False)
    dnd = pd.read_csv(DND_DETAIL, dtype={"race_id": str, "horse_id": str}, low_memory=False)
    race = prepare_race(race, dnd)
    critical = build_critical_expand_analysis(race)
    usage_audit = build_reasoning_usage_audit(race, dnd, critical)
    pairwise = build_pairwise_swap_dataset(race, dnd)
    builder_detail = build_reasoning_candidate_builder(race, dnd, pairwise)
    no_cap_rescue = build_no_cap_rescue_analysis(builder_detail)
    top8_value = build_top8_value_analysis(builder_detail)
    budget_efficiency = build_budget_efficiency_analysis(builder_detail)
    daily_decision = build_daily_decision_report(builder_detail)
    policy_detail, policy_summary = build_policy_backtest(race, dnd, pairwise, builder_detail)

    critical.to_csv(out_dir / "high_model_selective_expand_analysis.csv", index=False)
    usage_audit["csv"].to_csv(out_dir / "high_model_reasoning_usage_audit.csv", index=False)
    pairwise.to_csv(out_dir / "high_model_pairwise_rerank_analysis.csv", index=False)
    builder_detail.to_csv(out_dir / "high_model_reasoning_candidate_builder_detail.csv", index=False)
    no_cap_rescue.to_csv(out_dir / "high_model_reasoning_no_cap_rescue_analysis.csv", index=False)
    top8_value.to_csv(out_dir / "high_model_reasoning_top8_value_analysis.csv", index=False)
    budget_efficiency.to_csv(out_dir / "high_model_reasoning_budget_efficiency_analysis.csv", index=False)
    daily_decision.to_csv(out_dir / "high_model_reasoning_daily_decision_report.csv", index=False)
    policy_detail.to_csv(out_dir / "high_model_selective_expand_policy_detail.csv", index=False)
    policy_summary.to_csv(out_dir / "high_model_selective_expand_policy_backtest.csv", index=False)
    (out_dir / "high_model_selective_expand_analysis.md").write_text(render_analysis(critical, race), encoding="utf-8")
    (out_dir / "high_model_reasoning_usage_audit.md").write_text(usage_audit["markdown"], encoding="utf-8")
    (out_dir / "high_model_pairwise_rerank_analysis.md").write_text(render_pairwise(pairwise), encoding="utf-8")
    (out_dir / "high_model_reasoning_candidate_builder_report.md").write_text(
        render_candidate_builder(builder_detail, policy_summary, no_cap_rescue, top8_value, budget_efficiency, daily_decision),
        encoding="utf-8",
    )
    (out_dir / "high_model_selective_expand_policy_backtest.md").write_text(render_policy(policy_summary, critical), encoding="utf-8")
    (out_dir / "high_model_advanced_policy_comparison_v2.md").write_text(render_v2(policy_summary), encoding="utf-8")
    print(f"wrote {out_dir / 'high_model_selective_expand_policy_backtest.md'}")
    return 0


def prepare_race(race: pd.DataFrame, dnd: pd.DataFrame) -> pd.DataFrame:
    out = race.copy()
    bool_cols = ["top3_hit", "top5_hit", "top7_hit", "top8_hit", "top5_miss", "top5_to_top7_rescue_possible", "top5_to_top8_rescue_possible"]
    for c in bool_cols:
        if c in out.columns:
            out[c] = out[c].astype(bool)
    numeric_cols = [
        "winner_rank", "top1_top3_gap", "top3_top5_gap", "top5_top7_gap", "score_entropy",
        "top4_5_max_scenario_fit", "top4_5_max_win_path_count", "top6_8_max_scenario_fit",
        "top6_8_max_win_path_count", "top6_8_min_fragility", "scenario_conflict_score",
        "favorite_fragility_score",
    ]
    for c in numeric_cols:
        out[c] = pd.to_numeric(out.get(c), errors="coerce")
    agg = rank_tail_features(dnd)
    out = out.merge(agg, on="race_id", how="left")
    for c in ["rank6_7_reasoning_keep_count", "rank6_7_max_scenario_fit", "rank6_7_max_win_path_count", "rank6_7_min_fragility"]:
        out[c] = pd.to_numeric(out.get(c), errors="coerce").fillna(0)
    out["expand_score"] = compute_expand_score(out)
    return out


def rank_tail_features(dnd: pd.DataFrame) -> pd.DataFrame:
    d = dnd.copy()
    d["high_model_rank"] = pd.to_numeric(d["high_model_rank"], errors="coerce")
    for c in ["scenario_fit_score", "win_path_count", "fragility_score", "reasoning_score", "score_gap_from_top5"]:
        d[c] = pd.to_numeric(d.get(c), errors="coerce")
    final_decision = d["final_decision"].fillna("").astype(str) if "final_decision" in d.columns else pd.Series("", index=d.index)
    d["reasoning_keep"] = (
        d["high_model_rank"].between(6, 7)
        & (
            d["scenario_fit_score"].ge(0.58)
            | d["win_path_count"].ge(2)
            | final_decision.isin(["core", "backup"])
        )
    )
    tail67 = d[d["high_model_rank"].between(6, 7)].copy()
    if tail67.empty:
        return pd.DataFrame(columns=["race_id"])
    return tail67.groupby("race_id").agg(
        rank6_7_reasoning_keep_count=("reasoning_keep", "sum"),
        rank6_7_max_scenario_fit=("scenario_fit_score", "max"),
        rank6_7_max_win_path_count=("win_path_count", "max"),
        rank6_7_min_fragility=("fragility_score", "min"),
        rank6_7_max_reasoning_score=("reasoning_score", "max"),
    ).reset_index()


def compute_expand_score(df: pd.DataFrame) -> pd.Series:
    score = pd.Series(0.0, index=df.index)
    score += df["top5_top7_gap"].fillna(1).rsub(0.08).clip(lower=0) * 8.0
    score += df["rank6_7_max_scenario_fit"].fillna(0) * 0.8
    score += df["rank6_7_max_win_path_count"].fillna(0) * 0.18
    score += df["scenario_conflict_score"].fillna(0) * 0.45
    score += df["favorite_fragility_score"].fillna(0) * 0.25
    score += df["rank6_7_reasoning_keep_count"].fillna(0) * 0.25
    score -= df["rank6_7_min_fragility"].fillna(0.2) * 0.35
    return score


def build_critical_expand_analysis(race: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for date, g in race.groupby("race_date", sort=True):
        top5_hit_day = bool(g["top5_hit"].all())
        top7_hit_day = bool(g["top7_hit"].all())
        top8_hit_day = bool(g["top8_hit"].all())
        miss_top5 = g[~g["top5_hit"].astype(bool)]
        misses = int(len(miss_top5))
        minimal_top7_rescue = bool((not top5_hit_day) and top7_hit_day and 1 <= misses <= 2)
        minimal_top8_rescue = bool((not top5_hit_day) and top8_hit_day and 1 <= misses <= 2)
        for _, r in g.iterrows():
            is_miss = not bool(r["top5_hit"])
            expands_to_top7 = bool(is_miss and r["top7_hit"])
            expands_to_top8 = bool(is_miss and r["top8_hit"])
            rows.append(
                {
                    "race_date": date,
                    "year": int(r["year"]),
                    "race_id": r["race_id"],
                    "race_name": r["race_name"],
                    "winner_name": r["winner_name"],
                    "winner_rank": r["winner_rank"],
                    "top5_hit_day": top5_hit_day,
                    "top7_hit_day": top7_hit_day,
                    "top8_hit_day": top8_hit_day,
                    "top5_miss_count_on_day": misses,
                    "critical_expand_race_top7": bool(minimal_top7_rescue and expands_to_top7),
                    "critical_expand_race_top8": bool(minimal_top8_rescue and expands_to_top8),
                    "redundant_expand_race": bool((not is_miss) or (is_miss and not expands_to_top8)),
                    "needed_expansion": "top7" if expands_to_top7 else "top8" if expands_to_top8 else "unrescued",
                    "expand_score": r["expand_score"],
                    "top5_top7_gap": r["top5_top7_gap"],
                    "rank6_7_reasoning_keep_count": r["rank6_7_reasoning_keep_count"],
                    "rank6_7_max_scenario_fit": r["rank6_7_max_scenario_fit"],
                    "rank6_7_max_win_path_count": r["rank6_7_max_win_path_count"],
                    "rank6_7_min_fragility": r["rank6_7_min_fragility"],
                    "scenario_conflict_score": r["scenario_conflict_score"],
                    "favorite_fragility_score": r["favorite_fragility_score"],
                    "decision_type": r.get("decision_type", ""),
                    "surface": r["surface"],
                    "distance_group": r["distance_group"],
                    "class_group": r["class_group"],
                }
            )
    return pd.DataFrame(rows)


def build_reasoning_usage_audit(race: pd.DataFrame, dnd: pd.DataFrame, critical: pd.DataFrame) -> dict[str, object]:
    d = dnd.copy()
    for c in ["high_model_rank", "high_model_score", "scenario_fit_score", "win_path_count", "fragility_score", "reasoning_score", "score_gap_from_top3", "score_gap_from_top5"]:
        d[c] = pd.to_numeric(d.get(c), errors="coerce")
    d["promotion_score_probe"] = (
        d["scenario_fit_score"].fillna(0) * 0.45
        + d["win_path_count"].fillna(0) * 0.12
        + d["reasoning_score"].fillna(0) * 0.12
        - d["fragility_score"].fillna(0) * 0.35
        + d.get("final_decision", "").isin(["core", "backup"]).astype(float) * 0.18
    )
    crit_ids = set(critical[critical["critical_expand_race_top7"] | critical["critical_expand_race_top8"]]["race_id"].astype(str))
    winner_tail = d[d["is_winner"].astype(bool) & d["high_model_rank"].between(6, 8)].copy()
    winner_tail["critical_expand_race"] = winner_tail["race_id"].astype(str).isin(crit_ids)
    score_breakdown = winner_tail.groupby(["critical_expand_race", "high_model_rank"]).agg(
        winners=("horse_id", "count"),
        avg_high_model_score=("high_model_score", "mean"),
        avg_score_gap_from_top5=("score_gap_from_top5", "mean"),
        avg_reasoning_score=("reasoning_score", "mean"),
        avg_scenario_fit_score=("scenario_fit_score", "mean"),
        avg_win_path_count=("win_path_count", "mean"),
        avg_fragility_score=("fragility_score", "mean"),
        avg_promotion_score_probe=("promotion_score_probe", "mean"),
    ).reset_index()
    stage_rows = pd.DataFrame(
        [
            {
                "feature": "reasoning_score",
                "included_in_final_high_model_rank_score": False,
                "weight_in_final_score": 0.0,
                "used_stage": "do_not_drop/recovery/expand_score filters only",
            },
            {
                "feature": "scenario_fit_score",
                "included_in_final_high_model_rank_score": False,
                "weight_in_final_score": 0.0,
                "used_stage": "tail protection, rank6_7 keep count, expand_score",
            },
            {
                "feature": "win_path_count",
                "included_in_final_high_model_rank_score": False,
                "weight_in_final_score": 0.0,
                "used_stage": "tail protection, rank6_7 keep count, expand_score",
            },
            {
                "feature": "fragility_score",
                "included_in_final_high_model_rank_score": False,
                "weight_in_final_score": 0.0,
                "used_stage": "tail protection and expand_score penalty",
            },
            {
                "feature": "decision_type",
                "included_in_final_high_model_rank_score": False,
                "weight_in_final_score": 0.0,
                "used_stage": "top8 chaotic expansion gate only",
            },
        ]
    )
    markdown = "\n".join(
        [
            "# High Model Reasoning Usage Audit",
            "",
            "## Direct Answers",
            "",
            "- `reasoning_score`, `scenario_fit_score`, `win_path_count`, `fragility_score`, `decision_type` are **not added** to `active_model_score` or `high_model_score`.",
            "- The final high-model rank is created by sorting the selected score column only.",
            "- Reasoning features are used after ranking as filters/gates: do-not-drop, selective top7/top8 expansion, and v5-style protection.",
            "- Before this audit patch, there was no policy that pushed rank6/7 into top5 by replacing a weak rank4/5 horse.",
            "- This patch adds rerank comparison policies, but keeps them separate from the original high_model ranking.",
            "",
            "## Feature Usage Table",
            "",
            stage_rows.to_markdown(index=False),
            "",
            "## Rank6-8 Winner Score Breakdown",
            "",
            score_breakdown.to_markdown(index=False),
            "",
            "## Interpretation",
            "",
            "- If rank6/7 has high reasoning evidence, current production-like policies usually expand count to 7 rather than reorder top5.",
            "- A true rerank policy should compute a promotion score for rank6/7 and replace rank4/5 only when promotion evidence beats the dropped horse by a margin.",
        ]
    )
    return {"csv": pd.concat([stage_rows, score_breakdown], ignore_index=True, sort=False), "markdown": markdown}


def build_policy_backtest(race: pd.DataFrame, dnd: pd.DataFrame, pairwise: pd.DataFrame, builder_detail: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    rerank = build_rerank_policy_hits(dnd, race)
    pairwise_hits = build_pairwise_policy_hits(race, pairwise)
    rows = []
    for date, g in race.groupby("race_date", sort=True):
        g = g.sort_values("race_id").copy()
        if len(g) != 5:
            continue
        ranked = g.sort_values("expand_score", ascending=False)
        one = set(ranked.head(1)["race_id"].astype(str))
        two = set(ranked.head(2)["race_id"].astype(str))
        three = set(ranked.head(3)["race_id"].astype(str))
        top8_one = set(ranked.head(1)["race_id"].astype(str))
        top8_two = set(ranked.head(2)["race_id"].astype(str))
        hybrid_top8_one_top7_next2 = set(ranked.head(3)["race_id"].astype(str))
        hybrid_top8_race = set(ranked.head(1)["race_id"].astype(str))
        for _, r in g.iterrows():
            policies = {
                "high_model_top5": 5,
                "high_model_top7": 7,
                "high_model_top8": 8,
                "high_model_expand_one_race_to_top7": 7 if r["race_id"] in one else 5,
                "high_model_expand_two_races_to_top7": 7 if r["race_id"] in two else 5,
                "high_model_expand_three_races_to_top7": 7 if r["race_id"] in three else 5,
                "high_model_expand_one_race_to_top8": 8 if r["race_id"] in top8_one else 5,
                "high_model_expand_two_races_to_top8": 8 if r["race_id"] in top8_two else 5,
                "high_model_expand_top8_one_top7_next2": mixed_count(r, hybrid_top8_race, hybrid_top8_one_top7_next2),
                "high_model_expand_top7_only_if_rank6_7_has_reasoning": 7 if r["rank6_7_reasoning_keep_count"] >= 1 else 5,
                "high_model_expand_top7_if_score_gap_small": 7 if pd.to_numeric(r["top5_top7_gap"], errors="coerce") <= 0.04 else 5,
                "high_model_expand_top7_if_tail_reasoning_strong": 7 if (r["rank6_7_max_scenario_fit"] >= 0.70 or r["rank6_7_max_win_path_count"] >= 3) else 5,
                "high_model_expand_top8_for_chaotic_only": 8 if str(r.get("decision_type", "")) in {"chaotic_wide", "upset_target"} and r["scenario_conflict_score"] >= 0.58 else 5,
                "high_model_top5_plus_do_not_drop_rank6_7_only": 5 + min(2, int(r["rank6_7_reasoning_keep_count"])),
                "high_model_top5_plus_do_not_drop_slim_v2": slim_v2_count(r),
                "high_model_expand_score_threshold_top7": 7 if r["expand_score"] >= 0.95 else 5,
                "high_model_expand_score_threshold_top8": 8 if r["expand_score"] >= 1.35 else 5,
            }
            for variant, count in policies.items():
                hit = hit_at_count(r, count)
                rows.append(
                    {
                        "race_date": date,
                        "year": int(r["year"]),
                        "race_id": r["race_id"],
                        "variant": variant,
                        "count": int(count),
                        "hit": hit,
                        "top5_hit": bool(r["top5_hit"]),
                        "top7_hit": bool(r["top7_hit"]),
                        "top8_hit": bool(r["top8_hit"]),
                        "rescued_race_vs_top5": bool((not r["top5_hit"]) and hit),
                        "missed_race_vs_top7": bool(r["top7_hit"] and not hit),
                        "expand_score": r["expand_score"],
                    }
                )
            rr = rerank.get(str(r["race_id"]), {})
            for variant in ["high_model_rerank_reasoning_promote_top5", "high_model_rerank_gap_small_promote_top5"]:
                rows.append(
                    {
                        "race_date": date,
                        "year": int(r["year"]),
                        "race_id": r["race_id"],
                        "variant": variant,
                        "count": int(rr.get(f"{variant}_count", 5)),
                        "hit": bool(rr.get(f"{variant}_hit", r["top5_hit"])),
                        "top5_hit": bool(r["top5_hit"]),
                        "top7_hit": bool(r["top7_hit"]),
                        "top8_hit": bool(r["top8_hit"]),
                        "rescued_race_vs_top5": bool((not r["top5_hit"]) and rr.get(f"{variant}_hit", False)),
                        "missed_race_vs_top7": bool(r["top7_hit"] and not rr.get(f"{variant}_hit", False)),
                        "expand_score": r["expand_score"],
                    }
                )
            for variant in ["high_model_rerank_pairwise_top5", "high_model_rerank_pairwise_conservative_top5"]:
                ph = pairwise_hits.get(str(r["race_id"]), {})
                rows.append(
                    {
                        "race_date": date,
                        "year": int(r["year"]),
                        "race_id": r["race_id"],
                        "variant": variant,
                        "count": 5,
                        "hit": bool(ph.get(f"{variant}_hit", r["top5_hit"])),
                        "top5_hit": bool(r["top5_hit"]),
                        "top7_hit": bool(r["top7_hit"]),
                        "top8_hit": bool(r["top8_hit"]),
                        "rescued_race_vs_top5": bool((not r["top5_hit"]) and ph.get(f"{variant}_hit", False)),
                        "missed_race_vs_top7": bool(r["top7_hit"] and not ph.get(f"{variant}_hit", False)),
                        "expand_score": r["expand_score"],
                    }
                )
        if builder_detail is not None and not builder_detail.empty:
            for _, br in builder_detail[builder_detail["race_date"].astype(str).eq(str(date))].iterrows():
                rows.append(
                    {
                        "race_date": date,
                        "year": int(br["year"]),
                        "race_id": br["race_id"],
                        "variant": br["variant"],
                        "count": int(br["selected_count"]),
                        "hit": bool(br["hit"]),
                        "top5_hit": bool(br["top5_hit"]),
                        "top7_hit": bool(br["top7_hit"]),
                        "top8_hit": bool(br["top8_hit"]),
                        "rescued_race_vs_top5": bool((not br["top5_hit"]) and br["hit"]),
                        "missed_race_vs_top7": bool(br["top7_hit"] and not br["hit"]),
                        "expand_score": br["race_risk_score"],
                    }
                )
    detail = pd.DataFrame(rows)
    summary = summarize_policy(detail)
    return detail, summary


def build_reasoning_candidate_builder(race: pd.DataFrame, dnd: pd.DataFrame, pairwise: pd.DataFrame) -> pd.DataFrame:
    base = race.copy()
    race_reason = race_reasoning_features(dnd)
    base = base.merge(race_reason, on="race_id", how="left")
    for c in [
        "rank8_scenario_fit", "rank8_win_path_count", "rank8_fragility", "rank8_reasoning_score",
        "rank8_keep_signal", "rank8_score_gap_from_top5", "top5_tail_weak_count", "top5_tail_max_fragility",
    ]:
        base[c] = pd.to_numeric(base.get(c), errors="coerce").fillna(0)
    if not pairwise.empty and "selected_by_pairwise_conservative" in pairwise.columns:
        cons_mask = pairwise["selected_by_pairwise_conservative"].astype(bool)
        base["pairwise_swap_available"] = base["race_id"].astype(str).isin(pairwise[cons_mask]["race_id"].astype(str))
    else:
        base["pairwise_swap_available"] = False
    base["race_risk_score"] = compute_race_risk_score(base)
    base["top8_value_score"] = compute_top8_value_score(base)
    base["race_risk_level"] = base.apply(classify_race_risk, axis=1)

    pair_hits = build_pairwise_policy_hits(race, pairwise)
    pair_chosen = selected_pairwise_map(pairwise, conservative=True)
    variants = [
        ("high_model_reasoning_builder_no_cap", None, "legacy_risk", "risk"),
        ("high_model_reasoning_builder_cap8000", 8000, "legacy_risk", "risk"),
        ("high_model_reasoning_builder_cap12000", 12000, "legacy_risk", "risk"),
        ("high_model_reasoning_builder_cap16000", 16000, "legacy_risk", "risk"),
        ("high_model_reasoning_builder_top8_strict", None, "top8_strict", "risk"),
        ("high_model_reasoning_builder_top8_value_gate", None, "top8_value_gate", "risk"),
        ("high_model_reasoning_builder_top7_base_plus_rank8_value", None, "top7_plus_rank8_value", "risk"),
        ("high_model_reasoning_builder_cap16000_efficiency", 16000, "top8_value_gate", "efficiency"),
        ("high_model_reasoning_builder_cap18000_efficiency", 18000, "top8_value_gate", "efficiency"),
        ("high_model_reasoning_builder_budget_optimizer_v2", 18000, "top7_plus_rank8_value", "efficiency"),
    ]
    rows = []
    for date, g in base.groupby("race_date", sort=True):
        if len(g) != 5:
            continue
        g = g.sort_values("race_id").copy()
        for variant, cap, mode, allocator in variants:
            desired = {str(r["race_id"]): desired_builder_count(r, mode=mode) for _, r in g.iterrows()}
            if allocator == "efficiency":
                chosen_counts = apply_daily_efficiency_cap(g, desired, cap)
            else:
                chosen_counts = apply_daily_ticket_cap(g, desired, cap)
            for _, r in g.iterrows():
                rid = str(r["race_id"])
                count = int(chosen_counts[rid])
                action = builder_action(r, count, pair_chosen.get(rid))
                hit = builder_hit(r, count, pair_hits.get(rid, {}))
                rows.append(
                    {
                        "variant": variant,
                        "race_date": date,
                        "year": int(r["year"]),
                        "race_id": rid,
                        "race_name": r.get("race_name", ""),
                        "surface": r.get("surface", ""),
                        "distance_group": r.get("distance_group", ""),
                        "class_group": r.get("class_group", ""),
                        "decision_type": r.get("decision_type", ""),
                        "winner_name": r.get("winner_name", ""),
                        "winner_rank": r.get("winner_rank", np.nan),
                        "top5_hit": bool(r["top5_hit"]),
                        "top7_hit": bool(r["top7_hit"]),
                        "top8_hit": bool(r["top8_hit"]),
                        "selected_count": count,
                        "hit": hit,
                        "race_risk_score": r["race_risk_score"],
                        "race_risk_level": r["race_risk_level"],
                        "builder_action": action["action"],
                        "builder_reason": action["reason"],
                        "pairwise_swap_used": action["pairwise_swap_used"],
                        "swap_drop_horse_name": action["drop_horse_name"],
                        "swap_add_horse_name": action["add_horse_name"],
                        "top5_top7_gap": r.get("top5_top7_gap", np.nan),
                        "rank6_7_reasoning_keep_count": r.get("rank6_7_reasoning_keep_count", np.nan),
                        "rank6_7_max_scenario_fit": r.get("rank6_7_max_scenario_fit", np.nan),
                        "rank6_7_max_win_path_count": r.get("rank6_7_max_win_path_count", np.nan),
                        "rank6_7_min_fragility": r.get("rank6_7_min_fragility", np.nan),
                        "rank8_scenario_fit": r.get("rank8_scenario_fit", np.nan),
                        "rank8_win_path_count": r.get("rank8_win_path_count", np.nan),
                        "rank8_fragility": r.get("rank8_fragility", np.nan),
                        "rank8_reasoning_score": r.get("rank8_reasoning_score", np.nan),
                        "rank8_score_gap_from_top5": r.get("rank8_score_gap_from_top5", np.nan),
                        "top8_value_score": r.get("top8_value_score", np.nan),
                        "scenario_conflict_score": r.get("scenario_conflict_score", np.nan),
                        "favorite_fragility_score": r.get("favorite_fragility_score", np.nan),
                        "top5_tail_weak_count": r.get("top5_tail_weak_count", np.nan),
                    }
                )
    return pd.DataFrame(rows)


def race_reasoning_features(dnd: pd.DataFrame) -> pd.DataFrame:
    d = dnd.copy()
    d["high_model_rank"] = pd.to_numeric(d["high_model_rank"], errors="coerce")
    for c in ["scenario_fit_score", "win_path_count", "fragility_score", "reasoning_score"]:
        d[c] = pd.to_numeric(d.get(c), errors="coerce")
    final_decision = d["final_decision"].fillna("").astype(str) if "final_decision" in d.columns else pd.Series("", index=d.index)
    d["strong_reasoning"] = (
        d["scenario_fit_score"].ge(0.70)
        | d["win_path_count"].ge(4)
        | (final_decision.isin(["core", "backup"]) & d["fragility_score"].le(0.12))
    )
    d["weak_tail"] = (
        d["high_model_rank"].between(4, 5)
        & d["scenario_fit_score"].le(0.35)
        & d["win_path_count"].le(2)
        & d["fragility_score"].ge(0.14)
    )
    rank8 = d[d["high_model_rank"].eq(8)].groupby("race_id").agg(
        rank8_scenario_fit=("scenario_fit_score", "max"),
        rank8_win_path_count=("win_path_count", "max"),
        rank8_fragility=("fragility_score", "min"),
        rank8_reasoning_score=("reasoning_score", "max"),
        rank8_score_gap_from_top5=("score_gap_from_top5", "min"),
        rank8_keep_signal=("strong_reasoning", "sum"),
    ).reset_index()
    tail45 = d[d["high_model_rank"].between(4, 5)].groupby("race_id").agg(
        top5_tail_weak_count=("weak_tail", "sum"),
        top5_tail_max_fragility=("fragility_score", "max"),
        top5_tail_min_scenario_fit=("scenario_fit_score", "min"),
        top5_tail_min_win_path_count=("win_path_count", "min"),
    ).reset_index()
    if rank8.empty and tail45.empty:
        return pd.DataFrame(columns=["race_id"])
    frames = [x for x in [rank8, tail45] if not x.empty]
    return reduce(lambda left, right: left.merge(right, on="race_id", how="outer"), frames)


def compute_race_risk_score(df: pd.DataFrame) -> pd.Series:
    score = pd.Series(0.0, index=df.index)
    score += pd.to_numeric(df["top5_top7_gap"], errors="coerce").fillna(1).rsub(0.10).clip(lower=0) * 7.0
    score += pd.to_numeric(df["rank6_7_reasoning_keep_count"], errors="coerce").fillna(0) * 0.22
    score += pd.to_numeric(df["rank6_7_max_scenario_fit"], errors="coerce").fillna(0) * 0.55
    score += pd.to_numeric(df["rank6_7_max_win_path_count"], errors="coerce").fillna(0) * 0.13
    score += pd.to_numeric(df["scenario_conflict_score"], errors="coerce").fillna(0) * 0.38
    score += pd.to_numeric(df["favorite_fragility_score"], errors="coerce").fillna(0) * 0.20
    score += pd.to_numeric(df["rank8_keep_signal"], errors="coerce").fillna(0) * 0.18
    score += df.get("pairwise_swap_available", False).astype(float) * 0.25
    score -= pd.to_numeric(df["rank6_7_min_fragility"], errors="coerce").fillna(0.20) * 0.30
    return score


def compute_top8_value_score(df: pd.DataFrame) -> pd.Series:
    score = pd.Series(0.0, index=df.index)
    score += pd.to_numeric(df["rank8_scenario_fit"], errors="coerce").fillna(0) * 0.46
    score += pd.to_numeric(df["rank8_win_path_count"], errors="coerce").fillna(0) * 0.14
    score += pd.to_numeric(df["rank8_reasoning_score"], errors="coerce").fillna(0) * 0.10
    score += pd.to_numeric(df["scenario_conflict_score"], errors="coerce").fillna(0) * 0.28
    score += pd.to_numeric(df["favorite_fragility_score"], errors="coerce").fillna(0) * 0.16
    score += pd.to_numeric(df["top5_top7_gap"], errors="coerce").fillna(1).rsub(0.08).clip(lower=0) * 4.0
    score -= pd.to_numeric(df["rank8_fragility"], errors="coerce").fillna(0.20) * 0.45
    score -= pd.to_numeric(df["rank8_score_gap_from_top5"], errors="coerce").abs().fillna(0.25).clip(upper=0.25) * 0.40
    score += df["decision_type"].astype(str).isin(["chaotic_wide", "upset_target"]).astype(float) * 0.10
    return score


def classify_race_risk(r: pd.Series) -> str:
    decision_type = str(r.get("decision_type", ""))
    rank8_backed = (
        float(pd.to_numeric(r.get("rank8_scenario_fit", 0), errors="coerce") or 0) >= 0.70
        or float(pd.to_numeric(r.get("rank8_win_path_count", 0), errors="coerce") or 0) >= 4
    )
    if decision_type in {"chaotic_wide", "upset_target"} and float(r.get("scenario_conflict_score", 0) or 0) >= 0.58 and rank8_backed and float(r.get("race_risk_score", 0) or 0) >= 1.45:
        return "very_high"
    if float(r.get("race_risk_score", 0) or 0) >= 1.10 or float(r.get("rank6_7_max_scenario_fit", 0) or 0) >= 0.70 or float(r.get("rank6_7_max_win_path_count", 0) or 0) >= 4:
        return "high"
    if bool(r.get("pairwise_swap_available", False)) or float(r.get("race_risk_score", 0) or 0) >= 0.82:
        return "medium"
    return "low"


def strict_rank8_value(r: pd.Series, threshold: float = 0.95, max_fragility: float = 0.14) -> bool:
    if float(r.get("top8_value_score", 0) or 0) < threshold:
        return False
    if float(r.get("rank8_fragility", 1) or 1) > max_fragility:
        return False
    if float(r.get("rank8_scenario_fit", 0) or 0) < 0.70 and float(r.get("rank8_win_path_count", 0) or 0) < 4:
        return False
    if str(r.get("decision_type", "")) not in {"chaotic_wide", "upset_target"}:
        return False
    return True


def desired_builder_count(r: pd.Series, mode: str = "legacy_risk") -> int:
    level = str(r.get("race_risk_level", "low"))
    if mode == "top8_strict":
        if strict_rank8_value(r, threshold=1.10):
            return 8
        if level in {"high", "very_high"}:
            return 7
        return 5
    if mode == "top8_value_gate":
        if strict_rank8_value(r, threshold=0.95, max_fragility=0.08):
            return 8
        if level in {"high", "very_high"}:
            return 7
        return 5
    if mode == "top7_plus_rank8_value":
        if strict_rank8_value(r, threshold=1.18):
            return 8
        if level in {"high", "very_high"}:
            return 7
        return 5
    if level == "very_high":
        return 8
    if level == "high":
        return 7
    return 5


def apply_daily_ticket_cap(g: pd.DataFrame, desired: dict[str, int], cap: int | None) -> dict[str, int]:
    counts = {str(rid): 5 for rid in g["race_id"].astype(str)}
    if cap is None:
        return {rid: int(desired.get(rid, 5)) for rid in counts}
    upgrades = []
    for _, r in g.iterrows():
        rid = str(r["race_id"])
        want = int(desired.get(rid, 5))
        if want > 5:
            upgrades.append((float(r["race_risk_score"]), rid, want))
    for _, rid, want in sorted(upgrades, reverse=True):
        current = counts[rid]
        counts[rid] = want
        if product(list(counts.values())) > cap:
            counts[rid] = current
    return counts


def expected_rescue_score(r: pd.Series, from_count: int, to_count: int) -> float:
    if to_count <= from_count:
        return 0.0
    if from_count == 5 and to_count == 7:
        return (
            0.12
            + float(r.get("race_risk_score", 0) or 0) * 0.26
            + float(r.get("rank6_7_max_scenario_fit", 0) or 0) * 0.30
            + float(r.get("rank6_7_max_win_path_count", 0) or 0) * 0.08
            - float(r.get("rank6_7_min_fragility", 0.2) or 0.2) * 0.18
        )
    if from_count == 7 and to_count == 8:
        return (
            0.08
            + float(r.get("top8_value_score", 0) or 0) * 0.55
            + float(r.get("rank8_scenario_fit", 0) or 0) * 0.16
            + float(r.get("rank8_win_path_count", 0) or 0) * 0.04
            - float(r.get("rank8_fragility", 0.2) or 0.2) * 0.12
        )
    return float(r.get("race_risk_score", 0) or 0) * 0.1


def apply_daily_efficiency_cap(g: pd.DataFrame, desired: dict[str, int], cap: int | None) -> dict[str, int]:
    counts = {str(rid): 5 for rid in g["race_id"].astype(str)}
    if cap is None:
        return {rid: int(desired.get(rid, 5)) for rid in counts}
    meta = {str(r["race_id"]): r for _, r in g.iterrows()}
    while True:
        current_product = product(list(counts.values()))
        candidates = []
        for rid, current in counts.items():
            want = int(desired.get(rid, 5))
            if current >= want:
                continue
            nxt = 7 if current == 5 else 8
            if nxt > want:
                continue
            new_counts = dict(counts)
            new_counts[rid] = nxt
            new_product = product(list(new_counts.values()))
            added_cost = new_product - current_product
            if added_cost <= 0 or new_product > cap:
                continue
            gain = expected_rescue_score(meta[rid], current, nxt)
            candidates.append((gain / added_cost, gain, -added_cost, rid, nxt))
        if not candidates:
            return counts
        _, _, _, rid, nxt = sorted(candidates, reverse=True)[0]
        counts[rid] = nxt


def selected_pairwise_map(pairwise: pd.DataFrame, conservative: bool) -> dict[str, pd.Series]:
    if pairwise.empty:
        return {}
    col = "selected_by_pairwise_conservative" if conservative else "selected_by_pairwise"
    if col not in pairwise.columns:
        return {}
    out = {}
    for _, r in pairwise[pairwise[col].astype(bool)].iterrows():
        out[str(r["race_id"])] = r
    return out


def builder_action(r: pd.Series, count: int, pair: pd.Series | None) -> dict[str, object]:
    if count >= 8:
        action = "selective_expand_top8"
        reason = (
            f"very_high risk: decision_type={r.get('decision_type')}, scenario_conflict={r.get('scenario_conflict_score'):.2f}, "
            f"rank8_fit={r.get('rank8_scenario_fit'):.2f}, rank8_win_paths={r.get('rank8_win_path_count')}, "
            f"rank8_fragility={r.get('rank8_fragility'):.2f}, top8_value={r.get('top8_value_score'):.3f}"
        )
    elif count >= 7:
        action = "selective_expand_top7"
        reason = (
            f"high risk: top5_top7_gap={r.get('top5_top7_gap'):.3f}, "
            f"rank6_7_keep={r.get('rank6_7_reasoning_keep_count')}, "
            f"rank6_7_fit={r.get('rank6_7_max_scenario_fit'):.2f}, "
            f"rank6_7_win_paths={r.get('rank6_7_max_win_path_count')}"
        )
    elif pair is not None:
        action = "pairwise_swap_top5"
        reason = (
            f"medium risk pairwise swap: add={pair.get('add_horse_name')} strength={pair.get('add_pair_strength'):.3f}, "
            f"drop={pair.get('drop_horse_name')} weakness={pair.get('drop_pair_weakness'):.3f}, "
            f"score_gap={pair.get('high_model_score_gap'):.3f}"
        )
    else:
        action = "keep_top5"
        risk_note = "low risk" if str(r.get("race_risk_level", "low")) == "low" else f"kept top5 after cap/gate: risk_level={r.get('race_risk_level')}"
        reason = (
            f"{risk_note}: race_risk_score={r.get('race_risk_score'):.3f}, "
            f"rank6_7_keep={r.get('rank6_7_reasoning_keep_count')}, top5_top7_gap={r.get('top5_top7_gap'):.3f}"
        )
    return {
        "action": action,
        "reason": reason,
        "pairwise_swap_used": bool(action == "pairwise_swap_top5"),
        "drop_horse_name": "" if pair is None else pair.get("drop_horse_name", ""),
        "add_horse_name": "" if pair is None else pair.get("add_horse_name", ""),
    }


def builder_hit(r: pd.Series, count: int, pair_hit: dict[str, object]) -> bool:
    if count > 5:
        return hit_at_count(r, count)
    if pair_hit:
        return bool(pair_hit.get("high_model_rerank_pairwise_conservative_top5_hit", r["top5_hit"]))
    return bool(r["top5_hit"])


def build_no_cap_rescue_analysis(builder: pd.DataFrame) -> pd.DataFrame:
    if builder.empty:
        return pd.DataFrame()
    b = builder[builder["variant"].eq("high_model_reasoning_builder_no_cap")].copy()
    day = b.groupby("race_date").agg(
        no_cap_hit_day=("hit", "all"),
        top7_hit_day=("top7_hit", "all"),
    ).reset_index()
    b = b.merge(day, on="race_date", how="left")
    b["rescued_by_builder"] = b["no_cap_hit_day"].astype(bool) & ~b["top7_hit_day"].astype(bool)
    b["missed_by_top7"] = ~b["top7_hit"].astype(bool)
    b["rank8_rescue_race"] = b["rescued_by_builder"] & b["missed_by_top7"] & b["hit"].astype(bool) & b["selected_count"].ge(8)
    cols = [
        "race_date", "rescued_by_builder", "missed_by_top7", "rank8_rescue_race", "race_id", "race_name",
        "winner_name", "winner_rank", "selected_count", "builder_action", "race_risk_level", "race_risk_score",
        "decision_type", "class_group", "distance_group", "surface", "rank8_reasoning_score",
        "rank8_scenario_fit", "rank8_win_path_count", "rank8_fragility", "rank8_score_gap_from_top5",
        "top8_value_score", "builder_reason",
    ]
    return b[b["rescued_by_builder"] | b["rank8_rescue_race"]][[c for c in cols if c in b.columns]].sort_values(["race_date", "race_id"])


def build_top8_value_analysis(builder: pd.DataFrame) -> pd.DataFrame:
    if builder.empty:
        return pd.DataFrame()
    rows = []
    for variant, g in builder.groupby("variant", sort=False):
        top8 = g[g["selected_count"].ge(8)].copy()
        if top8.empty:
            continue
        rescued = top8[(~top8["top7_hit"].astype(bool)) & top8["hit"].astype(bool)]
        wasted = top8[~((~top8["top7_hit"].astype(bool)) & top8["hit"].astype(bool))]
        added = int((top8["selected_count"] - 7).clip(lower=0).sum())
        rows.append(
            {
                "variant": variant,
                "top8_expanded_races": int(len(top8)),
                "top8_rescued_races": int(len(rescued)),
                "top8_wasted_races": int(len(wasted)),
                "rank8_winner_count": int(top8["winner_rank"].eq(8).sum()),
                "added_head_count_vs_top7": added,
                "rescue_per_added_head": float(len(rescued) / added) if added else np.nan,
                "avg_top8_value_score": float(pd.to_numeric(top8["top8_value_score"], errors="coerce").mean()),
                "avg_rank8_scenario_fit": float(pd.to_numeric(top8["rank8_scenario_fit"], errors="coerce").mean()),
                "avg_rank8_win_path_count": float(pd.to_numeric(top8["rank8_win_path_count"], errors="coerce").mean()),
                "avg_rank8_fragility": float(pd.to_numeric(top8["rank8_fragility"], errors="coerce").mean()),
            }
        )
    return pd.DataFrame(rows).sort_values(["top8_rescued_races", "top8_expanded_races"], ascending=[False, True])


def build_budget_efficiency_analysis(builder: pd.DataFrame) -> pd.DataFrame:
    if builder.empty:
        return pd.DataFrame()
    rows = []
    for _, r in builder.iterrows():
        selected = int(r["selected_count"])
        if selected <= 5:
            added_count = 0
            gain = 0.0
            efficiency = 0.0
            adopted_reason = "kept top5 or pairwise-only"
        elif selected == 7:
            added_count = 2
            gain = (
                0.12
                + float(r.get("race_risk_score", 0) or 0) * 0.26
                + float(r.get("rank6_7_max_scenario_fit", 0) or 0) * 0.30
                + float(r.get("rank6_7_max_win_path_count", 0) or 0) * 0.08
                - float(r.get("rank6_7_min_fragility", 0.2) or 0.2) * 0.18
            )
            efficiency = gain / (7 / 5 - 1)
            adopted_reason = "top7 selected by risk/value budget"
        else:
            added_count = 3
            gain = (
                0.12
                + float(r.get("race_risk_score", 0) or 0) * 0.20
                + float(r.get("top8_value_score", 0) or 0) * 0.55
            )
            efficiency = gain / (8 / 5 - 1)
            adopted_reason = "top8 selected by rank8 value"
        rows.append(
            {
                "variant": r["variant"],
                "race_date": r["race_date"],
                "race_id": r["race_id"],
                "race_name": r.get("race_name", ""),
                "selected_count": selected,
                "builder_action": r.get("builder_action", ""),
                "added_count": added_count,
                "added_ticket_multiplier": selected / 5,
                "expected_rescue_score": gain,
                "efficiency_score": efficiency,
                "adopted": selected > 5,
                "adopted_reason": adopted_reason,
                "race_risk_score": r.get("race_risk_score", np.nan),
                "top8_value_score": r.get("top8_value_score", np.nan),
                "decision_type": r.get("decision_type", ""),
                "class_group": r.get("class_group", ""),
                "distance_group": r.get("distance_group", ""),
                "surface": r.get("surface", ""),
                "hit": r.get("hit", False),
                "top5_hit": r.get("top5_hit", False),
                "top7_hit": r.get("top7_hit", False),
                "top8_hit": r.get("top8_hit", False),
            }
        )
    return pd.DataFrame(rows)


def build_daily_decision_report(builder: pd.DataFrame) -> pd.DataFrame:
    if builder.empty:
        return pd.DataFrame()
    rows = []
    for (variant, date), g in builder.groupby(["variant", "race_date"], sort=True):
        counts = pd.to_numeric(g["selected_count"], errors="coerce").fillna(0).astype(int).tolist()
        rows.append(
            {
                "variant": variant,
                "race_date": date,
                "final_policy": variant,
                "total_ticket_count": product(counts),
                "hit_day": bool(g["hit"].astype(bool).all()),
                "race_counts": "|".join(map(str, counts)),
                "race_actions": " / ".join(f"{r.race_name}:{r.selected_count}:{r.builder_action}" for r in g.itertuples()),
                "reasoning_explanation": " / ".join(str(x) for x in g["builder_reason"].tolist()),
            }
        )
    return pd.DataFrame(rows)


def build_pairwise_swap_dataset(race: pd.DataFrame, dnd: pd.DataFrame) -> pd.DataFrame:
    d = dnd.copy()
    for c in [
        "high_model_rank", "high_model_score", "scenario_fit_score", "win_path_count", "fragility_score",
        "reasoning_score", "score_gap_from_top3", "score_gap_from_top5", "current_popularity", "current_win_odds",
    ]:
        d[c] = pd.to_numeric(d.get(c), errors="coerce")
    d["pair_strength"] = pair_strength(d)
    d["pair_weakness"] = pair_weakness(d)
    race_cols = [
        "race_id", "race_date", "race_name", "year", "winner_horse_id", "winner_name", "top5_hit", "top7_hit",
        "scenario_conflict_score", "favorite_fragility_score", "decision_type", "class_group", "distance_group", "surface",
    ]
    meta = race[[c for c in race_cols if c in race.columns]].drop_duplicates("race_id")
    rows = []
    for race_id, g in d.groupby("race_id"):
        top45 = g[g["high_model_rank"].between(4, 5)]
        tail67 = g[g["high_model_rank"].between(6, 7)]
        if top45.empty or tail67.empty:
            continue
        m = meta[meta["race_id"].eq(str(race_id))]
        mrow = m.iloc[0].to_dict() if not m.empty else {}
        for _, drop in top45.iterrows():
            for _, add in tail67.iterrows():
                winner = str(mrow.get("winner_horse_id", ""))
                swap_rescues = (not bool(mrow.get("top5_hit", False))) and winner == str(add["horse_id"])
                swap_breaks = bool(mrow.get("top5_hit", False)) and winner == str(drop["horse_id"])
                rows.append(
                    {
                        **mrow,
                        "drop_horse_id": str(drop["horse_id"]),
                        "drop_horse_name": drop.get("horse_name", ""),
                        "drop_rank": int(drop["high_model_rank"]),
                        "drop_high_model_score": drop["high_model_score"],
                        "drop_reasoning_score": drop["reasoning_score"],
                        "drop_scenario_fit": drop["scenario_fit_score"],
                        "drop_win_path_count": drop["win_path_count"],
                        "drop_fragility": drop["fragility_score"],
                        "drop_popularity": drop.get("current_popularity", np.nan),
                        "drop_odds": drop.get("current_win_odds", np.nan),
                        "drop_pair_weakness": drop["pair_weakness"],
                        "add_horse_id": str(add["horse_id"]),
                        "add_horse_name": add.get("horse_name", ""),
                        "add_rank": int(add["high_model_rank"]),
                        "add_high_model_score": add["high_model_score"],
                        "add_reasoning_score": add["reasoning_score"],
                        "add_scenario_fit": add["scenario_fit_score"],
                        "add_win_path_count": add["win_path_count"],
                        "add_fragility": add["fragility_score"],
                        "add_popularity": add.get("current_popularity", np.nan),
                        "add_odds": add.get("current_win_odds", np.nan),
                        "add_pair_strength": add["pair_strength"],
                        "high_model_score_gap": float(drop["high_model_score"] - add["high_model_score"]),
                        "popularity_gap": float(drop.get("current_popularity", np.nan) - add.get("current_popularity", np.nan)) if not pd.isna(drop.get("current_popularity", np.nan)) and not pd.isna(add.get("current_popularity", np.nan)) else np.nan,
                        "swap_rescues_winner": bool(swap_rescues),
                        "swap_breaks_existing_top5_winner": bool(swap_breaks),
                        "swap_success_label": "success" if swap_rescues else "failure_breaks_top5" if swap_breaks else "neutral",
                        "pairwise_swap_score": add["pair_strength"] - drop["pair_weakness"] - max(0.0, float(drop["high_model_score"] - add["high_model_score"])) * 0.35,
                    }
                )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["selected_by_pairwise"] = False
    out["selected_by_pairwise_conservative"] = False
    for race_id, pairs in out.groupby("race_id"):
        chosen = choose_pairwise_swap(pairs, conservative=False)
        if chosen is not None:
            mask = (
                out["race_id"].astype(str).eq(str(race_id))
                & out["drop_horse_id"].astype(str).eq(str(chosen["drop_horse_id"]))
                & out["add_horse_id"].astype(str).eq(str(chosen["add_horse_id"]))
            )
            out.loc[mask, "selected_by_pairwise"] = True
        chosen_cons = choose_pairwise_swap(pairs, conservative=True)
        if chosen_cons is not None:
            mask = (
                out["race_id"].astype(str).eq(str(race_id))
                & out["drop_horse_id"].astype(str).eq(str(chosen_cons["drop_horse_id"]))
                & out["add_horse_id"].astype(str).eq(str(chosen_cons["add_horse_id"]))
            )
            out.loc[mask, "selected_by_pairwise_conservative"] = True
    return out


def pair_strength(d: pd.DataFrame) -> pd.Series:
    final_decision = d["final_decision"].fillna("").astype(str) if "final_decision" in d.columns else pd.Series("", index=d.index)
    final_decision_bonus = final_decision.isin(["core", "backup"]).astype(float) * 0.20
    return (
        d["scenario_fit_score"].fillna(0) * 0.42
        + d["win_path_count"].fillna(0) * 0.14
        + d["reasoning_score"].fillna(0) * 0.10
        - d["fragility_score"].fillna(0.2) * 0.40
        + final_decision_bonus
    )


def pair_weakness(d: pd.DataFrame) -> pd.Series:
    final_decision = d["final_decision"].fillna("").astype(str) if "final_decision" in d.columns else pd.Series("", index=d.index)
    weak = (1.0 - d["scenario_fit_score"].fillna(0)).clip(lower=0) * 0.25
    weak += (2.0 - d["win_path_count"].fillna(0)).clip(lower=0) * 0.12
    weak += d["fragility_score"].fillna(0.0) * 0.45
    weak += (~final_decision.isin(["core", "backup"])).astype(float) * 0.12
    return weak


def build_pairwise_policy_hits(race: pd.DataFrame, pairwise: pd.DataFrame) -> dict[str, dict[str, object]]:
    out: dict[str, dict[str, object]] = {}
    race_meta = race.set_index("race_id")
    for race_id, pairs in pairwise.groupby("race_id"):
        result: dict[str, object] = {}
        for variant, conservative in [
            ("high_model_rerank_pairwise_top5", False),
            ("high_model_rerank_pairwise_conservative_top5", True),
        ]:
            chosen = choose_pairwise_swap(pairs, conservative=conservative)
            meta = race_meta.loc[str(race_id)] if str(race_id) in race_meta.index else pd.Series(dtype=object)
            if chosen is None:
                hit = bool(meta.get("top5_hit", False))
            else:
                winner = str(meta.get("winner_horse_id", ""))
                if bool(meta.get("top5_hit", False)) and winner == str(chosen["drop_horse_id"]):
                    hit = False
                elif (not bool(meta.get("top5_hit", False))) and winner == str(chosen["add_horse_id"]):
                    hit = True
                else:
                    hit = bool(meta.get("top5_hit", False))
            result[f"{variant}_hit"] = bool(hit)
            result[f"{variant}_count"] = 5
        out[str(race_id)] = result
    return out


def choose_pairwise_swap(pairs: pd.DataFrame, conservative: bool) -> pd.Series | None:
    p = pairs.copy()
    p["strong_add"] = (
        (p["add_pair_strength"] >= 0.78)
        & ((p["add_scenario_fit"] >= 0.58) | (p["add_win_path_count"] >= 3))
        & (p["add_fragility"] <= 0.16)
    )
    p["weak_drop"] = (
        (p["drop_pair_weakness"] >= 0.34)
        & (p["drop_scenario_fit"] <= 0.58)
        & (p["drop_win_path_count"] <= 2)
        & (p["drop_fragility"] >= 0.08)
    )
    p["gap_ok"] = pd.to_numeric(p["high_model_score_gap"], errors="coerce").fillna(1.0) <= (0.05 if conservative else 0.10)
    p["score_ok"] = pd.to_numeric(p["pairwise_swap_score"], errors="coerce").fillna(-99) >= (0.35 if conservative else 0.25)
    cand = p[p["strong_add"] & p["weak_drop"] & p["gap_ok"] & p["score_ok"]].copy()
    if cand.empty:
        return None
    return cand.sort_values(["pairwise_swap_score", "add_pair_strength", "drop_pair_weakness"], ascending=False).iloc[0]


def build_rerank_policy_hits(dnd: pd.DataFrame, race: pd.DataFrame) -> dict[str, dict[str, object]]:
    out: dict[str, dict[str, object]] = {}
    d = dnd.copy()
    race_meta = race.set_index("race_id")
    d["high_model_rank"] = pd.to_numeric(d["high_model_rank"], errors="coerce")
    for c in ["scenario_fit_score", "win_path_count", "fragility_score", "reasoning_score", "score_gap_from_top5"]:
        d[c] = pd.to_numeric(d.get(c), errors="coerce").fillna(0)
    final_decision = d["final_decision"].fillna("").astype(str) if "final_decision" in d.columns else pd.Series("", index=d.index)
    d["promotion_score"] = (
        d["scenario_fit_score"] * 0.45
        + d["win_path_count"] * 0.12
        + d["reasoning_score"] * 0.12
        - d["fragility_score"] * 0.35
        + final_decision.isin(["core", "backup"]).astype(float) * 0.18
    )
    for race_id, g in d.groupby("race_id"):
        # dnd contains ranks 4-8. Ranks 1-3 are always kept.
        top45 = g[g["high_model_rank"].between(4, 5)].sort_values(["promotion_score", "high_model_rank"], ascending=[True, False])
        tail67 = g[g["high_model_rank"].between(6, 7)].sort_values(["promotion_score", "high_model_rank"], ascending=[False, True])
        meta = race_meta.loc[str(race_id)] if str(race_id) in race_meta.index else pd.Series(dtype=object)
        result: dict[str, object] = {}
        for variant, require_gap in [
            ("high_model_rerank_reasoning_promote_top5", False),
            ("high_model_rerank_gap_small_promote_top5", True),
        ]:
            selected_tail = set(g[g["high_model_rank"].between(4, 5)]["horse_id"].astype(str))
            if not top45.empty and not tail67.empty:
                cand = tail67.iloc[0]
                drop = top45.iloc[0]
                gap_ok = abs(float(cand.get("score_gap_from_top5", 1.0))) <= 0.08
                promote_ok = (
                    float(cand["promotion_score"]) >= max(0.72, float(drop["promotion_score"]) + 0.10)
                    and (float(cand["scenario_fit_score"]) >= 0.58 or float(cand["win_path_count"]) >= 2)
                    and float(cand["fragility_score"]) <= 0.18
                    and ((not require_gap) or gap_ok)
                )
                if promote_ok:
                    selected_tail.discard(str(drop["horse_id"]))
                    selected_tail.add(str(cand["horse_id"]))
            winner_rows = g[g["is_winner"].astype(bool)]
            winner = str(winner_rows["horse_id"].iloc[0]) if not winner_rows.empty else ""
            if not winner:
                hit = bool(meta.get("top3_hit", False))
            else:
                wrank = int(pd.to_numeric(winner_rows["high_model_rank"].iloc[0], errors="coerce"))
                hit = wrank <= 3 or winner in selected_tail
            result[f"{variant}_hit"] = bool(hit)
            result[f"{variant}_count"] = 5
        out[str(race_id)] = result
    return out


def slim_v2_count(r: pd.Series) -> int:
    add = 0
    if r["rank6_7_max_scenario_fit"] >= 0.70 or r["rank6_7_max_win_path_count"] >= 3:
        add += 1
    if r["rank6_7_reasoning_keep_count"] >= 2 and r["rank6_7_min_fragility"] <= 0.10:
        add += 1
    return min(7, 5 + add)


def mixed_count(r: pd.Series, top8_races: set[str], expanded_races: set[str]) -> int:
    rid = str(r["race_id"])
    if rid in top8_races:
        return 8
    if rid in expanded_races:
        return 7
    return 5


def hit_at_count(r: pd.Series, count: int) -> bool:
    if count <= 3:
        return bool(r["top3_hit"])
    if count <= 5:
        return bool(r["top5_hit"])
    if count <= 7:
        return bool(r["top7_hit"])
    return bool(r["top8_hit"])


def summarize_policy(detail: pd.DataFrame) -> pd.DataFrame:
    top5_days = day_hits(detail, "high_model_top5")
    top7_days = day_hits(detail, "high_model_top7")
    rows = []
    for variant, gv in detail.groupby("variant", sort=False):
        day_rows = []
        for date, g in gv.groupby("race_date"):
            if len(g) != 5:
                continue
            counts = pd.to_numeric(g["count"], errors="coerce").fillna(0).astype(int).tolist()
            hit = bool(g["hit"].astype(bool).all())
            day_rows.append({"race_date": date, "hit": hit, "tickets": product(counts), "counts": counts})
        dd = pd.DataFrame(day_rows)
        hits = int(dd["hit"].sum()) if not dd.empty else 0
        tickets = pd.to_numeric(dd["tickets"], errors="coerce") if not dd.empty else pd.Series(dtype=float)
        rows.append(
            {
                "variant": variant,
                "full_win5_days": int(len(dd)),
                "hit_days": hits,
                "hit_day_rate": float(dd["hit"].mean()) if len(dd) else np.nan,
                "avg_ticket_count": float(tickets.mean()) if len(dd) else np.nan,
                "total_ticket_count": int(tickets.sum()) if len(dd) else 0,
                "cost_per_hit": float(tickets.sum() / hits) if hits else np.nan,
                "rescued_days_vs_high_model_top5": int(sum((not top5_days.get(d, False)) and h for d, h in zip(dd["race_date"], dd["hit"]))) if len(dd) else 0,
                "newly_missed_days_vs_high_model_top5": int(sum(top5_days.get(d, False) and not h for d, h in zip(dd["race_date"], dd["hit"]))) if len(dd) else 0,
                "missed_days_vs_high_model_top7": int(sum(top7_days.get(d, False) and not h for d, h in zip(dd["race_date"], dd["hit"]))) if len(dd) else 0,
                "avg_race_count": float(gv["count"].mean()) if len(gv) else np.nan,
                "race_hit_rate": float(gv["hit"].mean()) if len(gv) else np.nan,
                "critical_miss_count": int(sum(top5_days.get(d, False) and not h for d, h in zip(dd["race_date"], dd["hit"]))) if len(dd) else 0,
            }
        )
    return pd.DataFrame(rows).sort_values(["hit_days", "avg_ticket_count"], ascending=[False, True])


def day_hits(detail: pd.DataFrame, variant: str) -> dict[str, bool]:
    out = {}
    for date, g in detail[detail["variant"].eq(variant)].groupby("race_date"):
        out[str(date)] = bool(g["hit"].astype(bool).all())
    return out


def render_analysis(critical: pd.DataFrame, race: pd.DataFrame) -> str:
    crit7 = critical[critical["critical_expand_race_top7"].astype(bool)]
    crit8 = critical[critical["critical_expand_race_top8"].astype(bool)]
    summary = pd.DataFrame(
        [
            {
                "top5_miss_days_rescued_by_top7": int(critical.drop_duplicates("race_date")["top7_hit_day"].sum() - critical.drop_duplicates("race_date")["top5_hit_day"].sum()),
                "top5_miss_days_rescued_by_top8": int(critical.drop_duplicates("race_date")["top8_hit_day"].sum() - critical.drop_duplicates("race_date")["top5_hit_day"].sum()),
                "critical_top7_race_count": int(len(crit7)),
                "critical_top8_race_count": int(len(crit8)),
                "top5_miss_races": int((~race["top5_hit"].astype(bool)).sum()),
            }
        ]
    )
    return "\n".join(
        [
            "# High Model Selective Expand Analysis",
            "",
            "## Summary",
            "",
            summary.to_markdown(index=False),
            "",
            "## Critical Expand Race Features",
            "",
            critical[(critical["critical_expand_race_top7"] | critical["critical_expand_race_top8"])].describe(include="all").transpose().head(40).to_markdown(),
            "",
            "## Critical Top7 Races",
            "",
            crit7.sort_values(["race_date", "expand_score"], ascending=[True, False]).head(80).to_markdown(index=False),
        ]
    )


def render_pairwise(pairwise: pd.DataFrame) -> str:
    if pairwise.empty:
        return "# High Model Pairwise Rerank Analysis\n\nNo rank4/5 vs rank6/7 pairs were available.\n"

    p = pairwise.copy()
    bool_cols = ["swap_rescues_winner", "swap_breaks_existing_top5_winner", "top5_hit", "top7_hit"]
    for c in bool_cols:
        if c in p.columns:
            p[c] = p[c].astype(bool)
    numeric_cols = [
        "add_pair_strength", "drop_pair_weakness", "pairwise_swap_score", "high_model_score_gap",
        "popularity_gap", "add_scenario_fit", "drop_scenario_fit", "add_win_path_count",
        "drop_win_path_count", "add_fragility", "drop_fragility",
    ]
    for c in numeric_cols:
        if c in p.columns:
            p[c] = pd.to_numeric(p[c], errors="coerce")

    summary = p.groupby("swap_success_label").agg(
        pairs=("race_id", "count"),
        races=("race_id", "nunique"),
        avg_add_strength=("add_pair_strength", "mean"),
        avg_drop_weakness=("drop_pair_weakness", "mean"),
        avg_swap_score=("pairwise_swap_score", "mean"),
        avg_score_gap=("high_model_score_gap", "mean"),
        avg_popularity_gap=("popularity_gap", "mean"),
        avg_add_scenario_fit=("add_scenario_fit", "mean"),
        avg_drop_scenario_fit=("drop_scenario_fit", "mean"),
        avg_add_win_paths=("add_win_path_count", "mean"),
        avg_drop_win_paths=("drop_win_path_count", "mean"),
        avg_add_fragility=("add_fragility", "mean"),
        avg_drop_fragility=("drop_fragility", "mean"),
    ).reset_index()

    success = p[p["swap_rescues_winner"]].sort_values(["race_date", "pairwise_swap_score"], ascending=[True, False])
    failure = p[p["swap_breaks_existing_top5_winner"]].sort_values(["race_date", "pairwise_swap_score"], ascending=[True, False])
    selected_mask = p["selected_by_pairwise"].astype(bool) if "selected_by_pairwise" in p.columns else pd.Series(False, index=p.index)
    selected_cons_mask = p["selected_by_pairwise_conservative"].astype(bool) if "selected_by_pairwise_conservative" in p.columns else pd.Series(False, index=p.index)
    selected = p[selected_mask].sort_values(["race_date", "pairwise_swap_score"], ascending=[True, False])
    selected_cons = p[selected_cons_mask].sort_values(["race_date", "pairwise_swap_score"], ascending=[True, False])
    selected_summary = pd.DataFrame(
        [
            {
                "policy": "pairwise",
                "selected_swaps": int(len(selected)),
                "selected_rescue_pairs": int(selected["swap_rescues_winner"].sum()) if not selected.empty else 0,
                "selected_break_pairs": int(selected["swap_breaks_existing_top5_winner"].sum()) if not selected.empty else 0,
            },
            {
                "policy": "pairwise_conservative",
                "selected_swaps": int(len(selected_cons)),
                "selected_rescue_pairs": int(selected_cons["swap_rescues_winner"].sum()) if not selected_cons.empty else 0,
                "selected_break_pairs": int(selected_cons["swap_breaks_existing_top5_winner"].sum()) if not selected_cons.empty else 0,
            },
        ]
    )
    strongest_neutral = p[~p["swap_rescues_winner"] & ~p["swap_breaks_existing_top5_winner"]].sort_values(
        ["pairwise_swap_score", "add_pair_strength"], ascending=False
    )
    cols = [
        "race_date", "race_id", "race_name", "winner_name", "drop_horse_name", "drop_rank",
        "add_horse_name", "add_rank", "pairwise_swap_score", "high_model_score_gap",
        "add_pair_strength", "drop_pair_weakness", "add_scenario_fit", "drop_scenario_fit",
        "add_win_path_count", "drop_win_path_count", "add_fragility", "drop_fragility",
        "class_group", "distance_group", "decision_type",
    ]
    cols = [c for c in cols if c in p.columns]

    return "\n".join(
        [
            "# High Model Pairwise Rerank Analysis",
            "",
            "## Rule Intent",
            "",
            "- Keep top5 ticket count fixed.",
            "- Consider only rank4/5 vs rank6/7 swaps.",
            "- Require both a strong add horse and a weak drop horse.",
            "- Use reasoning features as a pairwise replacement gate, not as a direct addition to `active_model_score`.",
            "",
            "## Pair Outcome Summary",
            "",
            summary.to_markdown(index=False),
            "",
            "## Selected Swap Summary",
            "",
            selected_summary.to_markdown(index=False),
            "",
            "## Selected Pairwise Swaps",
            "",
            selected[cols + [c for c in ["swap_rescues_winner", "swap_breaks_existing_top5_winner"] if c in selected.columns]].head(40).to_markdown(index=False) if not selected.empty else "No selected pairwise swaps.",
            "",
            "## Selected Conservative Pairwise Swaps",
            "",
            selected_cons[cols + [c for c in ["swap_rescues_winner", "swap_breaks_existing_top5_winner"] if c in selected_cons.columns]].head(40).to_markdown(index=False) if not selected_cons.empty else "No selected conservative pairwise swaps.",
            "",
            "## Successful Swap Candidates",
            "",
            success[cols].head(40).to_markdown(index=False) if not success.empty else "No success candidates.",
            "",
            "## Failure Candidates",
            "",
            failure[cols].head(40).to_markdown(index=False) if not failure.empty else "No failure candidates.",
            "",
            "## Strong Neutral Candidates",
            "",
            strongest_neutral[cols].head(40).to_markdown(index=False) if not strongest_neutral.empty else "No neutral candidates.",
        ]
    )


def render_candidate_builder(
    builder: pd.DataFrame,
    summary: pd.DataFrame,
    no_cap_rescue: pd.DataFrame,
    top8_value: pd.DataFrame,
    budget_efficiency: pd.DataFrame,
    daily_decision: pd.DataFrame,
) -> str:
    if builder.empty:
        return "# High Model Reasoning Candidate Builder\n\nNo builder rows were generated.\n"
    focus = summary[summary["variant"].astype(str).str.contains("high_model_|reasoning_builder", regex=True)].copy()
    action_summary = builder.groupby(["variant", "builder_action"]).agg(
        races=("race_id", "count"),
        hit_rate=("hit", "mean"),
        avg_count=("selected_count", "mean"),
        avg_risk_score=("race_risk_score", "mean"),
    ).reset_index()
    risk_summary = builder.groupby(["variant", "race_risk_level"]).agg(
        races=("race_id", "count"),
        hit_rate=("hit", "mean"),
        avg_count=("selected_count", "mean"),
    ).reset_index()
    expand_rescues = builder[
        builder["builder_action"].astype(str).str.contains("expand")
        & (~builder["top5_hit"].astype(bool))
        & builder["hit"].astype(bool)
    ].sort_values(["variant", "race_date", "race_risk_score"], ascending=[True, True, False])
    swap_rescues = builder[
        builder["pairwise_swap_used"].astype(bool)
        & (~builder["top5_hit"].astype(bool))
        & builder["hit"].astype(bool)
    ].sort_values(["variant", "race_date"])
    misses = builder[
        builder["top5_hit"].astype(bool)
        & (~builder["hit"].astype(bool))
    ].sort_values(["variant", "race_date"])
    by_variant = summary.set_index("variant") if "variant" in summary.columns else pd.DataFrame()

    def policy_line(label: str, variant: str) -> str:
        if by_variant.empty or variant not in by_variant.index:
            return f"- {label}: `{variant}` was not generated."
        r = by_variant.loc[variant]
        return (
            f"- {label}: `{variant}` "
            f"hit_days={int(r.get('hit_days', 0))}, "
            f"avg_ticket_count={float(r.get('avg_ticket_count', 0)):.1f}, "
            f"newly_missed_vs_top5={int(r.get('newly_missed_days_vs_high_model_top5', 0))}, "
            f"critical_miss={int(r.get('critical_miss_count', 0))}"
        )
    cols = [
        "variant", "race_date", "race_id", "race_name", "winner_name", "winner_rank",
        "selected_count", "builder_action", "race_risk_score", "race_risk_level",
        "builder_reason", "swap_drop_horse_name", "swap_add_horse_name",
    ]
    cols = [c for c in cols if c in builder.columns]
    return "\n".join(
        [
            "# High Model Reasoning Candidate Builder",
            "",
            "## Design",
            "",
            "- `active_model_score` remains the base ranking score.",
            "- Reasoning is used in three gates: `race_risk_model`, `pairwise_swap_model`, and `selective_expand_model`.",
            "- The builder first ranks by high model to top8, then decides whether to keep top5, pairwise-swap inside top5, or expand to top7/top8.",
            "- Legacy cap variants allocate expansions by `race_risk_score`; efficiency variants allocate by estimated rescue value per added ticket cost.",
            "- `top8_value_gate` only allows rank8 when rank8 has strong reasoning evidence and low fragility.",
            "",
            "## Policy Comparison",
            "",
            focus.to_markdown(index=False),
            "",
            "## Action Summary",
            "",
            action_summary.to_markdown(index=False),
            "",
            "## Risk Level Summary",
            "",
            risk_summary.to_markdown(index=False),
            "",
            "## No-cap Rescue Analysis",
            "",
            no_cap_rescue.head(80).to_markdown(index=False) if not no_cap_rescue.empty else "No no-cap rescue rows.",
            "",
            "## Top8 Value Analysis",
            "",
            top8_value.to_markdown(index=False) if not top8_value.empty else "No top8 value rows.",
            "",
            "## Budget Efficiency Analysis",
            "",
            budget_efficiency.sort_values(["variant", "efficiency_score"], ascending=[True, False]).head(120).to_markdown(index=False) if not budget_efficiency.empty else "No budget efficiency rows.",
            "",
            "## Daily Decision Report",
            "",
            daily_decision.head(80).to_markdown(index=False) if not daily_decision.empty else "No daily decision rows.",
            "",
            "## Recommendation",
            "",
            policy_line("Low budget top5 fixed", "high_model_rerank_pairwise_conservative_top5"),
            policy_line("Cost-conscious standard", "high_model_top5_plus_do_not_drop_slim_v2"),
            policy_line("Standard / top7-beating", "high_model_reasoning_builder_top8_value_gate"),
            policy_line("Aggressive", "high_model_reasoning_builder_no_cap"),
            policy_line("Validation ceiling", "high_model_top8"),
            "",
            "- Current recommendation: use `high_model_reasoning_builder_top8_value_gate` when the objective is to beat top7 with materially lower cost than no-cap/top8.",
            "- Use `high_model_top5_plus_do_not_drop_slim_v2` when the budget ceiling is closer to 11k tickets/day.",
            "- The efficiency cap variants are diagnostic for now; they reduce tickets, but do not yet beat `slim_v2` or `top8_value_gate` on hit_days.",
            "",
            "## Pairwise Swap Rescue Examples",
            "",
            swap_rescues[cols].head(40).to_markdown(index=False) if not swap_rescues.empty else "No pairwise rescue examples.",
            "",
            "## Selective Expand Rescue Examples",
            "",
            expand_rescues[cols].head(60).to_markdown(index=False) if not expand_rescues.empty else "No selective expand rescue examples.",
            "",
            "## Newly Missed Top5 Hit Races",
            "",
            misses[cols].head(40).to_markdown(index=False) if not misses.empty else "No newly missed top5 hit races.",
        ]
    )


def render_policy(summary: pd.DataFrame, critical: pd.DataFrame) -> str:
    return "\n".join(
        [
            "# High Model Selective Expand Policy Backtest",
            "",
            "## Policy Comparison",
            "",
            summary.to_markdown(index=False),
            "",
            "## Interpretation",
            "",
            "- `high_model_top7` is the upper comparison target for hit_days but has high ticket cost.",
            "- Selective policies expand only races with small top5-top7 score gap or strong rank6-7 reasoning evidence.",
            "- Use `rescued_days_vs_high_model_top5` with `avg_ticket_count` to judge the trade-off.",
        ]
    )


def render_v2(summary: pd.DataFrame) -> str:
    best_hit = summary.sort_values(["hit_days", "avg_ticket_count"], ascending=[False, True]).head(8)
    best_cost = summary.dropna(subset=["cost_per_hit"]).sort_values(["cost_per_hit", "hit_days"], ascending=[True, False]).head(8)
    return "\n".join(
        [
            "# High Model Advanced Policy Comparison V2",
            "",
            "## All Policies",
            "",
            summary.to_markdown(index=False),
            "",
            "## Best By Hit Days",
            "",
            best_hit.to_markdown(index=False),
            "",
            "## Best By Cost Per Hit",
            "",
            best_cost.to_markdown(index=False),
        ]
    )


def product(values: list[int]) -> int:
    return int(reduce(mul, values, 1)) if values else 0


if __name__ == "__main__":
    raise SystemExit(main())
