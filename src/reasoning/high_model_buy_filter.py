from __future__ import annotations

import argparse
from functools import reduce
from operator import mul
from pathlib import Path

import numpy as np
import pandas as pd

from .high_model_roi_analysis import PAYOUT_DEFAULT, TARGET_VARIANTS, boolish, load_payouts
from .pre_only_switch_policy import OUT


DETAIL_DEFAULT = OUT / "high_model_selective_expand_policy_detail.csv"
BUILDER_DEFAULT = OUT / "high_model_reasoning_candidate_builder_detail.csv"
POLICY_SUMMARY_DEFAULT = OUT / "high_model_selective_expand_policy_backtest.csv"

FOCUS_VARIANTS = [
    "high_model_top5",
    "high_model_top5_plus_do_not_drop_slim_v2",
    "high_model_reasoning_builder_top8_value_gate",
    "high_model_reasoning_builder_no_cap",
]


def product(values: list[int]) -> int:
    return int(reduce(mul, [int(v) for v in values], 1))


def yen(v: float) -> str:
    return "" if pd.isna(v) else f"{v:,.0f}"


def pct(v: float) -> str:
    return "" if pd.isna(v) else f"{v:.2%}"


def common_race_features(builder: pd.DataFrame) -> pd.DataFrame:
    b = builder[builder["variant"].eq("high_model_reasoning_builder_no_cap")].copy()
    if b.empty:
        b = builder.drop_duplicates(["race_date", "race_id"]).copy()
    cols = [
        "race_date",
        "race_id",
        "race_name",
        "surface",
        "distance_group",
        "class_group",
        "decision_type",
        "race_risk_score",
        "top5_top7_gap",
        "rank6_7_reasoning_keep_count",
        "favorite_fragility_score",
        "scenario_conflict_score",
    ]
    out = b[[c for c in cols if c in b.columns]].drop_duplicates(["race_date", "race_id"])
    for c in [
        "race_risk_score",
        "top5_top7_gap",
        "rank6_7_reasoning_keep_count",
        "favorite_fragility_score",
        "scenario_conflict_score",
    ]:
        out[c] = pd.to_numeric(out.get(c), errors="coerce")
    return out


def build_daily_dataset(detail: pd.DataFrame, builder: pd.DataFrame, payouts: pd.DataFrame, variants: list[str]) -> pd.DataFrame:
    d = detail[detail["variant"].isin(variants)].copy()
    for c in ["hit", "top5_hit", "top7_hit", "top8_hit"]:
        d[c] = boolish(d[c])
    d["count"] = pd.to_numeric(d["count"], errors="coerce").fillna(0).astype(int)
    d = d.merge(common_race_features(builder), on=["race_date", "race_id"], how="left")
    rows = []
    for (variant, race_date), g in d.groupby(["variant", "race_date"], sort=True):
        g = g.sort_values("race_id")
        if len(g) != 5:
            continue
        counts = g["count"].astype(int).tolist()
        ticket_count = product(counts)
        decision_types = g["decision_type"].fillna("unknown").astype(str)
        class_groups = g["class_group"].fillna("unknown").astype(str)
        distance_groups = g["distance_group"].fillna("unknown").astype(str)
        surfaces = g["surface"].fillna("unknown").astype(str)
        row = {
            "variant": variant,
            "race_date": str(race_date),
            "year": int(pd.to_datetime(race_date).year),
            "ticket_count": ticket_count,
            "stake_yen": ticket_count * 100.0,
            "hit_day": bool(g["hit"].all()),
            "top5_hit_day": bool(g["top5_hit"].all()),
            "selected_count_pattern": "|".join(map(str, counts)),
            "selected_count_min": int(min(counts)),
            "selected_count_max": int(max(counts)),
            "selected_count_mean": float(np.mean(counts)),
            "race_risk_mean": float(pd.to_numeric(g["race_risk_score"], errors="coerce").mean()),
            "race_risk_max": float(pd.to_numeric(g["race_risk_score"], errors="coerce").max()),
            "top5_top7_gap_mean": float(pd.to_numeric(g["top5_top7_gap"], errors="coerce").mean()),
            "top5_top7_gap_min": float(pd.to_numeric(g["top5_top7_gap"], errors="coerce").min()),
            "rank6_7_keep_sum": float(pd.to_numeric(g["rank6_7_reasoning_keep_count"], errors="coerce").sum()),
            "favorite_fragility_mean": float(pd.to_numeric(g["favorite_fragility_score"], errors="coerce").mean()),
            "favorite_fragility_max": float(pd.to_numeric(g["favorite_fragility_score"], errors="coerce").max()),
            "scenario_conflict_mean": float(pd.to_numeric(g["scenario_conflict_score"], errors="coerce").mean()),
            "scenario_conflict_max": float(pd.to_numeric(g["scenario_conflict_score"], errors="coerce").max()),
            "chaotic_wide_count": int(decision_types.eq("chaotic_wide").sum()),
            "upset_target_count": int(decision_types.eq("upset_target").sum()),
            "g2_g3_count": int(class_groups.eq("g2_g3").sum()),
            "other_or_unknown_count": int(class_groups.eq("other_or_unknown").sum()),
            "sprint_count": int(distance_groups.eq("sprint").sum()),
            "mile_count": int(distance_groups.eq("mile").sum()),
            "middle_count": int(distance_groups.eq("middle").sum()),
            "turf_count": int(surfaces.eq("芝").sum()),
            "dirt_count": int(surfaces.eq("ダート").sum()),
        }
        rows.append(row)
    out = pd.DataFrame(rows).merge(payouts, on="race_date", how="left")
    out["return_yen_all"] = np.where(out["hit_day"], out["win5_payout_yen"].fillna(0.0), 0.0)
    out["profit_yen_all"] = out["return_yen_all"] - out["stake_yen"]
    out["actual_roi"] = np.where(out["stake_yen"].gt(0), out["return_yen_all"] / out["stake_yen"], np.nan)
    return out.sort_values(["variant", "race_date"])


def add_rolling_expectations(daily: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for variant, g in daily.groupby("variant", sort=False):
        g = g.sort_values("race_date").reset_index(drop=True).copy()
        g["ticket_bucket"] = pd.qcut(g["ticket_count"].rank(method="first"), q=4, labels=False, duplicates="drop")
        g["risk_bucket"] = pd.qcut(g["race_risk_max"].rank(method="first"), q=3, labels=False, duplicates="drop")
        for idx, row in g.iterrows():
            past = g.iloc[:idx].copy()
            stake = float(row["stake_yen"])
            if len(past) == 0:
                expected_hit = np.nan
                expected_payout = np.nan
                expected_roi = np.nan
                similar_days = 0
                reason = "no_history"
            else:
                similar = past[
                    past["ticket_bucket"].eq(row["ticket_bucket"])
                    & past["risk_bucket"].eq(row["risk_bucket"])
                    & past["selected_count_max"].eq(row["selected_count_max"])
                ]
                if len(similar) < 8:
                    similar = past[
                        past["risk_bucket"].eq(row["risk_bucket"])
                        & past["selected_count_max"].eq(row["selected_count_max"])
                    ]
                if len(similar) < 8:
                    similar = past
                similar_days = int(len(similar))
                expected_hit = float(similar["hit_day"].mean()) if len(similar) else np.nan
                hit_payouts = pd.to_numeric(similar.loc[similar["hit_day"], "win5_payout_yen"], errors="coerce").dropna()
                if len(hit_payouts) >= 3:
                    expected_payout = float(hit_payouts.median())
                elif len(hit_payouts):
                    expected_payout = float(hit_payouts.mean())
                else:
                    expected_payout = float(pd.to_numeric(past.loc[past["hit_day"], "win5_payout_yen"], errors="coerce").dropna().median()) if past["hit_day"].any() else np.nan
                expected_roi = expected_hit * expected_payout / stake if pd.notna(expected_payout) and stake else np.nan
                similar_roi = np.where(
                    pd.to_numeric(similar["stake_yen"], errors="coerce").gt(0),
                    pd.to_numeric(similar["return_yen_all"], errors="coerce") / pd.to_numeric(similar["stake_yen"], errors="coerce"),
                    np.nan,
                )
                tail_prob_roi_gt1 = float(np.nanmean(similar_roi > 1.0)) if len(similar) else np.nan
                tail_prob_roi_gt3 = float(np.nanmean(similar_roi > 3.0)) if len(similar) else np.nan
                tail_prob_roi_gt10 = float(np.nanmean(similar_roi > 10.0)) if len(similar) else np.nan
                tail_payouts = pd.to_numeric(similar.loc[pd.Series(similar_roi, index=similar.index).gt(1.0), "win5_payout_yen"], errors="coerce").dropna()
                expected_tail_payout = float(tail_payouts.median()) if len(tail_payouts) else np.nan
                reason = ""
            if len(past) == 0:
                tail_prob_roi_gt1 = np.nan
                tail_prob_roi_gt3 = np.nan
                tail_prob_roi_gt10 = np.nan
                expected_tail_payout = np.nan
            current_buy_flag, current_no_bet_reason = decide_buy(row, expected_hit, expected_roi, similar_days, reason)
            tail_buy_flag, tail_reason, high_payout_potential = decide_tail_protected_buy(
                row,
                current_buy_flag,
                current_no_bet_reason,
                expected_roi,
                tail_prob_roi_gt1,
                tail_prob_roi_gt3,
                tail_prob_roi_gt10,
            )
            out = row.to_dict()
            out.update(
                {
                    "similar_past_days": similar_days,
                    "expected_hit_probability": expected_hit,
                    "expected_payout": expected_payout,
                    "expected_tail_payout": expected_tail_payout,
                    "expected_roi": expected_roi,
                    "tail_prob_roi_gt1": tail_prob_roi_gt1,
                    "tail_prob_roi_gt3": tail_prob_roi_gt3,
                    "tail_prob_roi_gt10": tail_prob_roi_gt10,
                    "high_payout_potential": high_payout_potential,
                    "current_buy_flag": bool(current_buy_flag),
                    "current_no_bet_reason": current_no_bet_reason,
                    "tail_protected_buy_flag": bool(tail_buy_flag),
                    "tail_protected_reason": tail_reason,
                    "buy_flag": bool(tail_buy_flag),
                    "no_bet_reason": tail_reason,
                    "return_yen_filtered": float(row["return_yen_all"]) if tail_buy_flag else 0.0,
                    "stake_yen_filtered": stake if tail_buy_flag else 0.0,
                    "profit_yen_filtered": (float(row["return_yen_all"]) - stake) if tail_buy_flag else 0.0,
                    "skipped_hit_day": bool((not tail_buy_flag) and row["hit_day"]),
                    "avoided_loss_day": bool((not tail_buy_flag) and (not row["hit_day"])),
                    "current_skipped_hit_day": bool((not current_buy_flag) and row["hit_day"]),
                    "current_avoided_loss_day": bool((not current_buy_flag) and (not row["hit_day"])),
                    "skipped_high_payout_hit_day": bool((not tail_buy_flag) and row["hit_day"] and float(row.get("actual_roi", 0) or 0) > 1.0),
                }
            )
            rows.append(out)
    return pd.DataFrame(rows)


def decide_buy(row: pd.Series, expected_hit: float, expected_roi: float, similar_days: int, reason: str) -> tuple[bool, str]:
    if reason == "no_history" or similar_days < 12 or pd.isna(expected_roi):
        return True, "buy: insufficient rolling history"
    if expected_roi >= 0.95:
        return True, "buy: expected_roi >= 0.95"
    if expected_roi >= 0.75 and expected_hit >= 0.35:
        return True, "buy: acceptable roi with high hit probability"
    if expected_roi >= 0.70 and float(row.get("race_risk_max", 0) or 0) >= 1.8 and int(row.get("selected_count_max", 5) or 5) >= 8:
        return True, "buy: high-risk/high-upside day"
    if expected_hit < 0.18:
        return False, "no_bet: low expected hit probability"
    if expected_roi < 0.55:
        return False, "no_bet: low expected ROI"
    if float(row.get("ticket_count", 0) or 0) >= 20000 and expected_roi < 0.75:
        return False, "no_bet: high ticket count with weak expected ROI"
    return True, "buy: neutral"


def decide_tail_protected_buy(
    row: pd.Series,
    current_buy_flag: bool,
    current_reason: str,
    expected_roi: float,
    tail_prob_roi_gt1: float,
    tail_prob_roi_gt3: float,
    tail_prob_roi_gt10: float,
) -> tuple[bool, str, float]:
    selected_max = int(row.get("selected_count_max", 5) or 5)
    chaotic = int(row.get("chaotic_wide_count", 0) or 0)
    upset = int(row.get("upset_target_count", 0) or 0)
    risk = float(row.get("race_risk_max", 0) or 0)
    conflict = float(row.get("scenario_conflict_max", 0) or 0)
    fragility = float(row.get("favorite_fragility_max", 0) or 0)
    tail1 = 0.0 if pd.isna(tail_prob_roi_gt1) else float(tail_prob_roi_gt1)
    tail3 = 0.0 if pd.isna(tail_prob_roi_gt3) else float(tail_prob_roi_gt3)
    tail10 = 0.0 if pd.isna(tail_prob_roi_gt10) else float(tail_prob_roi_gt10)
    roi = 0.0 if pd.isna(expected_roi) else float(expected_roi)
    high_payout_potential = (
        0.18 * max(0, selected_max - 5)
        + 0.16 * chaotic
        + 0.08 * upset
        + 0.22 * max(0.0, risk - 1.5)
        + 0.70 * max(0.0, conflict - 0.58)
        + 0.35 * max(0.0, fragility - 0.45)
        + 1.20 * tail1
        + 1.80 * tail3
        + 2.50 * tail10
    )
    if current_buy_flag:
        return True, current_reason, high_payout_potential
    if (
        selected_max >= 7
        and chaotic >= 3
        and risk >= 1.65
        and (conflict >= 0.65 or fragility >= 0.70)
        and high_payout_potential >= 1.05
    ):
        return True, "buy: tail_protected high chaos/high payout potential", high_payout_potential
    if selected_max >= 8 and risk >= 2.0 and chaotic >= 3 and high_payout_potential >= 1.00:
        return True, "buy: tail_protected top8/rank8 upside", high_payout_potential
    if tail3 >= 0.05 and selected_max >= 7 and high_payout_potential >= 0.90:
        return True, "buy: tail_protected similar days had ROI>3 hits", high_payout_potential
    if selected_max == 5 and chaotic >= 3 and risk >= 1.9 and conflict >= 0.65 and roi >= 0.20:
        return True, "buy: tail_protected low-budget chaos upside", high_payout_potential
    return False, current_reason, high_payout_potential


def summarize(filtered: pd.DataFrame, label_col: str = "buy_flag") -> pd.DataFrame:
    rows = []
    modes = [
        ("tail_protected_buy_filter", "tail_protected_buy_flag", "skipped_hit_day", "avoided_loss_day"),
        ("current_buy_filter", "current_buy_flag", "current_skipped_hit_day", "current_avoided_loss_day"),
    ]
    for variant, g in filtered.groupby("variant", sort=False):
        all_stake = float(g["stake_yen"].sum())
        all_return = float(g["return_yen_all"].sum())
        for mode, flag_col, skipped_col, avoided_col in modes:
            bought = g[g[flag_col].astype(bool)].copy()
            stake = float(bought["stake_yen"].sum())
            ret = float(bought["return_yen_all"].sum())
            rows.append(
                {
                    "variant": variant,
                    "mode": mode,
                    "full_win5_days": int(len(g)),
                    "buy_days": int(len(bought)),
                    "hit_days": int(bought["hit_day"].sum()),
                    "hit_day_rate_among_bought": float(bought["hit_day"].mean()) if len(bought) else np.nan,
                    "total_stake_yen": stake,
                    "total_return_yen": ret,
                    "roi": ret / stake if stake else np.nan,
                    "roi_percent": 100.0 * ret / stake if stake else np.nan,
                    "net_profit_yen": ret - stake,
                    "skipped_hit_days": int(g[skipped_col].sum()),
                    "skipped_high_payout_hit_days": int((~g[flag_col].astype(bool) & g["hit_day"].astype(bool) & g["actual_roi"].gt(1.0)).sum()),
                    "avoided_loss_days": int(g[avoided_col].sum()),
                    "all_days_stake_yen": all_stake,
                    "all_days_return_yen": all_return,
                    "all_days_roi_percent": 100.0 * all_return / all_stake if all_stake else np.nan,
                    "stake_reduction_rate": 1.0 - stake / all_stake if all_stake else np.nan,
                }
            )
        rows.append(
            {
                "variant": variant,
                "mode": "all_days",
                "full_win5_days": int(len(g)),
                "buy_days": int(len(g)),
                "hit_days": int(g["hit_day"].sum()),
                "hit_day_rate_among_bought": float(g["hit_day"].mean()),
                "total_stake_yen": all_stake,
                "total_return_yen": all_return,
                "roi": all_return / all_stake if all_stake else np.nan,
                "roi_percent": 100.0 * all_return / all_stake if all_stake else np.nan,
                "net_profit_yen": all_return - all_stake,
                "skipped_hit_days": 0,
                "skipped_high_payout_hit_days": 0,
                "avoided_loss_days": 0,
                "all_days_stake_yen": all_stake,
                "all_days_return_yen": all_return,
                "all_days_roi_percent": 100.0 * all_return / all_stake if all_stake else np.nan,
                "stake_reduction_rate": 0.0,
            }
        )
    return pd.DataFrame(rows).sort_values(["variant", "mode"])


def render_report(summary: pd.DataFrame, daily: pd.DataFrame) -> str:
    focus = summary[summary["variant"].isin(FOCUS_VARIANTS)].copy()
    skipped = daily[daily["skipped_hit_day"]].copy()
    avoided = daily[daily["avoided_loss_day"]].copy()
    cols = [
        "variant",
        "mode",
        "buy_days",
        "hit_days",
        "hit_day_rate_among_bought",
        "total_stake_yen",
        "total_return_yen",
        "roi_percent",
        "net_profit_yen",
        "skipped_hit_days",
        "skipped_high_payout_hit_days",
        "avoided_loss_days",
        "stake_reduction_rate",
    ]
    day_cols = [
        "variant",
        "race_date",
        "ticket_count",
        "hit_day",
        "buy_flag",
        "no_bet_reason",
        "expected_hit_probability",
        "expected_payout",
        "expected_tail_payout",
        "expected_roi",
        "tail_prob_roi_gt1",
        "tail_prob_roi_gt3",
        "high_payout_potential",
        "actual_roi",
    ]
    high_skipped = daily[daily["skipped_high_payout_hit_day"]].copy()
    return "\n".join(
        [
            "# High Model Buy Filter Analysis",
            "",
            "## Method",
            "",
            "- Buy/no_bet is decided by rolling historical similar-day performance only.",
            "- The current day's hit/payout is used only for evaluation, not for the buy decision.",
            "- Similar days are matched by ticket bucket, risk bucket, and selected-count max, with fallback to past variant history.",
            "",
            "## Comparison",
            "",
            focus[[c for c in cols if c in focus.columns]].to_markdown(index=False),
            "",
            "## Skipped Hit Days",
            "",
            skipped[[c for c in day_cols if c in skipped.columns]].head(80).to_markdown(index=False) if not skipped.empty else "No skipped hit days.",
            "",
            "## Skipped High Payout Hit Days",
            "",
            high_skipped[[c for c in day_cols if c in high_skipped.columns]].head(80).to_markdown(index=False) if not high_skipped.empty else "No skipped high-payout hit days.",
            "",
            "## Avoided Loss Days",
            "",
            avoided[[c for c in day_cols if c in avoided.columns]].head(80).to_markdown(index=False) if not avoided.empty else "No avoided loss days.",
            "",
            "## Final Notes",
            "",
            "- A useful filter should improve ROI while keeping skipped_hit_days small.",
            "- If a policy's profit depends on a few extreme payouts, a strict buy filter can easily skip the winning day; inspect skipped hit days before adoption.",
        ]
    ) + "\n"


def top_payout_sensitivity(filtered: pd.DataFrame) -> pd.DataFrame:
    rows = []
    modes = [
        ("all_days", None),
        ("current_buy_filter", "current_buy_flag"),
        ("tail_protected_buy_filter", "tail_protected_buy_flag"),
    ]
    for variant, g in filtered.groupby("variant", sort=False):
        for mode, flag_col in modes:
            work = g if flag_col is None else g[g[flag_col].astype(bool)]
            stake = float(work["stake_yen"].sum())
            payouts = pd.to_numeric(work.loc[work["hit_day"], "win5_payout_yen"], errors="coerce").dropna().sort_values(ascending=False)
            gross = float(payouts.sum())
            for drop_n in [0, 1, 3, 5]:
                adjusted = gross - float(payouts.head(drop_n).sum())
                rows.append(
                    {
                        "variant": variant,
                        "mode": mode,
                        "drop_top_n_hit_payouts": drop_n,
                        "hit_days": int(len(payouts)),
                        "stake_yen": stake,
                        "adjusted_return_yen": adjusted,
                        "adjusted_net_profit_yen": adjusted - stake,
                        "adjusted_roi_percent": 100.0 * adjusted / stake if stake else np.nan,
                    }
                )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Add rolling buy/no_bet filter to high_model WIN5 policies.")
    parser.add_argument("--detail", default=str(DETAIL_DEFAULT))
    parser.add_argument("--builder-detail", default=str(BUILDER_DEFAULT))
    parser.add_argument("--payouts", default=str(PAYOUT_DEFAULT))
    parser.add_argument("--output-dir", default=str(OUT))
    args = parser.parse_args(argv)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    detail = pd.read_csv(args.detail, dtype={"race_id": str}, low_memory=False)
    builder = pd.read_csv(args.builder_detail, dtype={"race_id": str}, low_memory=False)
    payouts = load_payouts(Path(args.payouts))
    variants = [v for v in TARGET_VARIANTS if v in set(detail["variant"].astype(str))]
    daily = build_daily_dataset(detail, builder, payouts, variants)
    filtered = add_rolling_expectations(daily)
    summary = summarize(filtered)
    sensitivity = top_payout_sensitivity(filtered)
    skipped_high = filtered[filtered["skipped_high_payout_hit_day"]].copy()

    filtered.to_csv(out_dir / "high_model_buy_filter_daily_results.csv", index=False)
    summary.to_csv(out_dir / "high_model_buy_filter_summary.csv", index=False)
    sensitivity.to_csv(out_dir / "high_model_buy_filter_top_payout_sensitivity.csv", index=False)
    skipped_high.to_csv(out_dir / "high_model_buy_filter_skipped_high_payout_hits.csv", index=False)
    (out_dir / "high_model_buy_filter_analysis.md").write_text(render_report(summary, filtered), encoding="utf-8")
    print(out_dir / "high_model_buy_filter_analysis.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
