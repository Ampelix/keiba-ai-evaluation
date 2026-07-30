from __future__ import annotations

import argparse
from functools import reduce
from operator import mul
from pathlib import Path

import numpy as np
import pandas as pd

from .pre_only_switch_policy import OUT


DETAIL_DEFAULT = OUT / "high_model_selective_expand_policy_detail.csv"
SUMMARY_DEFAULT = OUT / "high_model_selective_expand_policy_backtest.csv"
PAYOUT_DEFAULT = Path("outputs/backtest/win5_payouts_from_jvlink_wf.csv")

TARGET_VARIANTS = [
    "high_model_top5",
    "high_model_rerank_pairwise_conservative_top5",
    "high_model_top5_plus_do_not_drop_slim_v2",
    "high_model_top5_plus_do_not_drop_rank6_7_only",
    "high_model_expand_top7_only_if_rank6_7_has_reasoning",
    "high_model_top7",
    "high_model_reasoning_builder_top8_value_gate",
    "high_model_reasoning_builder_no_cap",
    "high_model_top8",
    "high_model_expand_top8_for_chaotic_only",
]


def product(values: list[int]) -> int:
    return int(reduce(mul, [int(v) for v in values], 1))


def boolish(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s
    return s.astype(str).str.lower().isin(["true", "1", "yes"])


def yen(v: float) -> str:
    if pd.isna(v):
        return ""
    return f"{v:,.0f}"


def pct(v: float) -> str:
    if pd.isna(v):
        return ""
    return f"{v:.2%}"


def load_payouts(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["race_date", "win5_payout_yen", "hit_votes", "sold_votes", "sold_amount_yen"])
    p = pd.read_csv(path, low_memory=False)
    date_col = "set_date" if "set_date" in p.columns else "race_date" if "race_date" in p.columns else None
    payout_col = "payout_yen" if "payout_yen" in p.columns else "win5_payout" if "win5_payout" in p.columns else None
    if date_col is None or payout_col is None:
        return pd.DataFrame(columns=["race_date", "win5_payout_yen", "hit_votes", "sold_votes", "sold_amount_yen"])
    out = pd.DataFrame(
        {
            "race_date": pd.to_datetime(p[date_col], errors="coerce").dt.strftime("%Y-%m-%d"),
            "win5_payout_yen": pd.to_numeric(p[payout_col], errors="coerce"),
            "hit_votes": pd.to_numeric(p.get("hit_votes"), errors="coerce"),
            "sold_votes": pd.to_numeric(p.get("sold_votes"), errors="coerce"),
            "sold_amount_yen": pd.to_numeric(p.get("sold_amount_yen"), errors="coerce"),
        }
    )
    return out.dropna(subset=["race_date"]).drop_duplicates("race_date")


def build_daily(detail: pd.DataFrame, payouts: pd.DataFrame, variants: list[str]) -> pd.DataFrame:
    d = detail[detail["variant"].isin(variants)].copy()
    for c in ["hit", "top5_hit", "top7_hit", "top8_hit"]:
        d[c] = boolish(d[c])
    d["count"] = pd.to_numeric(d["count"], errors="coerce").fillna(0).astype(int)
    rows = []
    for (variant, race_date), g in d.groupby(["variant", "race_date"], sort=True):
        counts = g.sort_values("race_id")["count"].astype(int).tolist()
        rows.append(
            {
                "variant": variant,
                "race_date": str(race_date),
                "year": int(pd.to_datetime(race_date).year),
                "full_win5_race_count": int(len(g)),
                "ticket_count": product(counts) if len(g) == 5 else np.nan,
                "hit_day": bool(g["hit"].all()) if len(g) == 5 else False,
                "top5_hit_day": bool(g["top5_hit"].all()) if len(g) == 5 else False,
                "top7_hit_day": bool(g["top7_hit"].all()) if len(g) == 5 else False,
                "race_counts": "|".join(map(str, counts)),
                "race_ids": "|".join(g.sort_values("race_id")["race_id"].astype(str).tolist()),
            }
        )
    day = pd.DataFrame(rows)
    day = day.merge(payouts, on="race_date", how="left")
    day["stake_yen"] = pd.to_numeric(day["ticket_count"], errors="coerce") * 100.0
    day["payout_yen"] = day["win5_payout_yen"]
    day["payout_missing"] = day["win5_payout_yen"].isna()
    day["return_yen"] = np.where(day["hit_day"] & day["win5_payout_yen"].notna(), day["win5_payout_yen"], 0.0)
    day["profit_yen"] = day["return_yen"] - day["stake_yen"]
    day["daily_roi"] = np.where(day["stake_yen"].gt(0), day["return_yen"] / day["stake_yen"], np.nan)
    return day.sort_values(["variant", "race_date"])


def summarize(daily: pd.DataFrame, base_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    base_cols = [
        "variant",
        "newly_missed_days_vs_high_model_top5",
        "critical_miss_count",
        "missed_days_vs_high_model_top7",
        "rescued_days_vs_high_model_top5",
        "race_hit_rate",
        "avg_race_count",
    ]
    meta = base_summary[[c for c in base_cols if c in base_summary.columns]].drop_duplicates("variant")
    for variant, g in daily.groupby("variant", sort=False):
        hits = g[g["hit_day"].astype(bool)].copy()
        total_ticket = float(g["ticket_count"].sum())
        total_stake = float(g["stake_yen"].sum())
        total_return = float(g["return_yen"].sum())
        hit_days = int(g["hit_day"].sum())
        payouts = pd.to_numeric(hits["win5_payout_yen"], errors="coerce").dropna()
        cost_per_hit = total_ticket / hit_days if hit_days else np.inf
        breakeven = total_stake / hit_days if hit_days else np.inf
        rows.append(
            {
                "variant": variant,
                "full_win5_days": int(len(g)),
                "hit_days": hit_days,
                "hit_day_rate": hit_days / len(g) if len(g) else np.nan,
                "total_ticket_count": total_ticket,
                "total_stake_yen": total_stake,
                "total_return_yen": total_return,
                "net_profit_yen": total_return - total_stake,
                "roi": total_return / total_stake if total_stake else np.nan,
                "roi_percent": 100.0 * total_return / total_stake if total_stake else np.nan,
                "net_roi_percent": 100.0 * (total_return - total_stake) / total_stake if total_stake else np.nan,
                "avg_ticket_count": float(g["ticket_count"].mean()),
                "cost_per_hit": cost_per_hit,
                "breakeven_payout_per_hit_yen": breakeven,
                "avg_payout_per_hit_yen": float(payouts.mean()) if len(payouts) else np.nan,
                "median_payout_per_hit_yen": float(payouts.median()) if len(payouts) else np.nan,
                "max_payout_hit_yen": float(payouts.max()) if len(payouts) else np.nan,
                "min_payout_hit_yen": float(payouts.min()) if len(payouts) else np.nan,
                "avg_payout_to_breakeven_ratio": float(payouts.mean() / breakeven) if len(payouts) and np.isfinite(breakeven) else np.nan,
                "missing_payout_days": int(g["payout_missing"].sum()),
                "missing_payout_hit_days": int((g["hit_day"] & g["payout_missing"]).sum()),
            }
        )
    out = pd.DataFrame(rows)
    out = out.merge(meta, on="variant", how="left")
    return out.sort_values(["roi", "hit_days"], ascending=[False, False])


def yearly_summary(daily: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (year, variant), g in daily.groupby(["year", "variant"], sort=True):
        stake = float(g["stake_yen"].sum())
        ret = float(g["return_yen"].sum())
        rows.append(
            {
                "year": int(year),
                "variant": variant,
                "full_win5_days": int(len(g)),
                "hit_days": int(g["hit_day"].sum()),
                "total_stake_yen": stake,
                "total_return_yen": ret,
                "net_profit_yen": ret - stake,
                "roi": ret / stake if stake else np.nan,
                "roi_percent": 100.0 * ret / stake if stake else np.nan,
            }
        )
    return pd.DataFrame(rows)


def payout_distribution(daily: pd.DataFrame) -> pd.DataFrame:
    rows = []
    qs = [0.25, 0.50, 0.75, 0.90, 0.95]
    for variant, g in daily.groupby("variant", sort=False):
        payouts = pd.to_numeric(g.loc[g["hit_day"], "win5_payout_yen"], errors="coerce").dropna().sort_values(ascending=False)
        total_return = float(payouts.sum())
        row = {"variant": variant, "hit_days_with_payout": int(len(payouts))}
        for q in qs:
            row[f"p{int(q*100)}_payout_yen"] = float(payouts.quantile(q)) if len(payouts) else np.nan
        for n in [1, 3, 5]:
            top_sum = float(payouts.head(n).sum())
            row[f"top{n}_payout_sum_yen"] = top_sum
            row[f"top{n}_share_of_return"] = top_sum / total_return if total_return else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def top_payout_sensitivity(daily: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for variant, g in daily.groupby("variant", sort=False):
        stake = float(g["stake_yen"].sum())
        payouts = pd.to_numeric(g.loc[g["hit_day"], "win5_payout_yen"], errors="coerce").dropna().sort_values(ascending=False)
        gross = float(payouts.sum())
        for drop_n in [0, 1, 3, 5]:
            adjusted_return = gross - float(payouts.head(drop_n).sum())
            rows.append(
                {
                    "variant": variant,
                    "drop_top_n_hit_payouts": drop_n,
                    "adjusted_return_yen": adjusted_return,
                    "adjusted_net_profit_yen": adjusted_return - stake,
                    "adjusted_roi": adjusted_return / stake if stake else np.nan,
                    "adjusted_roi_percent": 100.0 * adjusted_return / stake if stake else np.nan,
                }
            )
    return pd.DataFrame(rows)


def render_report(
    summary: pd.DataFrame,
    yearly: pd.DataFrame,
    dist: pd.DataFrame,
    sensitivity: pd.DataFrame,
    daily: pd.DataFrame,
    payout_path: Path,
) -> str:
    rankings = {
        "ROI順": summary.sort_values("roi", ascending=False),
        "的中率順": summary.sort_values("hit_day_rate", ascending=False),
        "純損益順": summary.sort_values("net_profit_yen", ascending=False),
        "cost_per_hit順": summary.sort_values("cost_per_hit", ascending=True),
        "平均点数順": summary.sort_values("avg_ticket_count", ascending=True),
    }
    missing = daily[daily["payout_missing"]][["race_date", "variant"]].drop_duplicates().sort_values(["race_date", "variant"])
    hit_missing = daily[daily["hit_day"] & daily["payout_missing"]][["race_date", "variant"]].drop_duplicates()
    cols = [
        "variant",
        "full_win5_days",
        "hit_days",
        "hit_day_rate",
        "avg_ticket_count",
        "total_stake_yen",
        "total_return_yen",
        "net_profit_yen",
        "roi_percent",
        "cost_per_hit",
        "breakeven_payout_per_hit_yen",
        "avg_payout_per_hit_yen",
        "avg_payout_to_breakeven_ratio",
        "newly_missed_days_vs_high_model_top5",
        "critical_miss_count",
    ]

    best_roi = summary.sort_values("roi", ascending=False).head(1)["variant"].iloc[0] if len(summary) else ""
    best_hit = summary.sort_values("hit_days", ascending=False).head(1)["variant"].iloc[0] if len(summary) else ""
    balance = summary.assign(balance_score=summary["roi"].rank(pct=True) + summary["hit_day_rate"].rank(pct=True)).sort_values("balance_score", ascending=False)
    best_balance = balance.head(1)["variant"].iloc[0] if len(balance) else ""
    low_budget = summary.sort_values(["avg_ticket_count", "roi"], ascending=[True, False]).head(1)["variant"].iloc[0] if len(summary) else ""

    lines = [
        "# High Model ROI Analysis",
        "",
        "## Payout Source",
        "",
        f"- source: `{payout_path}`",
        "- unit stake: 100 yen per WIN5 ticket",
        "- return model: one winning combination per hit day receives one WIN5 payout.",
        f"- missing payout dates: {missing['race_date'].nunique() if len(missing) else 0}",
        f"- hit days with missing payout: {len(hit_missing)}",
        "",
        "## Policy ROI Summary",
        "",
        summary[[c for c in cols if c in summary.columns]].to_markdown(index=False),
        "",
        "## Yearly ROI",
        "",
        yearly.to_markdown(index=False),
        "",
        "## Payout Distribution",
        "",
        dist.to_markdown(index=False),
        "",
        "## Top Payout Sensitivity",
        "",
        sensitivity.to_markdown(index=False),
    ]
    for title, frame in rankings.items():
        lines += ["", f"## {title}", "", frame[[c for c in cols if c in frame.columns]].to_markdown(index=False)]
    lines += [
        "",
        "## Final Judgment",
        "",
        f"- ROI最優先: `{best_roi}`",
        f"- 的中率最優先: `{best_hit}`",
        f"- 的中率とROIのバランス: `{best_balance}`",
        f"- 低予算: `{low_budget}`",
        "- 高配当狙い: ROI上位かつ平均点数が低いpolicyを優先。上位払戻除外後ROIも確認する。",
        "- 実運用候補: 的中率だけでなく、`roi_percent`, `net_profit_yen`, `newly_missed_days_vs_high_model_top5`, `critical_miss_count` を同時に見る。",
    ]
    if len(missing):
        lines += ["", "## Missing Payout Dates", "", missing.head(200).to_markdown(index=False)]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute ROI for high_model WIN5 policies.")
    parser.add_argument("--detail", default=str(DETAIL_DEFAULT))
    parser.add_argument("--policy-summary", default=str(SUMMARY_DEFAULT))
    parser.add_argument("--payouts", default=str(PAYOUT_DEFAULT))
    parser.add_argument("--output-dir", default=str(OUT))
    args = parser.parse_args(argv)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    detail = pd.read_csv(args.detail, dtype={"race_id": str}, low_memory=False)
    policy_summary = pd.read_csv(args.policy_summary)
    payouts = load_payouts(Path(args.payouts))

    available = [v for v in TARGET_VARIANTS if v in set(detail["variant"].astype(str))]
    missing_variants = [v for v in TARGET_VARIANTS if v not in set(detail["variant"].astype(str))]
    daily = build_daily(detail, payouts, available)
    summary = summarize(daily, policy_summary)
    summary["requested_variant_missing"] = False
    if missing_variants:
        missing_rows = pd.DataFrame({"variant": missing_variants, "requested_variant_missing": True})
        summary = pd.concat([summary, missing_rows], ignore_index=True, sort=False)
    yearly = yearly_summary(daily)
    dist = payout_distribution(daily)
    sensitivity = top_payout_sensitivity(daily)

    daily.to_csv(out_dir / "high_model_roi_daily_results.csv", index=False)
    summary.to_csv(out_dir / "high_model_roi_policy_summary.csv", index=False)
    yearly.to_csv(out_dir / "high_model_roi_yearly_summary.csv", index=False)
    dist.to_csv(out_dir / "high_model_roi_hit_payout_distribution.csv", index=False)
    sensitivity.to_csv(out_dir / "high_model_roi_top_payout_sensitivity.csv", index=False)
    (out_dir / "high_model_roi_analysis.md").write_text(
        render_report(summary[summary["requested_variant_missing"].ne(True)].copy(), yearly, dist, sensitivity, daily, Path(args.payouts)),
        encoding="utf-8",
    )
    print(out_dir / "high_model_roi_analysis.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
