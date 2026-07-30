from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .full_reasoning_calibrated_policy_eval import OUT
from .full_reasoning_selective_adoption_validation import (
    high_payout_dependency,
    load_daily_from_diag,
    longest_losing_streak,
    roi_excluding_hit_payouts,
)
from .high_model_10y_budget_backtest import max_drawdown


SELECTOR_MODES = [
    "difficult_year_detector",
    "ensemble_selector",
    "highest_past_roi_top5share_penalty",
    "drawdown_adjusted_roi",
    "robust_profit_score",
]

FIXED_SELECTOR_TO_VARIANT = {
    "fixed_dnd_tail040": "selective_reasoning_adjustment_dnd_tail040",
    "fixed_dnd_tail060": "selective_reasoning_adjustment_dnd_tail060",
    "fixed_dnd_tail070": "selective_reasoning_adjustment_dnd_tail070",
    "bucketized_base": "bucketized__base",
}


def summarize_panel(panel: pd.DataFrame, selector: str, split_group: str, split_count: int | None = None) -> dict[str, object]:
    g = panel.sort_values("race_date").copy()
    stake = float(g["stake_yen"].sum())
    ret = float(g["return_yen"].sum())
    profit = g["return_yen"] - g["stake_yen"]
    dep = high_payout_dependency(g.assign(variant=selector)).iloc[0]
    return {
        "split_group": split_group,
        "selector": selector,
        "split_count": split_count if split_count is not None else np.nan,
        "days": int(g["race_date"].nunique()),
        "hit_days": int(g["hit_day"].sum()),
        "hit_rate": float(g["hit_day"].mean()) if len(g) else np.nan,
        "stake_yen": stake,
        "return_yen": ret,
        "net_profit_yen": ret - stake,
        "roi_percent": ret / stake * 100 if stake else np.nan,
        "roi_ex_top1_percent": roi_excluding_hit_payouts(g, 1),
        "roi_ex_top3_percent": roi_excluding_hit_payouts(g, 3),
        "roi_ex_top5_percent": roi_excluding_hit_payouts(g, 5),
        "top1_return_share": float(dep["top1_return_share"]),
        "top3_return_share": float(dep["top3_return_share"]),
        "top5_return_share": float(dep["top5_return_share"]),
        "max_drawdown_yen": float(max_drawdown(profit)),
        "longest_losing_streak": longest_losing_streak(g),
    }


def split_group_name(split: str) -> str:
    if split.startswith("expanding_"):
        return "expanding_yearly"
    if split.startswith("halfyear_"):
        return "half_year"
    if split.startswith("quarter_"):
        return "quarter"
    return "other"


def panel_for_v2_selector(daily: pd.DataFrame, v2: pd.DataFrame, selector_mode: str, split_group: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    vv = v2[v2["selector_mode"].eq(selector_mode)].copy()
    vv["split_group"] = vv["split"].map(split_group_name)
    vv = vv[vv["split_group"].eq(split_group)]
    rows = []
    history_rows = []
    for r in vv.itertuples(index=False):
        start = pd.Timestamp(r.test_start)
        end = pd.Timestamp(r.test_end)
        variant = str(r.selected_policy)
        g = daily[
            daily["variant"].eq(variant)
            & pd.to_datetime(daily["race_date"]).between(start, end)
        ].copy()
        g["selector"] = selector_mode
        g["split"] = r.split
        rows.append(g)
        history_rows.append(
            {
                "split_group": split_group,
                "split": r.split,
                "selector": selector_mode,
                "selected_policy": variant,
                "test_start": r.test_start,
                "test_end": r.test_end,
                "test_days": int(r.test_days),
                "hit_days": int(r.hit_days),
                "roi_percent": float(r.roi_percent),
                "roi_ex_top5_percent": float(r.roi_ex_top5_percent),
            }
        )
    panel = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    return panel, pd.DataFrame(history_rows)


def fixed_panel(daily: pd.DataFrame, selector: str, split_group: str, v2: pd.DataFrame) -> pd.DataFrame:
    variant = FIXED_SELECTOR_TO_VARIANT[selector]
    vv = v2.copy()
    vv["split_group"] = vv["split"].map(split_group_name)
    vv = vv[vv["split_group"].eq(split_group)]
    rows = []
    for r in vv.drop_duplicates("split").itertuples(index=False):
        start = pd.Timestamp(r.test_start)
        end = pd.Timestamp(r.test_end)
        g = daily[
            daily["variant"].eq(variant)
            & pd.to_datetime(daily["race_date"]).between(start, end)
        ].copy()
        g["selector"] = selector
        g["split"] = r.split
        rows.append(g)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def yearly_performance_from_panel(panel: pd.DataFrame, selector: str, split_group: str) -> list[dict[str, object]]:
    rows = []
    if panel.empty:
        return rows
    panel = panel.copy()
    panel["year"] = pd.to_datetime(panel["race_date"]).dt.year
    for year, g in panel.groupby("year", sort=True):
        rows.append(summarize_panel(g, selector, split_group) | {"year": int(year)})
    return rows


def render_report(output_dir: Path, summary: pd.DataFrame, history: pd.DataFrame, yearly: pd.DataFrame) -> None:
    cols = [
        "split_group",
        "selector",
        "days",
        "hit_days",
        "roi_percent",
        "roi_ex_top1_percent",
        "roi_ex_top3_percent",
        "roi_ex_top5_percent",
        "top1_return_share",
        "top3_return_share",
        "top5_return_share",
        "max_drawdown_yen",
        "longest_losing_streak",
    ]
    lines = [
        "# Full Reasoning Rolling Selector Final Report",
        "",
        "## Executive Summary",
        "",
    ]
    for group in ["expanding_yearly", "half_year", "quarter"]:
        g = summary[summary["split_group"].eq(group)].sort_values(["roi_percent", "roi_ex_top5_percent"], ascending=False)
        if not g.empty:
            r = g.iloc[0]
            lines.append(f"- {group}: best `{r['selector']}` ROI {r['roi_percent']:.2f}%, roi_ex_top5 {r['roi_ex_top5_percent']:.2f}%, hit_days {int(r['hit_days'])}.")
    lines.extend(
        [
            "",
            "## Selector Summary",
            "",
            summary[[c for c in cols if c in summary.columns]].sort_values(["split_group", "roi_percent"], ascending=[True, False]).to_markdown(index=False),
            "",
            "## Policy History",
            "",
            history.to_markdown(index=False) if not history.empty else "No policy history.",
            "",
            "## Yearly Performance",
            "",
            yearly[[c for c in ["split_group", "selector", "year", "days", "hit_days", "roi_percent", "roi_ex_top5_percent", "max_drawdown_yen", "longest_losing_streak"] if c in yearly.columns]].to_markdown(index=False),
            "",
            "## Final Recommendation",
            "",
            "- fixed dnd_tail040: 全期間では強い。高配当依存はあるが、top1除外でも耐える。",
            "- difficult_year_detector / ensemble_selector: 2025のようなbase低調年では040を選べる。単純な過去ROI系より実用的。",
            "- highest_past_roi / drawdown_adjusted / robust score: 過去成績に引っ張られて070へ寄りやすく、難年の040選択に失敗しやすい。",
            "- full reasoning版の最終候補: 固定運用なら `fixed_dnd_tail040`、適応運用なら `ensemble_selector` または `difficult_year_detector`。",
        ]
    )
    (output_dir / "full_reasoning_rolling_selector_final_report.md").write_text("\n".join(lines), encoding="utf-8")


def run(output_dir: Path) -> None:
    daily = load_daily_from_diag(output_dir)
    v2 = pd.read_csv(output_dir / "rolling_selector_v2_validation.csv", low_memory=False)
    summary_rows = []
    history_rows = []
    yearly_rows = []
    for split_group in ["expanding_yearly", "half_year", "quarter"]:
        for selector in SELECTOR_MODES:
            panel, hist = panel_for_v2_selector(daily, v2, selector, split_group)
            if panel.empty:
                continue
            summary_rows.append(summarize_panel(panel, selector, split_group, split_count=hist["split"].nunique()))
            history_rows.extend(hist.to_dict("records"))
            yearly_rows.extend(yearly_performance_from_panel(panel, selector, split_group))
        for selector in FIXED_SELECTOR_TO_VARIANT:
            panel = fixed_panel(daily, selector, split_group, v2)
            if panel.empty:
                continue
            split_count = panel["split"].nunique() if "split" in panel.columns else np.nan
            summary_rows.append(summarize_panel(panel, selector, split_group, split_count=split_count))
            yearly_rows.extend(yearly_performance_from_panel(panel, selector, split_group))
    summary = pd.DataFrame(summary_rows)
    history = pd.DataFrame(history_rows)
    yearly = pd.DataFrame(yearly_rows)
    summary.to_csv(output_dir / "rolling_selector_summary.csv", index=False)
    history.to_csv(output_dir / "rolling_selector_policy_history.csv", index=False)
    yearly.to_csv(output_dir / "rolling_selector_yearly_performance.csv", index=False)
    render_report(output_dir, summary, history, yearly)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Final rolling selector aggregation for full reasoning policies.")
    parser.add_argument("--output-dir", default=str(OUT))
    args = parser.parse_args(argv)
    run(Path(args.output_dir))
    print(Path(args.output_dir) / "full_reasoning_rolling_selector_final_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
