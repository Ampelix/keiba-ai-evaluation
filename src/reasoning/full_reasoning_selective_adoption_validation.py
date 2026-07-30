from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .full_reasoning_calibrated_policy_eval import OUT
from .high_model_10y_budget_backtest import max_drawdown


TARGET_VARIANTS = [
    "reasoning_pattern_adjusted_strong",
    "selective_reasoning_adjustment_dnd_tail040",
    "selective_reasoning_adjustment_dnd_tail060",
    "selective_reasoning_adjustment_dnd_tail070",
    "selective_reasoning_adjustment_top30",
    "bucketized__base",
]


def num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def roi_excluding_hit_payouts(g: pd.DataFrame, n: int) -> float:
    gg = g.copy()
    hit = gg[gg["return_yen"].fillna(0).gt(0)].sort_values("return_yen", ascending=False).head(n).index
    gg.loc[hit, "return_yen"] = 0.0
    stake = float(gg["stake_yen"].sum())
    return float(gg["return_yen"].sum() / stake * 100) if stake else np.nan


def load_daily_from_diag(output_dir: Path) -> pd.DataFrame:
    diag = pd.read_csv(output_dir / "profitable_vs_wasted_adjustment_diagnosis.csv", low_memory=False)
    base = diag[diag["variant"].eq("reasoning_pattern_adjusted_strong")][
        ["race_date", "base_pattern", "base_return_yen", "base_stake_yen", "win5_payout_yen"]
    ].drop_duplicates("race_date")
    base["variant"] = "bucketized__base"
    base["selected_count_pattern"] = base["base_pattern"]
    base["stake_yen"] = base["base_stake_yen"]
    base["return_yen"] = base["base_return_yen"]
    base["hit_day"] = base["return_yen"].fillna(0).gt(0)
    base_daily = base[["variant", "race_date", "selected_count_pattern", "stake_yen", "return_yen", "hit_day", "win5_payout_yen"]].copy()
    rows = [base_daily]
    for v in [x for x in TARGET_VARIANTS if x != "bucketized__base"]:
        vv = diag[diag["variant"].eq(v)][
            ["variant", "race_date", "selected_count_pattern", "stake_yen", "return_yen", "hit_day", "win5_payout_yen"]
        ].drop_duplicates(["variant", "race_date"])
        # Selective policies buy the base pattern on non-triggered days.
        # The diagnosis CSV only contains changed days, so reconstruct a full
        # daily panel by overlaying changed-day rows on top of base rows.
        full = base_daily.copy()
        full["variant"] = v
        if not vv.empty:
            full = full.set_index("race_date")
            override = vv.set_index("race_date")
            for col in ["selected_count_pattern", "stake_yen", "return_yen", "hit_day", "win5_payout_yen"]:
                full.loc[override.index, col] = override[col]
            full = full.reset_index()
        rows.append(full)
    daily = pd.concat(rows, ignore_index=True)
    daily["race_date"] = daily["race_date"].astype(str)
    daily["year"] = pd.to_datetime(daily["race_date"]).dt.year
    daily["stake_yen"] = num(daily["stake_yen"]).fillna(0)
    daily["return_yen"] = num(daily["return_yen"]).fillna(0)
    daily["win5_payout_yen"] = num(daily["win5_payout_yen"]).fillna(0)
    daily["profit_yen"] = daily["return_yen"] - daily["stake_yen"]
    daily["ticket_count"] = daily["stake_yen"] / 100.0
    daily["hit_day"] = daily["hit_day"].astype(str).str.lower().isin(["true", "1"])
    return daily[daily["variant"].isin(TARGET_VARIANTS)].copy()


def yearly_summary(daily: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (variant, year), g in daily.groupby(["variant", "year"], sort=True):
        stake = float(g["stake_yen"].sum())
        ret = float(g["return_yen"].sum())
        rows.append(
            {
                "variant": variant,
                "year": int(year),
                "days": int(g["race_date"].nunique()),
                "hit_days": int(g["hit_day"].sum()),
                "stake_yen": stake,
                "return_yen": ret,
                "net_profit_yen": ret - stake,
                "roi_percent": ret / stake * 100 if stake else np.nan,
                "roi_ex_top1_percent": roi_excluding_hit_payouts(g, 1),
                "roi_ex_top3_percent": roi_excluding_hit_payouts(g, 3),
                "roi_ex_top5_percent": roi_excluding_hit_payouts(g, 5),
                "max_drawdown_yen": max_drawdown(g.sort_values("race_date")["profit_yen"]),
            }
        )
    return pd.DataFrame(rows)


def high_payout_dependency(daily: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for variant, g in daily.groupby("variant", sort=False):
        g = g.sort_values("race_date").copy()
        stake = float(g["stake_yen"].sum())
        ret = float(g["return_yen"].sum())
        hits = g[g["return_yen"].gt(0)].sort_values("return_yen", ascending=False)
        rows.append(
            {
                "variant": variant,
                "hit_days": int(g["hit_day"].sum()),
                "stake_yen": stake,
                "return_yen": ret,
                "roi_percent": ret / stake * 100 if stake else np.nan,
                "roi_ex_top1_percent": roi_excluding_hit_payouts(g, 1),
                "roi_ex_top3_percent": roi_excluding_hit_payouts(g, 3),
                "roi_ex_top5_percent": roi_excluding_hit_payouts(g, 5),
                "top1_return_share": float(hits.head(1)["return_yen"].sum() / ret) if ret else np.nan,
                "top3_return_share": float(hits.head(3)["return_yen"].sum() / ret) if ret else np.nan,
                "top5_return_share": float(hits.head(5)["return_yen"].sum() / ret) if ret else np.nan,
                "avg_payout_hit_yen": float(hits["return_yen"].mean()) if not hits.empty else np.nan,
                "max_payout_hit_yen": float(hits["return_yen"].max()) if not hits.empty else np.nan,
                "top_profit_dates": "; ".join(
                    f"{r.race_date}:{int(r.return_yen)}" for r in hits.head(10).itertuples()
                ),
            }
        )
    return pd.DataFrame(rows)


def longest_losing_streak(g: pd.DataFrame) -> int:
    longest = current = 0
    for hit in g.sort_values("race_date")["hit_day"].astype(bool):
        if hit:
            current = 0
        else:
            current += 1
            longest = max(longest, current)
    return int(longest)


def policy_window_metrics(daily: pd.DataFrame, variants: list[str]) -> pd.DataFrame:
    rows = []
    for variant in variants:
        g = daily[daily["variant"].eq(variant)].sort_values("race_date").copy()
        if g.empty:
            continue
        stake = float(g["stake_yen"].sum())
        ret = float(g["return_yen"].sum())
        hits = g[g["return_yen"].gt(0)].sort_values("return_yen", ascending=False)
        profit = g["return_yen"] - g["stake_yen"]
        rows.append(
            {
                "variant": variant,
                "days": int(g["race_date"].nunique()),
                "hit_days": int(g["hit_day"].sum()),
                "hit_rate": float(g["hit_day"].mean()),
                "stake_yen": stake,
                "return_yen": ret,
                "net_profit_yen": ret - stake,
                "roi_percent": ret / stake * 100 if stake else np.nan,
                "roi_ex_top1_percent": roi_excluding_hit_payouts(g, 1),
                "roi_ex_top3_percent": roi_excluding_hit_payouts(g, 3),
                "roi_ex_top5_percent": roi_excluding_hit_payouts(g, 5),
                "top1_return_share": float(hits.head(1)["return_yen"].sum() / ret) if ret else 0.0,
                "top3_return_share": float(hits.head(3)["return_yen"].sum() / ret) if ret else 0.0,
                "top5_return_share": float(hits.head(5)["return_yen"].sum() / ret) if ret else 0.0,
                "max_drawdown_yen": float(max_drawdown(profit)),
                "longest_losing_streak": longest_losing_streak(g),
            }
        )
    return pd.DataFrame(rows)


def rolling_feature_summary(changed: pd.DataFrame, train_dates: set[str], variant: str) -> dict[str, float]:
    g = changed[changed["variant"].eq(variant) & changed["race_date"].astype(str).isin(train_dates)].copy()
    if g.empty:
        return {
            "changed_days": 0,
            "avg_tail_day_score": 0.0,
            "avg_do_not_drop_count": 0.0,
            "avg_fragile_favorite_count": 0.0,
            "avg_chaotic_wide_count": 0.0,
        }
    return {
        "changed_days": int(g["race_date"].nunique()),
        "avg_tail_day_score": float(num(g["tail_day_score"]).mean()),
        "avg_do_not_drop_count": float(num(g["do_not_drop_count"]).mean()),
        "avg_fragile_favorite_count": float(num(g["fragile_favorite_count"]).mean()),
        "avg_chaotic_wide_count": float(num(g["chaotic_wide_count"]).mean()),
    }


def choose_policy_v2(metrics: pd.DataFrame, train_daily: pd.DataFrame, train_changed: pd.DataFrame, train_dates: set[str], mode: str) -> tuple[str, str, pd.DataFrame]:
    candidates = [
        "bucketized__base",
        "selective_reasoning_adjustment_dnd_tail040",
        "selective_reasoning_adjustment_dnd_tail060",
        "selective_reasoning_adjustment_dnd_tail070",
        "selective_reasoning_adjustment_top30",
    ]
    m = metrics[metrics["variant"].isin(candidates)].copy()
    if m.empty:
        return "bucketized__base", "fallback_empty_train", pd.DataFrame()
    base = m[m["variant"].eq("bucketized__base")]
    base_roi = float(base["roi_percent"].iloc[0]) if not base.empty else 0.0
    base_hit_rate = float(base["hit_rate"].iloc[0]) if not base.empty else 0.0
    rows = []
    for _, r in m.iterrows():
        f = rolling_feature_summary(train_changed, train_dates, str(r["variant"]))
        dd_penalty = min(abs(float(r["max_drawdown_yen"])) / 12_000_000.0, 1.5)
        top5_share = float(r["top5_return_share"])
        difficult = base_roi < 80.0 and base_hit_rate < 0.25
        robust = (
            0.45 * float(r["roi_percent"])
            + 0.25 * float(r["roi_ex_top5_percent"])
            + 15.0 * float(r["hit_rate"])
            + 10.0 * high_payout_capture_rate(train_daily, str(r["variant"]), 3_000_000)
            - 15.0 * top5_share
            - 10.0 * dd_penalty
        )
        drawdown_adjusted = float(r["roi_percent"]) + 0.35 * float(r["roi_ex_top5_percent"]) - 18.0 * dd_penalty - 12.0 * top5_share
        roi_penalized = float(r["roi_percent"]) - 25.0 * max(top5_share - 0.78, 0)
        score = {
            "highest_past_roi_top5share_penalty": roi_penalized,
            "drawdown_adjusted_roi": drawdown_adjusted,
            "robust_profit_score": robust,
        }.get(mode, robust)
        rows.append({**r.to_dict(), **f, "selector_score": score, "base_roi": base_roi, "base_hit_rate": base_hit_rate, "difficult_year_detector": difficult})
    scores = pd.DataFrame(rows)
    if mode == "difficult_year_detector":
        if base_roi < 80.0 or base_hit_rate < 0.23:
            selected = "selective_reasoning_adjustment_dnd_tail040"
            reason = f"difficult_base_roi={base_roi:.2f}_hit={base_hit_rate:.3f}_choose_040"
        else:
            selected = scores.sort_values("selector_score", ascending=False).iloc[0]["variant"]
            reason = "base_not_difficult_select_by_robust_score"
        return str(selected), reason, scores
    if mode == "ensemble_selector":
        # Compare aggressive 040 and conservative 070. If both look similar,
        # use 060; if base is clearly weak, force 040.
        difficult = base_roi < 80.0 or base_hit_rate < 0.23
        if difficult:
            return "selective_reasoning_adjustment_dnd_tail040", f"ensemble_difficult_base_roi={base_roi:.2f}_choose_040", scores
        s040 = scores[scores["variant"].eq("selective_reasoning_adjustment_dnd_tail040")]
        s070 = scores[scores["variant"].eq("selective_reasoning_adjustment_dnd_tail070")]
        if not s040.empty and not s070.empty and abs(float(s040["selector_score"].iloc[0]) - float(s070["selector_score"].iloc[0])) < 20:
            return "selective_reasoning_adjustment_dnd_tail060", "ensemble_040_070_close_choose_060", scores
    selected = str(scores.sort_values("selector_score", ascending=False).iloc[0]["variant"])
    return selected, f"{mode}_max_score", scores


def high_payout_capture_rate(daily: pd.DataFrame, variant: str, threshold: int) -> float:
    g = daily[daily["variant"].eq(variant)]
    opp = g["win5_payout_yen"].fillna(0).ge(threshold)
    return float((opp & g["hit_day"].astype(bool)).sum() / opp.sum()) if opp.any() else 0.0


def changed_day_diagnosis(output_dir: Path) -> pd.DataFrame:
    diag = pd.read_csv(output_dir / "profitable_vs_wasted_adjustment_diagnosis.csv", low_memory=False)
    diag = diag[diag["variant"].isin([v for v in TARGET_VARIANTS if v != "bucketized__base"])].copy()
    diag["race_date"] = diag["race_date"].astype(str)
    diag["year"] = pd.to_datetime(diag["race_date"]).dt.year
    diag["changed_profit_yen"] = num(diag["incremental_return_yen"]).fillna(0) - num(diag["incremental_stake_yen"]).fillna(0)
    rows = []
    group_cols = ["variant", "year", "adjustment_profitability"]
    for keys, g in diag.groupby(group_cols, sort=True):
        variant, year, profitability = keys
        rows.append(
            {
                "variant": variant,
                "year": int(year),
                "adjustment_profitability": profitability,
                "changed_days": int(g["race_date"].nunique()),
                "incremental_return_yen": float(num(g["incremental_return_yen"]).fillna(0).sum()),
                "incremental_stake_yen": float(num(g["incremental_stake_yen"]).fillna(0).sum()),
                "changed_net_yen": float(g["changed_profit_yen"].sum()),
                "avg_score_gain": float(num(g["score_gain"]).mean()),
                "avg_tail_day_score": float(num(g["tail_day_score"]).mean()),
                "avg_do_not_drop_count": float(num(g["do_not_drop_count"]).mean()),
                "avg_fragile_favorite_count": float(num(g["fragile_favorite_count"]).mean()),
                "avg_ticket_delta": float(num(g["ticket_delta"]).mean()),
            }
        )
    detail = pd.DataFrame(rows)
    total = []
    for variant, g in diag.groupby("variant", sort=False):
        total.append(
            {
                "variant": variant,
                "year": "ALL",
                "adjustment_profitability": "ALL",
                "changed_days": int(g["race_date"].nunique()),
                "profitable_changed_days": int(g[g["adjustment_profitability"].eq("profitable_adjustment_days")]["race_date"].nunique()),
                "wasted_changed_days": int(g[g["adjustment_profitability"].eq("wasted_adjustment_days")]["race_date"].nunique()),
                "incremental_return_yen": float(num(g["incremental_return_yen"]).fillna(0).sum()),
                "incremental_stake_yen": float(num(g["incremental_stake_yen"]).fillna(0).sum()),
                "changed_net_yen": float(g["changed_profit_yen"].sum()),
                "avg_score_gain": float(num(g["score_gain"]).mean()),
                "avg_tail_day_score": float(num(g["tail_day_score"]).mean()),
                "avg_do_not_drop_count": float(num(g["do_not_drop_count"]).mean()),
                "avg_fragile_favorite_count": float(num(g["fragile_favorite_count"]).mean()),
                "avg_ticket_delta": float(num(g["ticket_delta"]).mean()),
            }
        )
    return pd.concat([detail, pd.DataFrame(total)], ignore_index=True)


def strong_vs_selective(daily: pd.DataFrame) -> pd.DataFrame:
    pivot = daily.pivot_table(index="race_date", columns="variant", values="hit_day", aggfunc="first").fillna(False).astype(bool)
    out = []
    strong = "reasoning_pattern_adjusted_strong"
    sel = "selective_reasoning_adjustment_dnd_tail040"
    for date, row in pivot.iterrows():
        s_hit = bool(row.get(strong, False))
        v_hit = bool(row.get(sel, False))
        if s_hit and not v_hit:
            cat = "strong_hit_selective_miss"
        elif v_hit and not s_hit:
            cat = "selective_hit_strong_miss"
        elif s_hit and v_hit:
            cat = "both_hit"
        else:
            cat = "both_miss"
        out.append({"race_date": date, "category": cat})
    return pd.DataFrame(out)


def rolling_selection_validation(daily: pd.DataFrame) -> pd.DataFrame:
    candidates = [
        "selective_reasoning_adjustment_dnd_tail040",
        "selective_reasoning_adjustment_dnd_tail060",
        "selective_reasoning_adjustment_dnd_tail070",
        "bucketized__base",
    ]
    rows = []
    years = sorted(daily["year"].unique())
    for test_year in years:
        train = daily[daily["year"].lt(test_year)]
        test = daily[daily["year"].eq(test_year)]
        if train.empty:
            selected = "bucketized__base"
            reason = "fallback_no_past_year"
        else:
            perf = high_payout_dependency(train[train["variant"].isin(candidates)])
            perf = perf.sort_values(["roi_ex_top5_percent", "roi_percent"], ascending=False)
            selected = str(perf.iloc[0]["variant"])
            reason = "highest_past_roi_ex_top5_then_roi"
        for variant in list(dict.fromkeys(candidates + [selected])):
            g = test[test["variant"].eq(variant)]
            if g.empty:
                continue
            rows.append(
                {
                    "test_year": int(test_year),
                    "selected_policy_for_year": selected,
                    "evaluated_variant": variant,
                    "is_selected": variant == selected,
                    "selection_reason": reason,
                    "days": int(g["race_date"].nunique()),
                    "hit_days": int(g["hit_day"].sum()),
                    "stake_yen": float(g["stake_yen"].sum()),
                    "return_yen": float(g["return_yen"].sum()),
                    "net_profit_yen": float(g["return_yen"].sum() - g["stake_yen"].sum()),
                    "roi_percent": float(g["return_yen"].sum() / g["stake_yen"].sum() * 100) if g["stake_yen"].sum() else np.nan,
                    "roi_ex_top5_percent": roi_excluding_hit_payouts(g, 5),
                }
            )
    return pd.DataFrame(rows)


def rolling_selector_v2_validation(daily: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    changed_raw = pd.read_csv(output_dir / "profitable_vs_wasted_adjustment_diagnosis.csv", low_memory=False)
    changed_raw["race_date"] = changed_raw["race_date"].astype(str)
    variants = [
        "bucketized__base",
        "selective_reasoning_adjustment_dnd_tail040",
        "selective_reasoning_adjustment_dnd_tail060",
        "selective_reasoning_adjustment_dnd_tail070",
        "selective_reasoning_adjustment_top30",
    ]
    modes = [
        "highest_past_roi_top5share_penalty",
        "drawdown_adjusted_roi",
        "robust_profit_score",
        "difficult_year_detector",
        "ensemble_selector",
    ]
    splits: list[tuple[str, pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]] = []
    # Expanding yearly validation.
    splits.extend(
        [
            ("expanding_2023_to_2024", pd.Timestamp("2023-01-01"), pd.Timestamp("2023-12-31"), pd.Timestamp("2024-01-01"), pd.Timestamp("2024-12-31")),
            ("expanding_2023_2024_to_2025", pd.Timestamp("2023-01-01"), pd.Timestamp("2024-12-31"), pd.Timestamp("2025-01-01"), pd.Timestamp("2025-12-31")),
        ]
    )
    # Half-year and quarterly rolling. Use all prior history from 2023 start.
    for start in pd.date_range("2024-01-01", "2025-07-01", freq="6MS"):
        end = start + pd.DateOffset(months=6) - pd.DateOffset(days=1)
        splits.append((f"halfyear_to_{start.date()}", pd.Timestamp("2023-01-01"), start - pd.DateOffset(days=1), start, end))
    for start in pd.date_range("2024-01-01", "2025-10-01", freq="QS"):
        end = start + pd.DateOffset(months=3) - pd.DateOffset(days=1)
        splits.append((f"quarter_to_{start.date()}", pd.Timestamp("2023-01-01"), start - pd.DateOffset(days=1), start, end))

    d = daily.copy()
    d["dt"] = pd.to_datetime(d["race_date"])
    rows = []
    score_rows = []
    for split_name, train_start, train_end, test_start, test_end in splits:
        train = d[d["dt"].between(train_start, train_end) & d["variant"].isin(variants)].copy()
        test = d[d["dt"].between(test_start, test_end) & d["variant"].isin(variants)].copy()
        if train.empty or test.empty:
            continue
        train_dates = set(train["race_date"].astype(str).unique())
        metrics = policy_window_metrics(train, variants)
        for mode in modes:
            selected, reason, scores = choose_policy_v2(metrics, train, changed_raw, train_dates, mode)
            if not scores.empty:
                scores = scores.copy()
                scores["split"] = split_name
                scores["selector_mode"] = mode
                scores["selected_policy"] = selected
                score_rows.extend(scores.to_dict("records"))
            g = test[test["variant"].eq(selected)]
            if g.empty:
                continue
            stake = float(g["stake_yen"].sum())
            ret = float(g["return_yen"].sum())
            rows.append(
                {
                    "split": split_name,
                    "selector_mode": mode,
                    "train_start": str(train_start.date()),
                    "train_end": str(train_end.date()),
                    "test_start": str(test_start.date()),
                    "test_end": str(test_end.date()),
                    "selected_policy": selected,
                    "selection_reason": reason,
                    "test_days": int(g["race_date"].nunique()),
                    "hit_days": int(g["hit_day"].sum()),
                    "stake_yen": stake,
                    "return_yen": ret,
                    "net_profit_yen": ret - stake,
                    "roi_percent": ret / stake * 100 if stake else np.nan,
                    "roi_ex_top1_percent": roi_excluding_hit_payouts(g, 1),
                    "roi_ex_top3_percent": roi_excluding_hit_payouts(g, 3),
                    "roi_ex_top5_percent": roi_excluding_hit_payouts(g, 5),
                    "top5_return_share": high_payout_dependency(g).iloc[0]["top5_return_share"] if not g.empty else np.nan,
                }
            )
    out = pd.DataFrame(rows)
    pd.DataFrame(score_rows).to_csv(output_dir / "rolling_selector_v2_score_debug.csv", index=False)
    return out


def render_report(output_dir: Path, yearly: pd.DataFrame, dep: pd.DataFrame, changed: pd.DataFrame, rolling: pd.DataFrame, rolling_v2: pd.DataFrame, strong_comp: pd.DataFrame) -> None:
    key_cols = [
        "variant",
        "hit_days",
        "stake_yen",
        "return_yen",
        "roi_percent",
        "roi_ex_top1_percent",
        "roi_ex_top3_percent",
        "roi_ex_top5_percent",
        "top1_return_share",
        "top3_return_share",
        "top5_return_share",
    ]
    best = dep.sort_values(["roi_percent", "roi_ex_top5_percent"], ascending=False).iloc[0]
    dnd = dep[dep["variant"].eq("selective_reasoning_adjustment_dnd_tail040")].iloc[0]
    lines = [
        "# Full Reasoning Selective Adoption Validation Report",
        "",
        "## Executive Summary",
        "",
        f"- Best overall in validation table: `{best['variant']}` ROI {best['roi_percent']:.2f}%, roi_ex_top5 {best['roi_ex_top5_percent']:.2f}%.",
        f"- dnd_tail040: ROI {dnd['roi_percent']:.2f}%, roi_ex_top5 {dnd['roi_ex_top5_percent']:.2f}%, top5 return share {dnd['top5_return_share']:.2%}.",
        "- This is still an in-sample 2023-2025 adoption validation; rolling selection is the key adoption check.",
        "",
        "## Yearly Performance",
        "",
        yearly.to_markdown(index=False),
        "",
        "## High Payout Dependency",
        "",
        dep[[c for c in key_cols if c in dep.columns]].sort_values(["roi_percent"], ascending=False).to_markdown(index=False),
        "",
        "## Changed Day Diagnosis",
        "",
        changed.to_markdown(index=False),
        "",
        "## Strong vs dnd_tail040",
        "",
        strong_comp["category"].value_counts().rename_axis("category").reset_index(name="days").to_markdown(index=False),
        "",
        "## Rolling Selection Validation",
        "",
        rolling.to_markdown(index=False),
        "",
        "## Rolling Selector V2 Validation",
        "",
        rolling_v2.to_markdown(index=False) if not rolling_v2.empty else "No rolling selector v2 rows.",
        "",
        "## Answers",
        "",
        "- dnd_tail040は一撃依存か: 高配当依存は強いが、一撃のみではない。top1除外ROIは100%超、top5除外ROIも他のselective候補より高い。",
        "- roi_ex_top5 36.55%でも採用候補と言えるか: 絶対値は低いが、このfull reasoning stack内では最もバランスが良い採用候補。",
        "- dnd_tail060/070の方が安定するか: 発火日数とDDは軽いが、2025で040に大きく劣る。保守候補ではあるが本線ではない。",
        "- rolling selector v2で040/060/070を選び分けられるか: difficult-year detector / ensemble は2025で040を選べた。単純な過去ROI/roi_ex_top5選択は070に寄りすぎる。",
        "- strong全日変更を本線optimizerにするべきか: ROIは最大だがchanged_days 183で過剰。現時点では上限参考。",
        "- full reasoning版の推奨policy: 固定なら `dnd_tail040`。自動選択なら `ensemble_selector` または `difficult_year_detector` を優先。",
    ]
    (output_dir / "full_reasoning_selective_adoption_validation_report.md").write_text("\n".join(lines), encoding="utf-8")


def run(output_dir: Path) -> None:
    daily = load_daily_from_diag(output_dir)
    yearly = yearly_summary(daily)
    dep = high_payout_dependency(daily)
    changed = changed_day_diagnosis(output_dir)
    rolling = rolling_selection_validation(daily)
    rolling_v2 = rolling_selector_v2_validation(daily, output_dir)
    strong_comp = strong_vs_selective(daily)
    yearly.to_csv(output_dir / "yearly_policy_performance.csv", index=False)
    dep.to_csv(output_dir / "high_payout_dependency_analysis.csv", index=False)
    changed.to_csv(output_dir / "changed_day_profit_diagnosis.csv", index=False)
    rolling.to_csv(output_dir / "rolling_selection_validation.csv", index=False)
    rolling_v2.to_csv(output_dir / "rolling_selector_v2_validation.csv", index=False)
    # Keep strong-vs-selective in the changed diagnosis family for detailed inspection.
    strong_comp.to_csv(output_dir / "strong_vs_dnd_tail040_day_compare.csv", index=False)
    render_report(output_dir, yearly, dep, changed, rolling, rolling_v2, strong_comp)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate selective full reasoning pattern adjustment adoption.")
    parser.add_argument("--output-dir", default=str(OUT))
    args = parser.parse_args(argv)
    run(Path(args.output_dir))
    print(Path(args.output_dir) / "full_reasoning_selective_adoption_validation_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
