from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.win5.evaluation import evaluate_policy
from src.win5.oof import build_oof_predictions, fixed_2024_valid_2025_test_splits, leave_one_year_out_past_only
from src.win5.optimizer import add_blend_scores, build_policy_selections
from src.win5.value_models import default_model_specs


ROOT = Path(__file__).resolve().parents[2]


def load_truth() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    import sys

    scripts = ROOT / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    from analyze_win5_assigned_heads_shape_fit import load_base

    runners, _matrix, _days = load_base()
    runner = runners[["race_date", "race_id", "horse_id", "horse_power_rank", "is_winner"]].copy()
    runner["date"] = pd.to_datetime(runner["race_date"]).dt.date.astype(str)
    runner["race_id"] = runner["race_id"].astype(str)
    runner["horse_id"] = runner["horse_id"].astype(str)
    winners = runner[runner["is_winner"].astype(bool)][["date", "race_id", "horse_id"]].rename(
        columns={"horse_id": "winner_horse_id"}
    )
    payouts = pd.read_csv(ROOT / "outputs/win5_time_strict_flow_10y/separate_gate_day_features.csv", parse_dates=["race_date"])
    payouts["day_id"] = payouts["race_date"].dt.date.astype(str)
    meta = runner[["race_id", "horse_id", "horse_power_rank"]].drop_duplicates()
    return winners, payouts[["day_id", "win5_payout_yen"]], meta


def evaluate_selection_table(selections: pd.DataFrame, winners: pd.DataFrame, payouts: pd.DataFrame, meta: pd.DataFrame):
    result = evaluate_policy(selections, winners, payouts, horse_metadata=meta)
    overall = result.overall_metrics.copy()
    robust = result.robust_metrics.copy()
    dominance = result.dominance_metrics.copy()
    return result, pd.concat([overall, robust, dominance], axis=1)


def run_pipeline(
    labeled_path: str | Path = "outputs/candidate_labeled.parquet",
    out_dir: str | Path = "outputs",
    report_path: str | Path = "reports/kaggle_style_report.md",
) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(labeled_path)
    df["date"] = pd.to_datetime(df["date"]).dt.date.astype(str)
    df["race_year"] = pd.to_numeric(df["race_year"], errors="coerce").astype(int)

    oof_path = out_dir / "oof_candidate_predictions.parquet"
    fold_log_path = out_dir / "oof_fold_log.csv"
    if oof_path.exists():
        oof = pd.read_parquet(oof_path)
        fold_log = pd.read_csv(fold_log_path) if fold_log_path.exists() else pd.DataFrame()
    else:
        specs = default_model_specs()
        oof, fold_log = build_oof_predictions(df, specs)
        oof = add_blend_scores(oof)
        oof.to_parquet(oof_path, index=False)
        fold_log.to_csv(fold_log_path, index=False, encoding="utf-8-sig")

    winners, payouts, meta = load_truth()
    complete_dates = set(oof.groupby("date")["race_id"].nunique().loc[lambda s: s.eq(5)].index.astype(str))
    eval_oof = oof[oof["date"].isin(complete_dates)].copy()
    if "improved_without_tuning_fixed" in eval_oof.columns:
        eval_oof = eval_oof[eval_oof["improved_without_tuning_fixed"].astype(bool)].copy()

    configs = []
    for budget in [None, 500, 600, 700, 1000, 1500]:
        if budget is None:
            configs.append(("base_only", "value_score_blend", None, 999.0, "global"))
        else:
            configs.append((f"value_score_blend_b{budget}_t0", "value_score_blend", budget, 0.0, "global"))

    results = []
    yearly = []
    dominance = []
    for name, score_col, budget, threshold, threshold_mode in configs:
        sel = build_policy_selections(
            eval_oof,
            score_col=score_col,
            budget=budget,
            threshold=threshold,
            policy=f"kaggle_{name}",
            threshold_mode=threshold_mode,
        )
        result = evaluate_policy(sel, winners, payouts, horse_metadata=meta)
        row = result.overall_metrics.iloc[0].to_dict()
        row.update(result.robust_metrics.iloc[0].to_dict())
        row.update(result.dominance_metrics.iloc[0].to_dict())
        row.update({"policy": f"kaggle_{name}", "score_col": score_col, "budget": budget or "base", "threshold": threshold, "threshold_mode": threshold_mode})
        rank4_10 = eval_oof[pd.to_numeric(eval_oof["horse_power_rank"], errors="coerce").between(4, 10, inclusive="both")]
        selected_keys = set(zip(sel["race_id"].astype(str), sel["horse_id"].astype(str)))
        winners_rank4_10 = rank4_10[rank4_10["horse_win_label"].astype(bool)]
        row["rank4_10_winner_capture"] = (
            winners_rank4_10.apply(lambda r: (str(r["race_id"]), str(r["horse_id"])) in selected_keys, axis=1).mean()
            if len(winners_rank4_10)
            else float("nan")
        )
        results.append(row)
        yy = result.yearly_metrics.copy()
        yy.insert(0, "policy", f"kaggle_{name}")
        yearly.append(yy)
        dom = result.dominance_metrics.copy()
        dom.insert(0, "policy", f"kaggle_{name}")
        dominance.append(dom)

    res = pd.DataFrame(results).sort_values(["ROI", "profit"], ascending=False)
    by_year = pd.concat(yearly, ignore_index=True)
    dom = pd.concat(dominance, ignore_index=True)
    res.to_csv(out_dir / "kaggle_style_results.csv", index=False, encoding="utf-8-sig")
    by_year.to_csv(out_dir / "kaggle_style_by_year.csv", index=False, encoding="utf-8-sig")
    dom.to_csv(out_dir / "kaggle_style_dominance_metrics.csv", index=False, encoding="utf-8-sig")

    lines = [
        "# Kaggle Style WIN5 Pipeline Report",
        "",
        "Pipeline: candidate generation -> rolling OOF value models -> blended score -> day-level budget optimizer -> common evaluator.",
        "",
        f"OOF rows: `{len(oof)}`",
        f"Evaluation days: `{eval_oof['date'].nunique()}`",
        f"Rolling splits: `{fold_log['split'].nunique()}`",
        "",
        "## CV Design",
        "",
        "- Random CV is not used.",
        "- OOF predictions use only `train_years < valid_year`.",
        f"- Leave-one-year-out past-only splits available: `{len(leave_one_year_out_past_only(df))}`",
        f"- Fixed 2024/2025 splits available: `{len(fixed_2024_valid_2025_test_splits(df))}`",
        "",
        "## Top Results",
        "",
        res[
            [
                "policy",
                "n_days",
                "hit_days",
                "avg_points",
                "total_cost",
                "total_payout",
                "profit",
                "ROI",
                "rank4_10_winner_capture",
                "selected_rank6_10_share",
                "rank_dominance_ratio",
            ]
        ]
        .head(20)
        .to_markdown(index=False),
        "",
        "## Notes",
        "",
        "- Raw payout/result columns are excluded from feature construction.",
        "- Labels are used only as targets and for evaluation.",
        "- `base_only` is included as an OOF-period baseline.",
        "- Compare against `outputs/model_comparison.csv` for scenario_grid and MoE prototype results.",
    ]
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    Path(report_path).write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run_pipeline()
