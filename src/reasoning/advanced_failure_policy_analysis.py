from __future__ import annotations

import argparse
from functools import reduce
from operator import mul
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .pre_only_switch_policy import OUT, split_ids


RACE_EVAL = OUT / "backtest_strict_pre_only_with_pre2023_training.csv"
SCORES = OUT / "strict_pre_only_with_pre2023_training_scores.csv"
DAY_DETAIL = OUT / "full_win5_pre2023_training_day_detail.csv"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Advanced failure, recovery, do-not-drop, and scenario coverage analysis.")
    parser.add_argument("--output-dir", default=str(OUT))
    args = parser.parse_args(argv)
    out_dir = Path(args.output_dir)

    race_eval = pd.read_csv(RACE_EVAL, dtype={"race_id": str, "winner_horse_id": str})
    race_eval = race_eval[race_eval["score_set"].eq("strict_pre_only_all_past_train")].copy()
    scores = pd.read_csv(SCORES, dtype={"race_id": str, "horse_id": str})
    scores = scores[scores["score_set"].eq("strict_pre_only_all_past_train")].copy()
    scores["race_date"] = pd.to_datetime(scores["race_date"], errors="coerce").dt.date.astype(str)
    thesis = load_thesis(out_dir)
    race_reasoning = load_race_reasoning(out_dir)

    ranked = build_ranked_scores(scores, thesis)
    race_ds = build_race_failure_dataset(race_eval, ranked, race_reasoning)
    day_map = build_day_maps(race_ds)
    race_ds = add_win5_impact(race_ds, day_map)
    race_ds.to_csv(out_dir / "race_level_failure_mode_analysis.csv", index=False)
    (out_dir / "race_level_failure_mode_analysis.md").write_text(render_failure_report(race_ds), encoding="utf-8")

    recovery = build_recovery_model_report(race_ds)
    recovery["detail"].to_csv(out_dir / "recovery_model_top5_miss_to_top7.csv", index=False)
    (out_dir / "recovery_model_top5_miss_to_top7.md").write_text(recovery["markdown"], encoding="utf-8")

    dnd = build_do_not_drop(ranked, race_ds, day_map)
    dnd["detail"].to_csv(out_dir / "do_not_drop_model_rank4_8.csv", index=False)
    (out_dir / "do_not_drop_model_rank4_8.md").write_text(dnd["markdown"], encoding="utf-8")

    coverage = build_scenario_coverage(ranked, race_ds, day_map)
    coverage["race_detail"].to_csv(out_dir / "scenario_coverage_selection_backtest.csv", index=False)
    (out_dir / "scenario_coverage_selection_backtest.md").write_text(coverage["markdown"], encoding="utf-8")

    policy = build_policy_comparison(race_ds, ranked, coverage["race_detail"], day_map)
    policy["summary"].to_csv(out_dir / "advanced_policy_comparison.csv", index=False)
    (out_dir / "advanced_policy_comparison.md").write_text(policy["markdown"], encoding="utf-8")

    print(f"wrote {out_dir / 'advanced_policy_comparison.md'}")
    return 0


def load_thesis(out_dir: Path) -> pd.DataFrame:
    parts = []
    for y in [2023, 2024, 2025]:
        p = out_dir / f"horse_thesis_{y}.csv"
        if p.exists():
            parts.append(pd.read_csv(p, dtype={"race_id": str, "horse_id": str}))
    if not parts:
        return pd.DataFrame(columns=["race_id", "horse_id"])
    df = pd.concat(parts, ignore_index=True)
    keep = ["race_id", "horse_id", "reasoning_score", "scenario_fit_score", "fragility_score", "final_decision", "win_paths", "lose_paths", "evidence_for"]
    return df[[c for c in keep if c in df.columns]].drop_duplicates(["race_id", "horse_id"])


def load_race_reasoning(out_dir: Path) -> pd.DataFrame:
    parts = []
    for y in [2023, 2024, 2025]:
        p = out_dir / f"race_reasoning_{y}.csv"
        if p.exists():
            parts.append(pd.read_csv(p, dtype={"race_id": str}))
    if not parts:
        return pd.DataFrame(columns=["race_id"])
    df = pd.concat(parts, ignore_index=True)
    keep = ["race_id", "decision_type", "scenario_conflict_score", "favorite_fragility_score", "scenario_summary"]
    return df[[c for c in keep if c in df.columns]].drop_duplicates("race_id")


def build_ranked_scores(scores: pd.DataFrame, thesis: pd.DataFrame) -> pd.DataFrame:
    df = scores.merge(thesis, on=["race_id", "horse_id"], how="left")
    for c in ["selected_pre_score", "rule_pre_score", "reasoning_score", "scenario_fit_score", "fragility_score"]:
        df[c] = pd.to_numeric(df.get(c), errors="coerce")
    df["reasoning_score"] = df["reasoning_score"].fillna(0.0)
    df["scenario_fit_score"] = df["scenario_fit_score"].fillna(0.0)
    df["fragility_score"] = df["fragility_score"].fillna(0.0)
    df["final_decision"] = df.get("final_decision", "").fillna("").astype(str)
    df["win_paths"] = df.get("win_paths", "").fillna("").astype(str)
    df["lose_paths"] = df.get("lose_paths", "").fillna("").astype(str)
    df["evidence_for"] = df.get("evidence_for", "").fillna("").astype(str)
    df["win_path_count"] = df["win_paths"].map(count_paths)
    df["lose_path_count"] = df["lose_paths"].map(count_lose_paths)
    df["has_high_clock_run"] = (df["win_paths"] + " " + df["evidence_for"]).str.contains("clock|時計|time", case=False, regex=True, na=False)
    df["has_high_late_run"] = (df["win_paths"] + " " + df["evidence_for"]).str.contains("late|上がり|末脚|closing", case=False, regex=True, na=False)
    df["condition_match"] = (df["win_paths"] + " " + df["evidence_for"]).str.contains("condition|適性|match", case=False, regex=True, na=False)
    df["low_fragility"] = df["fragility_score"].le(0.10)
    ranks = []
    for _, g in df.groupby("race_id", sort=False):
        w = g.sort_values(["selected_pre_score", "horse_id"], ascending=[False, True]).copy()
        w["pre_rank"] = np.arange(1, len(w) + 1)
        vals = w["selected_pre_score"].astype(float).tolist()
        top1 = vals[0] if vals else np.nan
        top3 = vals[2] if len(vals) > 2 else np.nan
        w["top1_score"] = top1
        w["top3_score"] = top3
        w["score_gap_from_top3"] = top3 - w["selected_pre_score"] if not pd.isna(top3) else np.nan
        w["score_gap_from_top1"] = top1 - w["selected_pre_score"] if not pd.isna(top1) else np.nan
        ranks.append(w)
    out = pd.concat(ranks, ignore_index=True)
    out["scenario_tags"] = out.apply(scenario_tags, axis=1)
    return out


def build_race_failure_dataset(race_eval: pd.DataFrame, ranked: pd.DataFrame, race_reasoning: pd.DataFrame) -> pd.DataFrame:
    feats = []
    for race_id, g in ranked.groupby("race_id", sort=False):
        w = g.sort_values("pre_rank")
        vals = w["selected_pre_score"].astype(float).tolist()
        row = {
            "race_id": race_id,
            "top1_score": score_at(vals, 1),
            "top3_score": score_at(vals, 3),
            "top5_score": score_at(vals, 5),
            "top7_score": score_at(vals, 7),
            "top1_top3_gap": score_at(vals, 1) - score_at(vals, 3),
            "top3_top5_gap": score_at(vals, 3) - score_at(vals, 5),
            "top5_top7_gap": score_at(vals, 5) - score_at(vals, 7),
            "score_entropy": entropy(vals[:8]),
            "score_std": float(np.nanstd(vals[:8])) if vals else np.nan,
            "top5_tail_max_scenario_fit": float(w[w["pre_rank"].between(4, 5)]["scenario_fit_score"].max()) if len(w) else 0.0,
            "top5_tail_max_win_path_count": safe_int_max(w[w["pre_rank"].between(4, 5)]["win_path_count"]) if len(w) else 0,
            "top7_outside_top5_max_scenario_fit": float(w[w["pre_rank"].between(6, 7)]["scenario_fit_score"].max()) if len(w) else 0.0,
            "top7_outside_top5_max_win_path_count": safe_int_max(w[w["pre_rank"].between(6, 7)]["win_path_count"]) if len(w) else 0,
            "field_size": int(len(w)),
        }
        feats.append(row)
    f = pd.DataFrame(feats)
    ds = race_eval.merge(f, on="race_id", how="left").merge(race_reasoning, on="race_id", how="left")
    ds["winner_rank_by_pre_score"] = pd.to_numeric(ds["winner_rank"], errors="coerce")
    ds["top5_miss"] = ~ds["top5_hit"].astype(bool)
    ds["top5_to_top7_rescue_possible"] = ds["top5_miss"] & ds["top7_hit"].astype(bool)
    ds["top5_to_top8_rescue_possible"] = ds["top5_miss"] & ds["top8_hit"].astype(bool)
    ds["failure_type"] = ds.apply(classify_failure, axis=1)
    return ds


def add_win5_impact(ds: pd.DataFrame, day_map: pd.DataFrame) -> pd.DataFrame:
    out = ds.merge(day_map, on=["race_date", "race_id"], how="left")
    out["critical_4_of_5_top5_hit_day"] = out["top5_miss"].astype(bool) & out["same_day_top5_hit_count_other_4_races"].eq(4)
    out["critical_4_of_5_top7_hit_day"] = (~out["top7_hit"].astype(bool)) & out["same_day_top7_hit_count_other_4_races"].eq(4)
    return out


def build_day_maps(ds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for date, g in ds.groupby("race_date"):
        for _, r in g.iterrows():
            rows.append(
                {
                    "race_date": date,
                    "race_id": r["race_id"],
                    "same_day_top5_hit_count_other_4_races": int(g["top5_hit"].sum() - int(bool(r["top5_hit"]))),
                    "same_day_top7_hit_count_other_4_races": int(g["top7_hit"].sum() - int(bool(r["top7_hit"]))),
                    "same_day_top8_hit_count_other_4_races": int(g["top8_hit"].sum() - int(bool(r["top8_hit"]))),
                    "pre_top5_hit_day": bool(g["top5_hit"].all()),
                    "pre_top7_hit_day": bool(g["top7_hit"].all()),
                    "pre_top8_hit_day": bool(g["top8_hit"].all()),
                }
            )
    return pd.DataFrame(rows)


def classify_failure(r: pd.Series) -> str:
    if pd.isna(r.get("winner_rank_by_pre_score")):
        return "UNKNOWN_OR_DATA_GAP"
    if bool(r["top3_hit"]):
        return "HIT_TOP3"
    if bool(r["top5_hit"]):
        return "HIT_TOP5_TAIL"
    if bool(r["top7_hit"]):
        return "RESCUABLE_TOP7"
    if bool(r["top8_hit"]):
        return "RESCUABLE_TOP8"
    return "UNRESCUABLE_OUTSIDE_TOP8"


def build_recovery_model_report(ds: pd.DataFrame) -> dict[str, object]:
    data = ds.copy()
    data["y_recover_top7"] = (data["top5_miss"] & data["top7_hit"]).astype(int)
    data["y_recover_top8"] = (data["top5_miss"] & data["top8_hit"]).astype(int)
    data["y_unrecoverable"] = (~data["top8_hit"].astype(bool)).astype(int)
    feature_cols = [
        "top1_score", "top3_score", "top5_score", "top7_score", "top1_top3_gap", "top3_top5_gap", "top5_top7_gap",
        "score_entropy", "score_std", "scenario_conflict_score", "favorite_fragility_score", "top5_tail_max_scenario_fit",
        "top5_tail_max_win_path_count", "top7_outside_top5_max_scenario_fit", "top7_outside_top5_max_win_path_count",
        "field_size", "class_group", "distance_group", "surface",
    ]
    data["rule_recover_top7_pred"] = (
        data["top5_miss"].astype(bool)
        & (data["top5_top7_gap"].fillna(1) <= 0.08)
        & ((data["top7_outside_top5_max_scenario_fit"].fillna(0) >= 0.58) | (data["top7_outside_top5_max_win_path_count"].fillna(0) >= 2))
    ).astype(int)
    metrics = [metric_row("rule_baseline", "recover_top7", data["y_recover_top7"], data["rule_recover_top7_pred"])]
    preds = data[["race_id", "race_date", "year", "y_recover_top7", "y_recover_top8", "y_unrecoverable", "rule_recover_top7_pred"]].copy()
    for target in ["y_recover_top7", "y_unrecoverable"]:
        for model_name, model in [("logistic", LogisticRegression(max_iter=500, class_weight="balanced")), ("shallow_tree", DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, random_state=42, class_weight="balanced"))]:
            pred = walk_year_predictions(data, feature_cols, target, model)
            preds[f"{model_name}_{target}_pred"] = pred
            metrics.append(metric_row(model_name, target, data[target], pred))
    metrics_df = pd.DataFrame(metrics)
    top_decile = top_decile_table(data, preds)
    markdown = "\n".join([
        "# Recovery Model Top5 Miss To Top7",
        "",
        "## Metrics",
        "",
        metrics_df.to_markdown(index=False),
        "",
        "## Top Decile Recoverable Rate",
        "",
        top_decile.to_markdown(index=False),
        "",
        "## By Year",
        "",
        data.groupby("year").agg(races=("race_id", "count"), recover_top7_rate=("y_recover_top7", "mean"), unrecoverable_rate=("y_unrecoverable", "mean")).reset_index().to_markdown(index=False),
    ])
    detail = data.merge(preds.drop(columns=["race_date", "year"]), on="race_id", how="left")
    return {"markdown": markdown, "detail": detail}


def walk_year_predictions(data: pd.DataFrame, feature_cols: list[str], target: str, model) -> np.ndarray:
    preds = pd.Series(0, index=data.index, dtype=int)
    cat = ["class_group", "distance_group", "surface"]
    num = [c for c in feature_cols if c not in cat]
    pipe = Pipeline([
        ("prep", ColumnTransformer([
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat),
        ])),
        ("model", model),
    ])
    for year in sorted(data["year"].dropna().unique()):
        train = data[data["year"].ne(year)]
        test = data[data["year"].eq(year)]
        if train[target].nunique() < 2 or test.empty:
            continue
        pipe.fit(train[feature_cols], train[target].astype(int))
        preds.loc[test.index] = pipe.predict(test[feature_cols])
    return preds.values


def build_do_not_drop(ranked: pd.DataFrame, race_ds: pd.DataFrame, day_map: pd.DataFrame) -> dict[str, object]:
    d = ranked[ranked["pre_rank"].between(4, 8)].copy()
    d["do_not_drop"] = d["is_winner"].astype(bool)
    d["weak_reasoning"] = d["scenario_fit_score"].lt(0.35) & d["win_path_count"].le(1) & d["fragility_score"].ge(0.14) & ~d["has_high_clock_run"] & ~d["has_high_late_run"] & ~d["condition_match"]
    d["safe_to_drop"] = (~d["do_not_drop"]) & d["weak_reasoning"]
    d["keep_rule"] = (
        d["pre_rank"].le(5)
        | d["scenario_fit_score"].ge(0.58)
        | d["win_path_count"].ge(2)
        | d["final_decision"].isin(["core", "backup"])
        | d["score_gap_from_top3"].abs().le(0.08)
    )
    false_drop = d[d["do_not_drop"] & ~d["keep_rule"]]
    hit_days = set(race_ds[race_ds["pre_top5_hit_day"].astype(bool)]["race_date"].astype(str))
    false_drop["win5_hit_day_affected"] = false_drop["race_date"].astype(str).isin(hit_days)
    summary = pd.DataFrame([
        {
            "rank4_5_winner_keep_rate": float(d[d["pre_rank"].between(4, 5) & d["do_not_drop"]]["keep_rule"].mean()) if len(d[d["pre_rank"].between(4, 5) & d["do_not_drop"]]) else np.nan,
            "rank6_8_rescue_keep_rate": float(d[d["pre_rank"].between(6, 8) & d["do_not_drop"]]["keep_rule"].mean()) if len(d[d["pre_rank"].between(6, 8) & d["do_not_drop"]]) else np.nan,
            "false_keep_count": int((~d["do_not_drop"] & d["keep_rule"]).sum()),
            "false_drop_winner_count": int((d["do_not_drop"] & ~d["keep_rule"]).sum()),
            "win5_hit_day_affected_count": int(false_drop["win5_hit_day_affected"].sum()) if not false_drop.empty else 0,
        }
    ])
    md = "\n".join(["# Do-not-drop Model Rank4-8", "", summary.to_markdown(index=False), "", "## False Drop Winners", "", false_drop.head(50).to_markdown(index=False) if not false_drop.empty else "- None."])
    return {"detail": d, "markdown": md}


def build_scenario_coverage(ranked: pd.DataFrame, race_ds: pd.DataFrame, day_map: pd.DataFrame) -> dict[str, object]:
    rows = []
    for race_id, g in ranked.groupby("race_id"):
        g = g.sort_values("pre_rank").copy()
        base_top5 = g.head(5)
        coverage_top5 = select_coverage(g, fixed_ids=[], k=5)
        hybrid = select_coverage(g, fixed_ids=g.head(3)["horse_id"].astype(str).tolist(), k=5)
        top7_prune = select_coverage(g.head(7), fixed_ids=g.head(3)["horse_id"].astype(str).tolist(), k=5)
        for variant, sel in [("base_top5", base_top5), ("coverage_top5", coverage_top5), ("hybrid_top5", hybrid), ("top7_then_coverage_prune_to5", top7_prune)]:
            winner = str(g[g["is_winner"].astype(bool)]["horse_id"].iloc[0]) if g["is_winner"].any() else ""
            rows.append({
                "race_id": race_id,
                "race_date": g["race_date"].iloc[0],
                "year": int(g["race_year"].iloc[0]),
                "variant": variant,
                "selected_horse_ids": "|".join(sel["horse_id"].astype(str).tolist()),
                "count": len(sel),
                "hit": winner in set(sel["horse_id"].astype(str)),
                "winner_rank_coverage": winner_order(winner, sel["horse_id"].astype(str).tolist()),
                "top5_miss_rescued": bool(winner not in set(base_top5["horse_id"].astype(str)) and winner in set(sel["horse_id"].astype(str))),
            })
    detail = pd.DataFrame(rows).merge(race_ds[["race_id", "top5_hit"]], on="race_id", how="left")
    race_summary = detail.groupby("variant").agg(races=("race_id", "count"), hit_rate=("hit", "mean"), avg_count=("count", "mean"), top5_miss_rescued=("top5_miss_rescued", "sum")).reset_index()
    full = full_summary_from_race_detail(detail, baseline_variant="base_top5")
    md = "\n".join(["# Scenario Coverage Selection Backtest", "", "## Race Level", "", race_summary.to_markdown(index=False), "", "## Full WIN5", "", full.to_markdown(index=False)])
    return {"race_detail": detail, "markdown": md, "full": full}


def build_policy_comparison(race_ds: pd.DataFrame, ranked: pd.DataFrame, coverage_detail: pd.DataFrame, day_map: pd.DataFrame) -> dict[str, object]:
    policy_rows = []
    # score-based policies
    for _, r in race_ds.iterrows():
        for variant, ids, count in [
            ("pre_rolling_top5", r["top5_ids"], 5),
            ("switch_policy_v4", r["top3_ids"] if (r["class_group"] != "g2_g3" and r["distance_group"] == "sprint") else r["top5_ids"], 3 if (r["class_group"] != "g2_g3" and r["distance_group"] == "sprint") else 5),
            ("v5_safe_guard", r["top3_ids"] if v5_safe_trim(r) else r["top5_ids"], 3 if v5_safe_trim(r) else 5),
            ("confidence_policy_3_5_7", confidence_ids(r), len(split_ids(confidence_ids(r)))),
            ("recovery_policy_top5_to_top7", r["top7_ids"] if recovery_rule(r) else r["top5_ids"], 7 if recovery_rule(r) else 5),
            ("do_not_drop_policy", do_not_drop_ids(r, ranked), len(split_ids(do_not_drop_ids(r, ranked)))),
        ]:
            selected = split_ids(ids)
            policy_rows.append(policy_row(r, variant, selected, count))
    cov = coverage_detail[coverage_detail["variant"].isin(["coverage_top5", "hybrid_top5"])].copy()
    cov["variant"] = cov["variant"].map({"coverage_top5": "scenario_coverage_top5", "hybrid_top5": "hybrid_coverage_policy"})
    race_index = race_ds.set_index("race_id")
    for _, r in cov.iterrows():
        base = race_index.loc[r["race_id"]].copy()
        base["race_id"] = r["race_id"]
        policy_rows.append(policy_row(base, r["variant"], split_ids(r["selected_horse_ids"]), int(r["count"])))
    detail = pd.DataFrame(policy_rows)
    race_summary = detail.groupby("variant").agg(races=("race_id", "count"), race_hit_rate=("hit", "mean"), avg_race_count=("count", "mean"), critical_miss_count=("critical_miss", "sum")).reset_index()
    full = full_summary_from_policy_detail(detail)
    summary = race_summary.merge(full, on="variant", how="left")
    summary["cost_per_hit"] = summary["total_ticket_count"] / summary["hit_days"].replace(0, np.nan)
    md = "\n".join(["# Advanced Policy Comparison", "", summary.to_markdown(index=False), "", "## Final Notes", "", final_notes(race_ds, summary)])
    return {"summary": summary, "markdown": md}


def policy_row(r: pd.Series, variant: str, selected: list[str], count: int) -> dict[str, object]:
    hit = str(r["winner_horse_id"]) in set(selected)
    return {
        "race_id": r["race_id"], "race_date": r["race_date"], "year": int(r["year"]), "variant": variant,
        "selected_horse_ids": "|".join(selected), "count": count, "hit": hit,
        "pre_top5_hit": bool(r["top5_hit"]), "rescued_vs_top5": bool((not r["top5_hit"]) and hit),
        "missed_vs_top5": bool(r["top5_hit"] and not hit),
        "critical_miss": bool(r.get("critical_4_of_5_top5_hit_day", False) and not hit),
    }


def render_failure_report(ds: pd.DataFrame) -> str:
    by_type = ds.groupby("failure_type").agg(races=("race_id", "count"), share=("race_id", lambda s: len(s) / len(ds)), critical=("critical_4_of_5_top5_hit_day", "sum")).reset_index()
    by_year = ds.groupby(["year", "failure_type"]).size().reset_index(name="races")
    by_seg = ds.groupby(["surface", "distance_group", "class_group", "failure_type"]).size().reset_index(name="races").sort_values("races", ascending=False).head(80)
    critical = ds[ds["critical_4_of_5_top5_hit_day"].astype(bool)].copy()
    return "\n".join(["# Race Level Failure Mode Analysis", "", "## By Failure Type", "", by_type.to_markdown(index=False), "", "## By Year", "", by_year.to_markdown(index=False), "", "## Surface/Distance/Class", "", by_seg.to_markdown(index=False), "", "## Critical 4/5 Hit Day Races", "", critical.to_markdown(index=False) if not critical.empty else "- None."])


def select_coverage(g: pd.DataFrame, fixed_ids: list[str], k: int) -> pd.DataFrame:
    selected = g[g["horse_id"].astype(str).isin(fixed_ids)].copy()
    selected_ids = set(selected["horse_id"].astype(str))
    covered = set("|".join(selected["scenario_tags"]).split("|")) if not selected.empty else set()
    while len(selected) < k:
        cand = g[~g["horse_id"].astype(str).isin(selected_ids)].copy()
        if cand.empty:
            break
        cand["coverage_gain"] = cand["scenario_tags"].map(lambda x: len(set(x.split("|")) - covered))
        cand["coverage_score"] = cand["coverage_gain"] * 0.6 + normalize(cand["selected_pre_score"]) * 0.3 + cand["scenario_fit_score"].fillna(0) * 0.1
        pick = cand.sort_values(["coverage_score", "selected_pre_score"], ascending=[False, False]).iloc[0]
        selected = pd.concat([selected, pick.to_frame().T], ignore_index=True)
        selected_ids.add(str(pick["horse_id"]))
        covered |= set(str(pick["scenario_tags"]).split("|"))
    return selected


def scenario_tags(r: pd.Series) -> str:
    tags = []
    text = f"{r.get('win_paths','')} {r.get('evidence_for','')}".lower()
    if "front" in text or "sustain" in text:
        tags.append("front_speed")
    if "late" in text or "closing" in text:
        tags.append("late_closer")
    if "clock" in text:
        tags.append("high_clock")
    if "late" in text:
        tags.append("high_late")
    if "condition" in text:
        tags.append("condition_match")
    if pd.to_numeric(r.get("scenario_fit_score", 0), errors="coerce") >= 0.70:
        tags.extend(["distance_fit", "surface_fit"])
    if pd.to_numeric(r.get("fragility_score", 0), errors="coerce") <= 0.08:
        tags.append("low_fragility")
    if str(r.get("final_decision", "")) == "upset":
        tags.append("upset_path")
    if pd.to_numeric(r.get("pre_rank", 99), errors="coerce") <= 2 and pd.to_numeric(r.get("fragility_score", 0), errors="coerce") <= 0.10:
        tags.append("stable_favorite")
    return "|".join(sorted(set(tags))) or "score_only"


def confidence_ids(r: pd.Series) -> str:
    if r["top1_top3_gap"] >= 0.18 and r["score_entropy"] <= 1.5:
        return r["top3_ids"]
    if recovery_rule(r):
        return r["top7_ids"]
    return r["top5_ids"]


def recovery_rule(r: pd.Series) -> bool:
    return bool((r["top5_top7_gap"] <= 0.08) or (r["top7_outside_top5_max_scenario_fit"] >= 0.58) or (r["top7_outside_top5_max_win_path_count"] >= 2))


def v5_safe_trim(r: pd.Series) -> bool:
    if str(r.get("class_group", "")) == "g2_g3":
        return False
    if str(r.get("distance_group", "")) in {"middle", "long"}:
        return False
    return bool(r.get("class_group") == "other_or_unknown" or (r.get("distance_group") == "sprint" and r.get("class_group") != "g2_g3"))


def do_not_drop_ids(r: pd.Series, ranked: pd.DataFrame) -> str:
    g = ranked[ranked["race_id"].eq(r["race_id"])].sort_values("pre_rank")
    keep = g[g["pre_rank"].le(5)].copy()
    extra = g[g["pre_rank"].between(6, 8) & ((g["scenario_fit_score"] >= 0.58) | (g["win_path_count"] >= 2) | (g["final_decision"].isin(["core", "backup"])))]
    out = pd.concat([keep, extra]).drop_duplicates("horse_id").sort_values("pre_rank").head(7)
    return "|".join(out["horse_id"].astype(str).tolist())


def full_summary_from_race_detail(detail: pd.DataFrame, baseline_variant: str) -> pd.DataFrame:
    rows = []
    base = day_hit_map(detail, baseline_variant)
    for variant, gv in detail.groupby("variant"):
        tickets, hits, miss, rescue = [], [], 0, 0
        for date, g in gv.groupby("race_date"):
            counts = g["count"].astype(int).tolist()
            hit = bool(g["hit"].astype(bool).all())
            tickets.append(product(counts)); hits.append(hit)
            miss += int(base.get(date, False) and not hit)
            rescue += int((not base.get(date, False)) and hit)
        rows.append({"variant": variant, "full_win5_days": len(hits), "hit_days": int(sum(hits)), "avg_tickets": float(np.mean(tickets)), "total_ticket_count": int(sum(tickets)), "missed_days_vs_pre_top5": miss, "rescued_days_vs_pre_top5": rescue})
    return pd.DataFrame(rows)


def full_summary_from_policy_detail(detail: pd.DataFrame) -> pd.DataFrame:
    return full_summary_from_race_detail(detail, "pre_rolling_top5").rename(columns={"avg_tickets": "avg_ticket_count"})


def day_hit_map(detail: pd.DataFrame, variant: str) -> dict[str, bool]:
    return {d: bool(g["hit"].astype(bool).all()) for d, g in detail[detail["variant"].eq(variant)].groupby("race_date")}


def final_notes(race_ds: pd.DataFrame, summary: pd.DataFrame) -> str:
    miss = race_ds[race_ds["top5_miss"].astype(bool)]
    top7 = int((miss["top7_hit"]).sum())
    top8 = int((miss["top8_hit"]).sum())
    unrec = int((~miss["top8_hit"].astype(bool)).sum())
    best = summary.sort_values(["hit_days", "avg_ticket_count"], ascending=[False, True]).head(1)
    return "\n".join([
        f"- top5_miss races={len(miss)}; recoverable by top7={top7} ({top7/len(miss):.3f}); recoverable by top8={top8} ({top8/len(miss):.3f}); unrecoverable outside top8={unrec} ({unrec/len(miss):.3f})." if len(miss) else "- No top5 misses.",
        f"- Best tested policy by hit_days then cost: {best.iloc[0]['variant']}." if not best.empty else "- No policy summary.",
    ])


def metric_row(model: str, target: str, y, pred) -> dict[str, object]:
    return {"model": model, "target": target, "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred, zero_division=0), "f1": f1_score(y, pred, zero_division=0), "positive_predictions": int(np.sum(pred))}


def top_decile_table(data: pd.DataFrame, preds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in [c for c in preds.columns if c.endswith("_pred")]:
        subset = data[preds[c].astype(bool)]
        rows.append({"score": c, "selected_races": len(subset), "recover_top7_rate": float(subset["y_recover_top7"].mean()) if len(subset) else np.nan})
    return pd.DataFrame(rows)


def score_at(vals: list[float], n: int) -> float:
    return float(vals[n - 1]) if len(vals) >= n else np.nan


def safe_int_max(s: pd.Series) -> int:
    val = pd.to_numeric(s, errors="coerce").max()
    return int(val) if not pd.isna(val) else 0


def entropy(vals: list[float]) -> float:
    arr = np.array(vals, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return np.nan
    arr = arr - arr.min() + 1e-9
    p = arr / arr.sum() if arr.sum() else np.ones_like(arr) / len(arr)
    return float(-(p * np.log(p)).sum())


def normalize(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce").fillna(0)
    lo, hi = s.min(), s.max()
    return (s - lo) / (hi - lo) if hi != lo else pd.Series(0.0, index=s.index)


def count_paths(text: str) -> int:
    return len([x for x in str(text).split("|") if x.strip()]) if text and str(text).lower() != "nan" else 0


def count_lose_paths(text: str) -> int:
    if not text or "no major lose path" in str(text).lower():
        return 0
    return count_paths(text)


def winner_order(winner: str, ids: list[str]) -> int | float:
    return ids.index(str(winner)) + 1 if str(winner) in ids else np.nan


def product(vals: list[int]) -> int:
    return int(reduce(mul, vals, 1)) if vals else 0


if __name__ == "__main__":
    raise SystemExit(main())
