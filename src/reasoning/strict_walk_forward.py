from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .rolling_backtest import RuleSpec, apply_rule, build_rule_grid


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/reasoning"
CANDIDATE_PATH = ROOT / "outputs/win5_candidate_rule_search/candidate_combo_rule_matrix_2023_2025.csv"

LABEL_COLS = {
    "finish_position",
    "is_winner",
    "winner_horse_id",
    "winner_name",
    "actual_finish_position",
    "payout",
    "payoff",
    "result",
}

PRE_FEATURES = [
    "last5_top3_count",
    "last5_win_count",
    "last3_avg_finish_rank_in_race",
    "last5_avg_finish_rank_in_race",
    "last10_avg_finish_rank_in_race",
    "performance_profile_rank_v2_in_race",
    "performance_profile_score",
    "best_last3f_gain_with_fast_late_score",
    "has_front_sustain_run",
    "has_forward_fast_late_run",
    "has_elite_closing_run",
    "has_elite_late_position_gain_run",
    "has_balanced_strong_run",
    "has_elite_late_run",
    "advantage_count",
    "context_hidden_ability_score",
    "frame_bias_score_prior",
    "surface_distance_rating_rank_in_race",
    "recent_rating_rank_in_race",
    "generation_rating_rank_in_race",
    "dominant_front_score_rank_in_race",
    "dominant_front_score",
    "pace_fit_overall_score_rank_in_race",
    "likely_slow_pace_flag",
    "likely_fast_pace_flag",
    "dominant_front_horse_flag",
    "positive_frame_bias_prior",
]

MARKET_FEATURES = [
    "current_popularity",
    "current_win_odds",
]

STRICT_MODELS = [
    ("strict_logistic_pre_score", "pre"),
    ("strict_tree_pre_score", "pre"),
    ("strict_rule_pre_score", "pre"),
    ("strict_segment_pre_prior_score", "pre"),
    ("strict_logistic_market_score", "market"),
    ("strict_tree_market_score", "market"),
    ("strict_rule_market_score", "market"),
    ("strict_segment_market_prior_score", "market"),
]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Strict walk-forward scoring and rolling adaptive backtest.")
    ap.add_argument("--start-year", type=int, default=2023)
    ap.add_argument("--end-year", type=int, default=2025)
    ap.add_argument("--min-train-race-count", type=int, default=50)
    ap.add_argument("--train-window-days", type=int, default=365)
    ap.add_argument("--output-dir", default="outputs/reasoning")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    race = load_reasoning_rows(output_dir, args.start_year, args.end_year)
    candidates = load_candidates()
    official_ids = set(race["race_id"].astype(str))
    candidates = candidates[candidates["race_id"].astype(str).isin(official_ids)].copy()
    candidates["race_date"] = pd.to_datetime(candidates["race_date"], errors="coerce")
    scores, score_audit = build_strict_scores(candidates, race, args)
    scores_path = output_dir / "strict_walk_forward_scores.csv"
    score_export_columns(scores).to_csv(scores_path, index=False)

    model_metrics = build_model_metrics(scores, race)
    detail = build_strict_detail(race, model_metrics, args)
    detail_path = output_dir / "backtest_strict_walk_forward_1y_adaptive.csv"
    detail.to_csv(detail_path, index=False)

    summary = summarize_strict(detail)
    md_path = output_dir / "backtest_strict_walk_forward_1y_adaptive.md"
    md_path.write_text(render_backtest_markdown(summary, detail), encoding="utf-8")

    audit_path = output_dir / "strict_walk_forward_score_audit.md"
    audit_path.write_text(render_score_audit(score_audit, candidates, scores, detail), encoding="utf-8")
    print(f"wrote {scores_path}")
    print(f"wrote {detail_path}")
    print(f"wrote {md_path}")
    print(f"wrote {audit_path}")
    return 0


def load_reasoning_rows(output_dir: Path, start_year: int, end_year: int) -> pd.DataFrame:
    frames = []
    for year in range(start_year, end_year + 1):
        path = output_dir / f"backtest_prev_miss_adaptive_{year}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path, dtype={"race_id": str, "winner_horse_id": str})
        df["year"] = year
        frames.append(df)
    if not frames:
        raise FileNotFoundError("No backtest_prev_miss_adaptive_YEAR.csv files found.")
    out = pd.concat(frames, ignore_index=True).drop_duplicates(["year", "race_id"], keep="last")
    return out


def load_candidates() -> pd.DataFrame:
    if not CANDIDATE_PATH.exists():
        raise FileNotFoundError(f"{CANDIDATE_PATH} not found")
    df = pd.read_csv(CANDIDATE_PATH, dtype={"race_id": str, "horse_id": str})
    df["race_id"] = df["race_id"].astype(str)
    df["horse_id"] = df["horse_id"].astype(str)
    return df


def build_strict_scores(candidates: pd.DataFrame, race: pd.DataFrame, args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    out_parts = []
    audit_rows = []
    target_dates = sorted(candidates["race_date"].dropna().unique())
    for target_date in target_dates:
        target_date = pd.Timestamp(target_date)
        train = candidates[candidates["race_date"].lt(target_date)].copy()
        target = candidates[candidates["race_date"].eq(target_date)].copy()
        if target.empty:
            continue
        train_races = train["race_id"].nunique()
        target_races = target["race_id"].nunique()
        scored = target.copy()
        scored = add_rule_scores(scored)
        train_scored = add_rule_scores(train)
        scored = add_segment_prior_scores(scored, train_scored)
        fit_cols_pre = safe_feature_cols(scored, include_market=False)
        fit_cols_market = safe_feature_cols(scored, include_market=True)
        trained = []
        for include_market, suffix, cols in [(False, "pre", fit_cols_pre), (True, "market", fit_cols_market)]:
            if train_races < args.min_train_race_count or len(cols) == 0 or train_scored["is_winner"].nunique() < 2:
                scored[f"strict_logistic_{suffix}_score"] = np.nan
                scored[f"strict_tree_{suffix}_score"] = np.nan
                continue
            if include_market:
                train_fit = train_scored[train_scored["current_popularity"].notna()].copy()
            else:
                train_fit = train_scored.copy()
            if train_fit["race_id"].nunique() < args.min_train_race_count or train_fit["is_winner"].nunique() < 2:
                scored[f"strict_logistic_{suffix}_score"] = np.nan
                scored[f"strict_tree_{suffix}_score"] = np.nan
                continue
            x_train = to_numeric_frame(train_fit, cols)
            x_target = to_numeric_frame(scored, cols)
            y_train = train_fit["is_winner"].astype(bool).astype(int)
            lr = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
                ]
            )
            rf = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "model",
                        RandomForestClassifier(
                            n_estimators=80,
                            max_depth=5,
                            min_samples_leaf=20,
                            class_weight="balanced",
                            random_state=42,
                            n_jobs=2,
                        ),
                    ),
                ]
            )
            lr.fit(x_train, y_train)
            rf.fit(x_train, y_train)
            scored[f"strict_logistic_{suffix}_score"] = lr.predict_proba(x_target)[:, 1]
            scored[f"strict_tree_{suffix}_score"] = rf.predict_proba(x_target)[:, 1]
            trained.extend([f"strict_logistic_{suffix}_score", f"strict_tree_{suffix}_score"])
        scored["strict_score_train_race_count"] = train_races
        scored["strict_score_train_max_date"] = train["race_date"].max().date().isoformat() if not train.empty else ""
        out_parts.append(scored)
        audit_rows.append(
            {
                "target_date": target_date.date().isoformat(),
                "target_race_count": target_races,
                "train_race_count": train_races,
                "train_max_race_date": train["race_date"].max().date().isoformat() if not train.empty else "",
                "same_day_in_train_flag": bool(train["race_date"].dt.normalize().eq(target_date.normalize()).any()) if not train.empty else False,
                "score_columns_trained": "|".join(trained),
                "pre_feature_count": len(fit_cols_pre),
                "market_feature_count": len(fit_cols_market),
                "excluded_label_columns": "|".join(sorted(LABEL_COLS.intersection(candidates.columns))),
            }
        )
    if not out_parts:
        return pd.DataFrame(), pd.DataFrame(audit_rows)
    return pd.concat(out_parts, ignore_index=True), pd.DataFrame(audit_rows)


def add_rule_scores(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    score = pd.Series(0.0, index=out.index)
    score += num(out, "last5_top3_count").ge(1).astype(float) * 3
    score += num(out, "last5_win_count").ge(1).astype(float) * 2
    perf = num(out, "performance_profile_rank_v2_in_race")
    score += perf.le(5).astype(float) * 3
    score += (perf.gt(5) & perf.le(8)).astype(float) * 2
    for col in ["has_forward_fast_late_run", "has_front_sustain_run", "has_elite_closing_run"]:
        score += bool_series(out, col).astype(float) * 2
    score += bool_series(out, "has_elite_late_run").astype(float)
    score += bool_series(out, "has_balanced_strong_run").astype(float)
    scored = out.assign(strict_rule_pre_score=score)
    pop = num(scored, "current_popularity")
    market = (
        pop.le(1).astype(float) * 5
        + (pop.gt(1) & pop.le(2)).astype(float) * 4
        + (pop.gt(2) & pop.le(3)).astype(float) * 3
        + (pop.gt(3) & pop.le(5)).astype(float) * 2
        + (pop.gt(5) & pop.le(8)).astype(float)
    )
    scored["strict_rule_market_score"] = scored["strict_rule_pre_score"] + market
    return scored


def add_segment_prior_scores(target: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    out = target.copy()
    base = float(train["is_winner"].astype(bool).mean()) if len(train) else 0.0
    for market, name in [(False, "strict_segment_pre_prior_score"), (True, "strict_segment_market_prior_score")]:
        keys = ["segment_surface_distance"]
        if market and "current_popularity" in train.columns:
            train = train.copy()
            out = out.copy()
            train["_pop_bucket"] = pop_bucket(train["current_popularity"])
            out["_pop_bucket"] = pop_bucket(out["current_popularity"])
            keys = ["segment_surface_distance", "_pop_bucket"]
        if all(k in train.columns for k in keys):
            stat = train.groupby(keys)["is_winner"].mean().rename(name).reset_index()
            out = out.merge(stat, on=keys, how="left")
            out[name] = pd.to_numeric(out[name], errors="coerce").fillna(base)
        else:
            out[name] = base
    return out


def pop_bucket(s: pd.Series) -> pd.Series:
    n = pd.to_numeric(s, errors="coerce")
    return pd.cut(n, bins=[0, 1, 3, 5, 8, 99], labels=["p1", "p2_3", "p4_5", "p6_8", "p9p"]).astype(str)


def safe_feature_cols(df: pd.DataFrame, include_market: bool) -> list[str]:
    candidates = PRE_FEATURES + (MARKET_FEATURES if include_market else [])
    cols = []
    for col in candidates:
        if col in df.columns and col not in LABEL_COLS:
            cols.append(col)
    return cols


def to_numeric_frame(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for col in cols:
        if df[col].dtype == bool:
            out[col] = df[col].astype(int)
        elif df[col].dtype == object:
            lower = df[col].astype(str).str.lower()
            if lower.isin(["true", "false", "1", "0", "yes", "no", "nan"]).all():
                out[col] = lower.isin(["true", "1", "yes"]).astype(int)
            else:
                out[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            out[col] = pd.to_numeric(df[col], errors="coerce")
    return out


def bool_series(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(False, index=df.index)
    s = df[col]
    if s.dtype == bool:
        return s.fillna(False)
    return s.astype(str).str.lower().isin(["true", "1", "yes"])


def num(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index)
    return pd.to_numeric(df[col], errors="coerce")


def build_model_metrics(scores: pd.DataFrame, race: pd.DataFrame) -> pd.DataFrame:
    winners = dict(zip(race["race_id"].astype(str), race["winner_horse_id"].astype(str)))
    rows = []
    for model, group_name in STRICT_MODELS:
        if model not in scores.columns:
            continue
        for rid, group in scores.groupby("race_id", sort=False):
            winner = winners.get(str(rid))
            if not winner:
                continue
            work = group[["horse_id", model]].copy()
            work[model] = pd.to_numeric(work[model], errors="coerce")
            work = work.dropna(subset=[model]).sort_values([model, "horse_id"], ascending=[False, True])
            if work.empty:
                continue
            order = work["horse_id"].astype(str).tolist()
            vals = work[model].astype(float).tolist()[:5]
            while len(vals) < 5:
                vals.append(0.0)
            rows.append(
                {
                    "race_id": str(rid),
                    "model": model,
                    "model_group": group_name,
                    "top3_hit": winner in set(order[:3]),
                    "top5_hit": winner in set(order[:5]),
                    "top3_ids": "|".join(order[:3]),
                    "top5_ids": "|".join(order[:5]),
                    "prev_top1_top3_gap": vals[0] - vals[2],
                }
            )
    return pd.DataFrame(rows)


def score_export_columns(scores: pd.DataFrame) -> pd.DataFrame:
    keep = [
        "race_id",
        "race_date",
        "race_name",
        "horse_id",
        "horse_name",
        "current_popularity",
        "current_win_odds",
        "strict_score_train_race_count",
        "strict_score_train_max_date",
    ]
    keep += [m for m, _ in STRICT_MODELS if m in scores.columns]
    return scores[[c for c in keep if c in scores.columns]].copy()


def build_strict_detail(race: pd.DataFrame, metrics: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    race = race.copy()
    race_dates = pd.read_csv(CANDIDATE_PATH, dtype={"race_id": str}, usecols=["race_id", "race_date"]).drop_duplicates("race_id")
    race = race.merge(race_dates, on="race_id", how="left")
    race["race_date"] = pd.to_datetime(race["race_date"], errors="coerce")
    race = race.dropna(subset=["race_date"]).sort_values(["race_date", "race_id"]).reset_index(drop=True)
    rules = build_rule_grid()
    rows = []
    for _, row in race.iterrows():
        target_date = row["race_date"]
        train_start = target_date - timedelta(days=args.train_window_days)
        train = race[race["race_date"].ge(train_start) & race["race_date"].lt(target_date)].copy()
        enough = train["race_id"].nunique() >= args.min_train_race_count
        for group_name in ["all", "pre", "market"]:
            allowed_models = [m for m, g in STRICT_MODELS if group_name == "all" or g == group_name]
            selected_model = select_model(train, metrics, allowed_models) if enough else allowed_models[0]
            selected_rule = select_rule(train, metrics, selected_model, rules) if enough else RuleSpec("fallback_no_train", action="top5")
            rows.append(evaluate_row(row, train, metrics, selected_model, selected_rule, group_name, enough))
    return pd.DataFrame(rows)


def select_model(train: pd.DataFrame, metrics: pd.DataFrame, models: list[str]) -> str:
    ids = set(train["race_id"].astype(str))
    m = metrics[metrics["race_id"].isin(ids) & metrics["model"].isin(models)]
    if m.empty:
        return models[0]
    table = m.groupby("model").agg(top3=("top3_hit", "mean"), top5=("top5_hit", "mean"), n=("race_id", "count")).reset_index()
    return str(table.sort_values(["top3", "top5", "n"], ascending=False).iloc[0]["model"])


def select_rule(train: pd.DataFrame, metrics: pd.DataFrame, model: str, rules: list[RuleSpec]) -> RuleSpec:
    eval_train = attach_hits(train, metrics, model)
    best = None
    for rule in rules:
        mask = apply_rule(eval_train, rule)
        hit = eval_train["strict_top3_hit"].astype(bool).copy()
        hit.loc[mask] = eval_train["strict_top5_hit"].astype(bool).loc[mask]
        count = pd.Series(3, index=eval_train.index, dtype="float64")
        count.loc[mask] = 5
        score = float(hit.mean()) - 0.01 * (float(count.mean()) - 3.0) - 0.02 * int((eval_train["strict_top3_hit"].astype(bool) & ~hit).sum())
        key = (score, float(hit.mean()), -float(count.mean()), -int(mask.sum()))
        if best is None or key > best[0]:
            best = (key, rule)
    return best[1] if best else RuleSpec("fallback_top5", action="top5")


def attach_hits(frame: pd.DataFrame, metrics: pd.DataFrame, model: str) -> pd.DataFrame:
    out = frame.copy()
    m = metrics[metrics["model"].eq(model)][["race_id", "top3_hit", "top5_hit", "prev_top1_top3_gap"]]
    out = out.merge(m, on="race_id", how="left")
    out["strict_top3_hit"] = out["top3_hit"].fillna(False).astype(bool)
    out["strict_top5_hit"] = out["top5_hit"].fillna(False).astype(bool)
    out["rolling_prev_top1_top3_gap"] = pd.to_numeric(out["prev_top1_top3_gap_y"], errors="coerce").fillna(pd.to_numeric(out.get("prev_top1_top3_gap_x"), errors="coerce"))
    return out


def evaluate_row(row: pd.Series, train: pd.DataFrame, metrics: pd.DataFrame, model: str, rule: RuleSpec, group_name: str, enough: bool) -> dict[str, object]:
    frame = attach_hits(pd.DataFrame([row]), metrics, model)
    miss = bool(apply_rule(frame, rule).iloc[0])
    strict_top3 = bool(frame["strict_top3_hit"].iloc[0])
    strict_top5 = bool(frame["strict_top5_hit"].iloc[0])
    adaptive_hit = strict_top5 if miss else strict_top3
    adaptive_count = 5 if miss else 3
    return {
        "race_id": row["race_id"],
        "race_date": row["race_date"].date().isoformat(),
        "year": int(row["year"]),
        "model_group": group_name,
        "selected_model": model,
        "selected_rule": rule.name,
        "train_race_count": int(train["race_id"].nunique()),
        "train_max_race_date": train["race_date"].max().date().isoformat() if not train.empty else "",
        "same_day_in_train_flag": bool(train["race_date"].dt.normalize().eq(row["race_date"].normalize()).any()) if not train.empty else False,
        "target_in_train_flag": bool(train["race_id"].astype(str).eq(str(row["race_id"])).any()) if not train.empty else False,
        "enough_train": enough,
        "strict_top3_hit": strict_top3,
        "strict_top5_hit": strict_top5,
        "rolling_miss_risk": miss,
        "strict_miss_risk_top5_hit": adaptive_hit,
        "strict_miss_risk_top5_count": adaptive_count,
        "reasoning_hit": bool(row.get("reasoning_hit", False)),
        "hybrid_hit": bool(row.get("hybrid_hit", False)),
        "period_artifact_prev_top3_hit": bool(row.get("prev_top3_hit", False)),
        "period_artifact_prev_top5_hit": bool(row.get("prev_top5_hit", False)),
    }


def summarize_strict(detail: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for group_name, g0 in detail.groupby("model_group", sort=False):
        for year, group in list(g0.groupby("year", sort=True)) + [("ALL", g0)]:
            for variant, hit_col, count in [
                ("strict_rolling_top3", "strict_top3_hit", 3),
                ("strict_rolling_top5", "strict_top5_hit", 5),
                ("strict_rolling_miss-risk_top5", "strict_miss_risk_top5_hit", None),
                ("reasoning_top5_existing", "reasoning_hit", 5),
                ("hybrid_existing", "hybrid_hit", 5),
                ("period_artifact_static_top3", "period_artifact_prev_top3_hit", 3),
                ("period_artifact_static_top5", "period_artifact_prev_top5_hit", 5),
            ]:
                hit = group[hit_col].astype(bool)
                cnt = pd.to_numeric(group["strict_miss_risk_top5_count"], errors="coerce") if count is None else pd.Series(count, index=group.index)
                base = group["period_artifact_prev_top3_hit"].astype(bool)
                rows.append(
                    {
                        "model_group": group_name,
                        "year": year,
                        "variant": variant,
                        "races": int(len(group)),
                        "hit_rate": float(hit.mean()) if len(hit) else 0.0,
                        "avg_count": float(cnt.mean()) if len(cnt) else 0.0,
                        "hit_rate_per_count": float(hit.mean() / cnt.mean()) if len(hit) and float(cnt.mean()) else 0.0,
                        "rescued_vs_period_artifact_top3": int(((~base) & hit).sum()),
                        "worsened_vs_period_artifact_top3": int((base & ~hit).sum()),
                    }
                )
    return pd.DataFrame(rows)


def render_backtest_markdown(summary: pd.DataFrame, detail: pd.DataFrame) -> str:
    all_rows = summary[summary["year"].astype(str).eq("ALL")]
    by_year = summary[summary["year"].astype(str).ne("ALL")]
    model_dist = detail.groupby(["model_group", "selected_model"]).agg(count=("race_id", "count"), top3_hit=("strict_top3_hit", "mean")).reset_index()
    return "\n".join(
        [
            "# Strict Walk-Forward 1Y Adaptive Backtest",
            "",
            "## Setup",
            "",
            "- Scores are regenerated per target race date using only rows with race_date < target_race_date.",
            "- `finish_position`, `is_winner`, winner/result/payout columns are excluded from feature columns.",
            "- market and pre-race model groups are reported separately.",
            "",
            "## Overall",
            "",
            all_rows.to_markdown(index=False),
            "",
            "## By Year",
            "",
            by_year.to_markdown(index=False),
            "",
            "## Selected Model Distribution",
            "",
            model_dist.to_markdown(index=False),
            "",
            "## Judgment",
            "",
            strict_judgment(all_rows),
        ]
    )


def strict_judgment(all_rows: pd.DataFrame) -> str:
    lines = []
    for group_name, group in all_rows.groupby("model_group"):
        table = group.set_index("variant")
        top3 = float(table.loc["strict_rolling_top3", "hit_rate"]) if "strict_rolling_top3" in table.index else 0.0
        top5 = float(table.loc["strict_rolling_top5", "hit_rate"]) if "strict_rolling_top5" in table.index else 0.0
        adapt = float(table.loc["strict_rolling_miss-risk_top5", "hit_rate"]) if "strict_rolling_miss-risk_top5" in table.index else 0.0
        avg = float(table.loc["strict_rolling_miss-risk_top5", "avg_count"]) if "strict_rolling_miss-risk_top5" in table.index else 0.0
        lines.append(f"- {group_name}: strict_top3={top3:.4f}, strict_top5={top5:.4f}, miss-risk_top5={adapt:.4f}, avg_count={avg:.4f}.")
    lines.append("- Treat market scores separately unless current_popularity/current_win_odds are confirmed to be pre-bet snapshots rather than final odds.")
    return "\n".join(lines)


def render_score_audit(score_audit: pd.DataFrame, candidates: pd.DataFrame, scores: pd.DataFrame, detail: pd.DataFrame) -> str:
    split_bad = int(score_audit["same_day_in_train_flag"].astype(bool).sum()) if not score_audit.empty else 0
    excluded = sorted(LABEL_COLS.intersection(candidates.columns))
    train_counts = score_audit["train_race_count"].describe().to_frame("train_race_count").reset_index() if not score_audit.empty else pd.DataFrame()
    risk = "MEDIUM"
    reason = "market odds/popularity timing is not independently verified"
    if split_bad:
        risk = "HIGH"
        reason = "same-day rows were included in score training"
    return "\n".join(
        [
            "# Strict Walk-Forward Score Audit",
            "",
            "## Leakage Controls",
            "",
            f"- same_day_in_train_count: {split_bad}",
            "- target rows are scored only from train rows with race_date < target_race_date.",
            f"- excluded_label_columns: {', '.join(excluded) if excluded else 'NONE'}",
            "- existing period-trained score columns are not used as model features.",
            "",
            "## Train Count Distribution",
            "",
            train_counts.to_markdown(index=False) if not train_counts.empty else "No train count rows.",
            "",
            "## Score Columns Generated",
            "",
            ", ".join([m for m, _ in STRICT_MODELS if m in scores.columns]),
            "",
            "## Market Timing",
            "",
            "- `current_popularity` and `current_win_odds` are used only in market variants.",
            "- If these are final odds rather than pre-bet snapshots, market variants are not live-valid; pre variants remain the stricter comparison.",
            "",
            "## Leakage Risk",
            "",
            f"- risk_level: {risk}",
            f"- reason: {reason}",
        ]
    )


if __name__ == "__main__":
    raise SystemExit(main())
