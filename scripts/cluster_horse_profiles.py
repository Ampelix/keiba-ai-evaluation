#!/usr/bin/env python3
"""
Cluster horse profiles from existing keiba-db index views.

Run:
  export PSQL_URL="postgresql://USER:PASSWORD@HOST:5432/DBNAME"
  python scripts/cluster_horse_profiles.py
  python scripts/cluster_horse_profiles.py --target-win5
  python scripts/cluster_horse_profiles.py --n-clusters 6
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from sqlalchemy import create_engine, text


DEFAULT_PSQL_URL = ""
WIN5_RACE_IDS = [
    "202605020910",  # 東京10R
    "202608030910",  # 京都10R
    "202604010711",  # 新潟11R
    "202605020911",  # 東京11R
    "202608030911",  # 京都11R
]
VENUE_MAP = {
    "01": "札幌",
    "02": "函館",
    "03": "福島",
    "04": "新潟",
    "05": "東京",
    "06": "中山",
    "07": "中京",
    "08": "京都",
    "09": "阪神",
    "10": "小倉",
}

FEATURE_COLUMNS = [
    "strength_score",
    "strength_deviation",
    "win_rate",
    "top3_rate",
    "avg_finish",
    "avg_last_3f",
    "avg_time_sec",
    "past_race_count",
    "absolute_time_field_score",
    "race_absolute_time_field_deviation",
    "recent_field_adjusted_score",
    "avg_past_field_level_score",
    "avg_past_top5_level_score",
    "avg_gap_to_winner_sec",
    "avg_time_deviation",
    "recent_time_deviation",
    "past_time_race_count",
]

SUMMARY_FEATURES = {
    "avg_strength_deviation": "strength_deviation",
    "avg_time_field_deviation": "race_absolute_time_field_deviation",
    "avg_recent_score": "recent_field_adjusted_score",
    "avg_field_level": "avg_past_field_level_score",
    "avg_gap_win": "avg_gap_to_winner_sec",
    "avg_past_race_count": "past_race_count",
    "avg_past_time_race_count": "past_time_race_count",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cluster horse profiles from keiba-db index views.")
    parser.add_argument("--psql-url", default=os.getenv("PSQL_URL", DEFAULT_PSQL_URL))
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--n-clusters", type=int, default=None)
    parser.add_argument("--target-win5", action="store_true", help="Print only WIN5 rows in the CLI detail section.")
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def view_exists(engine, view_name: str) -> bool:
    sql = """
    select exists(
        select 1
        from information_schema.views
        where table_schema = 'public'
          and table_name = :view_name
    )
    """
    with engine.connect() as conn:
        return bool(conn.execute(text(sql), {"view_name": view_name}).scalar())


def load_feature_data(engine) -> tuple[pd.DataFrame, str]:
    if view_exists(engine, "v_target_horse_combined_strength"):
        sql = """
        select
            c.*,
            m.race_date,
            m.race_name as target_race_name
        from v_target_horse_combined_strength c
        left join target_race_metadata m
          on m.target_race_id = c.target_race_id
        """
        return pd.read_sql(sql, engine), "v_target_horse_combined_strength"

    sql = """
    select
        coalesce(s.target_race_id, t.target_race_id) as target_race_id,
        coalesce(s.horse_id, t.horse_id) as horse_id,
        coalesce(s.horse_name, t.horse_name) as horse_name,
        s.past_race_count,
        s.avg_finish,
        s.avg_last_3f,
        s.avg_time_sec,
        s.win_rate,
        s.top3_rate,
        s.strength_score,
        s.strength_deviation,
        t.past_time_race_count,
        t.absolute_time_field_score,
        t.race_absolute_time_field_deviation,
        t.recent_field_adjusted_score,
        t.avg_past_field_level_score,
        t.avg_past_top5_level_score,
        t.avg_gap_to_winner_sec,
        t.avg_time_deviation,
        t.recent_time_deviation,
        m.race_date,
        m.race_name as target_race_name
    from v_target_horse_strength_deviation s
    full join v_target_horse_time_field_strength t
      on t.target_race_id = s.target_race_id
     and t.horse_id = s.horse_id
    left join target_race_metadata m
      on m.target_race_id = coalesce(s.target_race_id, t.target_race_id)
    """
    return pd.read_sql(sql, engine), "joined_strength_time_views"


def add_finish_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    out = df.copy()
    if "actual_finish_position" not in out.columns:
        out["actual_finish_position"] = np.nan

    out["actual_finish_position"] = pd.to_numeric(out["actual_finish_position"], errors="coerce")
    has_finish = out["actual_finish_position"].notna().any()

    if "is_win" not in out.columns:
        out["is_win"] = out["actual_finish_position"].eq(1)
    out["is_win"] = out["is_win"].astype("boolean")
    if "is_top3" not in out.columns:
        out["is_top3"] = out["actual_finish_position"].le(3)
    out["is_top3"] = out["is_top3"].astype("boolean")

    out.loc[out["actual_finish_position"].isna(), "is_win"] = pd.NA
    out.loc[out["actual_finish_position"].isna(), "is_top3"] = pd.NA
    return out, has_finish


def add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in FEATURE_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan
        out[col] = pd.to_numeric(out[col], errors="coerce")

    if "combined_score" not in out.columns:
        out["combined_score"] = (
            out["strength_deviation"].fillna(50) * 0.45
            + out["race_absolute_time_field_deviation"].fillna(50) * 0.40
            + out["recent_field_adjusted_score"].fillna(50) * 0.15
        )
    out["combined_score"] = pd.to_numeric(out["combined_score"], errors="coerce")

    if "combined_rank_in_race" not in out.columns:
        out["combined_rank_in_race"] = out.groupby("target_race_id")["combined_score"].rank(
            method="min", ascending=False
        )
    if "general_rank_in_race" not in out.columns:
        out["general_rank_in_race"] = out.groupby("target_race_id")["strength_deviation"].rank(
            method="min", ascending=False
        )
    if "time_field_rank_in_race" not in out.columns:
        out["time_field_rank_in_race"] = out.groupby("target_race_id")[
            "race_absolute_time_field_deviation"
        ].rank(method="min", ascending=False)

    counts = out[["past_race_count", "past_time_race_count"]].fillna(0)
    out["data_reliability"] = np.minimum(1.0, np.minimum(counts["past_race_count"], counts["past_time_race_count"]) / 3.0)

    out["race"] = out["target_race_id"].map(race_label)
    if "target_race_name" in out.columns:
        out["race"] = out["target_race_name"].fillna(out.get("race"))

    return out


def race_label(race_id: str) -> str:
    race_id = str(race_id)
    if len(race_id) < 12:
        return race_id
    venue = VENUE_MAP.get(race_id[4:6], f"場{race_id[4:6]}")
    return f"{venue}{int(race_id[10:12])}R"


def write_missing_report(df: pd.DataFrame, feature_cols: list[str], reports_dir: Path) -> pd.DataFrame:
    rows = []
    for col in feature_cols:
        missing_count = int(df[col].isna().sum())
        missing_rate = float(df[col].isna().mean())
        rows.append(
            {
                "feature": col,
                "missing_count": missing_count,
                "missing_rate": missing_rate,
                "warning": "high_missing" if missing_rate >= 0.30 else "",
            }
        )
    report = pd.DataFrame(rows).sort_values(["missing_rate", "feature"], ascending=[False, True])
    report.to_csv(reports_dir / "feature_missing_report.csv", index=False)
    return report


def prepare_matrix(df: pd.DataFrame, feature_cols: list[str]):
    matrix = df[feature_cols].copy()
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    x = imputer.fit_transform(matrix)
    x_scaled = scaler.fit_transform(x)
    return x_scaled, imputer, scaler


def compare_cluster_models(
    x_scaled: np.ndarray,
    n_clusters_arg: int | None,
    random_state: int,
) -> tuple[str, int, pd.DataFrame]:
    rows = []
    n_values = [n_clusters_arg] if n_clusters_arg else list(range(4, 9))
    max_n = max(2, min(len(x_scaled) - 1, max(n_values)))

    for n in n_values:
        if n < 2 or n > max_n:
            continue

        kmeans = KMeans(n_clusters=n, n_init=20, random_state=random_state)
        k_labels = kmeans.fit_predict(x_scaled)
        rows.append(
            {
                "model": "kmeans",
                "n_clusters": n,
                "silhouette": safe_silhouette(x_scaled, k_labels),
            }
        )

        gmm = GaussianMixture(n_components=n, covariance_type="full", random_state=random_state)
        g_labels = gmm.fit_predict(x_scaled)
        rows.append(
            {
                "model": "gmm",
                "n_clusters": n,
                "silhouette": safe_silhouette(x_scaled, g_labels),
            }
        )

    comparison = pd.DataFrame(rows)
    if comparison.empty:
        return "kmeans", 1, comparison

    best = comparison.sort_values(["silhouette", "model"], ascending=[False, True]).iloc[0]
    return str(best["model"]), int(best["n_clusters"]), comparison


def safe_silhouette(x_scaled: np.ndarray, labels: np.ndarray) -> float:
    if len(set(labels)) < 2 or len(set(labels)) >= len(labels):
        return float("nan")
    return float(silhouette_score(x_scaled, labels))


def fit_final_cluster_model(
    x_scaled: np.ndarray,
    model_name: str,
    n_clusters: int,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray, object]:
    if n_clusters <= 1:
        labels = np.zeros(len(x_scaled), dtype=int)
        probs = np.ones(len(x_scaled))
        return labels, probs, None

    if model_name == "gmm":
        model = GaussianMixture(n_components=n_clusters, covariance_type="full", random_state=random_state)
        labels = model.fit_predict(x_scaled)
        probs = model.predict_proba(x_scaled).max(axis=1)
        return labels, probs, model

    model = KMeans(n_clusters=n_clusters, n_init=30, random_state=random_state)
    labels = model.fit_predict(x_scaled)
    distances = model.transform(x_scaled)
    inv = np.exp(-distances)
    probs = inv.max(axis=1) / inv.sum(axis=1)
    return labels, probs, model


def assign_cluster_labels(summary: pd.DataFrame) -> dict[int, str]:
    labels: dict[int, str] = {}
    med = summary.median(numeric_only=True)
    for _, row in summary.iterrows():
        cid = int(row["cluster_id"])
        reliability_low = row["avg_past_race_count"] < 2.5 or row["avg_past_time_race_count"] < 2.5
        strength_high = row["avg_strength_deviation"] >= med.get("avg_strength_deviation", 50)
        time_high = row["avg_time_field_deviation"] >= med.get("avg_time_field_deviation", 50)
        recent_high = row["avg_recent_score"] >= med.get("avg_recent_score", 50)
        field_high = row["avg_field_level"] >= med.get("avg_field_level", 50)

        if reliability_low:
            label = "データ不足不安定型"
        elif strength_high and time_high:
            label = "総合・タイム両方高い本命型"
        elif time_high and not strength_high:
            label = "タイム高いが成績低い穴型"
        elif strength_high and not time_high:
            label = "成績高いがタイム弱い危険型"
        elif field_high:
            label = "相手強化経験あり型"
        elif recent_high:
            label = "近走上昇型"
        else:
            label = "平均型"
        labels[cid] = label
    return labels


def build_cluster_summary(df: pd.DataFrame, has_finish: bool) -> pd.DataFrame:
    agg = {"horse_id": "count"}
    for out_col, source_col in SUMMARY_FEATURES.items():
        agg[source_col] = "mean"

    summary = df.groupby("cluster_id").agg(agg).reset_index()
    summary = summary.rename(columns={"horse_id": "count"})
    for out_col, source_col in SUMMARY_FEATURES.items():
        summary = summary.rename(columns={source_col: out_col})

    if has_finish:
        finished = df[df["actual_finish_position"].notna()].copy()
        perf = (
            finished.groupby("cluster_id")
            .agg(
                win_rate=("is_win", "mean"),
                top3_rate=("is_top3", "mean"),
                avg_finish=("actual_finish_position", "mean"),
                high_score_failure_rate=("high_score_failure", "mean"),
                hidden_good_run_rate=("hidden_good_run", "mean"),
            )
            .reset_index()
        )
        summary = summary.merge(perf, on="cluster_id", how="left")
    else:
        for col in ["win_rate", "top3_rate", "avg_finish", "high_score_failure_rate", "hidden_good_run_rate"]:
            summary[col] = np.nan

    labels = assign_cluster_labels(summary)
    summary["cluster_label"] = summary["cluster_id"].map(labels)
    return summary


def add_result_patterns(df: pd.DataFrame, has_finish: bool) -> pd.DataFrame:
    out = df.copy()
    if has_finish:
        out["is_win"] = out["is_win"].astype("float")
        out["is_top3"] = out["is_top3"].astype("float")
        out["high_score_failure"] = (
            out["actual_finish_position"].ge(8) & out["combined_rank_in_race"].le(3)
        ).astype(int)
        out["hidden_good_run"] = (
            out["actual_finish_position"].le(3) & out["combined_rank_in_race"].gt(5)
        ).astype(int)
    else:
        out["high_score_failure"] = np.nan
        out["hidden_good_run"] = np.nan
    return out


def add_outlier_scores(df: pd.DataFrame, x_scaled: np.ndarray, labels: np.ndarray, model, random_state: int) -> pd.DataFrame:
    out = df.copy()
    if len(out) >= 20:
        iso = IsolationForest(contamination=0.05, random_state=random_state)
        out["isolation_score"] = iso.fit(x_scaled).decision_function(x_scaled)
        out["is_isolation_outlier"] = iso.predict(x_scaled) == -1
    else:
        out["isolation_score"] = np.nan
        out["is_isolation_outlier"] = False

    centers = []
    for cid in sorted(set(labels)):
        centers.append((cid, x_scaled[labels == cid].mean(axis=0)))
    center_map = {cid: center for cid, center in centers}
    out["cluster_distance"] = [
        float(np.linalg.norm(x_scaled[i] - center_map[int(labels[i])])) for i in range(len(out))
    ]
    return out


def build_reason(row: pd.Series) -> str:
    reasons = []
    if row.get("data_reliability", 1.0) < 0.67:
        reasons.append("データ不足")
    if row.get("general_rank_in_race", 99) <= 3 and row.get("time_field_rank_in_race", 99) <= 3:
        reasons.append("総合・タイム上位")
    elif row.get("time_field_rank_in_race", 99) <= 3:
        reasons.append("タイム補正上位")
    elif row.get("general_rank_in_race", 99) <= 3:
        reasons.append("成績指数上位")
    if pd.notna(row.get("cluster_top3_rate")):
        reasons.append(f"クラスタ3着内率{row['cluster_top3_rate']:.1%}")
    if pd.notna(row.get("model_top3_prob")):
        reasons.append(f"モデル3着内{row['model_top3_prob']:.1%}")
    return " / ".join(reasons)


def train_tree_models(df: pd.DataFrame, feature_cols: list[str], reports_dir: Path, has_finish: bool):
    if not has_finish:
        (reports_dir / "top3_decision_tree_rules.txt").write_text(
            "実着順が取れないため、is_top3 の決定木は作成できません。\n必要データ: 実着順\n",
            encoding="utf-8",
        )
        return None, None

    train = df[df["actual_finish_position"].notna()].copy()
    if train["is_top3"].nunique(dropna=True) < 2 or len(train) < 20:
        (reports_dir / "top3_decision_tree_rules.txt").write_text(
            "学習に必要な is_top3 の正負例が不足しています。\n",
            encoding="utf-8",
        )
        return None, None

    x = train[feature_cols]
    y_top3 = train["is_top3"].astype(int)
    top3_model = make_pipeline(
        SimpleImputer(strategy="median"),
        DecisionTreeClassifier(max_depth=4, min_samples_leaf=20, random_state=42),
    )
    top3_model.fit(x, y_top3)

    tree = top3_model.named_steps["decisiontreeclassifier"]
    rules = export_text(tree, feature_names=feature_cols, decimals=2)
    lines = [
        "DecisionTreeClassifier for is_top3",
        f"training_rows={len(train)} top3_rate={y_top3.mean():.4f}",
        "",
        rules,
    ]

    win_model = None
    if train["is_win"].nunique(dropna=True) >= 2:
        y_win = train["is_win"].astype(int)
        win_model = make_pipeline(
            SimpleImputer(strategy="median"),
            DecisionTreeClassifier(max_depth=4, min_samples_leaf=20, random_state=42),
        )
        win_model.fit(x, y_win)
        lines.extend(
            [
                "",
                "DecisionTreeClassifier for is_win",
                f"training_rows={len(train)} win_rate={y_win.mean():.4f}",
                "",
                export_text(win_model.named_steps["decisiontreeclassifier"], feature_names=feature_cols, decimals=2),
            ]
        )

    (reports_dir / "top3_decision_tree_rules.txt").write_text("\n".join(lines), encoding="utf-8")
    return top3_model, win_model


def add_model_probabilities(df: pd.DataFrame, feature_cols: list[str], top3_model, win_model) -> pd.DataFrame:
    out = df.copy()
    if top3_model is not None:
        out["model_top3_prob"] = top3_model.predict_proba(out[feature_cols])[:, 1]
    else:
        out["model_top3_prob"] = np.nan
    if win_model is not None:
        out["model_win_prob"] = win_model.predict_proba(out[feature_cols])[:, 1]
    else:
        out["model_win_prob"] = np.nan
    return out


def write_outliers(df: pd.DataFrame, reports_dir: Path, has_finish: bool) -> None:
    out = df.copy()
    outlier_mask = out["is_isolation_outlier"].fillna(False) | (
        out["cluster_distance"] >= out["cluster_distance"].quantile(0.95)
    )
    if has_finish:
        outlier_mask = outlier_mask | out["high_score_failure"].eq(1) | out["hidden_good_run"].eq(1)

    columns = [
        "target_race_id",
        "race",
        "horse_id",
        "horse_name",
        "cluster_id",
        "cluster_label",
        "combined_score",
        "combined_rank_in_race",
        "actual_finish_position",
        "high_score_failure",
        "hidden_good_run",
        "isolation_score",
        "cluster_distance",
        "data_reliability",
    ]
    out.loc[outlier_mask, [c for c in columns if c in out.columns]].sort_values(
        ["target_race_id", "combined_rank_in_race"], na_position="last"
    ).to_csv(reports_dir / "cluster_outliers.csv", index=False)


def print_table(df: pd.DataFrame, columns: Iterable[str], max_rows: int = 80) -> None:
    if df.empty:
        print("(no rows)")
        return
    with pd.option_context("display.max_rows", max_rows, "display.max_columns", None, "display.width", 240):
        print(df[list(columns)].head(max_rows).to_string(index=False))


def main() -> int:
    args = parse_args()
    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    engine = create_engine(args.psql_url)
    raw, source_name = load_feature_data(engine)
    df, has_finish = add_finish_columns(raw)
    df = add_derived_columns(df)
    df = add_result_patterns(df, has_finish)

    missing_report = write_missing_report(df, FEATURE_COLUMNS, reports_dir)
    x_scaled, _, _ = prepare_matrix(df, FEATURE_COLUMNS)

    best_model, best_n, comparison = compare_cluster_models(x_scaled, args.n_clusters, args.random_state)
    comparison.to_csv(reports_dir / "cluster_model_comparison.csv", index=False)
    labels, probs, cluster_model = fit_final_cluster_model(x_scaled, best_model, best_n, args.random_state)

    df["cluster_id"] = labels
    df["cluster_probability"] = probs
    df = add_outlier_scores(df, x_scaled, labels, cluster_model, args.random_state)

    summary = build_cluster_summary(df, has_finish)
    df = df.merge(
        summary[["cluster_id", "cluster_label", "count", "win_rate", "top3_rate"]],
        on="cluster_id",
        how="left",
        suffixes=("", "_cluster"),
    )
    df = df.rename(
        columns={
            "count": "cluster_count",
            "win_rate_cluster": "cluster_win_rate",
            "top3_rate_cluster": "cluster_top3_rate",
        }
    )

    top3_model, win_model = train_tree_models(df, FEATURE_COLUMNS, reports_dir, has_finish)
    df = add_model_probabilities(df, FEATURE_COLUMNS, top3_model, win_model)
    df["reason"] = df.apply(build_reason, axis=1)

    # Keep cluster summary rates from the final merge names.
    summary.to_csv(reports_dir / "cluster_summary.csv", index=False)
    assignment_cols = [
        "target_race_id",
        "race",
        "horse_id",
        "horse_name",
        "cluster_id",
        "cluster_probability",
        "cluster_label",
        "combined_score",
        "combined_rank_in_race",
        "general_rank_in_race",
        "time_field_rank_in_race",
        "data_reliability",
        "actual_finish_position",
        "is_win",
        "is_top3",
        "model_win_prob",
        "model_top3_prob",
        "reason",
    ]
    df[[c for c in assignment_cols if c in df.columns]].to_csv(reports_dir / "cluster_assignments.csv", index=False)
    write_outliers(df, reports_dir, has_finish)

    win5 = df[df["target_race_id"].astype(str).isin(WIN5_RACE_IDS)].copy()
    win5_cols = [
        "race",
        "horse_name",
        "cluster_id",
        "cluster_probability",
        "cluster_label",
        "cluster_count",
        "cluster_win_rate",
        "cluster_top3_rate",
        "data_reliability",
        "model_win_prob",
        "model_top3_prob",
        "reason",
    ]
    win5[[c for c in win5_cols if c in win5.columns]].sort_values(
        ["race", "model_top3_prob", "cluster_top3_rate"], ascending=[True, False, False]
    ).to_csv(reports_dir / "win5_cluster_report.csv", index=False)

    print("=== horse profile clustering ===")
    print(f"source_view={source_name}")
    print(f"rows={len(df)} has_finish={has_finish}")
    print(f"selected_model={best_model} n_clusters={best_n}")
    if not comparison.empty:
        print("\n=== model comparison ===")
        print_table(comparison.sort_values("silhouette", ascending=False), ["model", "n_clusters", "silhouette"], max_rows=20)

    print("\n=== feature missing warnings ===")
    warnings = missing_report[missing_report["warning"].ne("")]
    print_table(warnings, ["feature", "missing_count", "missing_rate", "warning"], max_rows=30)

    print("\n=== cluster summary ===")
    summary_cols = [
        "cluster_id",
        "cluster_label",
        "count",
        "avg_strength_deviation",
        "avg_time_field_deviation",
        "avg_recent_score",
        "avg_field_level",
        "avg_gap_win",
        "avg_past_race_count",
        "avg_past_time_race_count",
        "win_rate",
        "top3_rate",
        "high_score_failure_rate",
        "hidden_good_run_rate",
    ]
    print_table(summary.sort_values("cluster_id"), summary_cols)

    if not has_finish:
        print("\n勝敗との結びつけ不可。必要データ: 実着順")

    print("\n=== WIN5 cluster report ===")
    if win5.empty:
        print("WIN5対象馬が現在の特徴量データに見つかりません。")
    else:
        display_win5 = win5.sort_values(
            ["race", "model_top3_prob", "cluster_top3_rate", "combined_score"],
            ascending=[True, False, False, False],
        )
        print_table(display_win5, [c for c in win5_cols if c in display_win5.columns], max_rows=100)

    print("\n=== saved reports ===")
    for name in [
        "cluster_summary.csv",
        "cluster_assignments.csv",
        "win5_cluster_report.csv",
        "cluster_outliers.csv",
        "top3_decision_tree_rules.txt",
        "feature_missing_report.csv",
        "cluster_model_comparison.csv",
    ]:
        print(reports_dir / name)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
