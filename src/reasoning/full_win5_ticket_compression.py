from __future__ import annotations

import argparse
from datetime import timedelta
from functools import reduce
from operator import mul
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .pre_only_switch_policy import (
    OUT,
    build_race_level_dataset,
    load_ultra_conservative_rows,
    safe_top3_forbidden_v3,
    split_ids,
)
from .strict_walk_forward import (
    add_rule_scores,
    add_segment_prior_scores,
    safe_feature_cols,
    score_export_columns,
    to_numeric_frame,
)


ROOT = Path(__file__).resolve().parents[2]
CANDIDATE_PATH = ROOT / "outputs/win5_candidate_rule_search/candidate_combo_rule_matrix_2023_2025.csv"
PRE_MODELS = [
    "strict_logistic_pre_score",
    "strict_tree_pre_score",
    "strict_rule_pre_score",
    "strict_segment_pre_prior_score",
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Full five-race WIN5 ticket compression using strict pre-only scores.")
    parser.add_argument("--output-dir", default=str(OUT))
    parser.add_argument("--min-train-race-count", type=int, default=50)
    parser.add_argument("--train-window-days", type=int, default=365)
    parser.add_argument("--force-rebuild-scores", action="store_true")
    args = parser.parse_args(argv)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    candidates = load_candidates()
    race_info = build_race_info(candidates)
    scores = load_or_build_scores(candidates, out_dir, args)
    metrics = build_model_metrics(scores, race_info)
    decisions = build_full_race_decisions(race_info, metrics, out_dir, args)
    availability = build_availability(race_info, decisions)
    day_detail = build_day_detail(race_info, decisions)
    summary = summarize(day_detail)

    decisions.to_csv(out_dir / "full_win5_race_decision_pre_only.csv", index=False)
    day_detail.to_csv(out_dir / "full_win5_day_detail_pre_only.csv", index=False)
    summary.to_csv(out_dir / "backtest_full_win5_ticket_compression_pre_only.csv", index=False)
    (out_dir / "backtest_full_win5_ticket_compression_pre_only.md").write_text(render_summary(summary, day_detail, availability), encoding="utf-8")
    (out_dir / "full_win5_data_availability.md").write_text(render_availability(availability), encoding="utf-8")
    print(f"wrote {out_dir / 'backtest_full_win5_ticket_compression_pre_only.md'}")
    return 0


def load_candidates() -> pd.DataFrame:
    if not CANDIDATE_PATH.exists():
        raise FileNotFoundError(f"{CANDIDATE_PATH} not found")
    df = pd.read_csv(CANDIDATE_PATH, dtype={"race_id": str, "horse_id": str})
    df["race_date"] = pd.to_datetime(df["race_date"], errors="coerce")
    df["race_id"] = df["race_id"].astype(str)
    df["horse_id"] = df["horse_id"].astype(str)
    df = df[df["race_date"].dt.year.isin([2023, 2024, 2025])].copy()
    return df


def build_race_info(candidates: pd.DataFrame) -> pd.DataFrame:
    attrs = ["race_id", "race_date", "race_name", "surface", "distance", "distance_group", "class_group"]
    base = candidates[[c for c in attrs if c in candidates.columns]].drop_duplicates("race_id").copy()
    winners = candidates[candidates["is_winner"].astype(bool)][["race_id", "horse_id", "horse_name"]].drop_duplicates("race_id")
    winners = winners.rename(columns={"horse_id": "winner_horse_id", "horse_name": "winner_name"})
    out = base.merge(winners, on="race_id", how="left")
    out["year"] = out["race_date"].dt.year.astype(int)
    return out.sort_values(["race_date", "race_id"]).reset_index(drop=True)


def load_or_build_scores(candidates: pd.DataFrame, out_dir: Path, args: argparse.Namespace) -> pd.DataFrame:
    path = out_dir / "full_win5_strict_pre_scores.csv"
    if path.exists() and not args.force_rebuild_scores:
        scores = pd.read_csv(path, dtype={"race_id": str, "horse_id": str})
        scores["race_date"] = pd.to_datetime(scores["race_date"], errors="coerce")
        return scores
    scores = build_full_strict_pre_scores(candidates, args)
    score_export_columns(scores).to_csv(path, index=False)
    return pd.read_csv(path, dtype={"race_id": str, "horse_id": str})


def build_full_strict_pre_scores(candidates: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    parts = []
    target_dates = sorted(candidates["race_date"].dropna().unique())
    for target_date in target_dates:
        target_date = pd.Timestamp(target_date)
        train = candidates[candidates["race_date"].lt(target_date)].copy()
        target = candidates[candidates["race_date"].eq(target_date)].copy()
        scored = add_rule_scores(target)
        train_scored = add_rule_scores(train)
        scored = add_segment_prior_scores(scored, train_scored)
        scored["strict_logistic_market_score"] = np.nan
        scored["strict_tree_market_score"] = np.nan
        scored["strict_rule_market_score"] = np.nan
        scored["strict_segment_market_prior_score"] = np.nan
        cols = safe_feature_cols(scored, include_market=False)
        train_races = train_scored["race_id"].nunique()
        if train_races >= args.min_train_race_count and len(cols) > 0 and train_scored["is_winner"].nunique() >= 2:
            x_train = to_numeric_frame(train_scored, cols)
            x_target = to_numeric_frame(scored, cols)
            y_train = train_scored["is_winner"].astype(bool).astype(int)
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
            scored["strict_logistic_pre_score"] = lr.predict_proba(x_target)[:, 1]
            scored["strict_tree_pre_score"] = rf.predict_proba(x_target)[:, 1]
        else:
            scored["strict_logistic_pre_score"] = np.nan
            scored["strict_tree_pre_score"] = np.nan
        scored["strict_score_train_race_count"] = train_races
        scored["strict_score_train_max_date"] = train["race_date"].max().date().isoformat() if not train.empty else ""
        parts.append(scored)
    return pd.concat(parts, ignore_index=True)


def build_model_metrics(scores: pd.DataFrame, race_info: pd.DataFrame) -> pd.DataFrame:
    winners = dict(zip(race_info["race_id"].astype(str), race_info["winner_horse_id"].astype(str)))
    rows = []
    for model in PRE_MODELS:
        if model not in scores.columns:
            continue
        for race_id, g in scores.groupby("race_id", sort=False):
            winner = winners.get(str(race_id), "")
            work = g[["horse_id", model]].copy()
            work[model] = pd.to_numeric(work[model], errors="coerce")
            work = work.dropna(subset=[model]).sort_values([model, "horse_id"], ascending=[False, True])
            if work.empty:
                continue
            ids = work["horse_id"].astype(str).tolist()
            vals = work[model].astype(float).tolist()[:5] + [np.nan] * 5
            rows.append(
                {
                    "race_id": str(race_id),
                    "model": model,
                    "top3_ids": "|".join(ids[:3]),
                    "top5_ids": "|".join(ids[:5]),
                    "top3_hit": winner in set(ids[:3]),
                    "top5_hit": winner in set(ids[:5]),
                    "pre_top1_top3_gap": vals[0] - vals[2] if not pd.isna(vals[2]) else np.nan,
                    "pre_top3_top5_gap": vals[2] - vals[4] if not pd.isna(vals[4]) else np.nan,
                }
            )
    return pd.DataFrame(rows)


def build_full_race_decisions(race_info: pd.DataFrame, metrics: pd.DataFrame, out_dir: Path, args: argparse.Namespace) -> pd.DataFrame:
    reasoning_data = build_race_level_dataset(out_dir)
    reasoning_cols = [
        "race_id",
        "pre_top4_5_max_scenario_fit",
        "pre_top4_5_max_win_path_count",
        "scenario_conflict_score",
        "reasoning_top5_overlap_with_prev_top3",
    ]
    reasoning_data = reasoning_data[[c for c in reasoning_cols if c in reasoning_data.columns]].drop_duplicates("race_id")
    ultra = load_ultra_conservative_rows(reasoning_data).drop_duplicates("race_id") if not reasoning_data.empty else pd.DataFrame()
    ultra_safe = set(ultra[ultra["policy"].eq("SAFE_TOP3")]["race_id"].astype(str)) if not ultra.empty else set()
    rows = []
    for _, race in race_info.iterrows():
        target_date = race["race_date"]
        train_start = target_date - timedelta(days=args.train_window_days)
        train = race_info[(race_info["race_date"].ge(train_start)) & (race_info["race_date"].lt(target_date))].copy()
        model = select_model(train, metrics)
        m = metrics[metrics["race_id"].eq(str(race["race_id"])) & metrics["model"].eq(model)]
        if m.empty:
            fallback = metrics[metrics["race_id"].eq(str(race["race_id"]))].head(1)
            m = fallback
            model = str(fallback["model"].iloc[0]) if not fallback.empty else PRE_MODELS[-1]
        top3_ids = split_ids(m["top3_ids"].iloc[0]) if not m.empty else []
        top5_ids = split_ids(m["top5_ids"].iloc[0]) if not m.empty else []
        top3_hit = bool(m["top3_hit"].iloc[0]) if not m.empty else False
        top5_hit = bool(m["top5_hit"].iloc[0]) if not m.empty else False
        pre_top1_top3_gap = float(m["pre_top1_top3_gap"].iloc[0]) if not m.empty else np.nan
        pre_top3_top5_gap = float(m["pre_top3_top5_gap"].iloc[0]) if not m.empty else np.nan

        protected = reasoning_data[reasoning_data["race_id"].eq(str(race["race_id"]))]
        has_reasoning_protection = not protected.empty
        trim_v3 = False
        v3_reason = "top5_default_no_reasoning_protection"
        if has_reasoning_protection:
            p = protected.iloc[0].copy()
            p["pre_top1_top3_gap"] = pre_top1_top3_gap
            p["pre_top3_top5_gap"] = pre_top3_top5_gap
            candidate_trim = str(race["race_id"]) in ultra_safe
            trim_v3 = bool(candidate_trim and not safe_top3_forbidden_v3(p))
            v3_reason = "SAFE_TOP3_from_ultra_if_not_v3_forbidden" if trim_v3 else "EXPAND_TO_TOP5_v3_protected_or_no_safe_rule"
        ultra_trim = str(race["race_id"]) in ultra_safe
        v4_extra_trim = bool(race.get("class_group", "") != "g2_g3" and race.get("distance_group", "") == "sprint")
        v4_trim = bool(ultra_trim or v4_extra_trim)
        v4_reason = "ultra_safe_top3" if ultra_trim else "v4_extra_non_g2g3_sprint_top3" if v4_extra_trim else "top5_default"
        rows.extend(
            [
                decision_row(race, "pre_rolling_top3", model, top3_ids, top3_hit, top3_hit, top5_hit, "BASELINE_TOP3", "top3"),
                decision_row(race, "pre_rolling_top5", model, top5_ids, top5_hit, top3_hit, top5_hit, "BASELINE_TOP5", "top5"),
                decision_row(race, "switch_policy_v3", model, top3_ids if trim_v3 else top5_ids, top3_hit if trim_v3 else top5_hit, top3_hit, top5_hit, "SAFE_TOP3" if trim_v3 else "EXPAND_TO_TOP5", v3_reason),
                decision_row(race, "switch_policy_v4", model, top3_ids if v4_trim else top5_ids, top3_hit if v4_trim else top5_hit, top3_hit, top5_hit, "SAFE_TOP3" if v4_trim else "EXPAND_TO_TOP5", v4_reason),
                decision_row(race, "ultra_conservative", model, top3_ids if ultra_trim else top5_ids, top3_hit if ultra_trim else top5_hit, top3_hit, top5_hit, "SAFE_TOP3" if ultra_trim else "EXPAND_TO_TOP5", "ultra_rule_replayed_when_available"),
                decision_row(race, "oracle_top3_if_hit_else_top5", model, top3_ids if top3_hit else top5_ids, top5_hit, top3_hit, top5_hit, "ORACLE", "uses winner; reference only"),
            ]
        )
    return pd.DataFrame(rows)


def select_model(train: pd.DataFrame, metrics: pd.DataFrame) -> str:
    if train["race_id"].nunique() < 50:
        return "strict_rule_pre_score"
    ids = set(train["race_id"].astype(str))
    m = metrics[metrics["race_id"].isin(ids) & metrics["model"].isin(PRE_MODELS)]
    if m.empty:
        return "strict_rule_pre_score"
    table = m.groupby("model").agg(top3=("top3_hit", "mean"), top5=("top5_hit", "mean"), n=("race_id", "count")).reset_index()
    return str(table.sort_values(["top3", "top5", "n"], ascending=False).iloc[0]["model"])


def decision_row(race: pd.Series, variant: str, model: str, ids: list[str], hit: bool, top3_hit: bool, top5_hit: bool, policy: str, reason: str) -> dict[str, object]:
    count = 3 if policy in {"BASELINE_TOP3", "SAFE_TOP3"} else 5
    if policy == "ORACLE":
        count = 3 if top3_hit else 5
    return {
        "race_id": race["race_id"],
        "race_date": race["race_date"].date().isoformat(),
        "year": int(race["year"]),
        "race_name": race["race_name"],
        "winner_horse_id": race.get("winner_horse_id", ""),
        "winner_name": race.get("winner_name", ""),
        "surface": race.get("surface", ""),
        "distance_group": race.get("distance_group", ""),
        "class_group": race.get("class_group", ""),
        "variant": variant,
        "selected_model": model,
        "policy": policy,
        "selected_rule": reason,
        "selected_horse_ids": "|".join(ids),
        "count": count,
        "hit": bool(hit),
        "prev_top3_hit": bool(top3_hit),
        "prev_top5_hit": bool(top5_hit),
        "winner_selected_order_in_top5": winner_order(race.get("winner_horse_id", ""), ids),
        "lost_vs_top5": bool(top5_hit and not hit),
        "rescued_vs_top3": bool((not top3_hit) and hit),
    }


def winner_order(winner_id: object, ids: list[str]) -> int | None:
    winner = str(winner_id)
    if winner in ids:
        return ids.index(winner) + 1
    return None


def build_availability(race_info: pd.DataFrame, decisions: pd.DataFrame) -> pd.DataFrame:
    score_races = set(decisions["race_id"].astype(str))
    rows = []
    for date, g in race_info.groupby("race_date", sort=True):
        race_ids = g["race_id"].astype(str).tolist()
        rows.append(
            {
                "race_date": date.date().isoformat(),
                "year": int(g["year"].iloc[0]),
                "expected_race_count": int(len(g)),
                "strict_score_race_count": int(sum(r in score_races for r in race_ids)),
                "answer_race_count": int(g["winner_horse_id"].notna().sum()),
                "official_full_win5_allowed": bool(len(g) == 5 and all(r in score_races for r in race_ids) and g["winner_horse_id"].notna().all()),
                "race_missing_count": int(max(0, 5 - len(g))),
                "race_ids": "|".join(race_ids),
            }
        )
    return pd.DataFrame(rows)


def build_day_detail(race_info: pd.DataFrame, decisions: pd.DataFrame) -> pd.DataFrame:
    availability = build_availability(race_info, decisions)
    official_dates = set(availability[availability["official_full_win5_allowed"]]["race_date"].astype(str))
    rows = []
    top5_hit = day_hit_map(decisions, "pre_rolling_top5")
    top3_hit = day_hit_map(decisions, "pre_rolling_top3")
    top5_tickets = day_ticket_map(decisions, "pre_rolling_top5")
    for variant, g0 in decisions.groupby("variant", sort=False):
        for date, g in g0.groupby("race_date", sort=True):
            g = g.sort_values("race_id")
            counts = pd.to_numeric(g["count"], errors="coerce").fillna(0).astype(int).tolist()
            hit = bool(g["hit"].astype(bool).all())
            rows.append(
                {
                    "race_date": date,
                    "year": int(g["year"].iloc[0]),
                    "variant": variant,
                    "official_full_win5_allowed": date in official_dates,
                    "race_count": int(len(g)),
                    "race_ids": "|".join(g["race_id"].astype(str).tolist()),
                    "race_names": " | ".join(g["race_name"].fillna("").map(str).tolist()),
                    "policies": " | ".join(g["policy"].astype(str).tolist()),
                    "selected_counts": "|".join(str(c) for c in counts),
                    "selected_count_product": product(counts),
                    "hit_day": hit,
                    "pre_top5_hit_day": bool(top5_hit.get(date, False)),
                    "pre_top3_hit_day": bool(top3_hit.get(date, False)),
                    "missed_day_vs_top5": bool(top5_hit.get(date, False) and not hit),
                    "rescued_day_vs_top3": bool((not top3_hit.get(date, False)) and hit),
                    "lost_vs_top5_race_ids": "|".join(g[g["lost_vs_top5"].astype(bool)]["race_id"].astype(str).tolist()),
                    "safe_top3_race_ids": "|".join(g[g["policy"].eq("SAFE_TOP3")]["race_id"].astype(str).tolist()),
                    "v4_extra_trim_race_ids": "|".join(g[g["selected_rule"].astype(str).eq("v4_extra_non_g2g3_sprint_top3")]["race_id"].astype(str).tolist()),
                    "top5_ticket_count_same_races": int(top5_tickets.get(date, 0)),
                }
            )
    return pd.DataFrame(rows)


def day_hit_map(decisions: pd.DataFrame, variant: str) -> dict[str, bool]:
    return {d: bool(g["hit"].astype(bool).all()) for d, g in decisions[decisions["variant"].eq(variant)].groupby("race_date")}


def day_ticket_map(decisions: pd.DataFrame, variant: str) -> dict[str, int]:
    return {d: product(pd.to_numeric(g["count"], errors="coerce").fillna(0).astype(int).tolist()) for d, g in decisions[decisions["variant"].eq(variant)].groupby("race_date")}


def summarize(day_detail: pd.DataFrame) -> pd.DataFrame:
    official = day_detail[day_detail["official_full_win5_allowed"].astype(bool)].copy()
    top5_total = official[official["variant"].eq("pre_rolling_top5")]["selected_count_product"].sum()
    rows = []
    for variant, g in official.groupby("variant", sort=False):
        rows.append(summary_row(variant, "ALL", g, top5_total))
        for year, gy in g.groupby("year"):
            top5_y = official[official["variant"].eq("pre_rolling_top5") & official["year"].eq(year)]["selected_count_product"].sum()
            rows.append(summary_row(variant, str(int(year)), gy, top5_y))
    return pd.DataFrame(rows)


def summary_row(variant: str, year: str, g: pd.DataFrame, top5_total: float) -> dict[str, object]:
    hit = g["hit_day"].astype(bool)
    tickets = pd.to_numeric(g["selected_count_product"], errors="coerce")
    return {
        "variant": variant,
        "year": year,
        "full_win5_days": int(len(g)),
        "hit_days": int(hit.sum()),
        "hit_day_rate": float(hit.mean()) if len(g) else np.nan,
        "total_ticket_count": int(tickets.sum()),
        "avg_ticket_count_per_day": float(tickets.mean()) if len(g) else np.nan,
        "median_ticket_count_per_day": float(tickets.median()) if len(g) else np.nan,
        "ticket_reduction_rate": 1.0 - float(tickets.sum()) / float(top5_total) if top5_total else np.nan,
        "missed_days_vs_top5": int(g["missed_day_vs_top5"].astype(bool).sum()),
        "rescued_days_vs_top3": int(g["rescued_day_vs_top3"].astype(bool).sum()),
        "per_race_avg_count": per_race_avg_count(g),
        "race_missing_count": int((5 - g["race_count"]).clip(lower=0).sum()),
        "full_day_available_rate": 1.0,
    }


def product(values: list[int]) -> int:
    return int(reduce(mul, values, 1)) if values else 0


def per_race_avg_count(g: pd.DataFrame) -> float:
    vals = []
    for text in g["selected_counts"].astype(str):
        vals.extend(int(x) for x in text.split("|") if x.strip())
    return float(np.mean(vals)) if vals else np.nan


def render_summary(summary: pd.DataFrame, day_detail: pd.DataFrame, availability: pd.DataFrame) -> str:
    all_rows = summary[summary["year"].eq("ALL")]
    by_year = summary[~summary["year"].eq("ALL")]
    missed = day_detail[
        day_detail["official_full_win5_allowed"].astype(bool)
        & day_detail["variant"].eq("switch_policy_v3")
        & day_detail["missed_day_vs_top5"].astype(bool)
    ]
    return "\n".join(
        [
            "# Full WIN5 Ticket Compression Backtest - Pre-only",
            "",
            "Market/current odds columns are not used. Strict scores are regenerated from pre-only features with race_date < target_race_date.",
            "",
            "## Data Availability",
            "",
            availability_summary(availability).to_markdown(index=False),
            "",
            "## Overall Comparison",
            "",
            all_rows.to_markdown(index=False),
            "",
            "## By Year",
            "",
            by_year.to_markdown(index=False),
            "",
            "## Missed Days Vs Top5",
            "",
            missed.to_markdown(index=False) if not missed.empty else "- switch_policy_v3 has no missed official full WIN5 days versus pre_rolling_top5.",
            "",
            "## Top5 Hit Day Winner Orders",
            "",
            render_top5_hit_orders(day_detail),
            "",
            "## Ultra Lost Race Impact",
            "",
            render_ultra_lost_impact(day_detail),
            "",
            "## Final Judgment",
            "",
            final_judgment(all_rows),
        ]
    )


def render_availability(availability: pd.DataFrame) -> str:
    by_year = availability.groupby("year").agg(
        win5_dates=("race_date", "count"),
        official_full_win5_days=("official_full_win5_allowed", "sum"),
        avg_expected_race_count=("expected_race_count", "mean"),
        missing_race_days=("race_missing_count", lambda s: int((s > 0).sum())),
    ).reset_index()
    missing = availability[~availability["official_full_win5_allowed"]].copy()
    return "\n".join(
        [
            "# Full WIN5 Data Availability",
            "",
            by_year.to_markdown(index=False),
            "",
            "## Diagnostic Only Dates",
            "",
            missing.to_markdown(index=False) if not missing.empty else "- None.",
        ]
    )


def render_top5_hit_orders(day_detail: pd.DataFrame) -> str:
    race_path = OUT / "full_win5_race_decision_pre_only.csv"
    if not race_path.exists():
        return "- Race decision file not found."
    races = pd.read_csv(race_path, dtype={"race_id": str})
    top5_days = set(
        day_detail[
            day_detail["official_full_win5_allowed"].astype(bool)
            & day_detail["variant"].eq("pre_rolling_top5")
            & day_detail["hit_day"].astype(bool)
        ]["race_date"].astype(str)
    )
    top5 = races[races["variant"].eq("pre_rolling_top5") & races["race_date"].astype(str).isin(top5_days)].copy()
    cols = ["race_date", "race_id", "race_name", "winner_name", "winner_selected_order_in_top5", "surface", "distance_group", "class_group"]
    return top5[[c for c in cols if c in top5.columns]].to_markdown(index=False)


def render_ultra_lost_impact(day_detail: pd.DataFrame) -> str:
    race_path = OUT / "full_win5_race_decision_pre_only.csv"
    if not race_path.exists():
        return "- Race decision file not found."
    races = pd.read_csv(race_path, dtype={"race_id": str})
    lost = races[races["variant"].eq("ultra_conservative") & races["lost_vs_top5"].astype(bool)].copy()
    if lost.empty:
        return "- ultra_conservative has no race-level lost_vs_top5 cases in the full WIN5 set."
    hit_days = set(day_detail[day_detail["variant"].eq("pre_rolling_top5") & day_detail["hit_day"].astype(bool)]["race_date"].astype(str))
    lost["on_pre_top5_hit_day"] = lost["race_date"].astype(str).isin(hit_days)
    cols = ["race_date", "race_id", "race_name", "winner_name", "on_pre_top5_hit_day", "surface", "distance_group", "class_group"]
    return lost[[c for c in cols if c in lost.columns]].to_markdown(index=False)


def availability_summary(availability: pd.DataFrame) -> pd.DataFrame:
    total = len(availability)
    official = int(availability["official_full_win5_allowed"].sum())
    return pd.DataFrame(
        [
            {
                "years": "2023-2025",
                "win5_dates": total,
                "official_full_win5_days": official,
                "diagnostic_only_days": total - official,
                "full_day_available_rate": official / total if total else np.nan,
                "race_missing_count": int(availability["race_missing_count"].sum()),
            }
        ]
    )


def final_judgment(all_rows: pd.DataFrame) -> str:
    top5 = all_rows[all_rows["variant"].eq("pre_rolling_top5")]
    v3 = all_rows[all_rows["variant"].eq("switch_policy_v3")]
    v4 = all_rows[all_rows["variant"].eq("switch_policy_v4")]
    if top5.empty or v3.empty:
        return "- Missing required variants."
    t = top5.iloc[0]
    v = v3.iloc[0]
    return "\n".join(
        [
            f"- pre_rolling_top5: hit_day_rate={t['hit_day_rate']:.4f}, avg_tickets={t['avg_ticket_count_per_day']:.2f}, total_tickets={int(t['total_ticket_count'])}.",
            f"- switch_policy_v3: hit_day_rate={v['hit_day_rate']:.4f}, avg_tickets={v['avg_ticket_count_per_day']:.2f}, total_tickets={int(v['total_ticket_count'])}, reduction={v['ticket_reduction_rate']:.4f}, missed_days_vs_top5={int(v['missed_days_vs_top5'])}.",
            f"- switch_policy_v4: hit_day_rate={v4.iloc[0]['hit_day_rate']:.4f}, avg_tickets={v4.iloc[0]['avg_ticket_count_per_day']:.2f}, total_tickets={int(v4.iloc[0]['total_ticket_count'])}, reduction={v4.iloc[0]['ticket_reduction_rate']:.4f}, missed_days_vs_top5={int(v4.iloc[0]['missed_days_vs_top5'])}." if not v4.empty else "- switch_policy_v4 not available.",
            "- v4 is an exploratory full-WIN5 compression rule: ultra_conservative plus non-g2_g3 sprint races trimmed to top3. Validate out-of-sample before production use.",
            "- Days without all five races are excluded from official full WIN5 aggregation and reported as diagnostic only.",
        ]
    )


if __name__ == "__main__":
    raise SystemExit(main())
