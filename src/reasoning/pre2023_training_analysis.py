from __future__ import annotations

import argparse
from functools import reduce
from operator import mul
from pathlib import Path

import numpy as np
import pandas as pd
from .pre_only_switch_policy import OUT, split_ids


ROOT = Path(__file__).resolve().parents[2]
RUNNERS_PATH = ROOT / "outputs/win5_system_blocks_10y/runner_system_blocks_2018_2025.csv"
CURRENT_RACE_DECISIONS = OUT / "full_win5_race_decision_pre_only.csv"
CURRENT_DAY_DETAIL = OUT / "full_win5_day_detail_pre_only.csv"


WINDOWS = {
    "strict_pre_only_all_past_train": None,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Strict pre-only scoring with pre-2023 training rows.")
    parser.add_argument("--output-dir", default=str(OUT))
    parser.add_argument("--min-train-races", type=int, default=50)
    parser.add_argument("--force-rebuild-scores", action="store_true")
    args = parser.parse_args(argv)

    out_dir = Path(args.output_dir)
    runners = load_runners()
    current_decisions = pd.read_csv(CURRENT_RACE_DECISIONS, dtype={"race_id": str, "horse_id": str})
    current_days = pd.read_csv(CURRENT_DAY_DETAIL)
    official_race_ids = official_target_race_ids(current_days, current_decisions)
    target_runners = runners[runners["race_id"].isin(official_race_ids)].copy()

    availability = build_availability_report(runners, target_runners)
    (out_dir / "pre2023_training_data_availability.md").write_text(render_availability(availability), encoding="utf-8")

    score_path = out_dir / "strict_pre_only_with_pre2023_training_scores.csv"
    if score_path.exists() and not args.force_rebuild_scores:
        scores = pd.read_csv(score_path, dtype={"race_id": str, "horse_id": str})
        scores["race_date"] = pd.to_datetime(scores["race_date"], errors="coerce")
    else:
        scores = build_scores(runners, target_runners, args.min_train_races)
        scores.to_csv(score_path, index=False)

    race_eval = build_race_eval(scores, current_decisions)
    race_eval.to_csv(out_dir / "backtest_strict_pre_only_with_pre2023_training.csv", index=False)
    (out_dir / "backtest_strict_pre_only_with_pre2023_training.md").write_text(render_race_eval(race_eval), encoding="utf-8")

    full_eval, day_detail = build_full_win5_eval(race_eval, current_decisions, current_days)
    full_eval.to_csv(out_dir / "backtest_full_win5_pre_only_with_pre2023_training.csv", index=False)
    day_detail.to_csv(out_dir / "full_win5_pre2023_training_day_detail.csv", index=False)
    (out_dir / "backtest_full_win5_pre_only_with_pre2023_training.md").write_text(render_full_eval(full_eval), encoding="utf-8")
    print(f"wrote {out_dir / 'backtest_full_win5_pre_only_with_pre2023_training.md'}")
    return 0


def load_runners() -> pd.DataFrame:
    if not RUNNERS_PATH.exists():
        raise FileNotFoundError(f"{RUNNERS_PATH} not found")
    df = pd.read_csv(RUNNERS_PATH, dtype={"race_id": str, "horse_id": str}, low_memory=False)
    df["race_date"] = pd.to_datetime(df["race_date"], errors="coerce")
    df["race_year"] = pd.to_numeric(df["race_year"], errors="coerce").astype("Int64")
    df["is_winner"] = df["is_winner"].astype(bool)
    return df


def official_target_race_ids(current_days: pd.DataFrame, current_decisions: pd.DataFrame) -> set[str]:
    dates = set(
        current_days[
            current_days["variant"].eq("pre_rolling_top5")
            & current_days["official_full_win5_allowed"].astype(bool)
        ]["race_date"].astype(str)
    )
    target = current_decisions[
        current_decisions["variant"].eq("pre_rolling_top5")
        & current_decisions["race_date"].astype(str).isin(dates)
    ]
    return set(target["race_id"].astype(str))


def build_availability_report(runners: pd.DataFrame, target_runners: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for year in range(2016, 2026):
        g = runners[runners["race_year"].eq(year)]
        has = not g.empty
        answer_count = int(g[g["is_winner"].astype(bool)]["race_id"].nunique()) if has else 0
        rows.append(
            {
                "year": year,
                "race_count": int(g["race_id"].nunique()) if has else 0,
                "horse_row_count": int(len(g)) if has else 0,
                "answer_count": answer_count,
                "has_pre_only_features": bool(has and len(pre_feature_cols(g)) > 0),
                "has_winner_answers": bool(answer_count > 0),
                "official_eval_allowed": bool(year in [2023, 2024, 2025] and target_runners[target_runners["race_year"].eq(year)]["race_id"].nunique() > 0),
                "training_allowed": bool(has and year <= 2025 and len(pre_feature_cols(g)) > 0 and answer_count > 0),
                "reason_if_not_allowed": reason_if_not_allowed(year, has, g, answer_count),
            }
        )
    return pd.DataFrame(rows)


def reason_if_not_allowed(year: int, has: bool, g: pd.DataFrame, answer_count: int) -> str:
    if not has:
        return "runner_system_blocks_2018_2025 has no rows for this year"
    if answer_count == 0:
        return "no winner labels"
    if len(pre_feature_cols(g)) == 0:
        return "no usable pre-only numeric feature columns"
    if year in [2023, 2024, 2025]:
        return "usable for training and official test"
    return "usable for training only"


def pre_feature_cols(df: pd.DataFrame) -> list[str]:
    blocked = [
        "race_id",
        "horse_id",
        "target_entry_id",
        "race_date",
        "set_date",
        "race_year",
        "is_winner",
        "is_lower_pop",
        "winner",
        "finish",
        "result",
        "payout",
        "payoff",
        "odds",
        "popularity",
        "rank",
        "reason",
        "name",
    ]
    cols = []
    for c in df.columns:
        cl = c.lower()
        if any(b in cl for b in blocked):
            continue
        if pd.api.types.is_numeric_dtype(df[c]) or df[c].dropna().map(lambda x: isinstance(x, (int, float, np.integer, np.floating, bool))).all():
            cols.append(c)
    return cols


def build_scores(runners: pd.DataFrame, target_runners: pd.DataFrame, min_train_races: int) -> pd.DataFrame:
    features = pre_feature_cols(runners)
    parts = []
    for window_name, days in WINDOWS.items():
        for target_date in sorted(target_runners["race_date"].dropna().unique()):
            target_date = pd.Timestamp(target_date)
            train = runners[runners["race_date"].lt(target_date)].copy()
            if days is not None:
                train = train[train["race_date"].ge(target_date - pd.Timedelta(days=days))]
            target = target_runners[target_runners["race_date"].eq(target_date)].copy()
            scored = score_target(train, target, features, min_train_races)
            scored["score_set"] = window_name
            scored["train_window_days"] = -1 if days is None else days
            parts.append(scored)
    return pd.concat(parts, ignore_index=True)


def score_target(train: pd.DataFrame, target: pd.DataFrame, features: list[str], min_train_races: int) -> pd.DataFrame:
    base_cols = ["race_id", "race_date", "race_year", "race_name", "horse_id", "horse_name", "surface", "distance", "distance_group", "class_group", "is_winner"]
    target = target.copy()
    for c in base_cols:
        if c not in target.columns:
            target[c] = ""
    out = target[base_cols].copy()
    out["train_race_count"] = int(train["race_id"].nunique())
    out["train_min_date"] = train["race_date"].min().date().isoformat() if not train.empty else ""
    out["train_max_date"] = train["race_date"].max().date().isoformat() if not train.empty else ""
    out["rule_pre_score"] = rule_score(target)
    out["segment_pre_prior_score"] = segment_prior(train, target)
    out["logistic_pre_score"] = np.nan
    out["tree_pre_score"] = np.nan
    out["selected_pre_score"] = (
        normalize(out["rule_pre_score"]) * 0.80
        + normalize(out["segment_pre_prior_score"]) * 0.20
    )
    return out


def numeric_frame(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    return df[features].apply(pd.to_numeric, errors="coerce")


def rule_score(df: pd.DataFrame) -> pd.Series:
    score_cols = [c for c in ["horse_power_score", "surface_distance_fit_score", "running_power_score", "reproducibility_score", "horse_role_fit_score", "pace_interaction_score"] if c in df.columns]
    if not score_cols:
        return pd.Series(np.nan, index=df.index)
    z = df[score_cols].apply(pd.to_numeric, errors="coerce")
    return z.mean(axis=1)


def segment_prior(train: pd.DataFrame, target: pd.DataFrame) -> pd.Series:
    if train.empty:
        return pd.Series(np.nan, index=target.index)
    keys = [c for c in ["surface", "distance_group", "class_group"] if c in train.columns and c in target.columns]
    if not keys:
        return pd.Series(float(train["is_winner"].mean()), index=target.index)
    priors = train.groupby(keys, dropna=False)["is_winner"].mean().rename("segment_pre_prior_score").reset_index()
    merged = target[keys].merge(priors, on=keys, how="left")
    fallback = float(train["is_winner"].mean())
    return merged["segment_pre_prior_score"].fillna(fallback).reset_index(drop=True)


def normalize(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    lo, hi = s.min(), s.max()
    if pd.isna(lo) or pd.isna(hi) or hi == lo:
        return pd.Series(0.0, index=s.index)
    return (s - lo) / (hi - lo)


def build_race_eval(scores: pd.DataFrame, current_decisions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    current = current_decisions[current_decisions["variant"].eq("pre_rolling_top5")].copy()
    winners = dict(zip(current["race_id"].astype(str), current["winner_horse_id"].astype(str)))
    race_meta = current.drop_duplicates("race_id").set_index("race_id")
    for score_set, gs in scores.groupby("score_set", sort=False):
        for race_id, g in gs.groupby("race_id", sort=False):
            winner = winners.get(str(race_id), "")
            ranked = g.sort_values(["selected_pre_score", "horse_id"], ascending=[False, True]).copy()
            ids = ranked["horse_id"].astype(str).tolist()
            meta = race_meta.loc[str(race_id)] if str(race_id) in race_meta.index else pd.Series(dtype=object)
            rows.append(
                {
                    "score_set": score_set,
                    "race_id": str(race_id),
                    "race_date": str(pd.to_datetime(g["race_date"].iloc[0]).date()),
                    "year": int(g["race_year"].iloc[0]),
                    "race_name": meta.get("race_name", g["race_name"].iloc[0] if "race_name" in g else ""),
                    "winner_horse_id": winner,
                    "winner_name": meta.get("winner_name", ""),
                    "surface": meta.get("surface", g["surface"].iloc[0] if "surface" in g else ""),
                    "distance_group": meta.get("distance_group", g["distance_group"].iloc[0] if "distance_group" in g else ""),
                    "class_group": meta.get("class_group", g["class_group"].iloc[0] if "class_group" in g else ""),
                    "top1_hit": winner in set(ids[:1]),
                    "top3_hit": winner in set(ids[:3]),
                    "top5_hit": winner in set(ids[:5]),
                    "top6_hit": winner in set(ids[:6]),
                    "top7_hit": winner in set(ids[:7]),
                    "top8_hit": winner in set(ids[:8]),
                    "top3_ids": "|".join(ids[:3]),
                    "top5_ids": "|".join(ids[:5]),
                    "top6_ids": "|".join(ids[:6]),
                    "top7_ids": "|".join(ids[:7]),
                    "top8_ids": "|".join(ids[:8]),
                    "winner_rank": ids.index(winner) + 1 if winner in ids else np.nan,
                    "avg_score_gap": avg_score_gap(ranked["selected_pre_score"]),
                    "train_race_count": int(g["train_race_count"].iloc[0]),
                    "train_min_date": g["train_min_date"].iloc[0],
                    "train_max_date": g["train_max_date"].iloc[0],
                }
            )
    return pd.DataFrame(rows)


def avg_score_gap(scores: pd.Series) -> float:
    vals = pd.to_numeric(scores, errors="coerce").dropna().sort_values(ascending=False).head(5).tolist()
    if len(vals) < 2:
        return np.nan
    return float(np.mean([vals[i] - vals[i + 1] for i in range(len(vals) - 1)]))


def build_full_win5_eval(race_eval: pd.DataFrame, current_decisions: pd.DataFrame, current_days: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    current_top5_days = current_days[current_days["variant"].eq("pre_rolling_top5") & current_days["official_full_win5_allowed"].astype(bool)].copy()
    official_dates = set(current_top5_days["race_date"].astype(str))
    baseline = current_days[current_days["variant"].isin(["pre_rolling_top5", "switch_policy_v4", "oracle_top3_if_hit_else_top5"]) & current_days["official_full_win5_allowed"].astype(bool)].copy()
    rows = []
    for _, r in baseline.iterrows():
        rows.append(
            {
                "race_date": str(r["race_date"]),
                "year": int(r["year"]),
                "variant": "pre_rolling_top5_current" if r["variant"] == "pre_rolling_top5" else r["variant"],
                "selected_count_product": int(r["selected_count_product"]),
                "hit_day": bool(r["hit_day"]),
                "pre_top5_hit_day": bool(r["pre_top5_hit_day"]),
                "missed_day_vs_current_top5": bool(r["missed_day_vs_top5"]),
                "missed_day_vs_all_past_top5": False,
                "rescued_day_vs_top3": bool(r["rescued_day_vs_top3"]),
                "selected_counts": str(r["selected_counts"]),
            }
        )
    for score_set, gs in race_eval.groupby("score_set", sort=False):
        rows.extend(full_rows_for_score_set(gs, official_dates, score_set, "top5", "pre_rolling_top5_all_past_train" if score_set == "strict_pre_only_all_past_train" else f"{score_set}_top5"))
        if score_set == "strict_pre_only_all_past_train":
            rows.extend(full_rows_for_score_set(gs, official_dates, score_set, "top6", "pre_rolling_top6_all_past_train"))
            rows.extend(full_rows_for_score_set(gs, official_dates, score_set, "top7", "pre_rolling_top7_all_past_train"))
            rows.extend(full_rows_for_score_set(gs, official_dates, score_set, "v4", "switch_policy_v4_all_past_train"))
            rows.extend(full_rows_for_score_set(gs, official_dates, score_set, "v5", "best_v5_candidate_all_past_train"))
    day = pd.DataFrame(rows)
    current_top5_hit = dict(zip(day[day["variant"].eq("pre_rolling_top5_current")]["race_date"], day[day["variant"].eq("pre_rolling_top5_current")]["hit_day"]))
    all_past_top5_hit = dict(zip(day[day["variant"].eq("pre_rolling_top5_all_past_train")]["race_date"], day[day["variant"].eq("pre_rolling_top5_all_past_train")]["hit_day"]))
    day["missed_day_vs_current_top5"] = day.apply(lambda r: bool(current_top5_hit.get(r["race_date"], False) and not r["hit_day"]), axis=1)
    day["missed_day_vs_all_past_top5"] = day.apply(lambda r: bool(all_past_top5_hit.get(r["race_date"], False) and not r["hit_day"]), axis=1)
    summary = summarize_day(day)
    return summary, day


def full_rows_for_score_set(gs: pd.DataFrame, official_dates: set[str], score_set: str, mode: str, variant: str) -> list[dict[str, object]]:
    rows = []
    for date, g in gs[gs["race_date"].isin(official_dates)].groupby("race_date"):
        g = g.sort_values("race_id")
        if len(g) != 5:
            continue
        hits, counts = [], []
        for _, r in g.iterrows():
            if mode == "top5":
                hits.append(bool(r["top5_hit"])); counts.append(5)
            elif mode == "top6":
                hits.append(bool(r["top6_hit"])); counts.append(6)
            elif mode == "top7":
                hits.append(bool(r["top7_hit"])); counts.append(7)
            elif mode == "v4":
                trim = r["class_group"] != "g2_g3" and r["distance_group"] == "sprint"
                hits.append(bool(r["top3_hit"] if trim else r["top5_hit"])); counts.append(3 if trim else 5)
            elif mode == "v5":
                trim = is_v5_trim(r)
                hits.append(bool(r["top3_hit"] if trim else r["top5_hit"])); counts.append(3 if trim else 5)
        rows.append(
            {
                "race_date": date,
                "year": int(g["year"].iloc[0]),
                "variant": variant,
                "selected_count_product": product(counts),
                "hit_day": bool(all(hits)),
                "pre_top5_hit_day": False,
                "missed_day_vs_current_top5": False,
                "missed_day_vs_all_past_top5": False,
                "rescued_day_vs_top3": False,
                "selected_counts": "|".join(map(str, counts)),
            }
        )
    return rows


def is_v5_trim(r: pd.Series) -> bool:
    name = str(r.get("race_name", ""))
    g1_words = ["フェブラリー", "高松宮記念", "大阪杯", "桜花賞", "皐月賞", "天皇賞", "ＮＨＫマイル", "ヴィクトリア", "優駿牝馬", "東京優駿", "安田記念", "宝塚記念", "スプリンターズ", "秋華賞", "菊花賞", "エリザベス", "マイルチャンピオン", "ジャパンカップ", "チャンピオンズ", "阪神ジュベナイル", "朝日杯", "有馬記念", "ホープフル"]
    if any(w in name for w in g1_words):
        return False
    return bool(r["class_group"] == "other_or_unknown" or (r["class_group"] != "g2_g3" and r["distance_group"] == "sprint"))


def summarize_day(day: pd.DataFrame) -> pd.DataFrame:
    top5_total = day[day["variant"].eq("pre_rolling_top5_current")]["selected_count_product"].sum()
    rows = []
    for variant, g in day.groupby("variant", sort=False):
        rows.append(day_summary_row(variant, "ALL", g, top5_total))
        for year, gy in g.groupby("year", sort=True):
            top5_y = day[day["variant"].eq("pre_rolling_top5_current") & day["year"].eq(year)]["selected_count_product"].sum()
            rows.append(day_summary_row(variant, str(int(year)), gy, top5_y))
    return pd.DataFrame(rows)


def day_summary_row(variant: str, year: str, g: pd.DataFrame, top5_total: float) -> dict[str, object]:
    tickets = pd.to_numeric(g["selected_count_product"], errors="coerce")
    return {
        "variant": variant,
        "year": year,
        "full_win5_days": int(len(g)),
        "hit_days": int(g["hit_day"].astype(bool).sum()),
        "hit_day_rate": float(g["hit_day"].astype(bool).mean()) if len(g) else np.nan,
        "total_ticket_count": int(tickets.sum()),
        "avg_ticket_count_per_day": float(tickets.mean()) if len(g) else np.nan,
        "median_ticket_count_per_day": float(tickets.median()) if len(g) else np.nan,
        "ticket_reduction_rate": 1.0 - float(tickets.sum()) / float(top5_total) if top5_total else np.nan,
        "missed_days_vs_current_top5": int(g["missed_day_vs_current_top5"].astype(bool).sum()),
        "missed_days_vs_all_past_top5": int(g["missed_day_vs_all_past_top5"].astype(bool).sum()),
        "rescued_days_vs_top3": int(g["rescued_day_vs_top3"].astype(bool).sum()),
        "per_race_avg_count": per_race_avg_count(g),
    }


def render_availability(df: pd.DataFrame) -> str:
    return "\n".join(
        [
            "# Pre-2023 Training Data Availability",
            "",
            "Primary pre-2023 source: `outputs/win5_system_blocks_10y/runner_system_blocks_2018_2025.csv`.",
            "",
            df.to_markdown(index=False),
            "",
            "## Interpretation",
            "",
            "- 2016-2017 are not available in the discovered 10y runner-block source and are diagnostic only.",
            "- 2018-2022 have winner labels and pre-only numeric system-block features, so they are usable for training.",
            "- Official evaluation remains restricted to 2023-2025 full WIN5 days from the existing strict pre-only target set.",
            "- Market/current odds, popularity, payout, finish/result columns are excluded from model features.",
        ]
    )


def render_race_eval(df: pd.DataFrame) -> str:
    agg = df.groupby("score_set").agg(
        races=("race_id", "count"),
        top1_hit_rate=("top1_hit", "mean"),
        top3_hit_rate=("top3_hit", "mean"),
        top5_hit_rate=("top5_hit", "mean"),
        top6_hit_rate=("top6_hit", "mean"),
        top7_hit_rate=("top7_hit", "mean"),
        top8_hit_rate=("top8_hit", "mean"),
        avg_score_gap=("avg_score_gap", "mean"),
    ).reset_index()
    by_year = df.groupby(["year", "score_set"]).agg(top3_hit_rate=("top3_hit", "mean"), top5_hit_rate=("top5_hit", "mean"), races=("race_id", "count")).reset_index()
    by_surface = df.groupby(["surface", "score_set"]).agg(top3_hit_rate=("top3_hit", "mean"), top5_hit_rate=("top5_hit", "mean"), races=("race_id", "count")).reset_index()
    by_distance = df.groupby(["distance_group", "score_set"]).agg(top3_hit_rate=("top3_hit", "mean"), top5_hit_rate=("top5_hit", "mean"), races=("race_id", "count")).reset_index()
    by_class = df.groupby(["class_group", "score_set"]).agg(top3_hit_rate=("top3_hit", "mean"), top5_hit_rate=("top5_hit", "mean"), races=("race_id", "count")).reset_index()
    return "\n".join(["# Strict Pre-only With Pre-2023 Training - Race Level", "", "## Overall", "", agg.to_markdown(index=False), "", "## By Year", "", by_year.to_markdown(index=False), "", "## By Surface", "", by_surface.to_markdown(index=False), "", "## By Distance Group", "", by_distance.to_markdown(index=False), "", "## By Class Group", "", by_class.to_markdown(index=False)])


def render_full_eval(df: pd.DataFrame) -> str:
    all_rows = df[df["year"].eq("ALL")]
    by_year = df[~df["year"].eq("ALL")]
    return "\n".join(
        [
            "# Full WIN5 Pre-only With Pre-2023 Training",
            "",
            "Test target remains 2023-2025 official full WIN5 days. Training for pre2023 variants uses only rows with race_date < target race date.",
            "",
            "## Overall",
            "",
            all_rows.to_markdown(index=False),
            "",
            "## By Year",
            "",
            by_year.to_markdown(index=False),
            "",
            "## Final Comparison",
            "",
            final_comparison(all_rows),
        ]
    )


def final_comparison(all_rows: pd.DataFrame) -> str:
    cur = all_rows[all_rows["variant"].eq("pre_rolling_top5_current")]
    allp = all_rows[all_rows["variant"].eq("pre_rolling_top5_all_past_train")]
    if cur.empty or allp.empty:
        return "- Missing baseline rows."
    c, a = cur.iloc[0], allp.iloc[0]
    lines = [
        f"- current top5 hit_days={int(c['hit_days'])}, avg_tickets={c['avg_ticket_count_per_day']:.2f}.",
        f"- all-past top5 hit_days={int(a['hit_days'])}, avg_tickets={a['avg_ticket_count_per_day']:.2f}.",
    ]
    if int(a["hit_days"]) > int(c["hit_days"]):
        lines.append("- all-past training increases full WIN5 hit_days and should become the new scoring baseline candidate.")
    elif int(a["hit_days"]) == int(c["hit_days"]):
        lines.append("- all-past training preserves hit_days; choose the lower-ticket policy among derived compression rules.")
    else:
        lines.append("- all-past training reduces hit_days versus current baseline; do not replace current scoring without further segmentation.")
    return "\n".join(lines)


def product(values: list[int]) -> int:
    return int(reduce(mul, values, 1)) if values else 0


def per_race_avg_count(g: pd.DataFrame) -> float:
    vals = []
    for text in g["selected_counts"].astype(str):
        vals.extend(int(x) for x in text.split("|") if x.strip())
    return float(np.mean(vals)) if vals else np.nan


if __name__ == "__main__":
    raise SystemExit(main())
