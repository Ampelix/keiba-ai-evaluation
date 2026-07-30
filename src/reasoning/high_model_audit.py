from __future__ import annotations

import argparse
from functools import reduce
from operator import mul
from pathlib import Path

import numpy as np
import pandas as pd

from .advanced_failure_policy_analysis import (
    build_ranked_scores,
    load_race_reasoning,
    load_thesis,
    split_ids,
)
from .pre_only_switch_policy import OUT


ROOT = Path(__file__).resolve().parents[2]
CANDIDATE_MATRIX = ROOT / "outputs/win5_candidate_rule_search/candidate_combo_rule_matrix_2023_2025.csv"
STRICT_RACE_EVAL = OUT / "backtest_strict_pre_only_with_pre2023_training.csv"
STRICT_SCORES = OUT / "strict_pre_only_with_pre2023_training_scores.csv"
FULL_DAY_DETAIL = OUT / "full_win5_pre2023_training_day_detail.csv"
PREVIOUS_BEST_MODEL = "segment_surface_distance_market_score"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit previous high-accuracy model and evaluate strict high-model policies.")
    parser.add_argument("--output-dir", default=str(OUT))
    args = parser.parse_args(argv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    audit = build_provenance_audit()
    audit.to_csv(out_dir / "high_model_provenance_audit.csv", index=False)
    (out_dir / "high_model_provenance_audit.md").write_text(render_audit(audit), encoding="utf-8")

    race_eval = load_strict_race_eval()
    scores = load_strict_scores()
    thesis = load_thesis(out_dir)
    race_reasoning = load_race_reasoning(out_dir)
    ranked = build_ranked_scores(scores, thesis)
    strict_detail = build_strict_high_detail(race_eval, ranked, race_reasoning)
    strict_summary = summarize_race_detail(strict_detail)
    full_detail = build_full_win5_detail(strict_detail)
    full_summary = summarize_full_detail(full_detail)

    old_detail = load_old_previous_best_detail(race_eval)
    old_summary = summarize_old_previous_best(old_detail)
    current_baseline = summarize_current_strict_baseline()
    comparison = build_comparison(strict_summary, full_summary, old_summary, current_baseline)

    strict_detail.to_csv(out_dir / "backtest_strict_high_model.csv", index=False)
    comparison.to_csv(out_dir / "backtest_strict_high_model_summary.csv", index=False)
    full_detail.to_csv(out_dir / "strict_high_model_full_win5_detail.csv", index=False)
    (out_dir / "backtest_strict_high_model.md").write_text(
        render_high_model_report(audit, comparison, strict_summary, full_summary, strict_detail),
        encoding="utf-8",
    )

    protection = build_protection_reports(strict_detail, ranked, full_detail)
    protection["detail"].to_csv(out_dir / "high_model_reasoning_protection_detail.csv", index=False)
    protection["summary"].to_csv(out_dir / "high_model_reasoning_protection_summary.csv", index=False)
    (out_dir / "high_model_reasoning_protection.md").write_text(protection["markdown"], encoding="utf-8")

    print(f"wrote {out_dir / 'backtest_strict_high_model.md'}")
    print(f"wrote {out_dir / 'high_model_reasoning_protection.md'}")
    return 0


def build_provenance_audit() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    if CANDIDATE_MATRIX.exists():
        cols = pd.read_csv(CANDIDATE_MATRIX, nrows=0).columns.tolist()
        suspicious = [c for c in cols if is_suspicious_col(c)]
        rows.append(
            {
                "artifact": str(CANDIDATE_MATRIX),
                "artifact_type": "input_matrix",
                "score_column": PREVIOUS_BEST_MODEL,
                "exists": PREVIOUS_BEST_MODEL in cols,
                "uses_market_or_current_odds": any(c in cols for c in ["current_popularity", "current_win_odds"])
                or "market" in PREVIOUS_BEST_MODEL,
                "result_label_columns_present": "|".join([c for c in cols if c in ["finish_position", "is_winner", "actual_finish_position", "payout"]]),
                "suspicious_columns": "|".join(suspicious[:80]),
                "period_artifact_risk": "high",
                "live_valid_class": "not_live_valid",
                "reason": "historical candidate matrix contains current market columns and result labels; score name is market-based and not proven pre-bet live-valid",
            }
        )
    else:
        rows.append(
            {
                "artifact": str(CANDIDATE_MATRIX),
                "artifact_type": "input_matrix",
                "score_column": PREVIOUS_BEST_MODEL,
                "exists": False,
                "uses_market_or_current_odds": True,
                "result_label_columns_present": "",
                "suspicious_columns": "",
                "period_artifact_risk": "unknown",
                "live_valid_class": "unknown",
                "reason": "candidate matrix not found",
            }
        )
    for path in [
        ROOT / "src/reasoning/report_writer.py",
        ROOT / "src/reasoning/rolling_backtest.py",
        ROOT / "src/reasoning/strict_walk_forward.py",
        ROOT / "scripts/analyze_win5_candidate_budget_tradeoff.py",
    ]:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        markers = [m for m in [PREVIOUS_BEST_MODEL, "current_popularity", "current_win_odds", "finish_position", "is_winner", "period"] if m in text]
        rows.append(
            {
                "artifact": str(path),
                "artifact_type": "script",
                "score_column": PREVIOUS_BEST_MODEL if PREVIOUS_BEST_MODEL in text else "",
                "exists": True,
                "uses_market_or_current_odds": any(m in markers for m in ["current_popularity", "current_win_odds"]) or PREVIOUS_BEST_MODEL in text,
                "result_label_columns_present": "|".join([m for m in markers if m in ["finish_position", "is_winner"]]),
                "suspicious_columns": "|".join(markers),
                "period_artifact_risk": "high" if "period" in markers or PREVIOUS_BEST_MODEL in text else "medium",
                "live_valid_class": "not_live_valid" if any(m in markers for m in ["current_popularity", "current_win_odds", PREVIOUS_BEST_MODEL]) else "unknown",
                "reason": "script references market/current columns or previous_best market score; no fetched_at-before-post guarantee found",
            }
        )
    return pd.DataFrame(rows)


def is_suspicious_col(col: str) -> bool:
    c = col.lower()
    keys = ["finish", "winner", "is_win", "payout", "payoff", "result", "odds", "popularity", "market"]
    return any(k in c for k in keys)


def load_strict_race_eval() -> pd.DataFrame:
    if not STRICT_RACE_EVAL.exists():
        raise FileNotFoundError(f"{STRICT_RACE_EVAL} not found. Run python -m src.reasoning.pre2023_training_analysis first.")
    df = pd.read_csv(STRICT_RACE_EVAL, dtype={"race_id": str, "winner_horse_id": str})
    return df[df["score_set"].eq("strict_pre_only_all_past_train")].copy()


def load_strict_scores() -> pd.DataFrame:
    if not STRICT_SCORES.exists():
        raise FileNotFoundError(f"{STRICT_SCORES} not found. Run python -m src.reasoning.pre2023_training_analysis first.")
    df = pd.read_csv(STRICT_SCORES, dtype={"race_id": str, "horse_id": str})
    df = df[df["score_set"].eq("strict_pre_only_all_past_train")].copy()
    return df


def build_strict_high_detail(race_eval: pd.DataFrame, ranked: pd.DataFrame, race_reasoning: pd.DataFrame) -> pd.DataFrame:
    features = build_race_features(ranked, race_reasoning)
    detail = race_eval.merge(features, on="race_id", how="left")
    for n in [3, 5, 7, 8]:
        detail[f"strict_high_top{n}_count"] = n
        detail[f"strict_high_top{n}_hit"] = detail[f"top{n}_hit"].astype(bool)
    detail["confidence_policy_ids"] = detail.apply(confidence_policy_ids, axis=1)
    detail["confidence_policy_count"] = detail["confidence_policy_ids"].map(lambda x: len(split_ids(x)))
    detail["confidence_policy_hit"] = detail.apply(lambda r: str(r["winner_horse_id"]) in set(split_ids(r["confidence_policy_ids"])), axis=1)
    detail["do_not_drop_slim_ids"] = detail.apply(lambda r: do_not_drop_slim_ids(r, ranked), axis=1)
    detail["do_not_drop_slim_count"] = detail["do_not_drop_slim_ids"].map(lambda x: len(split_ids(x)))
    detail["do_not_drop_slim_hit"] = detail.apply(lambda r: str(r["winner_horse_id"]) in set(split_ids(r["do_not_drop_slim_ids"])), axis=1)
    detail["reasoning_protection_ids"] = detail.apply(reasoning_protection_ids, axis=1)
    detail["reasoning_protection_count"] = detail["reasoning_protection_ids"].map(lambda x: len(split_ids(x)))
    detail["reasoning_protection_hit"] = detail.apply(lambda r: str(r["winner_horse_id"]) in set(split_ids(r["reasoning_protection_ids"])), axis=1)
    detail["high_model_top5_miss"] = ~detail["top5_hit"].astype(bool)
    detail["top5_to_top7_rescue_possible"] = detail["high_model_top5_miss"] & detail["top7_hit"].astype(bool)
    detail["top5_to_top8_rescue_possible"] = detail["high_model_top5_miss"] & detail["top8_hit"].astype(bool)
    return detail


def build_race_features(ranked: pd.DataFrame, race_reasoning: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for race_id, g in ranked.groupby("race_id", sort=False):
        w = g.sort_values("pre_rank")
        vals = w["selected_pre_score"].astype(float).tolist()
        top45 = w[w["pre_rank"].between(4, 5)]
        outside5 = w[w["pre_rank"].between(6, 8)]
        rows.append(
            {
                "race_id": str(race_id),
                "top1_top3_gap": score_at(vals, 1) - score_at(vals, 3),
                "top3_top5_gap": score_at(vals, 3) - score_at(vals, 5),
                "top5_top7_gap": score_at(vals, 5) - score_at(vals, 7),
                "score_entropy": entropy(vals[:8]),
                "top4_5_max_scenario_fit": float(top45["scenario_fit_score"].max()) if not top45.empty else 0.0,
                "top4_5_max_win_path_count": int(top45["win_path_count"].max()) if not top45.empty else 0,
                "top4_5_min_fragility": float(top45["fragility_score"].min()) if not top45.empty else 0.0,
                "outside5_max_scenario_fit": float(outside5["scenario_fit_score"].max()) if not outside5.empty else 0.0,
                "outside5_max_win_path_count": int(outside5["win_path_count"].max()) if not outside5.empty else 0,
                "outside5_min_fragility": float(outside5["fragility_score"].min()) if not outside5.empty else 0.0,
            }
        )
    out = pd.DataFrame(rows)
    if not race_reasoning.empty:
        cols = ["race_id", "decision_type", "scenario_conflict_score", "favorite_fragility_score"]
        out = out.merge(race_reasoning[[c for c in cols if c in race_reasoning.columns]].drop_duplicates("race_id"), on="race_id", how="left")
    for c in ["scenario_conflict_score", "favorite_fragility_score"]:
        out[c] = pd.to_numeric(out.get(c), errors="coerce").fillna(0.0)
    return out


def confidence_policy_ids(r: pd.Series) -> str:
    safe_top3 = (
        pd.to_numeric(r.get("top1_top3_gap"), errors="coerce") >= 0.18
        and pd.to_numeric(r.get("scenario_conflict_score"), errors="coerce") <= 0.55
        and pd.to_numeric(r.get("favorite_fragility_score"), errors="coerce") <= 0.45
        and pd.to_numeric(r.get("top4_5_max_scenario_fit"), errors="coerce") < 0.70
        and pd.to_numeric(r.get("top4_5_max_win_path_count"), errors="coerce") < 2
    )
    if safe_top3:
        return str(r["top3_ids"])
    expand_top7 = (
        pd.to_numeric(r.get("top5_top7_gap"), errors="coerce") <= 0.04
        and (
            pd.to_numeric(r.get("outside5_max_scenario_fit"), errors="coerce") >= 0.70
            or pd.to_numeric(r.get("outside5_max_win_path_count"), errors="coerce") >= 3
        )
        and pd.to_numeric(r.get("outside5_min_fragility"), errors="coerce") <= 0.12
    )
    if expand_top7:
        return str(r["top7_ids"])
    return str(r["top5_ids"])


def do_not_drop_slim_ids(r: pd.Series, ranked: pd.DataFrame) -> str:
    g = ranked[ranked["race_id"].eq(str(r["race_id"]))].sort_values("pre_rank")
    keep = g[g["pre_rank"].le(5)].copy()
    protect = g[
        g["pre_rank"].between(6, 8)
        & (
            (g["scenario_fit_score"] >= 0.72)
            | (g["win_path_count"] >= 3)
            | ((g["final_decision"].isin(["core", "backup"])) & (g["fragility_score"] <= 0.10))
        )
    ].copy()
    out = pd.concat([keep, protect]).drop_duplicates("horse_id").sort_values("pre_rank").head(7)
    return "|".join(out["horse_id"].astype(str).tolist())


def reasoning_protection_ids(r: pd.Series) -> str:
    trim_allowed = (
        str(r.get("class_group", "")) != "g2_g3"
        and str(r.get("distance_group", "")) == "sprint"
        and pd.to_numeric(r.get("top4_5_max_scenario_fit"), errors="coerce") < 0.70
        and pd.to_numeric(r.get("top4_5_max_win_path_count"), errors="coerce") < 2
        and pd.to_numeric(r.get("scenario_conflict_score"), errors="coerce") < 0.70
    )
    return str(r["top3_ids"] if trim_allowed else r["top5_ids"])


def summarize_race_detail(detail: pd.DataFrame) -> pd.DataFrame:
    rows = []
    variants = {
        "strict_high_model_top3": ("strict_high_top3_hit", "strict_high_top3_count"),
        "strict_high_model_top5": ("strict_high_top5_hit", "strict_high_top5_count"),
        "strict_high_model_top7": ("strict_high_top7_hit", "strict_high_top7_count"),
        "strict_high_model_top8": ("strict_high_top8_hit", "strict_high_top8_count"),
        "strict_high_confidence_policy": ("confidence_policy_hit", "confidence_policy_count"),
        "strict_high_do_not_drop_slim": ("do_not_drop_slim_hit", "do_not_drop_slim_count"),
        "strict_high_reasoning_protection": ("reasoning_protection_hit", "reasoning_protection_count"),
    }
    for variant, (hit_col, count_col) in variants.items():
        rows.append(race_summary_row(detail, variant, "ALL", hit_col, count_col))
        for year, g in detail.groupby("year"):
            rows.append(race_summary_row(g, variant, str(int(year)), hit_col, count_col))
        for surface, g in detail.groupby("surface"):
            rows.append(race_summary_row(g, variant, f"surface:{surface}", hit_col, count_col))
        for dist, g in detail.groupby("distance_group"):
            rows.append(race_summary_row(g, variant, f"distance:{dist}", hit_col, count_col))
        for cls, g in detail.groupby("class_group"):
            rows.append(race_summary_row(g, variant, f"class:{cls}", hit_col, count_col))
    return pd.DataFrame(rows)


def race_summary_row(g: pd.DataFrame, variant: str, segment: str, hit_col: str, count_col: str) -> dict[str, object]:
    return {
        "variant": variant,
        "segment": segment,
        "races": int(len(g)),
        "race_hit_rate": float(g[hit_col].astype(bool).mean()) if len(g) else np.nan,
        "avg_count": float(pd.to_numeric(g[count_col], errors="coerce").mean()) if len(g) else np.nan,
        "hit_rate_per_count": float(g[hit_col].astype(bool).mean() / pd.to_numeric(g[count_col], errors="coerce").mean()) if len(g) else np.nan,
    }


def build_full_win5_detail(detail: pd.DataFrame) -> pd.DataFrame:
    variants = {
        "strict_high_model_top3": ("strict_high_top3_hit", "strict_high_top3_count"),
        "strict_high_model_top5": ("strict_high_top5_hit", "strict_high_top5_count"),
        "strict_high_model_top7": ("strict_high_top7_hit", "strict_high_top7_count"),
        "strict_high_model_top8": ("strict_high_top8_hit", "strict_high_top8_count"),
        "strict_high_confidence_policy": ("confidence_policy_hit", "confidence_policy_count"),
        "strict_high_do_not_drop_slim": ("do_not_drop_slim_hit", "do_not_drop_slim_count"),
        "strict_high_reasoning_protection": ("reasoning_protection_hit", "reasoning_protection_count"),
    }
    rows = []
    for date, g in detail.groupby("race_date"):
        if len(g) != 5:
            continue
        for variant, (hit_col, count_col) in variants.items():
            counts = pd.to_numeric(g[count_col], errors="coerce").fillna(0).astype(int).tolist()
            rows.append(
                {
                    "race_date": date,
                    "year": int(g["year"].iloc[0]),
                    "variant": variant,
                    "hit_day": bool(g[hit_col].astype(bool).all()),
                    "selected_count_product": product(counts),
                    "selected_counts": "|".join(map(str, counts)),
                    "pre_top5_hit_day": bool(g["top5_hit"].astype(bool).all()),
                }
            )
    return pd.DataFrame(rows)


def summarize_full_detail(day: pd.DataFrame) -> pd.DataFrame:
    base = day[day["variant"].eq("strict_high_model_top5")].set_index("race_date")["hit_day"].to_dict()
    rows = []
    top5_total = day[day["variant"].eq("strict_high_model_top5")]["selected_count_product"].sum()
    for variant, g in day.groupby("variant"):
        rows.append(full_summary_row(g, variant, "ALL", base, top5_total))
        for year, gy in g.groupby("year"):
            year_base = day[day["variant"].eq("strict_high_model_top5") & day["year"].eq(year)].set_index("race_date")["hit_day"].to_dict()
            year_total = day[day["variant"].eq("strict_high_model_top5") & day["year"].eq(year)]["selected_count_product"].sum()
            rows.append(full_summary_row(gy, variant, str(int(year)), year_base, year_total))
    return pd.DataFrame(rows)


def full_summary_row(g: pd.DataFrame, variant: str, segment: str, base: dict[str, bool], base_total: float) -> dict[str, object]:
    tickets = pd.to_numeric(g["selected_count_product"], errors="coerce")
    return {
        "variant": variant,
        "segment": segment,
        "full_win5_days": int(len(g)),
        "hit_days": int(g["hit_day"].astype(bool).sum()),
        "hit_day_rate": float(g["hit_day"].astype(bool).mean()) if len(g) else np.nan,
        "avg_ticket_count": float(tickets.mean()) if len(g) else np.nan,
        "total_ticket_count": int(tickets.sum()),
        "ticket_reduction_rate_vs_strict_top5": 1.0 - float(tickets.sum()) / float(base_total) if base_total else np.nan,
        "missed_days_vs_strict_top5": int(sum(bool(base.get(str(r["race_date"]), False)) and not bool(r["hit_day"]) for _, r in g.iterrows())),
        "rescued_days_vs_strict_top5": int(sum((not bool(base.get(str(r["race_date"]), False))) and bool(r["hit_day"]) for _, r in g.iterrows())),
    }


def load_old_previous_best_detail(strict_race_eval: pd.DataFrame) -> pd.DataFrame:
    parts = []
    meta = strict_race_eval[["race_id", "race_date", "year"]].drop_duplicates("race_id")
    for year in [2023, 2024, 2025]:
        p = OUT / f"backtest_prev_miss_adaptive_{year}.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p, dtype={"race_id": str, "winner_horse_id": str})
        df["year_from_file"] = year
        parts.append(df)
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True).merge(meta, on="race_id", how="left", suffixes=("", "_strict"))
    return out


def summarize_old_previous_best(old: pd.DataFrame) -> pd.DataFrame:
    if old.empty:
        return pd.DataFrame()
    rows = []
    for segment, g in [("ALL", old)] + [(str(int(y)), gy) for y, gy in old.groupby("year") if not pd.isna(y)]:
        rows.append(
            {
                "variant": "old_previous_best_top5_reference",
                "segment": segment,
                "races": int(len(g)),
                "race_hit_rate": float(g["prev_top5_hit"].astype(bool).mean()) if len(g) else np.nan,
                "avg_count": 5.0,
                "hit_rate_per_count": float(g["prev_top5_hit"].astype(bool).mean() / 5.0) if len(g) else np.nan,
                "live_valid_class": "not_live_valid",
            }
        )
        rows.append(
            {
                "variant": "old_previous_best_top3_reference",
                "segment": segment,
                "races": int(len(g)),
                "race_hit_rate": float(g["prev_top3_hit"].astype(bool).mean()) if len(g) else np.nan,
                "avg_count": 3.0,
                "hit_rate_per_count": float(g["prev_top3_hit"].astype(bool).mean() / 3.0) if len(g) else np.nan,
                "live_valid_class": "not_live_valid",
            }
        )
    return pd.DataFrame(rows)


def summarize_current_strict_baseline() -> pd.DataFrame:
    if not FULL_DAY_DETAIL.exists():
        return pd.DataFrame()
    day = pd.read_csv(FULL_DAY_DETAIL)
    if "variant" not in day.columns:
        return pd.DataFrame()
    rows = []
    for variant in ["pre_rolling_top5_current", "switch_policy_v4_all_past_train", "pre_rolling_top5_all_past_train"]:
        g = day[day["variant"].eq(variant)].copy()
        if g.empty:
            continue
        tickets = pd.to_numeric(g["selected_count_product"], errors="coerce")
        rows.append(
            {
                "level": "full_win5_reference",
                "variant": variant,
                "segment": "ALL",
                "races": int(len(g)),
                "race_hit_rate": float(g["hit_day"].astype(bool).mean()),
                "avg_count": float(tickets.mean()),
                "hit_rate_per_count": float(g["hit_day"].astype(bool).mean() / tickets.mean()) if tickets.mean() else np.nan,
                "hit_days": int(g["hit_day"].astype(bool).sum()),
                "total_ticket_count": int(tickets.sum()),
                "missed_days_vs_strict_top5": np.nan,
                "rescued_days_vs_strict_top5": np.nan,
                "live_valid_class": "live_valid_pre_only",
            }
        )
    return pd.DataFrame(rows)


def build_comparison(strict_summary: pd.DataFrame, full_summary: pd.DataFrame, old_summary: pd.DataFrame, current_baseline: pd.DataFrame) -> pd.DataFrame:
    race_overall = strict_summary[strict_summary["segment"].eq("ALL")].copy()
    race_overall["level"] = "race"
    full_overall = full_summary[full_summary["segment"].eq("ALL")].copy()
    full_overall = full_overall.rename(columns={"hit_day_rate": "race_hit_rate", "avg_ticket_count": "avg_count"})
    full_overall["races"] = full_overall["full_win5_days"]
    full_overall["hit_rate_per_count"] = full_overall["race_hit_rate"] / full_overall["avg_count"]
    full_overall["level"] = "full_win5"
    old = old_summary[old_summary["segment"].eq("ALL")].copy() if not old_summary.empty else pd.DataFrame()
    if not old.empty:
        old["level"] = "race_reference"
    cols = ["level", "variant", "segment", "races", "race_hit_rate", "avg_count", "hit_rate_per_count", "hit_days", "avg_ticket_count", "total_ticket_count", "missed_days_vs_strict_top5", "rescued_days_vs_strict_top5", "live_valid_class"]
    all_rows = pd.concat([old, current_baseline, race_overall, full_overall], ignore_index=True, sort=False)
    return all_rows[[c for c in cols if c in all_rows.columns]]


def build_protection_reports(detail: pd.DataFrame, ranked: pd.DataFrame, full_detail: pd.DataFrame) -> dict[str, object]:
    rows = []
    for _, r in detail.iterrows():
        for variant, ids_col, hit_col, count_col in [
            ("strict_high_model_top5", "top5_ids", "top5_hit", None),
            ("confidence_policy", "confidence_policy_ids", "confidence_policy_hit", "confidence_policy_count"),
            ("do_not_drop_slim", "do_not_drop_slim_ids", "do_not_drop_slim_hit", "do_not_drop_slim_count"),
            ("reasoning_protection", "reasoning_protection_ids", "reasoning_protection_hit", "reasoning_protection_count"),
        ]:
            count = 5 if count_col is None else int(r[count_col])
            rows.append(
                {
                    "race_id": r["race_id"],
                    "race_date": r["race_date"],
                    "year": r["year"],
                    "race_name": r["race_name"],
                    "variant": variant,
                    "selected_horse_ids": r[ids_col],
                    "count": count,
                    "hit": bool(r[hit_col]),
                    "top5_hit": bool(r["top5_hit"]),
                    "rescued_vs_top5": bool((not r["top5_hit"]) and r[hit_col]),
                    "missed_vs_top5": bool(r["top5_hit"] and not r[hit_col]),
                    "top1_top3_gap": r.get("top1_top3_gap"),
                    "top3_top5_gap": r.get("top3_top5_gap"),
                    "scenario_conflict_score": r.get("scenario_conflict_score"),
                    "favorite_fragility_score": r.get("favorite_fragility_score"),
                    "outside5_max_scenario_fit": r.get("outside5_max_scenario_fit"),
                    "outside5_max_win_path_count": r.get("outside5_max_win_path_count"),
                }
            )
    protection = pd.DataFrame(rows)
    summary = protection.groupby("variant").agg(
        races=("race_id", "count"),
        race_hit_rate=("hit", "mean"),
        avg_count=("count", "mean"),
        rescued_vs_top5=("rescued_vs_top5", "sum"),
        missed_vs_top5=("missed_vs_top5", "sum"),
    ).reset_index()
    full = summarize_full_detail(full_detail)
    md = "\n".join(
        [
            "# High Model Reasoning Protection",
            "",
            "Reasoning is used as protection / rescue metadata only; it does not replace the strict high-model ranking.",
            "",
            "## Race Level",
            "",
            summary.to_markdown(index=False),
            "",
            "## Full WIN5",
            "",
            full[full["segment"].eq("ALL")].to_markdown(index=False),
            "",
            "## Missed vs strict high top5",
            "",
            protection[protection["missed_vs_top5"].astype(bool)].head(50).to_markdown(index=False)
            if protection["missed_vs_top5"].any()
            else "- None for listed protection policies.",
        ]
    )
    return {"detail": protection, "summary": summary, "markdown": md}


def render_audit(df: pd.DataFrame) -> str:
    verdict = "not_live_valid" if df["live_valid_class"].astype(str).eq("not_live_valid").any() else "unknown"
    return "\n".join(
        [
            "# High Accuracy Model Provenance Audit",
            "",
            "## Verdict",
            "",
            f"- previous_best_model: `{PREVIOUS_BEST_MODEL}`",
            f"- live_valid_class: `{verdict}`",
            "- Operational evaluations must not use this previous_best market score as a live-valid baseline.",
            "- It remains useful only as a historical/reference upper bound until a pre-bet market snapshot provenance is proven.",
            "",
            "## Evidence",
            "",
            df.to_markdown(index=False),
        ]
    )


def render_high_model_report(audit: pd.DataFrame, comparison: pd.DataFrame, strict_summary: pd.DataFrame, full_summary: pd.DataFrame, detail: pd.DataFrame) -> str:
    old_class = audit["live_valid_class"].astype(str).mode().iloc[0] if not audit.empty else "unknown"
    race_overall = strict_summary[strict_summary["segment"].eq("ALL")]
    by_year = strict_summary[strict_summary["segment"].astype(str).str.fullmatch(r"\d{4}", na=False)]
    by_surface = strict_summary[strict_summary["segment"].astype(str).str.startswith("surface:", na=False)]
    by_distance = strict_summary[strict_summary["segment"].astype(str).str.startswith("distance:", na=False)]
    by_class = strict_summary[strict_summary["segment"].astype(str).str.startswith("class:", na=False)]
    full_overall = full_summary[full_summary["segment"].eq("ALL")]
    top5_miss = detail[~detail["top5_hit"].astype(bool)]
    top7_rescue = int((top5_miss["top7_hit"]).sum())
    top8_rescue = int((top5_miss["top8_hit"]).sum())
    return "\n".join(
        [
            "# Strict High Model Backtest",
            "",
            "## Previous Best Model",
            "",
            f"- previous_best_model: `{PREVIOUS_BEST_MODEL}`",
            f"- provenance verdict: `{old_class}`",
            "- Reason: market/current odds columns and result labels exist in the historical matrix; no pre-bet fetched_at proof.",
            "",
            "## Overall Comparison",
            "",
            comparison.to_markdown(index=False),
            "",
            "## Strict High Model Race Level",
            "",
            race_overall.to_markdown(index=False),
            "",
            "## Strict High Model Full WIN5",
            "",
            full_overall.to_markdown(index=False),
            "",
            "## By Year",
            "",
            by_year.to_markdown(index=False),
            "",
            "## By Surface",
            "",
            by_surface.to_markdown(index=False),
            "",
            "## By Distance Group",
            "",
            by_distance.to_markdown(index=False),
            "",
            "## By Class Group",
            "",
            by_class.to_markdown(index=False),
            "",
            "## Top5 Miss Recovery Capacity",
            "",
            f"- strict_high_model_top5_miss_races: {len(top5_miss)}",
            f"- recoverable_by_top7: {top7_rescue} ({top7_rescue / len(top5_miss):.3f})" if len(top5_miss) else "- recoverable_by_top7: NA",
            f"- recoverable_by_top8: {top8_rescue} ({top8_rescue / len(top5_miss):.3f})" if len(top5_miss) else "- recoverable_by_top8: NA",
            "",
            "## Final Judgment",
            "",
            "- The old high-accuracy previous_best_top5 should not be treated as operationally live-valid.",
            "- The live-valid operational main model should be the strict pre-only all-past high model unless a timestamped pre-bet market snapshot is supplied.",
            "- Reasoning is not promoted to the main ranking model; it is used for protection, top5-tail preservation, and top7/top8 rescue decisions.",
        ]
    )


def score_at(vals: list[float], n: int) -> float:
    return float(vals[n - 1]) if len(vals) >= n else np.nan


def entropy(vals: list[float]) -> float:
    arr = np.array(vals, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return np.nan
    arr = arr - arr.min() + 1e-9
    p = arr / arr.sum() if arr.sum() else np.ones_like(arr) / len(arr)
    return float(-(p * np.log(p)).sum())


def product(values: list[int]) -> int:
    return int(reduce(mul, values, 1)) if values else 0


if __name__ == "__main__":
    raise SystemExit(main())
