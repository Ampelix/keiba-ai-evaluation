from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Iterable

import pandas as pd

from .report_writer import PREVIOUS_BEST_MODEL_NAME


ROOT = Path(__file__).resolve().parents[2]


CANDIDATE_MODELS = [
    ("segment_surface_distance_market_score", "score", False),
    ("tree_market_score", "score", False),
    ("active_model_score", "score", False),
    ("active_model_rank", "rank", True),
    ("logistic_market_score", "score", False),
    ("logistic_market_rank", "rank", True),
    ("market_rule_score", "score", False),
    ("logistic_pre_race_score", "score", False),
    ("logistic_pre_race_rank", "rank", True),
    ("tree_pre_race_score", "score", False),
    ("global_pre_race_score", "score", False),
    ("segment_surface_distance_pre_race_score", "score", False),
    ("pre_race_rule_score", "score", False),
]


@dataclass(frozen=True)
class RuleSpec:
    name: str
    conflict_min: float | None = None
    fragility_min: float | None = None
    gap12_op: str | None = None
    gap12_threshold: float | None = None
    gap13_max: float | None = None
    outside_paths_min: int | None = None
    outside_fit_min: int | None = None
    overlap_prev3_max: int | None = None
    action: str = "top5"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Rolling 1-year walk-forward backtest for prev miss-risk adaptive policy.")
    ap.add_argument("--output-dir", default="outputs/reasoning")
    ap.add_argument("--min-train-race-count", type=int, default=50)
    ap.add_argument("--train-window-days", type=int, default=365)
    ap.add_argument("--start-year", type=int, default=2020)
    ap.add_argument("--end-year", type=int, default=2026)
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    race = load_race_level(output_dir, args.start_year, args.end_year)
    candidates, candidate_source = load_candidate_matrix()
    if not candidates.empty:
        race = race.merge(candidates[["race_id", "race_date"]].drop_duplicates(), on="race_id", how="left", suffixes=("", "_candidate"))
    race["race_date"] = pd.to_datetime(race.get("race_date"), errors="coerce")
    fallback_dates = pd.to_datetime(race["source_stem"].astype(str).str.slice(0, 8), format="%Y%m%d", errors="coerce")
    race["race_date"] = race["race_date"].fillna(fallback_dates)
    race = race.dropna(subset=["race_date"]).sort_values(["race_date", "race_id"]).reset_index(drop=True)

    model_metrics = build_model_race_metrics(candidates, race)
    rules = build_rule_grid()
    detail_rows = []
    for _, row in race.iterrows():
        target_date = row["race_date"]
        train_start = target_date - timedelta(days=args.train_window_days)
        train_mask = race["race_date"].ge(train_start) & race["race_date"].lt(target_date)
        train = race[train_mask].copy()
        enough_train = len(train) >= args.min_train_race_count
        selected_model = select_previous_model(train, model_metrics) if enough_train else PREVIOUS_BEST_MODEL_NAME
        selected_model_train_score = selected_model_train_top3(train, model_metrics, selected_model)
        selected_rule, allow_hybrid = select_rule(train, model_metrics, selected_model, rules) if enough_train else (RuleSpec("fallback_no_train", action="top5"), False)
        train_max = train["race_date"].max() if not train.empty else pd.NaT
        target = evaluate_target(row, model_metrics, selected_model, selected_rule, allow_hybrid, len(train), enough_train)
        target.update(
            {
                "train_start": train_start.date().isoformat(),
                "train_end": (target_date - timedelta(days=1)).date().isoformat(),
                "train_max_race_date": train_max.date().isoformat() if pd.notna(train_max) else "",
                "target_in_train_flag": bool(train["race_id"].astype(str).eq(str(row["race_id"])).any()),
                "same_day_in_train_flag": bool(train["race_date"].dt.normalize().eq(target_date.normalize()).any()) if not train.empty else False,
                "selected_model_train_score": selected_model_train_score,
                "selected_model_source_file": candidate_source,
            }
        )
        detail_rows.append(target)

    detail = pd.DataFrame(detail_rows)
    detail_path = output_dir / "rolling_1y_rule_selection_detail.csv"
    detail.to_csv(detail_path, index=False)

    summary = summarize(detail)
    summary_path = output_dir / "backtest_rolling_1y_adaptive.csv"
    summary.to_csv(summary_path, index=False)
    md_path = output_dir / "backtest_rolling_1y_adaptive.md"
    md_path.write_text(render_markdown(summary, detail, args), encoding="utf-8")
    write_leakage_audit(output_dir, detail, candidates, candidate_source, args)
    write_extended_outputs(output_dir, detail, candidates, candidate_source, args)
    print(f"wrote {summary_path}")
    print(f"wrote {detail_path}")
    print(f"wrote {md_path}")
    return 0


def load_race_level(output_dir: Path, start_year: int, end_year: int) -> pd.DataFrame:
    frames = []
    for path in sorted(output_dir.glob("backtest_prev_miss_adaptive_*.csv")):
        stem = path.stem.removeprefix("backtest_prev_miss_adaptive_")
        year = int(stem[:4]) if stem[:4].isdigit() else None
        if year is None or year < start_year or year > end_year:
            continue
        df = pd.read_csv(path)
        if df.empty:
            continue
        df["source_file"] = str(path)
        df["source_stem"] = stem
        df["year"] = year
        df["race_id"] = df["race_id"].astype(str)
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"No backtest_prev_miss_adaptive_*.csv found under {output_dir}")
    return pd.concat(frames, ignore_index=True).sort_values(["year", "race_id", "source_stem"]).drop_duplicates(["year", "race_id"], keep="last")


def load_candidate_matrix() -> tuple[pd.DataFrame, str]:
    paths = [
        ROOT / "outputs/win5_candidate_rule_search/candidate_combo_rule_matrix_2023_2025.csv",
        ROOT / "outputs/win5_2021_2025/win5_candidate_rule_search/candidate_combo_rule_matrix_2023_2025.csv",
    ]
    for path in paths:
        if path.exists():
            df = pd.read_csv(path)
            if {"race_id", "horse_id", "race_date"}.issubset(df.columns):
                df = df.copy()
                df["race_id"] = df["race_id"].astype(str)
                df["horse_id"] = df["horse_id"].astype(str)
                return df, str(path)
    return pd.DataFrame(), ""


def build_model_race_metrics(candidates: pd.DataFrame, race: pd.DataFrame) -> pd.DataFrame:
    if candidates.empty:
        return pd.DataFrame()
    winners = dict(zip(race["race_id"].astype(str), race["winner_horse_id"].astype(str)))
    rows = []
    for model, kind, ascending in CANDIDATE_MODELS:
        if model not in candidates.columns:
            continue
        for rid, group in candidates.groupby("race_id", sort=False):
            winner = winners.get(str(rid))
            if not winner:
                continue
            work = group.copy()
            work["_value"] = pd.to_numeric(work[model], errors="coerce")
            work = work.dropna(subset=["_value"])
            if work.empty:
                continue
            work = work.sort_values(["_value", "horse_id"], ascending=[ascending, True])
            order = work["horse_id"].astype(str).tolist()
            scores = []
            by_id = dict(zip(work["horse_id"].astype(str), work["_value"].astype(float)))
            for hid in order[:5]:
                raw = float(by_id.get(hid, 0.0))
                scores.append(-raw if kind == "rank" else raw)
            while len(scores) < 5:
                scores.append(0.0)
            rows.append(
                {
                    "race_id": str(rid),
                    "model": model,
                    "top1_hit": winner in set(order[:1]),
                    "top3_hit": winner in set(order[:3]),
                    "top5_hit": winner in set(order[:5]),
                    "top3_ids": "|".join(order[:3]),
                    "top5_ids": "|".join(order[:5]),
                    "prev_top1_top2_gap": scores[0] - scores[1],
                    "prev_top1_top3_gap": scores[0] - scores[2],
                    "prev_top3_top5_gap": scores[2] - scores[4],
                    "prev_top5_score_spread": scores[0] - scores[4],
                }
            )
    return pd.DataFrame(rows)


def select_previous_model(train: pd.DataFrame, model_metrics: pd.DataFrame) -> str:
    if train.empty or model_metrics.empty:
        return PREVIOUS_BEST_MODEL_NAME
    ids = set(train["race_id"].astype(str))
    m = model_metrics[model_metrics["race_id"].isin(ids)]
    if m.empty:
        return PREVIOUS_BEST_MODEL_NAME
    rows = []
    for model, group in m.groupby("model"):
        rows.append(
            {
                "model": model,
                "n": len(group),
                "top3": group["top3_hit"].astype(bool).mean(),
                "top5": group["top5_hit"].astype(bool).mean(),
                "eff": group["top3_hit"].astype(bool).mean() / 3.0,
            }
        )
    table = pd.DataFrame(rows)
    if table.empty:
        return PREVIOUS_BEST_MODEL_NAME
    return str(table.sort_values(["top3", "top5", "eff", "n"], ascending=False).iloc[0]["model"])


def selected_model_train_top3(train: pd.DataFrame, model_metrics: pd.DataFrame, model: str) -> float | None:
    if train.empty or model_metrics.empty:
        return None
    ids = set(train["race_id"].astype(str))
    m = model_metrics[model_metrics["race_id"].isin(ids) & model_metrics["model"].eq(model)]
    if m.empty:
        return None
    return float(m["top3_hit"].astype(bool).mean())


def build_rule_grid() -> list[RuleSpec]:
    rules = [RuleSpec("always_top5", action="top5")]
    for conflict in [0.58, 0.65, 0.70, 0.76]:
        rules.append(RuleSpec(f"conf>={conflict}_top5", conflict_min=conflict, action="top5"))
        for gap13 in [0.10, 0.15, 0.20, 0.30]:
            rules.append(RuleSpec(f"conf>={conflict}_gap13<={gap13}_top5", conflict_min=conflict, gap13_max=gap13, action="top5"))
            rules.append(RuleSpec(f"conf>={conflict}_gap13<={gap13}_hybrid", conflict_min=conflict, gap13_max=gap13, action="hybrid"))
        for paths in [4, 8, 10, 12]:
            rules.append(RuleSpec(f"conf>={conflict}_paths>={paths}_top5", conflict_min=conflict, outside_paths_min=paths, action="top5"))
        for overlap in [0, 1, 2]:
            rules.append(RuleSpec(f"conf>={conflict}_overlap<={overlap}_top5", conflict_min=conflict, overlap_prev3_max=overlap, action="top5"))
    for frag in [0.45, 0.70]:
        rules.append(RuleSpec(f"frag>={frag}_top5", fragility_min=frag, action="top5"))
    for paths in [4, 8, 10, 12]:
        for fit in [1, 2, 3, 4]:
            rules.append(RuleSpec(f"paths>={paths}_fit>={fit}_top5", outside_paths_min=paths, outside_fit_min=fit, action="top5"))
    return rules


def select_rule(train: pd.DataFrame, model_metrics: pd.DataFrame, model: str, rules: list[RuleSpec]) -> tuple[RuleSpec, bool]:
    if train.empty:
        return RuleSpec("fallback_no_train", action="top5"), False
    train_eval = attach_model_metrics(train, model_metrics, model)
    rows = []
    for rule in rules:
        mask = apply_rule(train_eval, rule)
        hit, count = adaptive_hit_count(train_eval, mask, rule.action)
        base3 = train_eval["rolling_top3_hit"].astype(bool)
        rows.append(
            {
                "rule": rule,
                "hit_rate": hit.mean(),
                "avg_count": count.mean(),
                "worsened": int((base3 & ~hit).sum()),
                "rescued": int(((~base3) & hit).sum()),
                "risk_count": int(mask.sum()),
            }
        )
    table = pd.DataFrame(rows)
    table = table[table["avg_count"].lt(5.0)]
    if table.empty:
        return RuleSpec("fallback_top5", action="top5"), False
    table["score"] = table["hit_rate"] - 0.02 * table["worsened"] + 0.005 * table["rescued"] - 0.01 * (table["avg_count"] - 3.0)
    best = table.sort_values(["score", "hit_rate", "avg_count"], ascending=[False, False, True]).iloc[0]
    train_eval = attach_model_metrics(train, model_metrics, model)
    top5_hit = train_eval["rolling_top5_hit"].astype(bool).mean()
    hybrid_hit = train_eval["hybrid_hit"].astype(bool).mean()
    allow_hybrid = hybrid_hit >= top5_hit
    rule = best["rule"]
    if rule.action == "hybrid" and not allow_hybrid:
        rule = RuleSpec(rule.name.replace("_hybrid", "_top5"), rule.conflict_min, rule.fragility_min, rule.gap12_op, rule.gap12_threshold, rule.gap13_max, rule.outside_paths_min, rule.outside_fit_min, rule.overlap_prev3_max, "top5")
    return rule, allow_hybrid


def attach_model_metrics(frame: pd.DataFrame, model_metrics: pd.DataFrame, model: str) -> pd.DataFrame:
    out = frame.copy()
    m = model_metrics[model_metrics["model"].eq(model)].copy() if not model_metrics.empty else pd.DataFrame()
    if m.empty:
        out["rolling_top3_hit"] = out["prev_top3_hit"].astype(bool)
        out["rolling_top5_hit"] = out["prev_top5_hit"].astype(bool)
        return out
    cols = ["race_id", "top3_hit", "top5_hit", "prev_top1_top2_gap", "prev_top1_top3_gap"]
    out = out.merge(m[cols], on="race_id", how="left", suffixes=("", "_rolling"))
    out["rolling_top3_hit"] = out["top3_hit"].fillna(out["prev_top3_hit"]).astype(bool)
    out["rolling_top5_hit"] = out["top5_hit"].fillna(out["prev_top5_hit"]).astype(bool)
    out["rolling_prev_top1_top2_gap"] = pd.to_numeric(out["prev_top1_top2_gap_rolling"], errors="coerce").fillna(pd.to_numeric(out["prev_top1_top2_gap"], errors="coerce"))
    out["rolling_prev_top1_top3_gap"] = pd.to_numeric(out["prev_top1_top3_gap_rolling"], errors="coerce").fillna(pd.to_numeric(out["prev_top1_top3_gap"], errors="coerce"))
    return out


def apply_rule(frame: pd.DataFrame, rule: RuleSpec) -> pd.Series:
    mask = pd.Series(True, index=frame.index)
    if rule.conflict_min is not None:
        mask &= pd.to_numeric(frame["scenario_conflict_score"], errors="coerce").fillna(0).ge(rule.conflict_min)
    if rule.fragility_min is not None:
        mask &= pd.to_numeric(frame["favorite_fragility_score"], errors="coerce").fillna(0).ge(rule.fragility_min)
    if rule.gap13_max is not None:
        col = "rolling_prev_top1_top3_gap" if "rolling_prev_top1_top3_gap" in frame.columns else "prev_top1_top3_gap"
        mask &= pd.to_numeric(frame[col], errors="coerce").fillna(999).lt(rule.gap13_max)
    if rule.outside_paths_min is not None:
        mask &= pd.to_numeric(frame["base_top3_outside_multi_win_path_count"], errors="coerce").fillna(0).ge(rule.outside_paths_min)
    if rule.outside_fit_min is not None:
        mask &= pd.to_numeric(frame["base_top3_outside_high_scenario_fit_count"], errors="coerce").fillna(0).ge(rule.outside_fit_min)
    if rule.overlap_prev3_max is not None:
        mask &= pd.to_numeric(frame["reasoning_top5_overlap_with_prev_top3"], errors="coerce").fillna(99).le(rule.overlap_prev3_max)
    return mask


def adaptive_hit_count(frame: pd.DataFrame, mask: pd.Series, action: str) -> tuple[pd.Series, pd.Series]:
    base_hit = frame["rolling_top3_hit"].astype(bool)
    base_count = pd.Series(3, index=frame.index, dtype="float64")
    if action == "hybrid":
        risk_hit = frame["hybrid_hit"].astype(bool)
        risk_count = pd.Series(5, index=frame.index, dtype="float64")
    else:
        risk_hit = frame["rolling_top5_hit"].astype(bool)
        risk_count = pd.Series(5, index=frame.index, dtype="float64")
    hit = base_hit.copy()
    count = base_count.copy()
    hit.loc[mask] = risk_hit.loc[mask]
    count.loc[mask] = risk_count.loc[mask]
    return hit, count


def evaluate_target(row: pd.Series, model_metrics: pd.DataFrame, model: str, rule: RuleSpec, allow_hybrid: bool, train_count: int, enough_train: bool) -> dict[str, object]:
    frame = pd.DataFrame([row])
    frame = attach_model_metrics(frame, model_metrics, model)
    miss_mask = apply_rule(frame, rule)
    rolling_top3_hit = bool(frame["rolling_top3_hit"].iloc[0])
    rolling_top5_hit = bool(frame["rolling_top5_hit"].iloc[0])
    hit, count = adaptive_hit_count(frame, miss_mask, rule.action)
    rolling_adaptive_hit = bool(hit.iloc[0])
    rolling_count = int(count.iloc[0])
    policy = "ROLLING_PREV_TOP3"
    if bool(miss_mask.iloc[0]):
        policy = "ROLLING_HYBRID_RESCUE" if rule.action == "hybrid" and allow_hybrid else "ROLLING_MISS_RISK_TOP5"
    return {
        "race_id": row["race_id"],
        "race_date": row["race_date"].date().isoformat(),
        "year": int(row["year"]),
        "winner_name": row.get("winner_name", ""),
        "train_race_count": train_count,
        "enough_train": enough_train,
        "selected_previous_model": model,
        "selected_rule": rule.name,
        "selected_rule_action": rule.action,
        "allow_hybrid": allow_hybrid,
        "rolling_miss_risk": bool(miss_mask.iloc[0]),
        "rolling_policy": policy,
        "rolling_top3_hit": rolling_top3_hit,
        "rolling_top5_hit": rolling_top5_hit,
        "rolling_adaptive_hit": rolling_adaptive_hit,
        "rolling_adaptive_count": rolling_count,
        "static_top3_hit": bool(row["prev_top3_hit"]),
        "static_top5_hit": bool(row["prev_top5_hit"]),
        "static_three_way_hit": bool(row["variant6_three_way_hit"]),
        "static_three_way_count": int(row["variant6_three_way_count"]),
        "static_v2_hit": bool(row["false_negative_rescue_v2_hit"]),
        "static_v2_count": int(row["false_negative_rescue_v2_count"]),
        "static_miss_top5_hit": bool(row["variant4_miss_to_prev_top5_hit"]),
        "static_miss_top5_count": int(row["variant4_miss_to_prev_top5_count"]),
        "static_miss_reasoning_hit": bool(row["variant3_miss_to_reasoning_hit"]),
        "static_miss_reasoning_count": int(row["variant3_miss_to_reasoning_count"]),
        "static_miss_hybrid_hit": bool(row["variant5_miss_to_hybrid_hit"]),
        "static_miss_hybrid_count": int(row["variant5_miss_to_hybrid_count"]),
    }


def summarize(detail: pd.DataFrame) -> pd.DataFrame:
    variants = [
        ("A_static_previous_best_top3", "static_top3_hit", None),
        ("B_static_previous_best_top5", "static_top5_hit", None),
        ("C_static_miss-risk_top5", "static_miss_top5_hit", "static_miss_top5_count"),
        ("D_static_current_three_way", "static_three_way_hit", "static_three_way_count"),
        ("E_static_v2_fixed", "static_v2_hit", "static_v2_count"),
        ("F_rolling_previous_best_top3", "rolling_top3_hit", None),
        ("G_rolling_previous_best_top5", "rolling_top5_hit", None),
        ("H_rolling_miss-risk_top5", "rolling_adaptive_hit", "rolling_adaptive_count"),
        ("I_rolling_adaptive_optional_hybrid", "rolling_adaptive_hit", "rolling_adaptive_count"),
    ]
    rows = []
    for year, group in list(detail.groupby("year", sort=True)) + [("ALL", detail)]:
        for variant, hit_col, count_col in variants:
            if variant == "H_rolling_miss-risk_top5":
                group2 = group.copy()
                hit, count = adaptive_hit_count_from_detail(group2, force_top5=True)
                rows.append(summary_row(year, variant, group2, hit, count))
            else:
                hit = group[hit_col].astype(bool)
                if count_col is None:
                    count = pd.Series(3 if "top3" in variant else 5, index=group.index, dtype="float64")
                else:
                    count = pd.to_numeric(group[count_col], errors="coerce").fillna(0)
                rows.append(summary_row(year, variant, group, hit, count))
    return pd.DataFrame(rows)


def adaptive_hit_count_from_detail(group: pd.DataFrame, force_top5: bool) -> tuple[pd.Series, pd.Series]:
    hit = group["rolling_top3_hit"].astype(bool).copy()
    count = pd.Series(3, index=group.index, dtype="float64")
    mask = group["rolling_miss_risk"].astype(bool)
    risk_hit = group["rolling_top5_hit"].astype(bool) if force_top5 else group["rolling_adaptive_hit"].astype(bool)
    hit.loc[mask] = risk_hit.loc[mask]
    count.loc[mask] = 5
    return hit, count


def summary_row(year: object, variant: str, group: pd.DataFrame, hit: pd.Series, count: pd.Series) -> dict[str, object]:
    base = group["static_top3_hit"].astype(bool)
    return {
        "year": year,
        "variant": variant,
        "races": int(len(group)),
        "hit_rate": float(hit.mean()) if len(hit) else 0.0,
        "avg_count": float(count.mean()) if len(count) else 0.0,
        "hit_rate_per_count": float(hit.mean() / count.mean()) if len(hit) and float(count.mean()) else 0.0,
        "rescued_vs_static_top3": int(((~base) & hit).sum()),
        "worsened_vs_static_top3": int((base & ~hit).sum()),
    }


def render_markdown(summary: pd.DataFrame, detail: pd.DataFrame, args: argparse.Namespace) -> str:
    model_dist = detail.groupby("selected_previous_model").agg(count=("race_id", "count"), hit_rate=("rolling_top3_hit", "mean")).reset_index()
    rule_dist = detail.groupby(["selected_rule", "selected_rule_action"]).agg(count=("race_id", "count"), miss_risk_races=("rolling_miss_risk", "sum"), adaptive_hit=("rolling_adaptive_hit", "mean")).reset_index()
    by_year_models = detail.groupby(["year", "selected_previous_model"]).size().reset_index(name="count")
    lines = [
        "# Rolling 1Y Adaptive Backtest",
        "",
        "## Rolling Setup",
        "",
        f"- train window length: {args.train_window_days} days",
        f"- min_train_race_count: {args.min_train_race_count}",
        f"- target years: {args.start_year}-{args.end_year}",
        "- no future leakage: each target race uses only races with race_date from target_date-365 through target_date-1.",
        "- if train_race_count is below minimum, rolling selection falls back to the fixed previous_best top3/top5 baseline.",
        "",
        "## Overall Comparison",
        "",
        summary[summary["year"].astype(str).eq("ALL")].to_markdown(index=False),
        "",
        "## By Year",
        "",
        summary[summary["year"].astype(str).ne("ALL")].to_markdown(index=False),
        "",
        "## Selected Previous Model Distribution",
        "",
        model_dist.to_markdown(index=False),
        "",
        "## Selected Previous Model Distribution By Year",
        "",
        by_year_models.to_markdown(index=False),
        "",
        "## Selected Miss-risk Rule Distribution",
        "",
        rule_dist.to_markdown(index=False),
        "",
        "## Rolling vs Static",
        "",
        rolling_judgment(summary),
    ]
    return "\n".join(lines)


def rolling_judgment(summary: pd.DataFrame) -> str:
    all_rows = summary[summary["year"].astype(str).eq("ALL")].set_index("variant")
    def get(v: str, c: str) -> float:
        return float(all_rows.loc[v, c]) if v in all_rows.index else 0.0
    return "\n".join(
        [
            f"- rolling_top3_hit={get('F_rolling_previous_best_top3','hit_rate'):.4f}, static_top3_hit={get('A_static_previous_best_top3','hit_rate'):.4f}.",
            f"- rolling_top5_hit={get('G_rolling_previous_best_top5','hit_rate'):.4f}, static_top5_hit={get('B_static_previous_best_top5','hit_rate'):.4f}.",
            f"- rolling_adaptive_hit={get('I_rolling_adaptive_optional_hybrid','hit_rate'):.4f}, avg_count={get('I_rolling_adaptive_optional_hybrid','avg_count'):.4f}.",
            "- Rolling is useful only if it beats static top3 while approaching static top5 with fewer average candidates and limited worsened_vs_static_top3.",
        ]
    )


def write_leakage_audit(output_dir: Path, detail: pd.DataFrame, candidates: pd.DataFrame, candidate_source: str, args: argparse.Namespace) -> None:
    suspicious_cols = suspicious_columns(candidates.columns if not candidates.empty else [])
    score_cols = [model for model, _, _ in CANDIDATE_MODELS if model in candidates.columns] if not candidates.empty else []
    rows = []
    for _, row in detail.iterrows():
        risk, reasons = leakage_risk(row, suspicious_cols, candidate_source)
        rows.append(
            {
                "target_race_id": row["race_id"],
                "target_race_date": row["race_date"],
                "train_start": row.get("train_start", ""),
                "train_end": row.get("train_end", ""),
                "train_race_count": row.get("train_race_count", 0),
                "train_max_race_date": row.get("train_max_race_date", ""),
                "target_in_train_flag": row.get("target_in_train_flag", False),
                "same_day_in_train_flag": row.get("same_day_in_train_flag", False),
                "selected_previous_model": row.get("selected_previous_model", ""),
                "selected_model_train_score": row.get("selected_model_train_score", ""),
                "selected_model_test_hit": row.get("rolling_top3_hit", False),
                "score_columns_used": "|".join(score_cols),
                "suspicious_columns": "|".join(suspicious_cols),
                "market_score_source": candidate_source or "NONE",
                "odds_source_timing": odds_source_timing(candidate_source),
                "selected_model_source_file": row.get("selected_model_source_file", ""),
                "leakage_risk_level": risk,
                "leakage_risk_reason": "; ".join(reasons),
            }
        )
    audit = pd.DataFrame(rows)
    audit_path = output_dir / "rolling_1y_leakage_audit.csv"
    audit.to_csv(audit_path, index=False)
    (output_dir / "rolling_1y_leakage_audit.md").write_text(render_leakage_markdown(audit, candidates, candidate_source, args), encoding="utf-8")


def suspicious_columns(columns: Iterable[str]) -> list[str]:
    exact = {
        "winner",
        "is_winner",
        "is_win",
        "finish_position",
        "actual_finish_position",
        "result",
        "payout",
        "payoff",
        "return",
        "dividend",
    }
    prefixes = [
        "winner_",
        "winning_",
        "actual_",
        "payout_",
        "payoff_",
        "result_",
    ]
    contains = [
        "winner",
        "payout",
        "payoff",
        "dividend",
    ]
    out = []
    for col in columns:
        c = str(col).lower()
        if c in exact or any(c.startswith(p) for p in prefixes) or any(p in c for p in contains):
            out.append(str(col))
    return out


def odds_source_timing(candidate_source: str) -> str:
    if not candidate_source:
        return "UNKNOWN: no candidate score source file was loaded"
    leakage_report = ROOT / "outputs/win5_feature_search/leakage_and_overfit_check_2023_2025.csv"
    if leakage_report.exists():
        return "current_popularity/current_win_odds; existing leakage report marks market features as market_only and available_before_bet=True, but final-odds provenance is not independently verified here"
    return "UNKNOWN: current_popularity/current_win_odds are used by market scores; source timing could not be verified"


def leakage_risk(row: pd.Series, suspicious_cols: list[str], candidate_source: str) -> tuple[str, list[str]]:
    reasons = []
    if bool(row.get("target_in_train_flag", False)):
        reasons.append("target race_id is present in the rolling train window")
    if bool(row.get("same_day_in_train_flag", False)):
        reasons.append("same-day races are present in the rolling train window")
    model = str(row.get("selected_previous_model", ""))
    year = int(row.get("year", 0) or 0)
    if suspicious_cols:
        reasons.append(f"candidate source contains result/label columns: {', '.join(suspicious_cols[:8])}")
    if model in {"tree_market_score", "logistic_market_score", "tree_pre_race_score", "logistic_pre_race_score"} and year in {2023, 2024}:
        reasons.append("selected ML score was generated by scripts/build_win5_single_win_ai.py with train years 2023-2024, so 2023/2024 rolling targets can be inside that score model's fit period")
    if model == "active_model_score":
        reasons.append("active_model_score provenance is blended/selected upstream and is not proven walk-forward in this audit")
    if model == PREVIOUS_BEST_MODEL_NAME:
        reasons.append("segment market score uses market features; source file is period-level 2023-2025 rather than a per-target regenerated walk-forward artifact")
    if not candidate_source:
        reasons.append("no candidate score source file was available")
    if bool(row.get("target_in_train_flag", False)) or bool(row.get("same_day_in_train_flag", False)):
        return "HIGH", reasons
    if any("inside that score model's fit period" in r for r in reasons):
        return "HIGH", reasons
    if suspicious_cols or not candidate_source:
        return "MEDIUM", reasons
    return "LOW", ["date window split is clean and no result-like columns were detected in the loaded score source"]


def render_leakage_markdown(audit: pd.DataFrame, candidates: pd.DataFrame, candidate_source: str, args: argparse.Namespace) -> str:
    risk_counts = audit["leakage_risk_level"].value_counts().rename_axis("risk").reset_index(name="count") if not audit.empty else pd.DataFrame()
    split_violations = {
        "target_in_train_count": int(audit["target_in_train_flag"].astype(bool).sum()) if not audit.empty else 0,
        "same_day_in_train_count": int(audit["same_day_in_train_flag"].astype(bool).sum()) if not audit.empty else 0,
        "train_end_not_before_target_count": int(
            (
                pd.to_datetime(audit["train_end"], errors="coerce")
                >= pd.to_datetime(audit["target_race_date"], errors="coerce")
            ).sum()
        )
        if not audit.empty
        else 0,
    }
    suspicious = suspicious_columns(candidates.columns if not candidates.empty else [])
    score_cols = [model for model, _, _ in CANDIDATE_MODELS if model in candidates.columns] if not candidates.empty else []
    high_rows = audit[audit["leakage_risk_level"].eq("HIGH")].head(20) if not audit.empty else pd.DataFrame()
    lines = [
        "# Rolling 1Y Leakage Audit",
        "",
        "## Split Audit",
        "",
        f"- train window length: {args.train_window_days} days",
        f"- min_train_race_count: {args.min_train_race_count}",
        f"- target_in_train_count: {split_violations['target_in_train_count']}",
        f"- same_day_in_train_count: {split_violations['same_day_in_train_count']}",
        f"- train_end_not_before_target_count: {split_violations['train_end_not_before_target_count']}",
        "",
        "## Score Source Audit",
        "",
        f"- candidate_score_source: {candidate_source or 'NONE'}",
        f"- score_columns_used: {', '.join(score_cols) if score_cols else 'NONE'}",
        f"- suspicious_columns_in_source: {', '.join(suspicious) if suspicious else 'NONE'}",
        f"- odds_source_timing: {odds_source_timing(candidate_source)}",
        "",
        "## Risk Counts",
        "",
        risk_counts.to_markdown(index=False) if not risk_counts.empty else "No rows.",
        "",
        "## High Risk Examples",
        "",
        high_rows[["target_race_id", "target_race_date", "selected_previous_model", "leakage_risk_reason"]].to_markdown(index=False)
        if not high_rows.empty
        else "No HIGH rows.",
        "",
        "## Judgment",
        "",
        leakage_judgment(audit, suspicious, candidate_source),
    ]
    return "\n".join(lines)


def leakage_judgment(audit: pd.DataFrame, suspicious: list[str], candidate_source: str) -> str:
    if audit.empty:
        return "- No audit rows were produced; rolling result is not trustable."
    date_clean = not audit["target_in_train_flag"].astype(bool).any() and not audit["same_day_in_train_flag"].astype(bool).any()
    high = int(audit["leakage_risk_level"].eq("HIGH").sum())
    lines = []
    lines.append(f"- Date split itself is {'clean' if date_clean else 'not clean'}: target race and same-day races are excluded from train.")
    if high:
        lines.append(f"- However, {high} rows are HIGH risk because selected score columns can come from period-level models/scores that were not regenerated walk-forward per target race.")
    if suspicious:
        lines.append("- The candidate source contains result labels (`finish_position`/`is_winner`). They are not used by rolling selection directly, but their coexistence means score provenance must be audited before treating results as live-trading evidence.")
    if candidate_source:
        lines.append("- Existing repository leakage report marks current odds/popularity as market-only and pre-bet available, but this audit does not independently prove those are not final odds.")
    lines.append("- Conclusion: the current high rolling result should be treated as a research diagnostic, not a fully reliable実運用評価, until previous-model score files are regenerated in a strict walk-forward manner.")
    return "\n".join(lines)


def write_extended_outputs(output_dir: Path, detail: pd.DataFrame, candidates: pd.DataFrame, candidate_source: str, args: argparse.Namespace) -> None:
    availability = build_year_availability(output_dir, candidates, candidate_source, args.start_year, args.end_year)
    availability_path = output_dir / "rolling_year_data_availability.md"
    availability_path.write_text(render_availability_markdown(availability), encoding="utf-8")

    comparable_years = set(availability.loc[availability["official_eval_allowed"], "year"].astype(int))
    diagnostic_years = set(availability.loc[~availability["official_eval_allowed"] & availability["joined_count"].gt(0), "year"].astype(int))
    ext_rows = []
    if comparable_years:
        official = detail[detail["year"].astype(int).isin(comparable_years)].copy()
        ext_rows.extend(summarize_extended(official, "ALL_OFFICIAL_ONLY"))
    if diagnostic_years:
        diag = detail[detail["year"].astype(int).isin(diagnostic_years)].copy()
        ext_rows.extend(summarize_extended(diag, "ALL_DIAGNOSTIC_ONLY"))
    ext_rows.extend(summarize_extended(detail, "ALL_WITH_DIAGNOSTIC"))
    for year, group in detail.groupby("year", sort=True):
        label = f"{int(year)}_{'official' if int(year) in comparable_years else 'diagnostic'}"
        ext_rows.extend(summarize_extended(group, label))
    extended = pd.DataFrame(ext_rows)
    extended_path = output_dir / "backtest_rolling_1y_adaptive_by_year_extended.csv"
    extended.to_csv(extended_path, index=False)

    audit = build_extended_audit(detail, candidates, candidate_source)
    audit_path = output_dir / "rolling_1y_by_year_extended_leakage_audit.csv"
    audit.to_csv(audit_path, index=False)

    md_path = output_dir / "backtest_rolling_1y_adaptive_by_year_extended.md"
    md_path.write_text(render_extended_markdown(extended, availability, detail, audit), encoding="utf-8")


def build_year_availability(output_dir: Path, candidates: pd.DataFrame, candidate_source: str, start_year: int, end_year: int) -> pd.DataFrame:
    rows = []
    candidate_years = {}
    if not candidates.empty and "race_date" in candidates.columns:
        tmp = candidates.copy()
        tmp["_year"] = pd.to_datetime(tmp["race_date"], errors="coerce").dt.year
        candidate_years = tmp.dropna(subset=["_year"]).groupby("_year")["race_id"].nunique().to_dict()
    candidate_cols = set(candidates.columns) if not candidates.empty else set()
    for year in range(start_year, end_year + 1):
        bt_path = output_dir / f"backtest_prev_miss_adaptive_{year}.csv"
        if year == 2026 and not bt_path.exists():
            bt_path = output_dir / "backtest_prev_miss_adaptive_20260606.csv"
        ans_path = output_dir / f"answers_from_db_{year}.csv"
        if year == 2026 and not ans_path.exists():
            ans_path = output_dir / "answers_from_db_20260606.csv"
        joined = 0
        has_reasoning = False
        if bt_path.exists():
            try:
                bt = pd.read_csv(bt_path, nrows=5)
                joined = len(pd.read_csv(bt_path, usecols=["race_id"])) if "race_id" in bt.columns else 0
                required = {
                    "scenario_conflict_score",
                    "favorite_fragility_score",
                    "base_top3_outside_multi_win_path_count",
                    "base_top3_outside_high_scenario_fit_count",
                    "reasoning_top5_overlap_with_prev_top3",
                    "prev_top3_hit",
                    "prev_top5_hit",
                    "reasoning_hit",
                    "hybrid_hit",
                }
                has_reasoning = required.issubset(set(bt.columns))
            except Exception:
                joined = 0
                has_reasoning = False
        answer_count = 0
        if ans_path.exists():
            try:
                answer_count = pd.read_csv(ans_path, usecols=["race_id"])["race_id"].nunique()
            except Exception:
                answer_count = 0
        has_segment = "segment_surface_distance_market_score" in candidate_cols and int(candidate_years.get(year, 0)) > 0
        has_tree = "tree_market_score" in candidate_cols and int(candidate_years.get(year, 0)) > 0
        has_logistic = "logistic_market_score" in candidate_cols and int(candidate_years.get(year, 0)) > 0
        has_pre = any(c in candidate_cols for c in ["logistic_pre_race_score", "tree_pre_race_score", "segment_surface_distance_pre_race_score"]) and int(candidate_years.get(year, 0)) > 0
        allowed = bool(joined > 0 and answer_count > 0 and has_reasoning and has_segment and has_tree and has_logistic and 2023 <= year <= 2025)
        reason = ""
        if not allowed:
            missing = []
            if joined == 0:
                missing.append("no backtest_prev_miss_adaptive joined rows")
            if answer_count == 0:
                missing.append("no answers_from_db rows")
            if not has_reasoning:
                missing.append("missing reasoning/miss-risk feature schema")
            if not has_segment:
                missing.append("missing segment_surface_distance_market_score in comparable candidate matrix")
            if not has_tree:
                missing.append("missing tree_market_score in comparable candidate matrix")
            if not has_logistic:
                missing.append("missing logistic_market_score in comparable candidate matrix")
            if year == 2026 and joined > 0:
                missing.append("2026 uses current-weekend/fallback schema, not 2023-2025 comparable matrix")
            reason = "; ".join(missing)
        rows.append(
            {
                "year": year,
                "race_count": int(candidate_years.get(year, 0)),
                "answer_count": int(answer_count),
                "joined_count": int(joined),
                "has_reasoning_features": has_reasoning,
                "has_segment_market": has_segment,
                "has_tree_market": has_tree,
                "has_logistic_market": has_logistic,
                "has_pre_race": has_pre,
                "official_eval_allowed": allowed,
                "reason_if_not_allowed": reason,
            }
        )
    return pd.DataFrame(rows)


def render_availability_markdown(availability: pd.DataFrame) -> str:
    return "\n".join(
        [
            "# Rolling Year Data Availability",
            "",
            availability.to_markdown(index=False),
            "",
            "## Official Comparable Years",
            "",
            "- official_eval_allowed requires winner answers, joined race-level rows, race_date availability through the comparable candidate matrix, previous model score columns, and the reasoning/miss-risk feature schema.",
            "- Years not meeting those conditions are diagnostic only and are excluded from ALL_OFFICIAL_ONLY.",
        ]
    )


def summarize_extended(group: pd.DataFrame, label: str) -> list[dict[str, object]]:
    if group.empty:
        return []
    base5 = group["static_top5_hit"].astype(bool)
    rows = []
    for row in summarize(group).to_dict("records"):
        if str(row["year"]) == "ALL":
            row["segment"] = label
            row["rescued_vs_static_top5"] = 0
            row["worsened_vs_static_top5"] = 0
            variant = row["variant"]
            hit = hit_series_for_variant(group, variant)
            row["rescued_vs_static_top5"] = int(((~base5) & hit).sum())
            row["worsened_vs_static_top5"] = int((base5 & ~hit).sum())
            rows.append(row)
    return rows


def hit_series_for_variant(group: pd.DataFrame, variant: str) -> pd.Series:
    if variant == "A_static_previous_best_top3":
        return group["static_top3_hit"].astype(bool)
    if variant == "B_static_previous_best_top5":
        return group["static_top5_hit"].astype(bool)
    if variant == "C_static_miss-risk_top5":
        return group["static_miss_top5_hit"].astype(bool)
    if variant == "D_static_current_three_way":
        return group["static_three_way_hit"].astype(bool)
    if variant == "E_static_v2_fixed":
        return group["static_v2_hit"].astype(bool)
    if variant == "F_rolling_previous_best_top3":
        return group["rolling_top3_hit"].astype(bool)
    if variant == "G_rolling_previous_best_top5":
        return group["rolling_top5_hit"].astype(bool)
    return group["rolling_adaptive_hit"].astype(bool)


def build_extended_audit(detail: pd.DataFrame, candidates: pd.DataFrame, candidate_source: str) -> pd.DataFrame:
    suspicious = suspicious_columns(candidates.columns if not candidates.empty else [])
    score_cols = [model for model, _, _ in CANDIDATE_MODELS if model in candidates.columns] if not candidates.empty else []
    rows = []
    for _, row in detail.iterrows():
        risk, reasons = leakage_risk(row, suspicious, candidate_source)
        rows.append(
            {
                "target_race_id": row["race_id"],
                "target_race_date": row["race_date"],
                "train_start": row.get("train_start", ""),
                "train_end": row.get("train_end", ""),
                "train_max_race_date": row.get("train_max_race_date", ""),
                "target_in_train_flag": row.get("target_in_train_flag", False),
                "same_day_in_train_flag": row.get("same_day_in_train_flag", False),
                "train_race_count": row.get("train_race_count", 0),
                "selected_previous_model": row.get("selected_previous_model", ""),
                "selected_rule": row.get("selected_rule", ""),
                "selected_model_source_file": row.get("selected_model_source_file", ""),
                "score_columns_used": "|".join(score_cols),
                "suspicious_columns": "|".join(suspicious),
                "leakage_risk_level": risk,
                "leakage_risk_reason": "; ".join(reasons),
            }
        )
    return pd.DataFrame(rows)


def render_extended_markdown(extended: pd.DataFrame, availability: pd.DataFrame, detail: pd.DataFrame, audit: pd.DataFrame) -> str:
    official = extended[extended["segment"].eq("ALL_OFFICIAL_ONLY")]
    with_diag = extended[extended["segment"].eq("ALL_WITH_DIAGNOSTIC")]
    by_year = extended[extended["segment"].astype(str).str.contains("_official|_diagnostic", regex=True)]
    model_dist = detail.groupby(["year", "selected_previous_model"]).agg(count=("race_id", "count"), rolling_top3_hit=("rolling_top3_hit", "mean")).reset_index()
    rule_dist = detail.groupby(["year", "selected_rule"]).agg(count=("race_id", "count"), miss_risk=("rolling_miss_risk", "sum"), adaptive_hit=("rolling_adaptive_hit", "mean")).reset_index()
    lines = [
        "# Rolling 1Y Adaptive By Year Extended",
        "",
        "## Data Availability",
        "",
        availability.to_markdown(index=False),
        "",
        "## Official Comparable Years",
        "",
        official.to_markdown(index=False) if not official.empty else "No official comparable years.",
        "",
        "## All With Diagnostic",
        "",
        with_diag.to_markdown(index=False) if not with_diag.empty else "No diagnostic aggregate.",
        "",
        "## By Year",
        "",
        by_year.to_markdown(index=False) if not by_year.empty else "No by-year rows.",
        "",
        "## Selected Previous Model Distribution",
        "",
        model_dist.to_markdown(index=False) if not model_dist.empty else "No model distribution.",
        "",
        "## Selected Rule Distribution",
        "",
        rule_dist.to_markdown(index=False) if not rule_dist.empty else "No rule distribution.",
        "",
        "## Leakage Summary",
        "",
        audit["leakage_risk_level"].value_counts().rename_axis("risk").reset_index(name="count").to_markdown(index=False)
        if not audit.empty
        else "No audit rows.",
        "",
        "## Final Judgment",
        "",
        final_extended_judgment(availability, official, with_diag, audit),
    ]
    return "\n".join(lines)


def final_extended_judgment(availability: pd.DataFrame, official: pd.DataFrame, with_diag: pd.DataFrame, audit: pd.DataFrame) -> str:
    official_years = availability.loc[availability["official_eval_allowed"], "year"].astype(str).tolist()
    diagnostic_years = availability.loc[~availability["official_eval_allowed"] & availability["joined_count"].gt(0), "year"].astype(str).tolist()
    lines = [
        f"- Official comparable years: {', '.join(official_years) if official_years else 'NONE'}.",
        f"- Diagnostic only years with joined rows: {', '.join(diagnostic_years) if diagnostic_years else 'NONE'}.",
    ]
    if not official.empty:
        all_off = official.set_index("variant")
        def val(v: str, c: str) -> float:
            return float(all_off.loc[v, c]) if v in all_off.index else 0.0
        lines.append(f"- Official rolling_top5_hit={val('G_rolling_previous_best_top5','hit_rate'):.4f}, rolling_miss-risk_top5_hit={val('H_rolling_miss-risk_top5','hit_rate'):.4f}, static_top5_hit={val('B_static_previous_best_top5','hit_rate'):.4f}.")
    high = int(audit["leakage_risk_level"].eq("HIGH").sum()) if not audit.empty else 0
    if high:
        lines.append(f"- Leakage audit found {high} HIGH-risk rows, mainly because some selected score columns are period-trained artifacts rather than per-target walk-forward score files.")
    lines.extend(
        [
            "- 2020-2022 were not officially evaluated unless the exact reasoning/backtest schema and comparable score matrix existed locally.",
            "- 2026 is diagnostic only unless the same previous-model score family exists in a comparable race-level matrix.",
            "- Operational recommendation: regenerate previous model scores in a strict walk-forward job first; until then, use these rolling numbers as hypothesis-screening, not final live-performance evidence.",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
