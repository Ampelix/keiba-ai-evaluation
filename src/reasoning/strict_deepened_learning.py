from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/reasoning"

MODEL_GROUPS = {
    "pre": [
        "strict_logistic_pre_score",
        "strict_tree_pre_score",
        "strict_rule_pre_score",
        "strict_segment_pre_prior_score",
    ],
    "market": [
        "strict_logistic_market_score",
        "strict_tree_market_score",
        "strict_rule_market_score",
        "strict_segment_market_prior_score",
    ],
}
MODEL_GROUPS["all"] = MODEL_GROUPS["pre"] + MODEL_GROUPS["market"]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    race = load_race()
    scores = pd.read_csv(OUT / "strict_walk_forward_scores.csv", dtype={"race_id": str, "horse_id": str})
    scores["race_date"] = pd.to_datetime(scores["race_date"], errors="coerce")
    metrics = build_metrics(scores, race)
    detail_rows = []
    segment_rows = []
    rescue_rows = []
    for model_group, models in MODEL_GROUPS.items():
        for window in ["rolling_1y", "rolling_2y", "rolling_3y", "expanding_window", "weighted_window"]:
            for _, target in race.iterrows():
                train = train_window(race, target["race_date"], window)
                global_model = choose_model(train, metrics, models)
                seg_model, seg_key, seg_fallback = choose_segment_model(train, target, metrics, models, global_model)
                rescue_rule = choose_rescue_rule(train, metrics, global_model)
                segment_rows.append(
                    {
                        "race_id": target["race_id"],
                        "race_date": target["race_date"].date().isoformat(),
                        "model_group": model_group,
                        "window": window,
                        "segment_key": seg_key,
                        "global_model": global_model,
                        "selected_segment_model": seg_model,
                        "segment_fallback": seg_fallback,
                        "train_race_count": train["race_id"].nunique(),
                    }
                )
                rescue_rows.append({"race_id": target["race_id"], "race_date": target["race_date"].date().isoformat(), "model_group": model_group, "window": window, **rescue_rule})
                detail_rows.extend(evaluate_variants(target, metrics, global_model, seg_model, rescue_rule, model_group, window))
    detail = pd.DataFrame(detail_rows)
    seg = pd.DataFrame(segment_rows)
    rescue = pd.DataFrame(rescue_rows)
    summary = summarize(detail)
    summary.to_csv(OUT / "backtest_strict_walk_forward_deepened_learning.csv", index=False)
    detail.to_csv(OUT / "backtest_strict_walk_forward_deepened_learning_detail.csv", index=False)
    seg.to_csv(OUT / "segment_model_selection_detail.csv", index=False)
    rescue.to_csv(OUT / "top5_rescue_policy_detail.csv", index=False)
    (OUT / "backtest_strict_walk_forward_deepened_learning.md").write_text(render(summary, seg, rescue), encoding="utf-8")
    print(f"wrote {OUT / 'backtest_strict_walk_forward_deepened_learning.md'}")
    return 0


def load_race() -> pd.DataFrame:
    frames = []
    for year in [2023, 2024, 2025]:
        p = OUT / f"backtest_prev_miss_adaptive_{year}.csv"
        df = pd.read_csv(p, dtype={"race_id": str, "winner_horse_id": str})
        df["year"] = year
        frames.append(df)
    race = pd.concat(frames, ignore_index=True).drop_duplicates(["year", "race_id"], keep="last")
    dates = pd.read_csv(ROOT / "outputs/win5_candidate_rule_search/candidate_combo_rule_matrix_2023_2025.csv", dtype={"race_id": str}, usecols=lambda c: c in ["race_id", "race_date", "surface", "distance_group", "class_group", "field_size"]).drop_duplicates("race_id")
    race = race.merge(dates, on="race_id", how="left", suffixes=("", "_cand"))
    race["race_date"] = pd.to_datetime(race["race_date"], errors="coerce")
    return race.dropna(subset=["race_date"]).sort_values(["race_date", "race_id"]).reset_index(drop=True)


def build_metrics(scores: pd.DataFrame, race: pd.DataFrame) -> pd.DataFrame:
    winners = dict(zip(race["race_id"].astype(str), race["winner_horse_id"].astype(str)))
    rows = []
    for model in MODEL_GROUPS["all"]:
        if model not in scores.columns:
            continue
        for rid, g in scores.groupby("race_id", sort=False):
            work = g[["horse_id", model]].copy()
            work[model] = pd.to_numeric(work[model], errors="coerce")
            work = work.dropna(subset=[model]).sort_values([model, "horse_id"], ascending=[False, True])
            if work.empty:
                continue
            ids = work["horse_id"].astype(str).tolist()
            winner = winners.get(str(rid), "")
            rows.append({"race_id": str(rid), "model": model, "top3_hit": winner in set(ids[:3]), "top5_hit": winner in set(ids[:5]), "top5_rescue": winner not in set(ids[:3]) and winner in set(ids[:5]), "top3_ids": "|".join(ids[:3]), "top5_ids": "|".join(ids[:5])})
    return pd.DataFrame(rows)


def train_window(race: pd.DataFrame, target_date: pd.Timestamp, window: str) -> pd.DataFrame:
    before = race[race["race_date"].lt(target_date)].copy()
    if window == "expanding_window":
        return before
    days = {"rolling_1y": 365, "rolling_2y": 730, "rolling_3y": 1095, "weighted_window": 1095}[window]
    return before[before["race_date"].ge(target_date - timedelta(days=days))].copy()


def choose_model(train: pd.DataFrame, metrics: pd.DataFrame, models: list[str]) -> str:
    if train.empty:
        return models[0]
    m = metrics[metrics["race_id"].isin(set(train["race_id"])) & metrics["model"].isin(models)]
    if m.empty:
        return models[0]
    tab = m.groupby("model").agg(top3=("top3_hit", "mean"), top5=("top5_hit", "mean"), n=("race_id", "count")).reset_index()
    return str(tab.sort_values(["top3", "top5", "n"], ascending=False).iloc[0]["model"])


def choose_segment_model(train: pd.DataFrame, target: pd.Series, metrics: pd.DataFrame, models: list[str], fallback: str) -> tuple[str, str, bool]:
    seg_cols = ["surface", "distance_group", "class_group"]
    best_key = "global"
    for col in seg_cols:
        if col in train.columns and col in target.index:
            sub = train[train[col].astype(str).eq(str(target.get(col)))]
            if sub["race_id"].nunique() >= 25:
                return choose_model(sub, metrics, models), f"{col}={target.get(col)}", False
            best_key = f"{col}={target.get(col)}"
    return fallback, best_key, True


def choose_rescue_rule(train: pd.DataFrame, metrics: pd.DataFrame, model: str) -> dict[str, object]:
    if train.empty:
        return {"rule_name": "fallback_expand", "rule_threshold": "", "train_hit_rate": np.nan, "train_avg_count": 5.0}
    base = attach_metric(train, metrics, model)
    candidates = [
        ("always_top5", pd.Series(True, index=base.index)),
        ("conflict_ge_0.58", num(base, "scenario_conflict_score").ge(0.58)),
        ("outside_paths_ge_4", num(base, "base_top3_outside_multi_win_path_count").ge(4)),
        ("outside_fit_ge_1", num(base, "base_top3_outside_high_scenario_fit_count").ge(1)),
        ("overlap_prev3_le_1", num(base, "reasoning_top5_overlap_with_prev_top3").le(1)),
        ("fragility_ge_0.45", num(base, "favorite_fragility_score").ge(0.45)),
    ]
    best = None
    for name, mask in candidates:
        hit = base["top3_hit"].astype(bool).copy()
        hit.loc[mask] = base["top5_hit"].astype(bool).loc[mask]
        count = pd.Series(3, index=base.index, dtype=float)
        count.loc[mask] = 5
        score = float(hit.mean()) - 0.015 * (float(count.mean()) - 3)
        key = (score, float(hit.mean()), -float(count.mean()))
        if best is None or key > best[0]:
            best = (key, name, float(hit.mean()), float(count.mean()), int(mask.sum()))
    return {"rule_name": best[1], "rule_threshold": best[1], "train_hit_rate": best[2], "train_avg_count": best[3], "train_expand_count": best[4]}


def attach_metric(frame: pd.DataFrame, metrics: pd.DataFrame, model: str) -> pd.DataFrame:
    return frame.merge(metrics[metrics["model"].eq(model)][["race_id", "top3_hit", "top5_hit", "top5_rescue"]], on="race_id", how="left")


def evaluate_variants(target: pd.Series, metrics: pd.DataFrame, global_model: str, seg_model: str, rescue_rule: dict[str, object], model_group: str, window: str) -> list[dict[str, object]]:
    rows = []
    for variant, model, mode in [
        ("A_strict_rolling_top3", global_model, "top3"),
        ("B_strict_rolling_top5", global_model, "top5"),
        ("C_strict_rolling_miss-risk_top5", global_model, "rescue"),
        ("D_strict_rolling_top5_rescue_policy", global_model, "rescue"),
        ("E_segment_model_top3", seg_model, "top3"),
        ("F_segment_model_top5", seg_model, "top5"),
        ("G_segment_model_top5_rescue_policy", seg_model, "rescue"),
    ]:
        m = metrics[(metrics["race_id"].eq(target["race_id"])) & (metrics["model"].eq(model))]
        top3 = bool(m["top3_hit"].iloc[0]) if not m.empty else False
        top5 = bool(m["top5_hit"].iloc[0]) if not m.empty else False
        expand = apply_rescue_to_target(target, rescue_rule)
        hit = top5 if mode in {"top5"} or (mode == "rescue" and expand) else top3
        count = 5 if mode in {"top5"} or (mode == "rescue" and expand) else 3
        rows.append({"race_id": target["race_id"], "race_date": target["race_date"].date().isoformat(), "year": int(target["year"]), "model_group": model_group, "window": window, "variant": variant, "selected_model": model, "hit": hit, "count": count, "expanded_to_top5": expand if mode == "rescue" else mode == "top5", "strict_top3_ref": top3, "strict_top5_ref": top5})
    return rows


def apply_rescue_to_target(target: pd.Series, rule: dict[str, object]) -> bool:
    name = rule.get("rule_name", "")
    if name == "always_top5" or name == "fallback_expand":
        return True
    if name == "conflict_ge_0.58":
        return float(target.get("scenario_conflict_score", 0) or 0) >= 0.58
    if name == "outside_paths_ge_4":
        return float(target.get("base_top3_outside_multi_win_path_count", 0) or 0) >= 4
    if name == "outside_fit_ge_1":
        return float(target.get("base_top3_outside_high_scenario_fit_count", 0) or 0) >= 1
    if name == "overlap_prev3_le_1":
        return float(target.get("reasoning_top5_overlap_with_prev_top3", 99) or 99) <= 1
    if name == "fragility_ge_0.45":
        return float(target.get("favorite_fragility_score", 0) or 0) >= 0.45
    return False


def summarize(detail: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, g in detail.groupby(["model_group", "window", "variant"], sort=False):
        model_group, window, variant = keys
        hit = g["hit"].astype(bool)
        count = pd.to_numeric(g["count"], errors="coerce")
        ref3 = g["strict_top3_ref"].astype(bool)
        ref5 = g["strict_top5_ref"].astype(bool)
        rows.append({"model_group": model_group, "window": window, "variant": variant, "year": "ALL", "races": len(g), "hit_rate": hit.mean(), "avg_count": count.mean(), "hit_rate_per_count": hit.mean() / count.mean(), "rescued_vs_strict_top3": int(((~ref3) & hit).sum()), "worsened_vs_strict_top3": int((ref3 & ~hit).sum()), "rescued_vs_strict_top5": int(((~ref5) & hit).sum()), "worsened_vs_strict_top5": int((ref5 & ~hit).sum())})
        for year, gy in g.groupby("year"):
            h = gy["hit"].astype(bool); c = pd.to_numeric(gy["count"], errors="coerce")
            rows.append({"model_group": model_group, "window": window, "variant": variant, "year": year, "races": len(gy), "hit_rate": h.mean(), "avg_count": c.mean(), "hit_rate_per_count": h.mean()/c.mean(), "rescued_vs_strict_top3": int(((~gy["strict_top3_ref"].astype(bool)) & h).sum()), "worsened_vs_strict_top3": int((gy["strict_top3_ref"].astype(bool) & ~h).sum()), "rescued_vs_strict_top5": int(((~gy["strict_top5_ref"].astype(bool)) & h).sum()), "worsened_vs_strict_top5": int((gy["strict_top5_ref"].astype(bool) & ~h).sum())})
    return pd.DataFrame(rows)


def num(df: pd.DataFrame, col: str) -> pd.Series:
    return pd.to_numeric(df[col], errors="coerce") if col in df.columns else pd.Series(np.nan, index=df.index)


def render(summary: pd.DataFrame, seg: pd.DataFrame, rescue: pd.DataFrame) -> str:
    all_rows = summary[summary["year"].astype(str).eq("ALL")]
    best = all_rows.sort_values(["hit_rate_per_count", "hit_rate"], ascending=False).head(20)
    pre = all_rows[all_rows["model_group"].eq("pre")].sort_values(["hit_rate_per_count", "hit_rate"], ascending=False).head(12)
    rule_dist = rescue.groupby(["model_group", "window", "rule_name"]).size().reset_index(name="count")
    seg_dist = seg.groupby(["model_group", "window", "selected_segment_model"]).size().reset_index(name="count")
    return "\n".join([
        "# Strict Walk-Forward Deepened Learning",
        "",
        "## Overall Best By Efficiency",
        "",
        best.to_markdown(index=False),
        "",
        "## Pre-only Best",
        "",
        pre.to_markdown(index=False),
        "",
        "## All Overall Rows",
        "",
        all_rows.to_markdown(index=False),
        "",
        "## Top5 Rescue Rule Distribution",
        "",
        rule_dist.to_markdown(index=False),
        "",
        "## Segment Model Selection Distribution",
        "",
        seg_dist.to_markdown(index=False),
        "",
        "## Final Judgment",
        "",
        judgment(all_rows),
    ])


def judgment(all_rows: pd.DataFrame) -> str:
    lines = []
    for group in ["pre", "market", "all"]:
        g = all_rows[all_rows["model_group"].eq(group)]
        if g.empty:
            continue
        best = g.sort_values(["hit_rate_per_count", "hit_rate"], ascending=False).iloc[0]
        top5 = g[g["variant"].eq("B_strict_rolling_top5")].sort_values("hit_rate", ascending=False).head(1)
        lines.append(f"- {group}: best_efficiency={best['variant']} / {best['window']} hit={best['hit_rate']:.4f} avg={best['avg_count']:.3f}; best_top5_hit={float(top5['hit_rate'].iloc[0]) if not top5.empty else 0:.4f}.")
    lines.append("- Segment-wise selection and top5-rescue are judged against strict regenerated scores, not period-trained artifacts.")
    lines.append("- If current odds are not live-valid, use the pre-only block as the operational benchmark.")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
