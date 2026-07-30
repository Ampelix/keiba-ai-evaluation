from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/reasoning"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    base = load_base()
    rules = build_trim_rules(base)
    detail = []
    for window in ["rolling_1y", "rolling_2y", "rolling_3y", "expanding_window", "weighted_window"]:
        data = base[base["window"].eq(window)].sort_values(["race_date", "race_id"]).reset_index(drop=True)
        for policy_name, tolerance, min_save in [
            ("pre_top5_rescue_ultra_conservative", 0.000, 0.02),
            ("pre_top5_rescue_conservative", 0.005, 0.05),
            ("pre_top5_rescue_balanced", 0.015, 0.10),
            ("pre_top5_rescue_efficient", 0.030, 0.20),
            ("pre_reasoning_feature_rescue", 0.020, 0.10),
        ]:
            for i, row in data.iterrows():
                train = data.iloc[:i].copy()
                selected = choose_rule(train, rules, tolerance, min_save, reasoning_only=(policy_name == "pre_reasoning_feature_rescue"))
                trim = apply_rule(pd.DataFrame([row]), selected).iloc[0] if selected else False
                top3 = bool(row["strict_top3_ref"])
                top5 = bool(row["strict_top5_ref"])
                hit = top3 if trim else top5
                detail.append(
                    {
                        "race_id": row["race_id"],
                        "race_date": row["race_date"],
                        "year": int(row["year"]),
                        "window": window,
                        "policy": policy_name,
                        "selected_rule": selected["name"] if selected else "no_trim_rule",
                        "trim_to_top3": bool(trim),
                        "hit": bool(hit),
                        "count": 3 if trim else 5,
                        "strict_top3_ref": top3,
                        "strict_top5_ref": top5,
                        "top5_rescue_value": bool((not top3) and top5),
                    }
                )
    detail_df = pd.DataFrame(detail)
    summary = summarize(base, detail_df)
    detail_df.to_csv(OUT / "pre_only_top5_rescue_policy_detail.csv", index=False)
    summary.to_csv(OUT / "backtest_pre_only_top5_rescue.csv", index=False)
    (OUT / "backtest_pre_only_top5_rescue.md").write_text(render(summary, detail_df), encoding="utf-8")
    print(f"wrote {OUT / 'backtest_pre_only_top5_rescue.md'}")
    return 0


def load_base() -> pd.DataFrame:
    detail = pd.read_csv(OUT / "backtest_strict_walk_forward_deepened_learning_detail.csv", dtype={"race_id": str})
    b = detail[
        detail["model_group"].eq("pre")
        & detail["variant"].eq("B_strict_rolling_top5")
    ].copy()
    race_frames = []
    for year in [2023, 2024, 2025]:
        p = OUT / f"backtest_prev_miss_adaptive_{year}.csv"
        df = pd.read_csv(p, dtype={"race_id": str})
        df["year"] = year
        race_frames.append(df)
    race = pd.concat(race_frames, ignore_index=True)
    cols = [
        "race_id",
        "decision_type",
        "scenario_conflict_score",
        "chaotic_race_score",
        "favorite_fragility_score",
        "base_top3_outside_high_scenario_fit_count",
        "base_top3_outside_multi_win_path_count",
        "reasoning_top5_overlap_with_prev_top3",
        "reasoning_top5_overlap_with_prev_top5",
        "horses_with_win_paths_ge_2",
        "horses_with_scenario_fit_ge_070",
        "horses_with_fragility_le_008",
        "horses_with_no_major_lose_path",
        "lower_popularity_multi_path_count",
        "surface",
        "distance_group",
        "class_group",
        "field_size",
    ]
    race = race[[c for c in cols if c in race.columns]].drop_duplicates("race_id")
    out = b.merge(race, on="race_id", how="left")
    out["race_date"] = pd.to_datetime(out["race_date"], errors="coerce")
    out["top5_rescue_value"] = (~out["strict_top3_ref"].astype(bool)) & out["strict_top5_ref"].astype(bool)
    return out


def build_trim_rules(base: pd.DataFrame) -> list[dict[str, object]]:
    rules: list[dict[str, object]] = []
    numeric_rules = [
        ("scenario_conflict_score", "<=", [0.45, 0.50, 0.58, 0.65], True),
        ("chaotic_race_score", "<=", [0.30, 0.40, 0.50], True),
        ("favorite_fragility_score", "<=", [0.20, 0.35, 0.45], True),
        ("base_top3_outside_multi_win_path_count", "<=", [0, 2, 4, 6, 8], True),
        ("base_top3_outside_high_scenario_fit_count", "<=", [0, 1, 2], True),
        ("reasoning_top5_overlap_with_prev_top3", ">=", [2, 3, 4], True),
        ("horses_with_win_paths_ge_2", "<=", [3, 5, 7], True),
        ("lower_popularity_multi_path_count", "<=", [0, 1, 2], True),
    ]
    for col, op, vals, reasoning in numeric_rules:
        if col in base.columns:
            for v in vals:
                rules.append({"name": f"trim_if_{col}{op}{v}", "col": col, "op": op, "value": v, "reasoning": reasoning})
    if "decision_type" in base.columns:
        for values in [
            ["narrow_core"],
            ["balanced_multi"],
            ["narrow_core", "balanced_multi"],
            ["pass_or_low_confidence", "narrow_core"],
        ]:
            rules.append({"name": "trim_if_decision_type_in_" + "_".join(values), "col": "decision_type", "op": "in", "value": values, "reasoning": True})
    return rules


def choose_rule(train: pd.DataFrame, rules: list[dict[str, object]], tolerance: float, min_save: float, reasoning_only: bool) -> dict[str, object] | None:
    if len(train) < 30:
        return None
    top5_hit = train["strict_top5_ref"].astype(bool).mean()
    candidates = []
    for rule in rules:
        if reasoning_only and not rule.get("reasoning", False):
            continue
        trim = apply_rule(train, rule)
        if trim.mean() < min_save:
            continue
        hit = train["strict_top5_ref"].astype(bool).copy()
        hit.loc[trim] = train["strict_top3_ref"].astype(bool).loc[trim]
        avg = 5 - 2 * float(trim.mean())
        loss = top5_hit - float(hit.mean())
        if loss <= tolerance:
            score = float(hit.mean()) / avg + 0.01 * (5 - avg)
            candidates.append((score, float(hit.mean()), -avg, rule))
    if not candidates:
        return None
    return sorted(candidates, key=lambda x: x[:3], reverse=True)[0][3]


def apply_rule(df: pd.DataFrame, rule: dict[str, object]) -> pd.Series:
    col = str(rule["col"])
    if col not in df.columns:
        return pd.Series(False, index=df.index)
    op = rule["op"]
    if op == "in":
        return df[col].astype(str).isin([str(v) for v in rule["value"]])
    s = pd.to_numeric(df[col], errors="coerce")
    v = float(rule["value"])
    if op == "<=":
        return s.le(v).fillna(False)
    if op == ">=":
        return s.ge(v).fillna(False)
    return pd.Series(False, index=df.index)


def summarize(base: pd.DataFrame, detail: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for window, g in base.groupby("window"):
        rows.append(row(window, "pre_rolling_top3", g["strict_top3_ref"], pd.Series(3, index=g.index), g))
        rows.append(row(window, "pre_rolling_top5", g["strict_top5_ref"], pd.Series(5, index=g.index), g))
    for (window, policy), g in detail.groupby(["window", "policy"]):
        rows.append(row(window, policy, g["hit"], g["count"], g))
    out = pd.DataFrame(rows)
    return out.sort_values(["hit_rate", "avg_count"], ascending=[False, True])


def row(window: str, policy: str, hit_s: pd.Series, count_s: pd.Series, g: pd.DataFrame) -> dict[str, object]:
    hit = hit_s.astype(bool)
    count = pd.to_numeric(count_s, errors="coerce")
    top3 = g["strict_top3_ref"].astype(bool)
    top5 = g["strict_top5_ref"].astype(bool)
    return {
        "window": window,
        "policy": policy,
        "races": int(len(g)),
        "hit_rate": float(hit.mean()),
        "avg_count": float(count.mean()),
        "hit_rate_per_count": float(hit.mean() / count.mean()),
        "rescued_vs_top3": int(((~top3) & hit).sum()),
        "worsened_vs_top3": int((top3 & ~hit).sum()),
        "lost_vs_top5": int((top5 & ~hit).sum()),
        "trim_rate": float((count.lt(5)).mean()),
    }


def render(summary: pd.DataFrame, detail: pd.DataFrame) -> str:
    best = summary.sort_values(["hit_rate", "avg_count"], ascending=[False, True]).head(20)
    eff = summary.sort_values(["hit_rate_per_count", "hit_rate"], ascending=False).head(20)
    rules = detail.groupby(["window", "policy", "selected_rule"]).size().reset_index(name="count").sort_values(["window", "policy", "count"], ascending=[True, True, False]).head(80)
    return "\n".join(
        [
            "# Pre-only Top5 Rescue Policy",
            "",
            "## Best By Hit Rate",
            "",
            best.to_markdown(index=False),
            "",
            "## Best By Efficiency",
            "",
            eff.to_markdown(index=False),
            "",
            "## Selected Rule Distribution",
            "",
            rules.to_markdown(index=False),
            "",
            "## Judgment",
            "",
            judgment(summary),
        ]
    )


def judgment(summary: pd.DataFrame) -> str:
    top5 = summary[summary["policy"].eq("pre_rolling_top5")].head(1)
    best_under5 = summary[summary["avg_count"].lt(5)].sort_values(["hit_rate", "avg_count"], ascending=[False, True]).head(1)
    lines = []
    if not top5.empty:
        lines.append(f"- pre top5 reference: hit={top5.iloc[0]['hit_rate']:.4f}, avg={top5.iloc[0]['avg_count']:.3f}.")
    if not best_under5.empty:
        r = best_under5.iloc[0]
        lines.append(f"- best avg<5 policy: {r['policy']} / {r['window']} hit={r['hit_rate']:.4f}, avg={r['avg_count']:.3f}, lost_vs_top5={int(r['lost_vs_top5'])}.")
    lines.append("- Policies are pre-only; current_popularity/current_win_odds and market score columns are not used.")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
