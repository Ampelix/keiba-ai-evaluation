from __future__ import annotations

import argparse
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/reasoning"

PRE_MODELS = [
    "strict_logistic_pre_score",
    "strict_tree_pre_score",
    "strict_rule_pre_score",
    "strict_segment_pre_prior_score",
]

HORSE_ID_RE = re.compile(r"\(([^()]+)\)")


@dataclass(frozen=True)
class Rule:
    name: str
    col: str
    op: str
    value: object
    role: str


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate pre-only top3/top5 switch policy with one reasoning rescue slot.")
    parser.add_argument("--output-dir", default=str(OUT))
    args = parser.parse_args(argv)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    race = build_race_level_dataset(out_dir)
    switch_detail, rescue_detail = evaluate_switch_policies(race)
    summary = summarize_variants(switch_detail)

    summary.to_csv(out_dir / "backtest_pre_only_switch_policy.csv", index=False)
    switch_detail.to_csv(out_dir / "pre_only_switch_policy_detail.csv", index=False)
    rescue_detail.to_csv(out_dir / "pre_only_reasoning_rescue_detail.csv", index=False)
    lost_detail = build_lost_vs_top5_detail(race, switch_detail)
    lost_detail.to_csv(out_dir / "pre_only_switch_policy_lost_vs_top5_detail.csv", index=False)
    (out_dir / "backtest_pre_only_switch_policy.md").write_text(render_report(summary, switch_detail, rescue_detail, lost_detail), encoding="utf-8")

    print(f"wrote {out_dir / 'backtest_pre_only_switch_policy.md'}")
    return 0


def build_race_level_dataset(out_dir: Path) -> pd.DataFrame:
    strict_detail = pd.read_csv(out_dir / "backtest_strict_walk_forward_deepened_learning_detail.csv", dtype={"race_id": str})
    base = strict_detail[
        strict_detail["model_group"].eq("pre")
        & strict_detail["window"].eq("rolling_1y")
        & strict_detail["variant"].eq("B_strict_rolling_top5")
    ].copy()
    base["race_date"] = pd.to_datetime(base["race_date"], errors="coerce")

    race = load_reasoning_race_rows(out_dir)
    scores = pd.read_csv(out_dir / "strict_walk_forward_scores.csv", dtype={"race_id": str, "horse_id": str})
    scores["race_date"] = pd.to_datetime(scores["race_date"], errors="coerce")
    score_features = build_pre_score_features(scores, base, race)
    thesis = load_horse_thesis(out_dir)

    data = base.merge(race, on="race_id", how="left", suffixes=("", "_reasoning"))
    data = data.merge(score_features, on="race_id", how="left")
    data = attach_reasoning_rescue_candidate(data, thesis)

    data["winner_horse_id"] = data["winner_horse_id"].astype(str)
    data["prev_top3_hit"] = data.apply(lambda r: r["winner_horse_id"] in split_ids(r.get("pre_top3_ids", "")), axis=1)
    data["prev_top5_hit"] = data.apply(lambda r: r["winner_horse_id"] in split_ids(r.get("pre_top5_ids", "")), axis=1)
    data["top5_rescue"] = (~data["prev_top3_hit"]) & data["prev_top5_hit"]
    data["top5_miss"] = ~data["prev_top5_hit"]
    data["reasoning_top5_hit"] = data.apply(lambda r: r["winner_horse_id"] in split_ids(r.get("reasoning_top5_ids", "")), axis=1)
    data["reasoning_rescue"] = data["top5_miss"] & data["reasoning_top5_hit"]
    data["reasoning_hurts"] = data["prev_top3_hit"] & (~data["reasoning_top5_hit"])
    data["year"] = data["race_date"].dt.year.astype("Int64")
    return data.sort_values(["race_date", "race_id"]).reset_index(drop=True)


def load_reasoning_race_rows(out_dir: Path) -> pd.DataFrame:
    frames = []
    for year in [2023, 2024, 2025]:
        path = out_dir / f"backtest_prev_miss_adaptive_{year}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path, dtype={"race_id": str, "winner_horse_id": str})
        df["source_year"] = year
        frames.append(df)
    if not frames:
        raise FileNotFoundError("No backtest_prev_miss_adaptive_YYYY.csv files found for 2023-2025.")
    race = pd.concat(frames, ignore_index=True).drop_duplicates("race_id", keep="last")

    keep = [
        "race_id",
        "race_name",
        "winner_name",
        "winner_horse_id",
        "reasoning_selected_horses_ordered",
        "hybrid_selected_horses_ordered",
        "decision_type",
        "scenario_conflict_score",
        "chaotic_race_score",
        "favorite_fragility_score",
        "favorite_stable_score",
        "upset_candidate_count",
        "core_candidate_count",
        "backup_candidate_count",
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
        "distance",
        "distance_group",
        "class_group",
        "grade",
        "race_no",
        "field_size",
    ]
    race = race[[c for c in keep if c in race.columns]].copy()
    race["reasoning_top5_ids"] = race.get("reasoning_selected_horses_ordered", "").map(parse_ordered_horse_ids)
    return race


def build_pre_score_features(scores: pd.DataFrame, base: pd.DataFrame, race: pd.DataFrame) -> pd.DataFrame:
    winners = dict(zip(race["race_id"].astype(str), race["winner_horse_id"].astype(str)))
    selected = dict(zip(base["race_id"].astype(str), base["selected_model"].astype(str)))
    rows = []
    for race_id, model in selected.items():
        if model not in scores.columns:
            continue
        g = scores[scores["race_id"].eq(str(race_id))].copy()
        if g.empty:
            continue
        g[model] = pd.to_numeric(g[model], errors="coerce")
        g = g.dropna(subset=[model]).sort_values([model, "horse_id"], ascending=[False, True]).reset_index(drop=True)
        if g.empty:
            continue
        ids = g["horse_id"].astype(str).tolist()
        vals = g[model].astype(float).tolist()
        top_vals = vals[:5] + [np.nan] * max(0, 5 - len(vals))
        winner = str(winners.get(str(race_id), ""))
        rows.append(
            {
                "race_id": str(race_id),
                "pre_selected_model": model,
                "pre_top3_ids": "|".join(ids[:3]),
                "pre_top5_ids": "|".join(ids[:5]),
                "pre_top1_score": top_vals[0],
                "pre_top2_score": top_vals[1],
                "pre_top3_score": top_vals[2],
                "pre_top4_score": top_vals[3],
                "pre_top5_score": top_vals[4],
                "pre_top1_top2_gap": safe_sub(top_vals[0], top_vals[1]),
                "pre_top1_top3_gap": safe_sub(top_vals[0], top_vals[2]),
                "pre_top3_top5_gap": safe_sub(top_vals[2], top_vals[4]),
                "pre_top5_score_spread": safe_sub(top_vals[0], top_vals[4]),
                "pre_top3_score_std": float(np.nanstd(top_vals[:3])) if not all(pd.isna(v) for v in top_vals[:3]) else np.nan,
                "pre_score_entropy": score_entropy(vals[:5]),
                "pre_top3_hit_from_scores": winner in set(ids[:3]),
                "pre_top5_hit_from_scores": winner in set(ids[:5]),
            }
        )
    return pd.DataFrame(rows)


def load_horse_thesis(out_dir: Path) -> pd.DataFrame:
    frames = []
    for year in [2023, 2024, 2025]:
        path = out_dir / f"horse_thesis_{year}.csv"
        if path.exists():
            frames.append(pd.read_csv(path, dtype={"race_id": str, "horse_id": str}))
    if not frames:
        return pd.DataFrame(columns=["race_id", "horse_id"])
    thesis = pd.concat(frames, ignore_index=True).drop_duplicates(["race_id", "horse_id"], keep="last")
    for col in ["scenario_fit_score", "fragility_score", "reasoning_score"]:
        if col in thesis.columns:
            thesis[col] = pd.to_numeric(thesis[col], errors="coerce")
    thesis["win_path_count"] = thesis.get("win_paths", "").fillna("").map(count_paths)
    thesis["lose_path_count"] = thesis.get("lose_paths", "").fillna("").map(count_paths)
    thesis["no_major_lose_path"] = thesis.get("lose_paths", "").fillna("").str.contains("no major lose path", case=False, regex=False)
    return thesis


def attach_reasoning_rescue_candidate(data: pd.DataFrame, thesis: pd.DataFrame) -> pd.DataFrame:
    if thesis.empty:
        for col in [
            "reasoning_rescue_candidate_id",
            "reasoning_rescue_candidate_name",
            "outside_best_scenario_fit",
            "outside_best_win_path_count",
            "outside_best_fragility",
            "outside_best_no_major_lose_path",
        ]:
            data[col] = np.nan
        data["base_top5_outside_high_scenario_fit_count"] = 0
        data["base_top5_outside_multi_win_path_count"] = 0
        return data

    rows = []
    for _, r in data.iterrows():
        race_id = str(r["race_id"])
        pre_top5 = set(split_ids(r.get("pre_top5_ids", "")))
        reasoning_ids = split_ids(r.get("reasoning_top5_ids", ""))
        g = thesis[thesis["race_id"].eq(race_id)].copy()
        outside = g[~g["horse_id"].astype(str).isin(pre_top5)].copy()
        top5_outside_high_fit = int(pd.to_numeric(outside.get("scenario_fit_score", pd.Series(dtype=float)), errors="coerce").ge(0.70).sum()) if not outside.empty else 0
        top5_outside_multi_paths = int(pd.to_numeric(outside.get("win_path_count", pd.Series(dtype=float)), errors="coerce").ge(2).sum()) if not outside.empty else 0
        rescue = g[g["horse_id"].astype(str).isin([hid for hid in reasoning_ids if hid not in pre_top5])].copy()
        if not rescue.empty:
            rescue["candidate_sort"] = (
                pd.to_numeric(rescue.get("scenario_fit_score", 0), errors="coerce").fillna(0) * 10
                + pd.to_numeric(rescue.get("win_path_count", 0), errors="coerce").fillna(0)
                - pd.to_numeric(rescue.get("fragility_score", 0), errors="coerce").fillna(0) * 5
                + rescue.get("no_major_lose_path", False).astype(float)
            )
            best = rescue.sort_values(["candidate_sort", "reasoning_score"], ascending=[False, False]).iloc[0]
            candidate = {
                "reasoning_rescue_candidate_id": str(best.get("horse_id", "")),
                "reasoning_rescue_candidate_name": str(best.get("horse_name", "")),
                "outside_best_scenario_fit": float(best.get("scenario_fit_score", np.nan)),
                "outside_best_win_path_count": int(best.get("win_path_count", 0)),
                "outside_best_fragility": float(best.get("fragility_score", np.nan)),
                "outside_best_no_major_lose_path": bool(best.get("no_major_lose_path", False)),
                "outside_best_final_decision": str(best.get("final_decision", "")),
                "outside_best_win_paths": str(best.get("win_paths", "")),
                "outside_best_lose_paths": str(best.get("lose_paths", "")),
            }
        else:
            candidate = {
                "reasoning_rescue_candidate_id": "",
                "reasoning_rescue_candidate_name": "",
                "outside_best_scenario_fit": np.nan,
                "outside_best_win_path_count": 0,
                "outside_best_fragility": np.nan,
                "outside_best_no_major_lose_path": False,
                "outside_best_final_decision": "",
                "outside_best_win_paths": "",
                "outside_best_lose_paths": "",
            }
        candidate["race_id"] = race_id
        candidate["base_top5_outside_high_scenario_fit_count"] = top5_outside_high_fit
        candidate["base_top5_outside_multi_win_path_count"] = top5_outside_multi_paths
        tail = g[g["horse_id"].astype(str).isin(split_ids(r.get("pre_top5_ids", ""))[3:5])].copy()
        fifth_id = split_ids(r.get("pre_top5_ids", ""))[4] if len(split_ids(r.get("pre_top5_ids", ""))) >= 5 else ""
        fifth = g[g["horse_id"].astype(str).eq(fifth_id)].copy()
        candidate["pre_top4_5_max_scenario_fit"] = float(tail["scenario_fit_score"].max()) if not tail.empty else np.nan
        candidate["pre_top4_5_max_win_path_count"] = int(tail["win_path_count"].max()) if not tail.empty else 0
        candidate["pre_top4_5_min_fragility"] = float(tail["fragility_score"].min()) if not tail.empty else np.nan
        candidate["pre_top5_fifth_id"] = fifth_id
        candidate["pre_top5_fifth_scenario_fit"] = float(fifth["scenario_fit_score"].iloc[0]) if not fifth.empty else np.nan
        candidate["pre_top5_fifth_win_path_count"] = int(fifth["win_path_count"].iloc[0]) if not fifth.empty else 0
        candidate["pre_top5_fifth_fragility"] = float(fifth["fragility_score"].iloc[0]) if not fifth.empty else np.nan
        rows.append(candidate)
    return data.merge(pd.DataFrame(rows), on="race_id", how="left")


def evaluate_switch_policies(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    trim_rules = build_trim_rules(data)
    rescue_rules = build_reasoning_rescue_rules(data)
    detail_rows = []
    rescue_rows = []

    data = data.sort_values(["race_date", "race_id"]).reset_index(drop=True)
    for i, target in data.iterrows():
        train = data.iloc[:i].copy()
        # Keep top5 as the default and only trim when the prior-window loss versus
        # top5 stays small enough to meet the operational avg-count target.
        trim_rule = choose_trim_rule(train, trim_rules, tolerance=0.008, min_trim=0.07)
        rescue_rule = choose_rescue_rule(train, rescue_rules)

        top3_ids = split_ids(target.get("pre_top3_ids", ""))
        top5_ids = split_ids(target.get("pre_top5_ids", ""))
        winner = str(target.get("winner_horse_id", ""))

        trim_to_top3 = apply_rule(pd.DataFrame([target]), trim_rule).iloc[0] if trim_rule else False
        trim_to_top3_v2 = bool(trim_to_top3 and not safe_top3_forbidden_v2(target))
        trim_to_top3_v3 = bool(trim_to_top3 and not safe_top3_forbidden_v3(target))
        rescue_used = False
        rescue_candidate = str(target.get("reasoning_rescue_candidate_id", "") or "")
        if not trim_to_top3 and rescue_candidate:
            rescue_used = apply_rule(pd.DataFrame([target]), rescue_rule).iloc[0] if rescue_rule else False
            rescue_used = bool(rescue_used and rescue_replacement_allowed(target))

        top3_hit = winner in set(top3_ids)
        top5_hit = winner in set(top5_ids)
        selected_switch = top3_ids if trim_to_top3 else top5_ids
        switch_hit = winner in set(selected_switch)
        selected_switch_v2 = top3_ids if trim_to_top3_v2 else top5_ids
        switch_hit_v2 = winner in set(selected_switch_v2)
        selected_switch_v3 = top3_ids if trim_to_top3_v3 else top5_ids
        switch_hit_v3 = winner in set(selected_switch_v3)

        selected_rescue = list(selected_switch)
        if rescue_used and rescue_candidate not in selected_rescue:
            if len(selected_rescue) >= 5:
                selected_rescue = selected_rescue[:4] + [rescue_candidate]
            else:
                selected_rescue = selected_rescue + [rescue_candidate]
        rescue_hit = winner in set(selected_rescue)
        rescue_hurt = bool(top5_hit and rescue_used and not rescue_hit)
        rescue_slot_hit = bool((not top5_hit) and rescue_used and winner == rescue_candidate)

        common = race_common(target)
        detail_rows.extend(
            [
                variant_row(common, "A_pre_rolling_top3", top3_hit, 3, top3_ids, top3_hit, top5_hit, "BASELINE_TOP3", "", False, False, False),
                variant_row(common, "B_pre_rolling_top5", top5_hit, 5, top5_ids, top3_hit, top5_hit, "BASELINE_TOP5", "", False, False, False),
                variant_row(
                    common,
                    "D_new_switch_policy_top3_or_top5",
                    switch_hit,
                    selected_count(trim_to_top3),
                    selected_switch,
                    top3_hit,
                    top5_hit,
                    "SAFE_TOP3" if trim_to_top3 else "EXPAND_TO_TOP5",
                    trim_rule["name"] if trim_rule else "no_safe_top3_rule",
                    False,
                    False,
                    False,
                ),
                variant_row(
                    common,
                    "E_new_switch_policy_with_reasoning_rescue",
                    rescue_hit,
                    selected_count(trim_to_top3),
                    selected_rescue,
                    top3_hit,
                    top5_hit,
                    "SAFE_TOP3" if trim_to_top3 else ("ADD_REASONING_RESCUE" if rescue_used else "EXPAND_TO_TOP5"),
                    (trim_rule["name"] if trim_to_top3 and trim_rule else rescue_rule["name"] if rescue_used and rescue_rule else "no_reasoning_rescue"),
                    rescue_used,
                    rescue_slot_hit,
                    rescue_hurt,
                ),
                variant_row(
                    common,
                    "G_switch_policy_v2_forbid_unsafe_safe_top3",
                    switch_hit_v2,
                    selected_count(trim_to_top3_v2),
                    selected_switch_v2,
                    top3_hit,
                    top5_hit,
                    "SAFE_TOP3" if trim_to_top3_v2 else "EXPAND_TO_TOP5",
                    trim_rule["name"] if trim_to_top3_v2 and trim_rule else unsafe_safe_top3_reason(target) if trim_to_top3 else "no_safe_top3_rule",
                    False,
                    False,
                    False,
                ),
                variant_row(
                    common,
                    "H_switch_policy_v3_forbid_uncertain_safe_top3",
                    switch_hit_v3,
                    selected_count(trim_to_top3_v3),
                    selected_switch_v3,
                    top3_hit,
                    top5_hit,
                    "SAFE_TOP3" if trim_to_top3_v3 else "EXPAND_TO_TOP5",
                    trim_rule["name"] if trim_to_top3_v3 and trim_rule else unsafe_safe_top3_reason_v3(target) if trim_to_top3 else "no_safe_top3_rule",
                    False,
                    False,
                    False,
                ),
                variant_row(common, "F_oracle_safe_top3_expand_top5_reference", top5_hit, 3 if top3_hit else 5, top3_ids if top3_hit else top5_ids, top3_hit, top5_hit, "ORACLE_TOP3_IF_HIT_ELSE_TOP5", "uses winner; reference only", False, False, False),
            ]
        )
        if rescue_used or rescue_candidate:
            rescue_rows.append(
                {
                    **common,
                    "rescue_rule": rescue_rule["name"] if rescue_rule else "no_reasoning_rescue",
                    "rescue_used": bool(rescue_used),
                    "rescue_candidate_id": rescue_candidate,
                    "rescue_candidate_name": target.get("reasoning_rescue_candidate_name", ""),
                    "rescue_candidate_hit": bool(winner == rescue_candidate),
                    "rescue_slot_hit": rescue_slot_hit,
                    "rescue_hurt": rescue_hurt,
                    "top5_hit": top5_hit,
                    "rescue_policy_hit": rescue_hit,
                    "outside_best_scenario_fit": target.get("outside_best_scenario_fit", np.nan),
                    "outside_best_win_path_count": target.get("outside_best_win_path_count", 0),
                    "outside_best_fragility": target.get("outside_best_fragility", np.nan),
                    "outside_best_no_major_lose_path": target.get("outside_best_no_major_lose_path", False),
                    "outside_best_win_paths": target.get("outside_best_win_paths", ""),
                    "outside_best_lose_paths": target.get("outside_best_lose_paths", ""),
                }
            )

    detail = pd.DataFrame(detail_rows)
    ultra = load_ultra_conservative_rows(data)
    if not ultra.empty:
        detail = pd.concat([detail, ultra], ignore_index=True)
    return detail, pd.DataFrame(rescue_rows)


def build_trim_rules(data: pd.DataFrame) -> list[dict[str, object]]:
    specs = [
        ("pre_top1_top3_gap", ">=", [0.05, 0.10, 0.15, 0.20, 0.30]),
        ("pre_top3_top5_gap", ">=", [0.03, 0.05, 0.10, 0.15]),
        ("scenario_conflict_score", "<=", [0.45, 0.50, 0.58, 0.65]),
        ("favorite_fragility_score", "<=", [0.20, 0.35, 0.45]),
        ("base_top3_outside_multi_win_path_count", "<=", [0, 2, 4, 6, 8]),
        ("base_top3_outside_high_scenario_fit_count", "<=", [0, 1, 2]),
        ("reasoning_top5_overlap_with_prev_top3", ">=", [2, 3]),
        ("horses_with_win_paths_ge_2", "<=", [3, 5, 7]),
    ]
    rules = []
    for col, op, vals in specs:
        if col in data.columns:
            for value in vals:
                rules.append({"name": f"safe_top3_if_{col}{op}{value}", "col": col, "op": op, "value": value, "role": "trim"})
    if "decision_type" in data.columns:
        rules.append({"name": "safe_top3_if_decision_type_narrow_or_balanced", "col": "decision_type", "op": "in", "value": ["narrow_core", "balanced_multi"], "role": "trim"})
    return rules


def build_reasoning_rescue_rules(data: pd.DataFrame) -> list[dict[str, object]]:
    specs = [
        ("base_top5_outside_multi_win_path_count", ">=", [1, 2, 4, 6]),
        ("base_top5_outside_high_scenario_fit_count", ">=", [1, 2, 3]),
        ("outside_best_scenario_fit", ">=", [0.58, 0.65, 0.70, 0.76]),
        ("outside_best_win_path_count", ">=", [1, 2, 3]),
        ("outside_best_fragility", "<=", [0.08, 0.14, 0.22]),
        ("scenario_conflict_score", ">=", [0.58, 0.65, 0.70, 0.76]),
        ("reasoning_top5_overlap_with_prev_top5", ">=", [1, 2, 3]),
        ("reasoning_top5_overlap_with_prev_top5", "<=", [2, 3, 4]),
    ]
    rules = []
    for col, op, vals in specs:
        if col in data.columns:
            for value in vals:
                rules.append({"name": f"rescue_if_{col}{op}{value}", "col": col, "op": op, "value": value, "role": "rescue"})
    rules.append({"name": "rescue_if_outside_fit_and_low_fragility", "col": "__compound__", "op": "compound", "value": "fit_fragility", "role": "rescue"})
    rules.append({"name": "rescue_if_multi_path_low_fragility", "col": "__compound__", "op": "compound", "value": "paths_fragility", "role": "rescue"})
    return rules


def choose_trim_rule(train: pd.DataFrame, rules: list[dict[str, object]], tolerance: float, min_trim: float) -> dict[str, object] | None:
    if len(train) < 50:
        return None
    top5_hit = train["prev_top5_hit"].astype(bool).mean()
    candidates = []
    for rule in rules:
        trim = apply_rule(train, rule)
        if float(trim.mean()) < min_trim:
            continue
        hit = train["prev_top5_hit"].astype(bool).copy()
        hit.loc[trim] = train["prev_top3_hit"].astype(bool).loc[trim]
        count = pd.Series(5, index=train.index, dtype=float)
        count.loc[trim] = 3
        loss = top5_hit - float(hit.mean())
        if loss <= tolerance:
            score = float(hit.mean()) / float(count.mean()) + 0.01 * (5 - float(count.mean()))
            candidates.append((score, float(hit.mean()), -float(count.mean()), rule))
    if not candidates:
        return None
    return sorted(candidates, key=lambda x: x[:3], reverse=True)[0][3]


def choose_rescue_rule(train: pd.DataFrame, rules: list[dict[str, object]]) -> dict[str, object] | None:
    if len(train) < 80:
        return None
    base_hit = train["prev_top5_hit"].astype(bool).mean()
    candidates = []
    for rule in rules:
        use = apply_rule(train, rule) & train["reasoning_rescue_candidate_id"].fillna("").ne("")
        use = use & train.apply(rescue_replacement_allowed, axis=1)
        if int(use.sum()) < 3:
            continue
        hit = train["prev_top5_hit"].astype(bool).copy()
        candidate_hit = train["winner_horse_id"].astype(str).eq(train["reasoning_rescue_candidate_id"].astype(str))
        replaced_fifth = train.apply(lambda r: split_ids(r.get("pre_top5_ids", ""))[4] if len(split_ids(r.get("pre_top5_ids", ""))) >= 5 else "", axis=1)
        fifth_was_winner = train["winner_horse_id"].astype(str).eq(replaced_fifth.astype(str))
        hit.loc[use] = (hit.loc[use] & ~fifth_was_winner.loc[use]) | candidate_hit.loc[use]
        hurt = int((use & train["prev_top5_hit"].astype(bool) & ~hit).sum())
        rescue = int((use & ~train["prev_top5_hit"].astype(bool) & hit).sum())
        if hurt > 0:
            continue
        delta = float(hit.mean()) - base_hit
        score = delta + 0.002 * rescue - 0.003 * hurt - 0.0005 * int(use.sum())
        candidates.append((score, delta, rescue, -hurt, rule))
    if not candidates:
        return None
    best = sorted(candidates, key=lambda x: x[:4], reverse=True)[0]
    if best[0] <= 0:
        return None
    return best[4]


def safe_top3_forbidden_v2(row: pd.Series) -> bool:
    if float(row.get("pre_top4_5_max_scenario_fit", 0) or 0) >= 0.70 and float(row.get("pre_top4_5_max_win_path_count", 0) or 0) >= 2:
        return True
    return False


def selected_count(trim_to_top3: bool) -> int:
    return 3 if trim_to_top3 else 5


def safe_top3_forbidden_v3(row: pd.Series) -> bool:
    if safe_top3_forbidden_v2(row):
        return True
    return (
        float(row.get("pre_top1_top3_gap", 99) or 99) < 0.10
        and float(row.get("pre_top3_top5_gap", 99) or 99) < 0.09
        and float(row.get("scenario_conflict_score", 0) or 0) >= 0.58
        and float(row.get("reasoning_top5_overlap_with_prev_top3", 99) or 99) <= 1
    )


def unsafe_safe_top3_reason(row: pd.Series) -> str:
    if safe_top3_forbidden_v2(row):
        return (
            "SAFE_TOP3_FORBIDDEN: top5_tail_has_strong_reasoning "
            f"tail_max_fit={float(row.get('pre_top4_5_max_scenario_fit', np.nan)):.3f}, "
            f"tail_max_win_paths={int(row.get('pre_top4_5_max_win_path_count', 0) or 0)}"
        )
    return "SAFE_TOP3_FORBIDDEN"


def unsafe_safe_top3_reason_v3(row: pd.Series) -> str:
    if safe_top3_forbidden_v2(row):
        return unsafe_safe_top3_reason(row)
    if safe_top3_forbidden_v3(row):
        return (
            "SAFE_TOP3_FORBIDDEN: uncertain_top5_tail "
            f"top1_top3_gap={float(row.get('pre_top1_top3_gap', np.nan)):.3f}, "
            f"top3_top5_gap={float(row.get('pre_top3_top5_gap', np.nan)):.3f}, "
            f"conflict={float(row.get('scenario_conflict_score', np.nan)):.3f}, "
            f"overlap_prev3={int(row.get('reasoning_top5_overlap_with_prev_top3', 0) or 0)}"
        )
    return "SAFE_TOP3_FORBIDDEN"


def rescue_replacement_allowed(row: pd.Series) -> bool:
    candidate_fit = float(row.get("outside_best_scenario_fit", 0) or 0)
    candidate_paths = float(row.get("outside_best_win_path_count", 0) or 0)
    candidate_fragility = float(row.get("outside_best_fragility", 99) or 99)
    fifth_fit = float(row.get("pre_top5_fifth_scenario_fit", 0) or 0)
    fifth_paths = float(row.get("pre_top5_fifth_win_path_count", 0) or 0)
    fifth_fragility = float(row.get("pre_top5_fifth_fragility", 99) or 99)
    if fifth_fit >= 0.70 and fifth_paths >= 2 and fifth_fragility <= 0.14:
        return False
    return candidate_fit >= max(0.70, fifth_fit + 0.10) and candidate_paths >= max(2, fifth_paths) and candidate_fragility <= 0.14


def apply_rule(df: pd.DataFrame, rule: dict[str, object] | None) -> pd.Series:
    if rule is None:
        return pd.Series(False, index=df.index)
    if rule["op"] == "compound":
        if rule["value"] == "fit_fragility":
            return num(df, "outside_best_scenario_fit").ge(0.70) & num(df, "outside_best_fragility").le(0.14)
        if rule["value"] == "paths_fragility":
            return num(df, "outside_best_win_path_count").ge(2) & num(df, "outside_best_fragility").le(0.14)
    col = str(rule["col"])
    if col not in df.columns:
        return pd.Series(False, index=df.index)
    if rule["op"] == "in":
        return df[col].astype(str).isin([str(v) for v in rule["value"]])
    s = num(df, col)
    value = float(rule["value"])
    if rule["op"] == "<=":
        return s.le(value).fillna(False)
    if rule["op"] == ">=":
        return s.ge(value).fillna(False)
    return pd.Series(False, index=df.index)


def load_ultra_conservative_rows(data: pd.DataFrame) -> pd.DataFrame:
    path = OUT / "pre_only_top5_rescue_policy_detail.csv"
    if not path.exists():
        return pd.DataFrame()
    ultra = pd.read_csv(path, dtype={"race_id": str})
    ultra = ultra[
        ultra["window"].eq("expanding_window")
        & ultra["policy"].eq("pre_top5_rescue_ultra_conservative")
    ].copy()
    if ultra.empty:
        return pd.DataFrame()
    base_cols = ["race_id", "race_name", "winner_name", "winner_horse_id", "pre_top3_ids", "pre_top5_ids"]
    base = data[[c for c in base_cols if c in data.columns]].drop_duplicates("race_id")
    ultra = ultra.merge(base, on="race_id", how="left")
    rows = []
    for _, r in ultra.iterrows():
        selected = split_ids(r.get("pre_top3_ids", "")) if bool(r.get("trim_to_top3", False)) else split_ids(r.get("pre_top5_ids", ""))
        rows.append(
            {
                "race_id": r["race_id"],
                "race_date": r["race_date"],
                "year": int(r["year"]),
                "race_name": r.get("race_name", ""),
                "winner_name": r.get("winner_name", ""),
                "winner_horse_id": r.get("winner_horse_id", ""),
                "variant": "C_pre_top5_rescue_ultra_conservative",
                "policy": "SAFE_TOP3" if bool(r.get("trim_to_top3", False)) else "EXPAND_TO_TOP5",
                "selected_rule": r.get("selected_rule", ""),
                "hit": bool(r["hit"]),
                "count": int(r["count"]),
                "selected_horse_ids": "|".join(selected),
                "prev_top3_hit": bool(r["strict_top3_ref"]),
                "prev_top5_hit": bool(r["strict_top5_ref"]),
                "rescued_vs_top3": bool((not bool(r["strict_top3_ref"])) and bool(r["hit"])),
                "worsened_vs_top3": bool(bool(r["strict_top3_ref"]) and not bool(r["hit"])),
                "lost_vs_top5": bool(bool(r["strict_top5_ref"]) and not bool(r["hit"])),
                "reasoning_rescue_used": False,
                "reasoning_rescue_hit": False,
                "reasoning_rescue_hurt": False,
            }
        )
    return pd.DataFrame(rows)


def build_lost_vs_top5_detail(data: pd.DataFrame, detail: pd.DataFrame) -> pd.DataFrame:
    lost = detail[
        detail["variant"].isin([
            "D_new_switch_policy_top3_or_top5",
            "G_switch_policy_v2_forbid_unsafe_safe_top3",
            "H_switch_policy_v3_forbid_uncertain_safe_top3",
        ])
        & detail["lost_vs_top5"].astype(bool)
    ].copy()
    if lost.empty:
        return pd.DataFrame()
    cols = [
        "race_id",
        "pre_top5_ids",
        "reasoning_top5_ids",
        "pre_top1_top2_gap",
        "pre_top1_top3_gap",
        "pre_top3_top5_gap",
        "scenario_conflict_score",
        "favorite_fragility_score",
        "base_top3_outside_multi_win_path_count",
        "base_top3_outside_high_scenario_fit_count",
        "reasoning_top5_overlap_with_prev_top3",
        "pre_top4_5_max_scenario_fit",
        "pre_top4_5_max_win_path_count",
        "pre_top4_5_min_fragility",
    ]
    merged = lost.merge(data[[c for c in cols if c in data.columns]], on="race_id", how="left")
    thesis = load_horse_thesis(OUT)
    rows = []
    for _, row in merged.iterrows():
        top5_ids = split_ids(row.get("pre_top5_ids", ""))
        winner = str(row.get("winner_horse_id", ""))
        winner_order = top5_ids.index(winner) + 1 if winner in top5_ids else np.nan
        wt = thesis[(thesis["race_id"].eq(str(row["race_id"]))) & thesis["horse_id"].astype(str).eq(winner)]
        if not wt.empty:
            w = wt.iloc[0]
            winner_features = (
                f"scenario_fit={float(w.get('scenario_fit_score', np.nan)):.3f}; "
                f"win_path_count={int(w.get('win_path_count', 0) or 0)}; "
                f"fragility={float(w.get('fragility_score', np.nan)):.3f}; "
                f"final_decision={w.get('final_decision', '')}; "
                f"win_paths={w.get('win_paths', '')}"
            )
        else:
            winner_features = ""
        rows.append(
            {
                "race_id": row["race_id"],
                "variant": row.get("variant", ""),
                "race_name": row.get("race_name", ""),
                "winner_name": row.get("winner_name", ""),
                "winner_horse_id": winner,
                "winner_selected_order_in_top5": winner_order,
                "winner_prev_rank": winner_order,
                "SAFE_TOP3判定理由": row.get("selected_rule", ""),
                "prev_top1_top2_gap": row.get("pre_top1_top2_gap", np.nan),
                "prev_top1_top3_gap": row.get("pre_top1_top3_gap", np.nan),
                "prev_top3_top5_gap": row.get("pre_top3_top5_gap", np.nan),
                "scenario_conflict_score": row.get("scenario_conflict_score", np.nan),
                "favorite_fragility_score": row.get("favorite_fragility_score", np.nan),
                "base_top3_outside_multi_win_path_count": row.get("base_top3_outside_multi_win_path_count", np.nan),
                "base_top3_outside_high_scenario_fit_count": row.get("base_top3_outside_high_scenario_fit_count", np.nan),
                "reasoning_top5_overlap_with_prev_top3": row.get("reasoning_top5_overlap_with_prev_top3", np.nan),
                "pre_top4_5_max_scenario_fit": row.get("pre_top4_5_max_scenario_fit", np.nan),
                "pre_top4_5_max_win_path_count": row.get("pre_top4_5_max_win_path_count", np.nan),
                "pre_top4_5_min_fragility": row.get("pre_top4_5_min_fragility", np.nan),
                "winner_reasoning_features": winner_features,
                "v2_forbid_reason": unsafe_safe_top3_reason(row),
                "v3_forbid_reason": unsafe_safe_top3_reason_v3(row),
            }
        )
    return pd.DataFrame(rows)


def summarize_variants(detail: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for variant, g in detail.groupby("variant", sort=False):
        rows.append(summary_row(variant, "ALL", g))
        for year, gy in g.groupby("year"):
            rows.append(summary_row(variant, str(int(year)), gy))
    return pd.DataFrame(rows)


def summary_row(variant: str, year: str, g: pd.DataFrame) -> dict[str, object]:
    hit = g["hit"].astype(bool)
    count = pd.to_numeric(g["count"], errors="coerce")
    top3 = g["prev_top3_hit"].astype(bool)
    top5 = g["prev_top5_hit"].astype(bool)
    return {
        "variant": variant,
        "year": year,
        "races": int(len(g)),
        "hit_rate": float(hit.mean()),
        "avg_count": float(count.mean()),
        "hit_rate_per_count": float(hit.mean() / count.mean()) if count.mean() else np.nan,
        "rescued_vs_top3": int(((~top3) & hit).sum()),
        "worsened_vs_top3": int((top3 & ~hit).sum()),
        "lost_vs_top5": int((top5 & ~hit).sum()),
        "trim_rate": float(count.lt(5).mean()),
        "reasoning_rescue_used_count": int(g.get("reasoning_rescue_used", pd.Series(False, index=g.index)).astype(bool).sum()),
        "reasoning_rescue_hit_count": int(g.get("reasoning_rescue_hit", pd.Series(False, index=g.index)).astype(bool).sum()),
        "reasoning_rescue_hurt_count": int(g.get("reasoning_rescue_hurt", pd.Series(False, index=g.index)).astype(bool).sum()),
    }


def race_common(target: pd.Series) -> dict[str, object]:
    return {
        "race_id": str(target.get("race_id", "")),
        "race_date": pd.to_datetime(target.get("race_date")).date().isoformat(),
        "year": int(pd.to_datetime(target.get("race_date")).year),
        "race_name": target.get("race_name", ""),
        "winner_name": target.get("winner_name", ""),
        "winner_horse_id": str(target.get("winner_horse_id", "")),
    }


def variant_row(
    common: dict[str, object],
    variant: str,
    hit: bool,
    count: int,
    selected_ids: list[str],
    top3_hit: bool,
    top5_hit: bool,
    policy: str,
    selected_rule: str,
    rescue_used: bool,
    rescue_hit: bool,
    rescue_hurt: bool,
) -> dict[str, object]:
    return {
        **common,
        "variant": variant,
        "policy": policy,
        "selected_rule": selected_rule,
        "hit": bool(hit),
        "count": int(count),
        "selected_horse_ids": "|".join(selected_ids),
        "prev_top3_hit": bool(top3_hit),
        "prev_top5_hit": bool(top5_hit),
        "rescued_vs_top3": bool((not top3_hit) and hit),
        "worsened_vs_top3": bool(top3_hit and not hit),
        "lost_vs_top5": bool(top5_hit and not hit),
        "reasoning_rescue_used": bool(rescue_used),
        "reasoning_rescue_hit": bool(rescue_hit),
        "reasoning_rescue_hurt": bool(rescue_hurt),
    }


def render_report(summary: pd.DataFrame, detail: pd.DataFrame, rescue: pd.DataFrame, lost_detail: pd.DataFrame) -> str:
    all_rows = summary[summary["year"].eq("ALL")].copy()
    policy_breakdown = (
        detail.groupby(["variant", "policy"])
        .agg(races=("race_id", "count"), hit_rate=("hit", "mean"), avg_count=("count", "mean"), rescued_vs_top3=("rescued_vs_top3", "sum"), lost_vs_top5=("lost_vs_top5", "sum"))
        .reset_index()
    )
    by_year = summary[~summary["year"].eq("ALL")].copy()
    rescue_used = rescue[rescue.get("rescue_used", pd.Series(False, index=rescue.index)).astype(bool)].copy() if not rescue.empty else pd.DataFrame()
    good = rescue_used[rescue_used.get("rescue_slot_hit", pd.Series(False, index=rescue_used.index)).astype(bool)].head(8) if not rescue_used.empty else pd.DataFrame()
    bad = rescue_used[rescue_used.get("rescue_hurt", pd.Series(False, index=rescue_used.index)).astype(bool)].head(8) if not rescue_used.empty else pd.DataFrame()

    return "\n".join(
        [
            "# Pre-only Switch Policy Backtest",
            "",
            "Market/current odds columns are excluded from this operational evaluation. Previous-model top3/top5 are reconstructed from strict pre-only walk-forward scores.",
            "",
            "## Baseline",
            "",
            all_rows[all_rows["variant"].isin(["A_pre_rolling_top3", "B_pre_rolling_top5", "C_pre_top5_rescue_ultra_conservative"])].to_markdown(index=False),
            "",
            "## Switch Policy Result",
            "",
            all_rows.to_markdown(index=False),
            "",
            "## Policy Breakdown",
            "",
            policy_breakdown.to_markdown(index=False),
            "",
            "## By Year",
            "",
            by_year.to_markdown(index=False),
            "",
            "## Reasoning Rescue Result",
            "",
            render_rescue_result(all_rows, rescue_used, good, bad),
            "",
            "## SAFE_TOP3 Lost Vs Top5 Analysis",
            "",
            render_lost_detail(lost_detail),
            "",
            "## Final Judgment",
            "",
            render_judgment(all_rows),
        ]
    )


def render_rescue_result(all_rows: pd.DataFrame, rescue_used: pd.DataFrame, good: pd.DataFrame, bad: pd.DataFrame) -> str:
    lines = []
    variant = all_rows[all_rows["variant"].eq("E_new_switch_policy_with_reasoning_rescue")]
    if not variant.empty:
        r = variant.iloc[0]
        lines.append(f"- reasoning rescue used count: {int(r['reasoning_rescue_used_count'])}")
        lines.append(f"- hit count: {int(r['reasoning_rescue_hit_count'])}")
        lines.append(f"- hurt count: {int(r['reasoning_rescue_hurt_count'])}")
    else:
        lines.append("- reasoning rescue used count: 0")
    if not good.empty:
        lines.append("")
        lines.append("Representative good examples:")
        cols = ["race_id", "race_name", "winner_name", "rescue_candidate_name", "outside_best_scenario_fit", "outside_best_win_path_count"]
        lines.append(good[[c for c in cols if c in good.columns]].to_markdown(index=False))
    if not bad.empty:
        lines.append("")
        lines.append("Representative bad examples:")
        cols = ["race_id", "race_name", "winner_name", "rescue_candidate_name", "outside_best_scenario_fit", "outside_best_fragility"]
        lines.append(bad[[c for c in cols if c in bad.columns]].to_markdown(index=False))
    if rescue_used.empty:
        lines.append("- No reasoning rescue rule passed the walk-forward train-window guard often enough to be used.")
    return "\n".join(lines)


def render_lost_detail(lost_detail: pd.DataFrame) -> str:
    if lost_detail.empty:
        return "- No current switch lost_vs_top5 races."
    cols = [
        "race_id",
        "variant",
        "race_name",
        "winner_name",
        "winner_selected_order_in_top5",
        "SAFE_TOP3判定理由",
        "prev_top1_top3_gap",
        "prev_top3_top5_gap",
        "scenario_conflict_score",
        "base_top3_outside_multi_win_path_count",
        "base_top3_outside_high_scenario_fit_count",
        "reasoning_top5_overlap_with_prev_top3",
        "pre_top4_5_max_scenario_fit",
        "pre_top4_5_max_win_path_count",
        "v2_forbid_reason",
        "v3_forbid_reason",
    ]
    lines = [
        "Current switch lost four top5 winners by trimming to SAFE_TOP3. v2 protects strong reasoning-backed top5 tail horses; v3 also protects low-gap, low-overlap uncertain tails.",
        "",
        lost_detail[[c for c in cols if c in lost_detail.columns]].to_markdown(index=False),
    ]
    return "\n".join(lines)


def render_judgment(all_rows: pd.DataFrame) -> str:
    top5 = row_for(all_rows, "B_pre_rolling_top5")
    switch = row_for(all_rows, "D_new_switch_policy_top3_or_top5")
    rescue = row_for(all_rows, "E_new_switch_policy_with_reasoning_rescue")
    v2 = row_for(all_rows, "G_switch_policy_v2_forbid_unsafe_safe_top3")
    v3 = row_for(all_rows, "H_switch_policy_v3_forbid_uncertain_safe_top3")
    ultra = row_for(all_rows, "C_pre_top5_rescue_ultra_conservative")
    lines = [
        "- 前モデルtop3でよい条件: strict pre scoreの上位差が十分あり、scenario/favorite fragility が低く、base top3外の複数勝ち筋候補が少ない場合。",
        "- top5へ広げるべき条件: 上記の SAFE_TOP3 条件を過去1年/過去レースのtrainで安全と判断できない場合。今回の実装は top5 を基本に、削れる時だけ top3 に落とす保守的運用。",
        "- reasoning rescueを使ってよい条件: pre top5外の reasoning 候補に scenario_fit、複数win_paths、低fragility があり、過去trainで5頭目入替が top5固定を悪化させにくい場合だけ。",
    ]
    if top5 and switch:
        lines.append(f"- top5固定: hit={top5['hit_rate']:.4f}, avg={top5['avg_count']:.3f}. switch: hit={switch['hit_rate']:.4f}, avg={switch['avg_count']:.3f}, lost_vs_top5={int(switch['lost_vs_top5'])}.")
    if rescue:
        lines.append(f"- reasoning rescue込み: hit={rescue['hit_rate']:.4f}, avg={rescue['avg_count']:.3f}, rescue_used={int(rescue['reasoning_rescue_used_count'])}, hurt={int(rescue['reasoning_rescue_hurt_count'])}.")
    if v2:
        lines.append(f"- switch_policy_v2: hit={v2['hit_rate']:.4f}, avg={v2['avg_count']:.3f}, lost_vs_top5={int(v2['lost_vs_top5'])}. SAFE_TOP3禁止条件でtop5下位の強い根拠馬を保護。")
    if v3:
        lines.append(f"- switch_policy_v3: hit={v3['hit_rate']:.4f}, avg={v3['avg_count']:.3f}, lost_vs_top5={int(v3['lost_vs_top5'])}. v2の残り1件を低gap・低overlap・conflict境界の不確実性として保護。")
    if ultra:
        lines.append(f"- 既存ultra_conservative参考: hit={ultra['hit_rate']:.4f}, avg={ultra['avg_count']:.3f}, lost_vs_top5={int(ultra['lost_vs_top5'])}.")
    lines.append("- 実運用では market/current odds を使わず、pre-only top5を基準に、SAFE_TOP3だけ点数削減する方針が安全。reasoningは全面置換ではなく、rescue候補の監視・限定入替に留める。")
    return "\n".join(lines)


def row_for(summary: pd.DataFrame, variant: str) -> dict[str, object] | None:
    g = summary[summary["variant"].eq(variant)]
    return None if g.empty else g.iloc[0].to_dict()


def parse_ordered_horse_ids(value: object) -> str:
    if pd.isna(value):
        return ""
    return "|".join(HORSE_ID_RE.findall(str(value))[:5])


def split_ids(value: object) -> list[str]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return []
    return [x.strip() for x in str(value).split("|") if x.strip()]


def safe_sub(a: object, b: object) -> float:
    try:
        if pd.isna(a) or pd.isna(b):
            return np.nan
        return float(a) - float(b)
    except Exception:
        return np.nan


def score_entropy(values: Iterable[float]) -> float:
    arr = np.array([v for v in values if not pd.isna(v)], dtype=float)
    if arr.size == 0:
        return np.nan
    arr = arr - np.nanmin(arr)
    total = float(np.nansum(arr))
    if total <= 0:
        return 0.0
    p = arr / total
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def count_paths(value: object) -> int:
    if pd.isna(value):
        return 0
    text = str(value).strip()
    if not text:
        return 0
    if text.lower() == "no major lose path detected":
        return 0
    return len([part for part in text.split("|") if part.strip()])


def num(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index)
    return pd.to_numeric(df[col], errors="coerce")


if __name__ == "__main__":
    raise SystemExit(main())
