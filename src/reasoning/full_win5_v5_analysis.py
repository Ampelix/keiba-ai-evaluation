from __future__ import annotations

import argparse
from functools import reduce
from operator import mul
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .pre_only_switch_policy import OUT, build_race_level_dataset, split_ids


BASE_VARIANTS = [
    "pre_rolling_top5",
    "switch_policy_v3",
    "switch_policy_v4",
    "ultra_conservative",
    "oracle_top3_if_hit_else_top5",
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate switch_policy_v4 and search v5 full WIN5 compression rules.")
    parser.add_argument("--output-dir", default=str(OUT))
    args = parser.parse_args(argv)

    out_dir = Path(args.output_dir)
    decisions = load_decisions(out_dir)
    day_detail = load_day_detail(out_dir)
    reasoning = load_reasoning_features(out_dir)
    race_frame = build_race_frame(decisions, day_detail, reasoning)

    v4_trim = build_v4_trim_detail(race_frame)
    oos = build_v4_oos(day_detail)
    candidate_rules = evaluate_v5_candidates(race_frame)
    v5_decisions = build_v5_decisions(race_frame, candidate_rules)
    v5_day_detail = build_day_detail(v5_decisions, day_detail)
    v5_summary = summarize(v5_day_detail)
    fixed_v5_rule = "v5_v4_plus_other_or_unknown_class"
    fixed_v5_oos = build_fixed_variant_oos(v5_day_detail, fixed_v5_rule)
    fixed_v5_dropped = build_fixed_v5_dropped_winner_detail(race_frame, fixed_v5_rule)
    dropped_risk = build_dropped_winner_risk(fixed_v5_dropped, v5_day_detail)
    safe_guard_decisions = build_v5_safe_guard_decisions(race_frame)
    safe_guard_day = build_day_detail(pd.concat([baseline_decisions_from_frame(race_frame), safe_guard_decisions], ignore_index=True), None)
    safe_guard_summary = summarize(safe_guard_day)

    v4_trim.to_csv(out_dir / "full_win5_v4_trim_detail.csv", index=False)
    candidate_rules.to_csv(out_dir / "full_win5_v5_candidate_rules.csv", index=False)
    v5_summary.to_csv(out_dir / "backtest_full_win5_ticket_compression_pre_only_v5.csv", index=False)
    fixed_v5_oos.to_csv(out_dir / "full_win5_v5_other_unknown_out_of_sample.csv", index=False)
    fixed_v5_dropped.to_csv(out_dir / "full_win5_v5_other_unknown_dropped_winners.csv", index=False)
    dropped_risk.to_csv(out_dir / "full_win5_v5_dropped_winner_risk.csv", index=False)
    (out_dir / "backtest_full_win5_ticket_compression_pre_only_v5.md").write_text(
        render_v5_report(v5_summary, v4_trim, candidate_rules, oos),
        encoding="utf-8",
    )
    (out_dir / "full_win5_v5_out_of_sample.md").write_text(render_oos_report(oos), encoding="utf-8")
    (out_dir / "full_win5_v5_other_unknown_out_of_sample.md").write_text(
        render_fixed_v5_oos_report(fixed_v5_rule, fixed_v5_oos, fixed_v5_dropped),
        encoding="utf-8",
    )
    (out_dir / "full_win5_v5_dropped_winner_risk.md").write_text(render_dropped_risk_report(dropped_risk), encoding="utf-8")
    (out_dir / "backtest_full_win5_v5_safe_guard.md").write_text(render_safe_guard_report(safe_guard_summary, dropped_risk), encoding="utf-8")
    print(f"wrote {out_dir / 'backtest_full_win5_ticket_compression_pre_only_v5.md'}")
    return 0


def load_decisions(out_dir: Path) -> pd.DataFrame:
    path = out_dir / "full_win5_race_decision_pre_only.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run python -m src.reasoning.full_win5_ticket_compression first.")
    df = pd.read_csv(path, dtype={"race_id": str, "winner_horse_id": str})
    df["race_date"] = df["race_date"].astype(str)
    return df


def load_day_detail(out_dir: Path) -> pd.DataFrame:
    path = out_dir / "full_win5_day_detail_pre_only.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run python -m src.reasoning.full_win5_ticket_compression first.")
    return pd.read_csv(path)


def load_reasoning_features(out_dir: Path) -> pd.DataFrame:
    try:
        r = build_race_level_dataset(out_dir)
    except Exception:
        r = pd.DataFrame()
    if r.empty:
        return pd.DataFrame(columns=["race_id"])
    cols = [
        "race_id",
        "decision_type",
        "scenario_conflict_score",
        "favorite_fragility_score",
        "base_top3_outside_multi_win_path_count",
        "base_top3_outside_high_scenario_fit_count",
        "reasoning_top5_overlap_with_prev_top3",
        "pre_top1_top3_gap",
        "pre_top3_top5_gap",
        "pre_top4_5_max_scenario_fit",
        "pre_top4_5_max_win_path_count",
        "pre_top4_5_min_fragility",
        "pre_top5_fifth_scenario_fit",
        "pre_top5_fifth_win_path_count",
        "pre_top5_fifth_fragility",
    ]
    out = r[[c for c in cols if c in r.columns]].drop_duplicates("race_id").copy()
    out["race_id"] = out["race_id"].astype(str)
    return out


def build_race_frame(decisions: pd.DataFrame, day_detail: pd.DataFrame, reasoning: pd.DataFrame) -> pd.DataFrame:
    top5 = decisions[decisions["variant"].eq("pre_rolling_top5")].copy()
    top3 = decisions[decisions["variant"].eq("pre_rolling_top3")][["race_id", "selected_horse_ids", "hit"]].rename(
        columns={"selected_horse_ids": "top3_horse_ids", "hit": "top3_hit"}
    )
    v3 = decisions[decisions["variant"].eq("switch_policy_v3")][["race_id", "count", "hit", "policy", "selected_rule"]].rename(
        columns={"count": "v3_count", "hit": "v3_hit", "policy": "v3_policy", "selected_rule": "v3_trim_reason"}
    )
    v4 = decisions[decisions["variant"].eq("switch_policy_v4")][["race_id", "count", "hit", "policy", "selected_rule"]].rename(
        columns={"count": "v4_count", "hit": "v4_hit", "policy": "v4_policy", "selected_rule": "v4_trim_reason"}
    )
    top5 = top5.rename(
        columns={
            "selected_horse_ids": "top5_horse_ids",
            "hit": "top5_hit",
            "count": "top5_count",
            "winner_selected_order_in_top5": "winner_selected_order_in_top5",
        }
    )
    keep = [
        "race_id",
        "race_date",
        "year",
        "race_name",
        "winner_horse_id",
        "winner_name",
        "surface",
        "distance_group",
        "class_group",
        "selected_model",
        "top5_horse_ids",
        "top5_count",
        "top5_hit",
        "prev_top3_hit",
        "prev_top5_hit",
        "winner_selected_order_in_top5",
    ]
    frame = top5[[c for c in keep if c in top5.columns]].merge(top3, on="race_id", how="left").merge(v3, on="race_id", how="left").merge(v4, on="race_id", how="left")
    if not reasoning.empty:
        frame = frame.merge(reasoning, on="race_id", how="left")
    else:
        frame["has_reasoning_features"] = False
    frame["has_reasoning_features"] = frame.get("scenario_conflict_score", pd.Series(index=frame.index, dtype=float)).notna()
    for c in [
        "scenario_conflict_score",
        "favorite_fragility_score",
        "base_top3_outside_multi_win_path_count",
        "base_top3_outside_high_scenario_fit_count",
        "reasoning_top5_overlap_with_prev_top3",
        "pre_top1_top3_gap",
        "pre_top3_top5_gap",
        "pre_top4_5_max_scenario_fit",
        "pre_top4_5_max_win_path_count",
        "pre_top4_5_min_fragility",
        "pre_top5_fifth_scenario_fit",
        "pre_top5_fifth_win_path_count",
        "pre_top5_fifth_fragility",
    ]:
        frame[c] = pd.to_numeric(frame.get(c), errors="coerce")
    top5_days = set(
        day_detail[
            day_detail["variant"].eq("pre_rolling_top5")
            & day_detail["official_full_win5_allowed"].astype(bool)
            & day_detail["hit_day"].astype(bool)
        ]["race_date"].astype(str)
    )
    official_dates = set(
        day_detail[
            day_detail["variant"].eq("pre_rolling_top5")
            & day_detail["official_full_win5_allowed"].astype(bool)
        ]["race_date"].astype(str)
    )
    frame["on_pre_top5_hit_day"] = frame["race_date"].astype(str).isin(top5_days)
    frame["official_full_win5_allowed"] = frame["race_date"].astype(str).isin(official_dates)
    return frame


def build_v4_trim_detail(frame: pd.DataFrame) -> pd.DataFrame:
    trimmed = frame[frame["v4_count"].lt(frame["top5_count"])].copy()
    trimmed["selected_count_before"] = trimmed["top5_count"]
    trimmed["selected_count_after"] = trimmed["v4_count"]
    trimmed["v4_dropped_winner"] = trimmed["top5_hit"].astype(bool) & (~trimmed["v4_hit"].astype(bool))
    cols = [
        "race_date",
        "race_id",
        "race_name",
        "year",
        "surface",
        "distance_group",
        "class_group",
        "selected_count_before",
        "selected_count_after",
        "winner_name",
        "winner_selected_order_in_top5",
        "top5_hit",
        "v4_hit",
        "v4_dropped_winner",
        "on_pre_top5_hit_day",
        "v4_trim_reason",
        "scenario_conflict_score",
        "favorite_fragility_score",
        "pre_top4_5_max_scenario_fit",
        "pre_top4_5_max_win_path_count",
    ]
    return trimmed[[c for c in cols if c in trimmed.columns]].sort_values(["race_date", "race_id"])


def build_v4_oos(day_detail: pd.DataFrame) -> pd.DataFrame:
    rows = []
    periods = [
        ("train_2023", "test_2024", [2024], "walk_forward"),
        ("train_2023_2024", "test_2025", [2025], "walk_forward_primary"),
        ("train_2024_2025", "test_2023", [2023], "leave_one_year_out_uses_future_for_rule_check"),
        ("train_2023_2025", "test_2024", [2024], "leave_one_year_out_uses_future_for_rule_check"),
        ("train_2023_2024", "test_2025_loo", [2025], "leave_one_year_out"),
    ]
    official = day_detail[day_detail["official_full_win5_allowed"].astype(bool)].copy()
    for train, test, years, mode in periods:
        top5 = official[official["variant"].eq("pre_rolling_top5") & official["year"].isin(years)]
        v4 = official[official["variant"].eq("switch_policy_v4") & official["year"].isin(years)]
        rows.append(compare_period(train, test, mode, top5, v4))
    return pd.DataFrame(rows)


def build_fixed_variant_oos(day_detail: pd.DataFrame, variant_name: str) -> pd.DataFrame:
    rows = []
    periods = [
        ("train_2023", "test_2024", [2024], "walk_forward"),
        ("train_2023_2024", "test_2025", [2025], "walk_forward_primary"),
        ("train_2024_2025", "test_2023", [2023], "leave_one_year_out_uses_future_for_rule_check"),
        ("train_2023_2025", "test_2024", [2024], "leave_one_year_out_uses_future_for_rule_check"),
        ("train_2023_2024", "test_2025_loo", [2025], "leave_one_year_out"),
    ]
    official = day_detail[day_detail["official_full_win5_allowed"].astype(bool)].copy()
    for train, test, years, mode in periods:
        top5 = official[official["variant"].eq("pre_rolling_top5") & official["year"].isin(years)]
        variant = official[official["variant"].eq(variant_name) & official["year"].isin(years)]
        row = compare_period(train, test, mode, top5, variant)
        row["hit_days_variant"] = row.pop("hit_days_v4")
        row["avg_tickets_variant"] = row.pop("avg_tickets_v4")
        row["variant"] = variant_name
        rows.append(row)
    return pd.DataFrame(rows)


def build_fixed_v5_dropped_winner_detail(frame: pd.DataFrame, variant_name: str) -> pd.DataFrame:
    predicate = dict(candidate_rule_definitions())[variant_name]
    decisions = apply_candidate_rule(frame, variant_name, predicate)
    rows = decisions[decisions["lost_vs_top5"].astype(bool)].copy()
    if rows.empty:
        return rows
    enrich_cols = [
        "race_id",
        "race_date",
        "year",
        "race_name",
        "surface",
        "distance_group",
        "class_group",
        "winner_name",
        "winner_selected_order_in_top5",
        "top5_hit",
        "v4_count",
        "v4_trim_reason",
        "on_pre_top5_hit_day",
        "scenario_conflict_score",
        "favorite_fragility_score",
        "pre_top4_5_max_scenario_fit",
        "pre_top4_5_max_win_path_count",
        "pre_top4_5_min_fragility",
    ]
    info = frame[[c for c in enrich_cols if c in frame.columns]].copy()
    out = rows.drop(columns=[c for c in rows.columns if c in info.columns and c != "race_id"], errors="ignore").merge(info, on="race_id", how="left")
    out["v5_dropped_winner"] = True
    out["affected_top5_hit_day"] = out["on_pre_top5_hit_day"].astype(bool)
    cols = [
        "race_date",
        "race_id",
        "race_name",
        "year",
        "surface",
        "distance_group",
        "class_group",
        "winner_name",
        "winner_selected_order_in_top5",
        "top5_hit",
        "hit",
        "v5_dropped_winner",
        "on_pre_top5_hit_day",
        "affected_top5_hit_day",
        "selected_rule",
        "v4_count",
        "v4_trim_reason",
        "scenario_conflict_score",
        "favorite_fragility_score",
        "pre_top4_5_max_scenario_fit",
        "pre_top4_5_max_win_path_count",
        "pre_top4_5_min_fragility",
        "selected_horse_ids",
    ]
    return out[[c for c in cols if c in out.columns]].sort_values(["race_date", "race_id"])


def build_dropped_winner_risk(dropped: pd.DataFrame, day_detail: pd.DataFrame) -> pd.DataFrame:
    if dropped.empty:
        return dropped
    top5_races = load_decisions(OUT)
    top5 = top5_races[top5_races["variant"].eq("pre_rolling_top5")][["race_date", "race_id", "hit"]].rename(columns={"hit": "top5_race_hit"})
    v5 = top5_races[top5_races["variant"].eq("pre_rolling_top5")][["race_date", "race_id"]].copy()
    # Recreate fixed v5 race hits from dropped table context and existing v5 output.
    v5_all = pd.read_csv(OUT / "backtest_full_win5_ticket_compression_pre_only_v5.csv")
    del v5_all
    fixed_decisions = apply_candidate_rule(build_race_frame(load_decisions(OUT), load_day_detail(OUT), load_reasoning_features(OUT)), "v5_v4_plus_other_or_unknown_class", dict(candidate_rule_definitions())["v5_v4_plus_other_or_unknown_class"])
    v5 = fixed_decisions[["race_date", "race_id", "hit"]].rename(columns={"hit": "v5_race_hit"})
    merged = dropped.merge(top5, on=["race_date", "race_id"], how="left").merge(v5, on=["race_date", "race_id"], how="left")
    top5_by_day = top5.groupby("race_date")["top5_race_hit"].sum().to_dict()
    v5_by_day = v5.groupby("race_date")["v5_race_hit"].sum().to_dict()
    merged["same_day_top5_hit_count_other_4_races"] = merged.apply(lambda r: int(top5_by_day.get(r["race_date"], 0) - int(bool(r["top5_race_hit"]))), axis=1)
    merged["same_day_v5_hit_count_other_4_races"] = merged.apply(lambda r: int(v5_by_day.get(r["race_date"], 0) - int(bool(r["v5_race_hit"]))), axis=1)
    merged["near_miss_risk"] = merged["same_day_top5_hit_count_other_4_races"].ge(4)
    return merged.sort_values(["near_miss_risk", "race_date", "race_id"], ascending=[False, True, True])


def build_v5_safe_guard_decisions(frame: pd.DataFrame) -> pd.DataFrame:
    return apply_candidate_rule(frame, "v5_safe_guard", v5_safe_guard_predicate)


def v5_safe_guard_predicate(r: pd.Series) -> bool:
    if not dict(candidate_rule_definitions())["v5_v4_plus_other_or_unknown_class"](r):
        return False
    if str(r.get("distance_group", "")) in {"middle", "long"}:
        return False
    if has_reasoning(r):
        if val(r, "pre_top4_5_max_scenario_fit") >= 0.58:
            return False
        if val(r, "pre_top4_5_max_win_path_count") >= 2:
            return False
    return True


def compare_period(train: str, test: str, mode: str, top5: pd.DataFrame, variant: pd.DataFrame) -> dict[str, object]:
    top5_hits = int(top5["hit_day"].astype(bool).sum())
    variant_hits = int(variant["hit_day"].astype(bool).sum())
    top5_tickets = pd.to_numeric(top5["selected_count_product"], errors="coerce").fillna(0)
    variant_tickets = pd.to_numeric(variant["selected_count_product"], errors="coerce").fillna(0)
    return {
        "train_period": train,
        "test_period": test,
        "mode": mode,
        "full_win5_days": int(len(top5)),
        "hit_days_top5": top5_hits,
        "hit_days_v4": variant_hits,
        "missed_days_vs_top5": int(variant["missed_day_vs_top5"].astype(bool).sum()),
        "avg_tickets_top5": float(top5_tickets.mean()) if len(top5) else np.nan,
        "avg_tickets_v4": float(variant_tickets.mean()) if len(variant) else np.nan,
        "reduction": 1.0 - float(variant_tickets.sum()) / float(top5_tickets.sum()) if top5_tickets.sum() else np.nan,
    }


def candidate_rule_definitions() -> list[tuple[str, Callable[[pd.Series], bool]]]:
    return [
        ("v5_v4_plus_non_g2g3_mile", lambda r: r["class_group"] != "g2_g3" and r["distance_group"] == "mile"),
        ("v5_v4_plus_other_or_unknown_class", lambda r: r["class_group"] == "other_or_unknown"),
        ("v5_v4_plus_low_scenario_conflict_058", lambda r: has_reasoning(r) and val(r, "scenario_conflict_score") <= 0.58),
        ("v5_v4_plus_low_favorite_fragility_045", lambda r: has_reasoning(r) and val(r, "favorite_fragility_score") <= 0.45),
        ("v5_v4_plus_low_outside_paths_4", lambda r: has_reasoning(r) and val(r, "base_top3_outside_multi_win_path_count") <= 4),
        ("v5_v4_plus_tail_weak_fit058_paths1", lambda r: has_reasoning(r) and val(r, "pre_top4_5_max_scenario_fit") < 0.58 and val(r, "pre_top4_5_max_win_path_count") <= 1),
        ("v5_v4_plus_gap_high_015_005", lambda r: has_reasoning(r) and val(r, "pre_top1_top3_gap") >= 0.15 and val(r, "pre_top3_top5_gap") >= 0.05),
        ("v5_v4_plus_overlap_prev3_ge3", lambda r: has_reasoning(r) and val(r, "reasoning_top5_overlap_with_prev_top3") >= 3),
        ("v5_v4_plus_non_g2g3_sprint_or_mile", lambda r: r["class_group"] != "g2_g3" and r["distance_group"] in {"sprint", "mile"}),
        ("v5_v4_plus_non_g2g3_sprint_mile_tail_safe", lambda r: r["class_group"] != "g2_g3" and r["distance_group"] in {"sprint", "mile"} and tail_not_reasoning_backed(r)),
    ]


def evaluate_v5_candidates(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    baseline = baseline_decisions_from_frame(frame)
    for name, predicate in candidate_rule_definitions():
        decisions = pd.concat([baseline, apply_candidate_rule(frame, name, predicate)], ignore_index=True)
        day = build_day_detail(decisions, None)
        summary = summarize(day)
        all_row = summary[summary["year"].eq("ALL") & summary["variant"].eq(name)].iloc[0].to_dict()
        year_missed = summary[~summary["year"].eq("ALL") & summary["variant"].eq(name)][["year", "missed_days_vs_top5"]]
        by_year_missed = ";".join(f"{int(r.year)}={int(r.missed_days_vs_top5)}" for _, r in year_missed.iterrows())
        rows.append(
            {
                "rule": name,
                **{k: all_row[k] for k in all_row if k not in {"variant", "year"}},
                "by_year_missed": by_year_missed,
                "adoption_candidate": bool(all_row["missed_days_vs_top5"] == 0 and all_row["hit_days"] >= baseline_top5_hit_days(frame) and all_row["ticket_reduction_rate"] > v4_reduction(frame)),
            }
        )
    return pd.DataFrame(rows).sort_values(["adoption_candidate", "ticket_reduction_rate", "hit_days"], ascending=[False, False, False])


def build_v5_decisions(frame: pd.DataFrame, candidate_rules: pd.DataFrame) -> pd.DataFrame:
    rows = []
    base_variants = {
        "pre_rolling_top5": ("top5_horse_ids", "BASELINE_TOP5", "top5"),
        "switch_policy_v3": (None, None, None),
        "switch_policy_v4": (None, None, None),
        "ultra_conservative": (None, None, None),
        "oracle_top3_if_hit_else_top5": (None, None, None),
    }
    # Reuse already materialized base variant decisions for exact parity.
    original = load_decisions(OUT)
    rows.append(original[original["variant"].isin(BASE_VARIANTS)].copy())
    for _, rule in candidate_rules.iterrows():
        name = str(rule["rule"])
        predicate = dict(candidate_rule_definitions())[name]
        rows.append(apply_candidate_rule(frame, name, predicate))
    return pd.concat(rows, ignore_index=True)


def baseline_decisions_from_frame(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in frame.iterrows():
        winner = str(r.get("winner_horse_id", ""))
        top3_ids = split_ids(r.get("top3_horse_ids", ""))
        top5_ids = split_ids(r.get("top5_horse_ids", ""))
        for variant, ids in [("pre_rolling_top3", top3_ids), ("pre_rolling_top5", top5_ids)]:
            rows.append(
                {
                    "race_id": r["race_id"],
                    "race_date": r["race_date"],
                    "year": int(r["year"]),
                    "race_name": r.get("race_name", ""),
                    "winner_horse_id": winner,
                    "winner_name": r.get("winner_name", ""),
                    "surface": r.get("surface", ""),
                    "distance_group": r.get("distance_group", ""),
                    "class_group": r.get("class_group", ""),
                    "variant": variant,
                    "selected_model": r.get("selected_model", ""),
                    "policy": "BASELINE_TOP3" if variant.endswith("top3") else "BASELINE_TOP5",
                    "selected_rule": "top3" if variant.endswith("top3") else "top5",
                    "selected_horse_ids": "|".join(ids),
                    "count": len(ids),
                    "hit": winner in set(ids),
                    "prev_top3_hit": bool(r.get("top3_hit", False)),
                    "prev_top5_hit": bool(r.get("top5_hit", False)),
                    "winner_selected_order_in_top5": r.get("winner_selected_order_in_top5", np.nan),
                    "lost_vs_top5": False,
                    "rescued_vs_top3": bool((not r.get("top3_hit", False)) and winner in set(ids)),
                }
            )
    return pd.DataFrame(rows)


def apply_candidate_rule(frame: pd.DataFrame, name: str, predicate: Callable[[pd.Series], bool]) -> pd.DataFrame:
    rows = []
    for _, r in frame.iterrows():
        top3_ids = split_ids(r.get("top3_horse_ids", ""))
        top5_ids = split_ids(r.get("top5_horse_ids", ""))
        v4_trim = int(r.get("v4_count", 5)) == 3
        candidate_trim = bool(predicate(r)) and not candidate_forbidden(r)
        trim = v4_trim or candidate_trim
        ids = top3_ids if trim else top5_ids
        winner = str(r.get("winner_horse_id", ""))
        rows.append(
            {
                "race_id": r["race_id"],
                "race_date": r["race_date"],
                "year": int(r["year"]),
                "race_name": r.get("race_name", ""),
                "winner_horse_id": winner,
                "winner_name": r.get("winner_name", ""),
                "surface": r.get("surface", ""),
                "distance_group": r.get("distance_group", ""),
                "class_group": r.get("class_group", ""),
                "variant": name,
                "selected_model": r.get("selected_model", ""),
                "policy": "SAFE_TOP3" if trim else "EXPAND_TO_TOP5",
                "selected_rule": "v4_trim" if v4_trim else "v5_candidate_trim" if candidate_trim else "top5_default",
                "selected_horse_ids": "|".join(ids),
                "count": len(ids),
                "hit": winner in set(ids),
                "prev_top3_hit": bool(r.get("top3_hit", False)),
                "prev_top5_hit": bool(r.get("top5_hit", False)),
                "winner_selected_order_in_top5": r.get("winner_selected_order_in_top5", np.nan),
                "lost_vs_top5": bool(r.get("top5_hit", False) and winner not in set(ids)),
                "rescued_vs_top3": bool((not r.get("top3_hit", False)) and winner in set(ids)),
            }
        )
    return pd.DataFrame(rows)


def candidate_forbidden(r: pd.Series) -> bool:
    if str(r.get("class_group", "")) == "g2_g3":
        return True
    if is_g1_like(r):
        return True
    if has_reasoning(r):
        if val(r, "pre_top4_5_max_scenario_fit") >= 0.70:
            return True
        if val(r, "pre_top4_5_max_win_path_count") >= 2 and val(r, "pre_top4_5_min_fragility") <= 0.12:
            return True
        if val(r, "base_top3_outside_multi_win_path_count") >= 8 and val(r, "scenario_conflict_score") >= 0.58:
            return True
    return False


def is_g1_like(r: pd.Series) -> bool:
    if str(r.get("class_group", "")) == "g1":
        return True
    name = str(r.get("race_name", ""))
    g1_keywords = [
        "フェブラリー",
        "高松宮記念",
        "大阪杯",
        "桜花賞",
        "皐月賞",
        "天皇賞",
        "ＮＨＫマイル",
        "NHKマイル",
        "ヴィクトリアマイル",
        "優駿牝馬",
        "東京優駿",
        "安田記念",
        "宝塚記念",
        "スプリンターズ",
        "秋華賞",
        "菊花賞",
        "エリザベス女王杯",
        "マイルチャンピオン",
        "ジャパンカップ",
        "チャンピオンズカップ",
        "阪神ジュベナイル",
        "朝日杯",
        "有馬記念",
        "ホープフル",
    ]
    return any(k in name for k in g1_keywords)


def build_day_detail(decisions: pd.DataFrame, existing_day_detail: pd.DataFrame | None) -> pd.DataFrame:
    if existing_day_detail is not None:
        official_dates = set(
            existing_day_detail[
                existing_day_detail["variant"].eq("pre_rolling_top5")
                & existing_day_detail["official_full_win5_allowed"].astype(bool)
            ]["race_date"].astype(str)
        )
        top5_hit = dict(
            zip(
                existing_day_detail[existing_day_detail["variant"].eq("pre_rolling_top5")]["race_date"].astype(str),
                existing_day_detail[existing_day_detail["variant"].eq("pre_rolling_top5")]["hit_day"].astype(bool),
            )
        )
        top3_hit = dict(
            zip(
                existing_day_detail[existing_day_detail["variant"].eq("pre_rolling_top3")]["race_date"].astype(str),
                existing_day_detail[existing_day_detail["variant"].eq("pre_rolling_top3")]["hit_day"].astype(bool),
            )
        )
    else:
        official_dates = set(decisions.groupby("race_date").filter(lambda g: len(g["race_id"].unique()) == 5)["race_date"].astype(str).unique())
        top5_hit = day_hit_map(decisions, "pre_rolling_top5")
        top3_hit = day_hit_map(decisions, "pre_rolling_top3") if "pre_rolling_top3" in set(decisions["variant"]) else {}
    rows = []
    for variant, gv in decisions.groupby("variant", sort=False):
        for date, g in gv.groupby("race_date", sort=True):
            counts = pd.to_numeric(g["count"], errors="coerce").fillna(0).astype(int).tolist()
            hit = bool(g["hit"].astype(bool).all())
            rows.append(
                {
                    "race_date": str(date),
                    "year": int(g["year"].iloc[0]),
                    "variant": variant,
                    "official_full_win5_allowed": str(date) in official_dates,
                    "race_count": int(len(g)),
                    "selected_count_product": product(counts),
                    "selected_counts": "|".join(str(c) for c in counts),
                    "hit_day": hit,
                    "pre_top5_hit_day": bool(top5_hit.get(str(date), False)),
                    "missed_day_vs_top5": bool(top5_hit.get(str(date), False) and not hit),
                    "rescued_day_vs_top3": bool((not top3_hit.get(str(date), False)) and hit),
                    "lost_vs_top5_race_ids": "|".join(g[g["lost_vs_top5"].astype(bool)]["race_id"].astype(str).tolist()) if "lost_vs_top5" in g.columns else "",
                }
            )
    return pd.DataFrame(rows)


def summarize(day_detail: pd.DataFrame) -> pd.DataFrame:
    official = day_detail[day_detail["official_full_win5_allowed"].astype(bool)].copy()
    top5_total = official[official["variant"].eq("pre_rolling_top5")]["selected_count_product"].sum()
    rows = []
    for variant, g in official.groupby("variant", sort=False):
        rows.append(summary_row(variant, "ALL", g, top5_total))
        for year, gy in g.groupby("year", sort=True):
            top5_y = official[official["variant"].eq("pre_rolling_top5") & official["year"].eq(year)]["selected_count_product"].sum()
            rows.append(summary_row(variant, str(int(year)), gy, top5_y))
    return pd.DataFrame(rows)


def summary_row(variant: str, year: str, g: pd.DataFrame, top5_total: float) -> dict[str, object]:
    hits = g["hit_day"].astype(bool)
    tickets = pd.to_numeric(g["selected_count_product"], errors="coerce").fillna(0)
    return {
        "variant": variant,
        "year": year,
        "full_win5_days": int(len(g)),
        "hit_days": int(hits.sum()),
        "hit_day_rate": float(hits.mean()) if len(g) else np.nan,
        "total_ticket_count": int(tickets.sum()),
        "avg_ticket_count_per_day": float(tickets.mean()) if len(g) else np.nan,
        "median_ticket_count_per_day": float(tickets.median()) if len(g) else np.nan,
        "ticket_reduction_rate": 1.0 - float(tickets.sum()) / float(top5_total) if top5_total else np.nan,
        "missed_days_vs_top5": int(g["missed_day_vs_top5"].astype(bool).sum()),
        "rescued_days_vs_top3": int(g["rescued_day_vs_top3"].astype(bool).sum()),
        "per_race_avg_count": per_race_avg_count(g),
    }


def render_v5_report(summary: pd.DataFrame, v4_trim: pd.DataFrame, candidate_rules: pd.DataFrame, oos: pd.DataFrame) -> str:
    all_rows = summary[summary["year"].eq("ALL")]
    by_year = summary[~summary["year"].eq("ALL")]
    current = all_rows[all_rows["variant"].isin(BASE_VARIANTS)]
    candidates = all_rows[all_rows["variant"].str.startswith("v5_", na=False)]
    return "\n".join(
        [
            "# Full WIN5 Ticket Compression Pre-only V5 Analysis",
            "",
            "Market/current odds are not used. Official aggregation includes only 2023-2025 dates with all five WIN5 races available.",
            "",
            "## Current Baseline",
            "",
            current.to_markdown(index=False),
            "",
            "## V4 Trim Impact",
            "",
            v4_trim_summary(v4_trim),
            "",
            v4_trim.head(80).to_markdown(index=False) if not v4_trim.empty else "- switch_policy_v4 did not trim any race.",
            "",
            "## V4 Out-of-sample",
            "",
            oos.to_markdown(index=False),
            "",
            "## V5 Candidate Search",
            "",
            candidate_rules.to_markdown(index=False),
            "",
            "## V5 Candidate Backtest",
            "",
            candidates.to_markdown(index=False),
            "",
            "## By Year",
            "",
            by_year.to_markdown(index=False),
            "",
            "## Final Recommendation",
            "",
            final_recommendation(all_rows, candidate_rules, oos),
        ]
    )


def render_oos_report(oos: pd.DataFrame) -> str:
    return "\n".join(
        [
            "# Switch Policy V4 Out-of-sample Check",
            "",
            "The v4 rule is applied as a fixed rule. Walk-forward rows do not retrain or tune on the test year.",
            "",
            oos.to_markdown(index=False),
        ]
    )


def render_fixed_v5_oos_report(variant_name: str, oos: pd.DataFrame, dropped: pd.DataFrame) -> str:
    affected = int(dropped["affected_top5_hit_day"].astype(bool).sum()) if not dropped.empty else 0
    return "\n".join(
        [
            f"# Fixed Rule OOS Check - {variant_name}",
            "",
            "The rule is applied as fixed. It is not retuned on the test year.",
            "",
            "## Out-of-sample Table",
            "",
            oos.to_markdown(index=False),
            "",
            "## Dropped Winners From Top5",
            "",
            f"- dropped_winner_races: {len(dropped)}",
            f"- affected_top5_hit_days: {affected}",
            "",
            dropped.to_markdown(index=False) if not dropped.empty else "- No top5 winner was dropped by this fixed v5 rule.",
            "",
            "## Judgment",
            "",
            "- The fixed rule is acceptable for the tested split only if missed_days_vs_top5 remains 0 in the walk-forward rows and affected_top5_hit_days is 0.",
        ]
    )


def render_dropped_risk_report(risk: pd.DataFrame) -> str:
    near = risk[risk["near_miss_risk"].astype(bool)] if not risk.empty else risk
    by_year = risk.groupby("year").agg(dropped=("race_id", "count"), near_miss=("near_miss_risk", "sum"), affected=("affected_top5_hit_day", "sum")).reset_index() if not risk.empty else pd.DataFrame()
    return "\n".join(
        [
            "# V5 Dropped Winner Risk",
            "",
            "A near miss means the dropped race was the only race preventing a top5 WIN5 hit on that date.",
            "",
            "## Summary",
            "",
            by_year.to_markdown(index=False) if not by_year.empty else "- No dropped winners.",
            "",
            f"- dropped_winner_races: {len(risk)}",
            f"- near_miss_days: {int(risk['near_miss_risk'].sum()) if not risk.empty else 0}",
            f"- affected_top5_hit_days: {int(risk['affected_top5_hit_day'].sum()) if not risk.empty else 0}",
            "",
            "## Near Miss Risk Races",
            "",
            near.to_markdown(index=False) if not near.empty else "- No near-miss risk races.",
            "",
            "## All Dropped Winner Races",
            "",
            risk.to_markdown(index=False) if not risk.empty else "- None.",
        ]
    )


def render_safe_guard_report(summary: pd.DataFrame, risk: pd.DataFrame) -> str:
    all_rows = summary[summary["year"].eq("ALL")]
    by_year = summary[~summary["year"].eq("ALL")]
    return "\n".join(
        [
            "# V5 Safe Guard Backtest",
            "",
            "Safe guard keeps top5 for other_or_unknown middle/long races and for races with strong reasoning evidence in the top5 tail.",
            "",
            "## Overall",
            "",
            all_rows.to_markdown(index=False),
            "",
            "## By Year",
            "",
            by_year.to_markdown(index=False),
            "",
            "## Dropped Winner Risk Reference",
            "",
            f"- original_v5_dropped_winner_races: {len(risk)}",
            f"- original_v5_near_miss_days: {int(risk['near_miss_risk'].sum()) if not risk.empty else 0}",
        ]
    )


def v4_trim_summary(v4_trim: pd.DataFrame) -> str:
    if v4_trim.empty:
        return "- No v4 trim rows."
    by_year = v4_trim.groupby("year").agg(
        trimmed_races=("race_id", "count"),
        dropped_winners=("v4_dropped_winner", "sum"),
        dropped_on_top5_hit_day=("on_pre_top5_hit_day", lambda s: int((s & v4_trim.loc[s.index, "v4_dropped_winner"].astype(bool)).sum())),
    ).reset_index()
    return by_year.to_markdown(index=False)


def final_recommendation(all_rows: pd.DataFrame, candidate_rules: pd.DataFrame, oos: pd.DataFrame) -> str:
    def get(name: str) -> pd.Series | None:
        m = all_rows[all_rows["variant"].eq(name)]
        return m.iloc[0] if not m.empty else None

    top5 = get("pre_rolling_top5")
    v4 = get("switch_policy_v4")
    valid = candidate_rules[candidate_rules["adoption_candidate"].astype(bool)].copy()
    lines = []
    if top5 is not None:
        lines.append(f"- pre_rolling_top5: hit_days={int(top5['hit_days'])}, avg_tickets={top5['avg_ticket_count_per_day']:.2f}.")
    if v4 is not None:
        lines.append(f"- switch_policy_v4: hit_days={int(v4['hit_days'])}, avg_tickets={v4['avg_ticket_count_per_day']:.2f}, missed_days_vs_top5={int(v4['missed_days_vs_top5'])}.")
    if not valid.empty:
        best = valid.sort_values("ticket_reduction_rate", ascending=False).iloc[0]
        lines.append(f"- Best v5 adoption candidate: {best['rule']} with hit_days={int(best['hit_days'])}, avg_tickets={best['avg_ticket_count_per_day']:.2f}, reduction={best['ticket_reduction_rate']:.4f}, by_year_missed={best['by_year_missed']}.")
    else:
        lines.append("- No v5 candidate satisfied all adoption constraints: hit_days >= top5, all-year missed_days_vs_top5=0, and reduction > v4.")
    if (oos["missed_days_vs_top5"] == 0).all():
        lines.append("- v4 preserved top5 hit days in every tested year split, including the primary Train 2023-2024 -> Test 2025 check.")
    else:
        lines.append("- v4 failed to preserve top5 hit days in at least one tested split; do not promote without tightening protections.")
    lines.extend(
        [
            "- Current operational recommendation: use switch_policy_v4 as the conservative compression policy.",
            "- Keep top5 for g2_g3/G1-like races and races where reasoning says top4-5 contains high scenario-fit or multi-win-path horses.",
            "- Trim to top3 where the race is non-g2_g3 sprint under v4, or an ultra_conservative SAFE_TOP3 case.",
            "- Reasoning should remain a protection layer: prevent trimming when the top5 tail has strong scenario evidence, rather than replacing the pre-only model.",
        ]
    )
    return "\n".join(lines)


def has_reasoning(r: pd.Series) -> bool:
    return bool(r.get("has_reasoning_features", False)) and not pd.isna(r.get("scenario_conflict_score", np.nan))


def val(r: pd.Series, col: str, default: float = np.nan) -> float:
    x = r.get(col, default)
    return float(x) if not pd.isna(x) else default


def tail_not_reasoning_backed(r: pd.Series) -> bool:
    if not has_reasoning(r):
        return False
    return val(r, "pre_top4_5_max_scenario_fit") < 0.58 and val(r, "pre_top4_5_max_win_path_count") <= 1


def baseline_top5_hit_days(frame: pd.DataFrame) -> int:
    return int(frame[frame["official_full_win5_allowed"].astype(bool)].groupby("race_date")["top5_hit"].all().sum())


def v4_reduction(frame: pd.DataFrame) -> float:
    official = frame[frame["official_full_win5_allowed"].astype(bool)].copy()
    top5_total = 5 ** 5 * official["race_date"].nunique()
    v4_total = 0
    for _, g in official.groupby("race_date"):
        v4_total += product(pd.to_numeric(g["v4_count"], errors="coerce").fillna(5).astype(int).tolist())
    return 1.0 - v4_total / top5_total if top5_total else 0.0


def day_hit_map(decisions: pd.DataFrame, variant: str) -> dict[str, bool]:
    return {str(d): bool(g["hit"].astype(bool).all()) for d, g in decisions[decisions["variant"].eq(variant)].groupby("race_date")}


def product(values: list[int]) -> int:
    return int(reduce(mul, values, 1)) if values else 0


def per_race_avg_count(g: pd.DataFrame) -> float:
    vals = []
    for text in g["selected_counts"].astype(str):
        vals.extend(int(x) for x in text.split("|") if x.strip())
    return float(np.mean(vals)) if vals else np.nan


if __name__ == "__main__":
    raise SystemExit(main())
