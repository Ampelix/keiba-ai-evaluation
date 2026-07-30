from __future__ import annotations

from dataclasses import dataclass
from math import prod
from typing import Iterable

import numpy as np
import pandas as pd


SCENARIO_SOURCES = {
    "base_power": "source_base_power_candidates",
    "slow_front": "source_slow_front_candidates",
    "high_pace_closer": "source_high_pace_closer_candidates",
    "middle_sustain": "source_sustain_candidates",
    "burst": "source_burst_candidates",
    "stamina": "source_sustain_candidates",
    "chaos": "source_chaos_candidates",
    "rescue": "source_rescue_6to10_candidates",
}

EXPERT_SOURCES = {
    "base_power_expert": "source_base_power_candidates",
    "slow_front_expert": "source_slow_front_candidates",
    "high_pace_closer_expert": "source_high_pace_closer_candidates",
    "sustain_expert": "source_sustain_candidates",
    "burst_expert": "source_burst_candidates",
    "rescue_6to10_expert": "source_rescue_6to10_candidates",
    "chaos_expert": "source_chaos_candidates",
    "skip_expert": "source_skip_candidates",
}


@dataclass(frozen=True)
class PolicyOutput:
    selections: pd.DataFrame
    debug_log: pd.DataFrame


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _series(df: pd.DataFrame, col: str, default: object = 0) -> pd.Series:
    if col in df.columns:
        return df[col]
    return pd.Series(default, index=df.index)


def _bool(s: object) -> pd.Series:
    if not isinstance(s, pd.Series):
        return pd.Series(bool(s))
    if s.dtype == bool:
        return s.fillna(False)
    return s.astype(str).str.lower().isin(["true", "1", "yes"])


def _empty_like(candidates: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "policy",
        "model_family",
        "day_id",
        "race_id",
        "horse_id",
        "candidate_source",
        "scenario",
        "expert",
        "expected_value_score",
        "selected_by_source",
        "selected_by_scenario",
        "selected_by_expert",
    ]
    return pd.DataFrame(columns=cols)


def _standardize(rows: list[pd.DataFrame], policy: str, model_family: str) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    raw = pd.concat(rows, ignore_index=True)
    for col in ["candidate_source", "scenario", "expert"]:
        if col not in raw.columns:
            raw[col] = ""
    if "expected_value_score" not in raw.columns:
        raw["expected_value_score"] = 0.0
    out = (
        raw.groupby(["policy", "date", "race_id", "horse_id"], as_index=False)
        .agg(
            candidate_source=("candidate_source", lambda s: "|".join(sorted(set(x for x in s.astype(str) if x)))),
            scenario=("scenario", lambda s: "|".join(sorted(set(x for x in s.astype(str) if x)))),
            expert=("expert", lambda s: "|".join(sorted(set(x for x in s.astype(str) if x)))),
            expected_value_score=("expected_value_score", "max"),
        )
    )
    out["model_family"] = model_family
    out["day_id"] = out["date"].astype(str)
    out["selected_by_source"] = out["candidate_source"]
    out["selected_by_scenario"] = out["scenario"]
    out["selected_by_expert"] = out["expert"]
    keep = _empty_like(out).columns.tolist()
    return out[[c for c in keep if c in out.columns]]


def _base_score(df: pd.DataFrame) -> pd.Series:
    rank = _num(df["horse_power_rank"])
    return (20.0 - rank).fillna(0.0)


def _source_score(df: pd.DataFrame, source_col: str) -> pd.Series:
    score = pd.Series(0.0, index=df.index)
    if source_col in df:
        score += _bool(df[source_col]).astype(float) * 3.0
    score += _num(_series(df, "candidate_source_count", 0)).fillna(0.0) * 0.4
    score += _num(_series(df, "race_shape_fit_score", 0)).fillna(0.0) * 0.25
    score += _bool(_series(df, "strong_win_path", False)).astype(float) * 0.6
    score += _bool(_series(df, "flow_path_signal", False)).astype(float) * 0.6
    score += (11.0 - _num(df["horse_power_rank"]).clip(upper=10)).fillna(0.0) * 0.12
    return score


def _pick_top(g: pd.DataFrame, n: int, score: pd.Series, *, allow_ties: bool = False) -> pd.DataFrame:
    work = g.copy()
    work["_pick_score"] = score.reindex(work.index).fillna(0.0)
    return work.sort_values(["_pick_score", "horse_power_rank", "horse_id"], ascending=[False, True, True]).head(n).drop(columns=["_pick_score"])


def _points(selection: pd.DataFrame) -> int:
    counts = selection.groupby("race_id")["horse_id"].nunique()
    return int(prod(counts.tolist())) if len(counts) else 0


def _race_counts(selection: pd.DataFrame) -> dict[str, int]:
    return selection.groupby("race_id")["horse_id"].nunique().astype(int).to_dict()


def current_scalar_baseline(candidates: pd.DataFrame) -> PolicyOutput:
    rows = []
    for _, g in candidates.groupby("race_id", sort=False):
        pick = g[_bool(g["in_base_heads"])].copy()
        pick["policy"] = "current_scalar_baseline"
        pick["candidate_source"] = "base_power_candidates"
        pick["scenario"] = "base_power"
        pick["expert"] = "base_power_expert"
        pick["expected_value_score"] = _base_score(pick)
        rows.append(pick)
    selected = _standardize(rows, "current_scalar_baseline", "current_scalar_baseline")
    return PolicyOutput(selected, _debug(selected, "current_scalar_baseline"))


def additive_rank_correction_negative_control(candidates: pd.DataFrame) -> PolicyOutput:
    rows = []
    for _, g in candidates.groupby("race_id", sort=False):
        n = int(g["base_heads"].iloc[0])
        score = (
            -_num(g["horse_power_rank"]).fillna(99.0)
            + _bool(_series(g, "strong_win_path", False)).astype(float) * 1.2
            + _bool(_series(g, "flow_path_signal", False)).astype(float) * 1.0
            + _num(_series(g, "race_shape_fit_score", 0)).fillna(0.0) * 0.3
            + _bool(_series(g, "rescue_6to10", False)).astype(float) * 0.8
            + _bool(_series(g, "source_chaos_candidates", False)).astype(float) * 0.5
        )
        pick = _pick_top(g, n, score)
        pick["policy"] = "additive_rank_correction_negative_control"
        pick["candidate_source"] = "additive_scalar_rank"
        pick["scenario"] = "scalar_rank_correction"
        pick["expert"] = "scalar_rank_expert"
        pick["expected_value_score"] = score.reindex(pick.index).to_numpy()
        rows.append(pick)
    selected = _standardize(rows, "additive_rank_correction_negative_control", "additive_rank_correction_negative_control")
    return PolicyOutput(selected, _debug(selected, "additive_rank_correction_negative_control"))


def scenario_grid_model(candidates: pd.DataFrame) -> PolicyOutput:
    rows = []
    for scenario, source_col in SCENARIO_SOURCES.items():
        for _, g in candidates.groupby("race_id", sort=False):
            part = g[_bool(_series(g, source_col, False))].copy()
            if part.empty:
                continue
            n = 2 if scenario != "base_power" else int(g["base_heads"].iloc[0])
            pick = _pick_top(part, n, _source_score(part, source_col))
            pick["policy"] = "scenario_grid_model"
            pick["candidate_source"] = source_col.removeprefix("source_")
            pick["scenario"] = scenario
            pick["expert"] = ""
            pick["expected_value_score"] = _source_score(pick, source_col)
            rows.append(pick)
    selected = _standardize(rows, "scenario_grid_model", "scenario_grid_model")
    return PolicyOutput(selected, _debug(selected, "scenario_grid_model"))


def _candidate_value(row: pd.Series) -> float:
    rank = float(row.get("horse_power_rank", 99) or 99)
    value = max(0.0, 12.0 - min(rank, 12.0)) * 0.10
    value += float(row.get("candidate_source_count", 0) or 0) * 0.7
    value += float(row.get("race_shape_fit_score", 0) or 0) * 0.25
    for col, bonus in [
        ("source_rank3_candidates", 1.2),
        ("source_rank4_5_candidates", 1.0),
        ("source_rescue_6to10_candidates", 1.5),
        ("source_slow_front_candidates", 1.0),
        ("source_high_pace_closer_candidates", 1.0),
        ("source_sustain_candidates", 0.8),
        ("source_burst_candidates", 0.9),
        ("source_chaos_candidates", 1.2),
    ]:
        if bool(row.get(col, False)):
            value += bonus
    return value


def _budgeted_day_selection(day: pd.DataFrame, policy: str, model_family: str, budget_points: int, mode: str) -> pd.DataFrame:
    base = day[_bool(day["in_base_heads"])].copy()
    selected_keys = set(zip(base["race_id"].astype(str), base["horse_id"].astype(str)))
    selected = base.copy()
    selected["policy"] = policy
    selected["candidate_source"] = "base_power_candidates"
    selected["scenario"] = "base_power"
    selected["expert"] = "base_power_expert"
    selected["expected_value_score"] = _base_score(selected)
    if _points(selected) > budget_points:
        return selected

    work = day[~day.apply(lambda r: (str(r["race_id"]), str(r["horse_id"])) in selected_keys, axis=1)].copy()
    if work.empty:
        return selected
    work["_value"] = work.apply(_candidate_value, axis=1)
    if mode == "scenario":
        work["_coverage_bonus"] = work["candidate_source_flags"].astype(str).str.count(r"\|").fillna(0) * 0.15
    elif mode == "expert":
        work["_coverage_bonus"] = _bool(_series(work, "source_chaos_candidates", False)).astype(float) * 0.5
    else:
        work["_coverage_bonus"] = 0.0
    work["_score"] = work["_value"] + work["_coverage_bonus"]
    for _, row in work.sort_values(["_score", "horse_power_rank"], ascending=[False, True]).iterrows():
        trial = pd.concat(
            [
                selected,
                day[
                    (day["race_id"].astype(str).eq(str(row["race_id"])))
                    & (day["horse_id"].astype(str).eq(str(row["horse_id"])))
                ],
            ]
        )
        if _points(trial) <= budget_points:
            add = day[
                (day["race_id"].astype(str).eq(str(row["race_id"])))
                & (day["horse_id"].astype(str).eq(str(row["horse_id"])))
            ].copy()
            add["policy"] = policy
            add["candidate_source"] = str(add["candidate_source_flags"].iloc[0])
            add["scenario"] = _infer_scenario(add.iloc[0])
            add["expert"] = _infer_expert(add.iloc[0])
            add["expected_value_score"] = float(row["_score"])
            selected = pd.concat([selected, add], ignore_index=True)
            selected_keys.add((str(row["race_id"]), str(row["horse_id"])))
    return selected


def scenario_grid_budgeted_slate(candidates: pd.DataFrame, budget_points: int) -> PolicyOutput:
    policy = f"scenario_grid_budgeted_slate_{budget_points}"
    rows = [
        _budgeted_day_selection(day, policy, "scenario_grid_budgeted_slate", budget_points, mode="scenario")
        for _, day in candidates.groupby("date", sort=True)
    ]
    selected = _standardize(rows, policy, "scenario_grid_budgeted_slate")
    return PolicyOutput(selected, _debug(selected, policy))


def mixture_of_experts(candidates: pd.DataFrame, budget_points: int = 700) -> PolicyOutput:
    policy = f"mixture_of_experts_{budget_points}"
    rows = []
    for _, day in candidates.groupby("date", sort=True):
        gated = []
        for expert, source_col in EXPERT_SOURCES.items():
            if expert == "skip_expert":
                continue
            for _, g in day.groupby("race_id", sort=False):
                part = g[_bool(_series(g, source_col, False))].copy()
                if part.empty:
                    continue
                n = 1 if expert != "base_power_expert" else int(g["base_heads"].iloc[0])
                pick = _pick_top(part, n, _source_score(part, source_col))
                pick["policy"] = policy
                pick["candidate_source"] = source_col.removeprefix("source_")
                pick["scenario"] = _expert_scenario(expert)
                pick["expert"] = expert
                pick["expected_value_score"] = _source_score(pick, source_col)
                gated.append(pick)
        union = pd.concat(gated, ignore_index=True).drop_duplicates(["race_id", "horse_id"]) if gated else day.head(0)
        rows.append(_budgeted_day_selection(union, policy, "mixture_of_experts", budget_points, mode="expert"))
    selected = _standardize(rows, policy, "mixture_of_experts")
    return PolicyOutput(selected, _debug(selected, policy))


def field_aware_interaction_model(candidates: pd.DataFrame, budget_points: int = 700) -> PolicyOutput:
    policy = f"field_aware_interaction_model_{budget_points}"
    enriched = candidates.copy()
    enriched = enriched.merge(_field_interactions(enriched), on="race_id", how="left")
    rows = []
    for _, day in enriched.groupby("date", sort=True):
        work = day.copy()
        work["_interaction_value"] = work.apply(_candidate_value, axis=1)
        work["_interaction_value"] += _bool(_series(work, "source_slow_front_candidates", False)).astype(float) * work["front_pressure"].rsub(1.0).clip(lower=0)
        work["_interaction_value"] += _bool(_series(work, "source_high_pace_closer_candidates", False)).astype(float) * work["front_pressure"].clip(lower=0)
        work["_interaction_value"] += _bool(_series(work, "source_rescue_6to10_candidates", False)).astype(float) * work["rank4_10_diverse_signal"].clip(lower=0)
        work["candidate_source_count"] = work["candidate_source_count"] + work["_interaction_value"] * 0.05
        rows.append(_budgeted_day_selection(work, policy, "field_aware_interaction_model", budget_points, mode="field"))
    selected = _standardize(rows, policy, "field_aware_interaction_model")
    return PolicyOutput(selected, _debug(selected, policy))


def _field_interactions(candidates: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for rid, g in candidates.groupby("race_id", sort=False):
        role = g["primary_running_role"].astype(str)
        rank = _num(g["horse_power_rank"])
        front = role.str.contains("front|cruise", case=False, regex=True)
        closer = role.str.contains("closer|burst", case=False, regex=True)
        sustain = role.str.contains("sustain|stamina|cruise", case=False, regex=True)
        top5 = rank.le(5)
        rows.append(
            {
                "race_id": rid,
                "front_count": int(front.sum()),
                "closer_count": int(closer.sum()),
                "sustain_count": int(sustain.sum()),
                "top5_front_share": float(front[top5].mean()) if int(top5.sum()) else 0.0,
                "rank1_2_same_type_competition": int(role[rank.le(2)].nunique() <= 1 and int(rank.le(2).sum()) >= 2),
                "rank4_10_diverse_signal": float(g.loc[rank.between(4, 10), "candidate_source_flags"].astype(str).nunique() > 2),
                "front_pressure": min(1.0, float(front.sum()) / 5.0),
                "closer_pressure": min(1.0, float(closer.sum()) / 5.0),
            }
        )
    return pd.DataFrame(rows)


def energy_based_subset_model(candidates: pd.DataFrame, budget_points: int = 700) -> PolicyOutput:
    policy = f"energy_based_subset_model_{budget_points}"
    rows = []
    for _, day in candidates.groupby("date", sort=True):
        work = day.copy()
        work["_energy_value"] = work.apply(_candidate_value, axis=1)
        work["_energy_value"] += _num(work["horse_power_rank"]).between(4, 10, inclusive="both").astype(float) * 0.7
        work["_energy_value"] += _num(work["horse_power_rank"]).le(3).astype(float) * -0.25
        work["candidate_source_count"] = work["candidate_source_count"] + work["_energy_value"] * 0.08
        rows.append(_budgeted_day_selection(work, policy, "energy_based_subset_model", budget_points, mode="energy"))
    selected = _standardize(rows, policy, "energy_based_subset_model")
    return PolicyOutput(selected, _debug(selected, policy))


def constrained_slate_generator_prototype(candidates: pd.DataFrame, budget_points: int = 700, beam_size: int = 16) -> PolicyOutput:
    policy = f"constrained_slate_generator_prototype_{budget_points}"
    rows = []
    for _, day in candidates.groupby("date", sort=True):
        work = day.copy()
        work["_generator_value"] = work.apply(_candidate_value, axis=1)
        # Structured generator proxy: prefer actions that add new scenario/source coverage while staying in budget.
        work["_generator_value"] += work["candidate_source_flags"].astype(str).str.count(r"\|").fillna(0) * 0.35
        work["candidate_source_count"] = work["candidate_source_count"] + work["_generator_value"] * 0.1
        rows.append(_budgeted_day_selection(work, policy, "constrained_slate_generator_prototype", budget_points, mode="generator"))
    selected = _standardize(rows, policy, "constrained_slate_generator_prototype")
    return PolicyOutput(selected, _debug(selected, policy))


def _choose_day_combo(race_options: list[list[tuple[float, pd.DataFrame]]], budget_points: int) -> pd.DataFrame:
    best_score = -1e18
    best_parts: list[pd.DataFrame] = []
    for combo in _limited_product(race_options, limit=20000):
        parts = [p for _, p in combo]
        slate = pd.concat(parts, ignore_index=True)
        pts = _points(slate)
        if pts > budget_points:
            continue
        score = sum(s for s, _ in combo) - pts * 0.002
        if score > best_score:
            best_score = score
            best_parts = parts
    return pd.concat(best_parts, ignore_index=True) if best_parts else pd.concat([opts[0][1] for opts in race_options], ignore_index=True)


def _limited_product(options: list[list[tuple[float, pd.DataFrame]]], limit: int) -> Iterable[tuple[tuple[float, pd.DataFrame], ...]]:
    count = 0
    pools = [sorted(o, key=lambda x: x[0], reverse=True)[:3] for o in options]
    for combo in __import__("itertools").product(*pools):
        yield combo
        count += 1
        if count >= limit:
            return


def _subset_energy(slate: pd.DataFrame) -> float:
    ranks = _num(slate["horse_power_rank"])
    sources = slate["candidate_source_flags"].astype(str).str.split("|").explode()
    source_coverage = sources.nunique()
    mid = ranks.between(4, 10, inclusive="both").mean()
    bias = ranks.le(3).mean()
    return float(source_coverage * 0.7 + mid * 1.4 - bias * 0.5 + slate["candidate_source_count"].mean() * 0.5)


def _infer_scenario(row: pd.Series) -> str:
    flags = str(row.get("candidate_source_flags", ""))
    for scenario, source_col in SCENARIO_SOURCES.items():
        if source_col.removeprefix("source_") in flags:
            return scenario
    return "base_power"


def _infer_expert(row: pd.Series) -> str:
    flags = str(row.get("candidate_source_flags", ""))
    for expert, source_col in EXPERT_SOURCES.items():
        if source_col.removeprefix("source_") in flags:
            return expert
    return "base_power_expert"


def _expert_scenario(expert: str) -> str:
    return {
        "base_power_expert": "base_power",
        "slow_front_expert": "slow_front",
        "high_pace_closer_expert": "high_pace_closer",
        "sustain_expert": "middle_sustain",
        "burst_expert": "burst",
        "rescue_6to10_expert": "rescue",
        "chaos_expert": "chaos",
        "skip_expert": "chaos",
    }.get(expert, "")


def _debug(selected: pd.DataFrame, policy: str) -> pd.DataFrame:
    if selected.empty:
        return pd.DataFrame()
    rows = []
    for day_id, g in selected.groupby("day_id", sort=True):
        rows.append(
            {
                "policy": policy,
                "day_id": day_id,
                "total_points": _points(g),
                "selected_horses": int(len(g)),
                "selected_races": int(g["race_id"].nunique()),
                "selected_by_source": "|".join(sorted(set(g["selected_by_source"].astype(str)))),
                "selected_by_scenario": "|".join(sorted(set(g["selected_by_scenario"].astype(str)))),
                "selected_by_expert": "|".join(sorted(set(g["selected_by_expert"].astype(str)))),
                "expected_value_score": float(_num(g["expected_value_score"]).sum()),
            }
        )
    return pd.DataFrame(rows)
