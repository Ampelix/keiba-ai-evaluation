from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha1
from itertools import combinations, product
from math import prod
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.win5.evaluation import evaluate_policy
from src.win5.kaggle_pipeline import load_truth
from src.win5.optimizer import add_blend_scores


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BUDGETS = [500, 700, 1000]
SCENARIO_COLUMNS = [
    "base_power",
    "slow_front",
    "middle_sustain",
    "high_pace_closer",
    "burst",
    "stamina",
    "chaos",
    "rescue",
]
EXPERT_COLUMNS = [
    "base_power_expert",
    "slow_front_expert",
    "high_pace_closer_expert",
    "sustain_expert",
    "burst_expert",
    "rescue_6to10_expert",
    "chaos_expert",
    "skip_expert",
]


@dataclass(frozen=True)
class SubsetSlateResult:
    race_subset_options: pd.DataFrame
    race_subset_evaluation: pd.DataFrame
    day_slate_options: pd.DataFrame
    policy_selections: pd.DataFrame
    day_results: pd.DataFrame
    comparison: pd.DataFrame


def _as_str(value: Any) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return str(value)


def _split_flags(value: Any) -> set[str]:
    text = _as_str(value)
    if not text:
        return set()
    for sep in ["|", ",", ";"]:
        if sep in text:
            return {part.strip() for part in text.split(sep) if part.strip()}
    return {text}


def _num(df: pd.DataFrame, col: str, default: float = 0.0) -> pd.Series:
    if col not in df.columns:
        return pd.Series(default, index=df.index, dtype=float)
    return pd.to_numeric(df[col], errors="coerce").fillna(default)


def _bool(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(False, index=df.index)
    s = df[col]
    if s.dtype == bool:
        return s.fillna(False)
    return s.astype(str).str.lower().isin(["true", "1", "yes"])


def _set_hash(horse_ids: list[str]) -> str:
    payload = "|".join(sorted(map(str, horse_ids)))
    return sha1(payload.encode("utf-8")).hexdigest()[:12]


def _join(values: set[str] | list[str]) -> str:
    return "|".join(sorted(v for v in values if v))


def _rank_band(rank: Any) -> str:
    value = pd.to_numeric(pd.Series([rank]), errors="coerce").iloc[0]
    if pd.isna(value):
        return "unknown"
    if value <= 2:
        return "rank1_2"
    if value == 3:
        return "rank3"
    if value <= 5:
        return "rank4_5"
    if value <= 10:
        return "rank6_10"
    return "outside10"


def load_subset_scoring_candidates(
    prediction_path: str | Path = ROOT / "outputs/oof_candidate_predictions.parquet",
    scenario_path: str | Path = ROOT / "outputs/scenario_score_by_horse.parquet",
    moe_path: str | Path = ROOT / "outputs/moe_expert_candidates.parquet",
) -> pd.DataFrame:
    """Load OOF candidate predictions plus scenario/expert annotations.

    The returned table can contain candidate-level OOF predictions, but the
    downstream policy output is a selected subset/slate, not a final horse rank.
    """
    df = pd.read_parquet(prediction_path)
    if "value_score_blend" not in df.columns:
        df = add_blend_scores(df)
    df["date"] = pd.to_datetime(df["date"]).dt.date.astype(str)
    df["race_id"] = df["race_id"].astype(str)
    df["horse_id"] = df["horse_id"].astype(str)
    complete_dates = set(df.groupby("date")["race_id"].nunique().loc[lambda s: s.eq(5)].index.astype(str))
    df = df[df["date"].isin(complete_dates)].copy()
    if "improved_without_tuning_fixed" in df.columns:
        df = df[df["improved_without_tuning_fixed"].astype(bool)].copy()

    if Path(scenario_path).exists():
        scenario = pd.read_parquet(scenario_path)
        scenario["race_id"] = scenario["race_id"].astype(str)
        scenario["horse_id"] = scenario["horse_id"].astype(str)
        keep = ["race_id", "horse_id", *[c for c in SCENARIO_COLUMNS if c in scenario.columns], "scenario_count", "top_scenarios"]
        df = df.merge(scenario[keep].drop_duplicates(["race_id", "horse_id"]), on=["race_id", "horse_id"], how="left")

    if Path(moe_path).exists():
        moe = pd.read_parquet(moe_path)
        moe["race_id"] = moe["race_id"].astype(str)
        moe["horse_id"] = moe["horse_id"].astype(str)
        moe_pivot = (
            moe.pivot_table(index=["race_id", "horse_id"], columns="expert", values="expert_score", aggfunc="max")
            .reset_index()
            .rename_axis(columns=None)
        )
        for expert in EXPERT_COLUMNS:
            if expert not in moe_pivot.columns:
                moe_pivot[expert] = 0.0
        top_experts = (
            moe.sort_values("expert_score", ascending=False)
            .groupby(["race_id", "horse_id"])["expert"]
            .apply(lambda s: "|".join(dict.fromkeys(s.astype(str).head(3))))
            .reset_index(name="top_experts")
        )
        df = df.merge(moe_pivot[["race_id", "horse_id", *EXPERT_COLUMNS]], on=["race_id", "horse_id"], how="left")
        df = df.merge(top_experts, on=["race_id", "horse_id"], how="left")

    for col in SCENARIO_COLUMNS + EXPERT_COLUMNS:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    for col in ["top_scenarios", "top_experts", "candidate_source_flags", "candidate_type", "primary_running_role", "rank_band"]:
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str)
    if "rank_band" in df.columns:
        df["rank_band"] = np.where(df["rank_band"].str.len().gt(0), df["rank_band"], df["horse_power_rank"].map(_rank_band))
    df["in_base_heads"] = _bool(df, "in_base_heads")
    return df


def _candidate_pool_for_race(race: pd.DataFrame, *, top_per_group: int = 2, max_pool: int = 9) -> pd.DataFrame:
    non_base = race[~race["in_base_heads"]].copy()
    if non_base.empty:
        return non_base
    picks: list[pd.DataFrame] = []
    for col in ["candidate_type", "rank_band"]:
        for _key, group in non_base.groupby(col, dropna=False):
            picks.append(group.sort_values("value_score_blend", ascending=False).head(top_per_group))
    for scenario in ["burst", "high_pace_closer", "middle_sustain", "slow_front", "rescue", "chaos"]:
        if scenario in non_base.columns:
            picks.append(non_base.sort_values(scenario, ascending=False).head(top_per_group))
    for expert in ["burst_expert", "high_pace_closer_expert", "rescue_6to10_expert", "chaos_expert"]:
        if expert in non_base.columns:
            picks.append(non_base.sort_values(expert, ascending=False).head(top_per_group))
    pool = pd.concat(picks, ignore_index=True).drop_duplicates(["race_id", "horse_id"])
    pool["_pool_score"] = (
        0.25 * _num(pool, "pred_rf_horse_win")
        + 0.20 * pool[["burst", "high_pace_closer", "middle_sustain", "slow_front", "rescue", "chaos"]].max(axis=1)
        + 0.20 * pool[["burst_expert", "high_pace_closer_expert", "rescue_6to10_expert", "chaos_expert"]].max(axis=1)
        + 0.15 * _num(pool, "pred_rf_conditional_rescue")
        + 0.10 * _num(pool, "candidate_source_count")
        + 0.10 * _num(pool, "value_score_blend")
    )
    return pool.sort_values("_pool_score", ascending=False).head(max_pool)


def _subset_features(race: pd.DataFrame, selected_ids: list[str], *, option_type: str) -> dict[str, Any]:
    selected = race[race["horse_id"].astype(str).isin(selected_ids)].copy()
    if selected.empty:
        raise ValueError("subset must contain at least one horse")
    ranks = _num(selected, "horse_power_rank", 99.0)
    rank_counts = selected["rank_band"].fillna("").astype(str).value_counts()
    rank_distribution = "|".join(f"{k}:{int(v)}" for k, v in rank_counts.sort_index().items() if k)
    role_counts = selected["primary_running_role"].fillna("").astype(str).replace("", "unknown").value_counts()
    running_role_distribution = "|".join(f"{k}:{int(v)}" for k, v in role_counts.sort_index().items())

    scenarios = {s for value in selected["top_scenarios"] for s in _split_flags(value)}
    scenario_scores = selected[SCENARIO_COLUMNS]
    if not scenario_scores.empty:
        best_scenarios = scenario_scores.idxmax(axis=1)
        best_values = scenario_scores.max(axis=1)
        scenarios.update(best_scenarios[best_values.gt(0)].astype(str).tolist())
    for prefix in ["scenario_set_", "base_plus_"]:
        if option_type.startswith(prefix):
            scenario_name = option_type.removeprefix(prefix)
            if scenario_name in SCENARIO_COLUMNS:
                scenarios.add(scenario_name)
    if option_type == "base_subset":
        scenarios.add("base_power")

    experts = {s for value in selected["top_experts"] for s in _split_flags(value)}
    expert_scores = selected[EXPERT_COLUMNS]
    if not expert_scores.empty:
        best_experts = expert_scores.idxmax(axis=1)
        best_values = expert_scores.max(axis=1)
        experts.update(best_experts[best_values.gt(0)].astype(str).tolist())
    if option_type.startswith("expert_set_"):
        expert_name = option_type.removeprefix("expert_set_")
        if expert_name in EXPERT_COLUMNS:
            experts.add(expert_name)
    sources = {s for value in selected["candidate_source_flags"] for s in _split_flags(value)}

    p = _num(selected, "pred_rf_horse_win").clip(lower=0.001, upper=0.85)
    subset_hit_probability = float(1.0 - np.prod(1.0 - p)) if len(p) else 0.0
    scenario_coverage_score = min(len(scenarios), 5) / 5.0
    expert_coverage_score = min(len(experts), 5) / 5.0
    source_coverage_score = min(len(sources), 6) / 6.0
    coverage_score = 0.45 * scenario_coverage_score + 0.35 * expert_coverage_score + 0.20 * source_coverage_score
    duplicated_coverage_penalty = max(0.0, 1.0 - (len(scenarios) / max(len(selected), 1))) * 0.25
    rank1_3_share = float(ranks.le(3).mean()) if len(ranks) else 0.0
    rank6_10_share = float(ranks.between(6, 10, inclusive="both").mean()) if len(ranks) else 0.0
    non_contiguous = sorted(set(ranks.dropna().astype(int))) != list(range(1, len(set(ranks.dropna().astype(int))) + 1))
    mid_rank_bonus = float(ranks.between(4, 10, inclusive="both").mean()) if len(ranks) else 0.0
    scenario_strength = float(selected[SCENARIO_COLUMNS].max(axis=1).mean())
    expert_strength = float(selected[EXPERT_COLUMNS].max(axis=1).mean())
    subset_value_score = (
        0.36 * subset_hit_probability
        + 0.24 * coverage_score
        + 0.16 * scenario_strength
        + 0.14 * expert_strength
        + 0.10 * mid_rank_bonus
        + (0.06 if non_contiguous else 0.0)
        - 0.10 * max(0.0, rank1_3_share - 0.65)
        - duplicated_coverage_penalty
        - 0.006 * max(len(selected) - 2, 0)
    )
    cost_efficiency = subset_value_score / max(len(selected), 1)
    winner_included = bool(selected.get("horse_win_label", pd.Series(False, index=selected.index)).astype(bool).any())
    return {
        "date": str(selected["date"].iloc[0]),
        "race_id": str(selected["race_id"].iloc[0]),
        "selected_horse_set": "|".join(sorted(selected["horse_id"].astype(str))),
        "selected_horse_set_hash": _set_hash(selected["horse_id"].astype(str).tolist()),
        "n_heads": int(selected["horse_id"].nunique()),
        "option_type": option_type,
        "rank_distribution": rank_distribution,
        "running_role_distribution": running_role_distribution,
        "scenario_coverage": _join(scenarios),
        "expert_coverage": _join(experts),
        "source_coverage": _join(sources),
        "subset_value_score": float(subset_value_score),
        "subset_hit_probability": subset_hit_probability,
        "subset_coverage_score": float(coverage_score),
        "subset_cost_efficiency": float(cost_efficiency),
        "duplicated_coverage_penalty": float(duplicated_coverage_penalty),
        "rank1_3_share": rank1_3_share,
        "rank6_10_share": rank6_10_share,
        "non_contiguous_subset": bool(non_contiguous),
        "winning_horse_included": winner_included,
        "race_chaos_score": float(_num(selected, "race_level_chaos_score", _num(selected, "race_chaos_score")).iloc[0]),
        "need4plus_risk_score": float(_num(selected, "race_need4plus_risk_score", _num(selected, "need4plus_risk_score")).iloc[0]),
        "field_size": float(_num(selected, "field_size", _num(selected, "field_candidate_count")).iloc[0]),
        "surface": _as_str(selected.get("surface", pd.Series([""])).iloc[0]),
        "distance_group": _as_str(selected.get("distance_group", pd.Series([""])).iloc[0]),
    }


def build_race_subset_options(
    candidates: pd.DataFrame,
    *,
    max_options_per_race: int = 10,
    max_pool: int = 9,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (_date, _race_id), race in candidates.groupby(["date", "race_id"], sort=True):
        race = race.copy()
        base_ids = race.loc[race["in_base_heads"], "horse_id"].astype(str).drop_duplicates().tolist()
        if not base_ids:
            base_ids = race.sort_values("horse_power_rank").head(2)["horse_id"].astype(str).tolist()
        option_sets: dict[str, tuple[list[str], str]] = {
            _set_hash(base_ids): (base_ids, "base_subset"),
        }
        pool = _candidate_pool_for_race(race, max_pool=max_pool)
        for row in pool.itertuples(index=False):
            ids = sorted(set(base_ids) | {str(row.horse_id)})
            option_sets.setdefault(_set_hash(ids), (ids, f"base_plus_{_as_str(row.candidate_type) or 'candidate'}"))
        pair_pool = pool.head(6)["horse_id"].astype(str).tolist()
        for pair in combinations(pair_pool, 2):
            ids = sorted(set(base_ids) | set(pair))
            option_sets.setdefault(_set_hash(ids), (ids, "base_plus_pair"))
        for scenario in ["burst", "high_pace_closer", "middle_sustain", "slow_front", "rescue", "chaos"]:
            if scenario not in pool.columns:
                continue
            ids = sorted(set(base_ids) | set(pool.sort_values(scenario, ascending=False).head(2)["horse_id"].astype(str)))
            option_sets.setdefault(_set_hash(ids), (ids, f"scenario_set_{scenario}"))
        for expert in ["burst_expert", "high_pace_closer_expert", "rescue_6to10_expert", "chaos_expert"]:
            if expert not in pool.columns:
                continue
            ids = sorted(set(base_ids) | set(pool.sort_values(expert, ascending=False).head(2)["horse_id"].astype(str)))
            option_sets.setdefault(_set_hash(ids), (ids, f"expert_set_{expert}"))

        scored = [_subset_features(race, ids, option_type=option_type) for ids, option_type in option_sets.values()]
        scored_df = pd.DataFrame(scored).sort_values(
            ["subset_value_score", "subset_coverage_score", "n_heads"], ascending=[False, False, True]
        )
        base = scored_df[scored_df["option_type"].eq("base_subset")]
        limited = scored_df.head(max_options_per_race)
        if not base.empty and base["selected_horse_set_hash"].iloc[0] not in set(limited["selected_horse_set_hash"]):
            limited = pd.concat([limited.head(max_options_per_race - 1), base], ignore_index=True)
        rows.extend(limited.to_dict("records"))
    return pd.DataFrame(rows)


def _points_from_options(options: tuple[Any, ...]) -> int:
    return int(prod(int(opt["n_heads"]) for opt in options))


def _day_slate_row(date: str, budget_points: int, options: tuple[Any, ...]) -> dict[str, Any]:
    total_points = _points_from_options(options)
    scenarios = set()
    experts = set()
    sources = set()
    chaos_scores = []
    need_scores = []
    subset_score = 0.0
    expected_hit = 1.0
    duplicate_penalty = 0.0
    for opt in options:
        scenarios.update(_split_flags(opt["scenario_coverage"]))
        experts.update(_split_flags(opt["expert_coverage"]))
        sources.update(_split_flags(opt["source_coverage"]))
        chaos_scores.append(float(opt["race_chaos_score"]))
        need_scores.append(float(opt["need4plus_risk_score"]))
        subset_score += float(opt["subset_value_score"])
        expected_hit *= float(opt["subset_hit_probability"])
        duplicate_penalty += float(opt["duplicated_coverage_penalty"])
    scenario_bonus = 0.08 * min(len(scenarios), 6)
    expert_bonus = 0.06 * min(len(experts), 6)
    source_bonus = 0.04 * min(len(sources), 8)
    cost_penalty = 0.22 * (total_points / max(budget_points, 1))
    context_risk = float(np.mean(chaos_scores) + 0.7 * np.mean(need_scores)) if chaos_scores else 0.0
    risk_penalty = 0.12 * context_risk + duplicate_penalty + cost_penalty
    day_slate_value = subset_score + scenario_bonus + expert_bonus + source_bonus - risk_penalty
    expected_capped_profit = expected_hit * 2_000_000 - total_points * 100
    return {
        "date": date,
        "day_id": date,
        "budget_points": int(budget_points),
        "race_ids": "|".join(str(opt["race_id"]) for opt in options),
        "selected_horse_sets": " / ".join(f"{opt['race_id']}:{opt['selected_horse_set']}" for opt in options),
        "race_option_coverages": " / ".join(
            f"{opt['race_id']}#scenario={opt['scenario_coverage']}#expert={opt['expert_coverage']}#source={opt['source_coverage']}"
            for opt in options
        ),
        "selected_horse_set_hash": _set_hash([str(opt["selected_horse_set_hash"]) for opt in options]),
        "total_points": total_points,
        "day_slate_value": float(day_slate_value),
        "expected_hit": float(expected_hit),
        "expected_capped_profit": float(expected_capped_profit),
        "risk_penalty": float(risk_penalty),
        "scenario_coverage": _join(scenarios),
        "expert_coverage": _join(experts),
        "source_coverage": _join(sources),
        "scenario_coverage_count": len(scenarios),
        "expert_coverage_count": len(experts),
        "subset_value_sum": float(subset_score),
    }


def build_day_slate_options(
    race_options: pd.DataFrame,
    *,
    budgets: list[int] | None = None,
    keep_top_per_day_budget: int = 20,
    max_options_per_race: int = 5,
) -> pd.DataFrame:
    budgets = DEFAULT_BUDGETS if budgets is None else budgets
    rows: list[dict[str, Any]] = []
    for date, day in race_options.groupby("date", sort=True):
        races = []
        for _race, g in day.groupby("race_id", sort=True):
            ranked = g.sort_values("subset_value_score", ascending=False).head(max_options_per_race)
            base = g[g["option_type"].eq("base_subset")]
            if not base.empty and base["selected_horse_set_hash"].iloc[0] not in set(ranked["selected_horse_set_hash"]):
                ranked = pd.concat([ranked.head(max_options_per_race - 1), base], ignore_index=True)
            races.append(ranked.to_dict("records"))
        if len(races) != 5:
            continue
        for budget in budgets:
            candidates: list[dict[str, Any]] = []
            for combo in product(*races):
                points = _points_from_options(combo)
                if points <= budget:
                    candidates.append(_day_slate_row(str(date), budget, combo))
            if not candidates:
                continue
            best = pd.DataFrame(candidates).sort_values(
                ["day_slate_value", "expected_capped_profit", "total_points"], ascending=[False, False, True]
            )
            best["slate_rank"] = np.arange(1, len(best) + 1)
            rows.extend(best.head(keep_top_per_day_budget).to_dict("records"))
    return pd.DataFrame(rows)


def selections_from_day_slates(day_slates: pd.DataFrame, *, policy_prefix: str = "subset_slate") -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    best = day_slates.sort_values(["budget_points", "date", "slate_rank"]).groupby(["budget_points", "date"], as_index=False).head(1)
    for row in best.itertuples(index=False):
        policy = f"{policy_prefix}_budget{int(row.budget_points)}"
        coverage_by_race: dict[str, dict[str, str]] = {}
        for coverage_part in str(getattr(row, "race_option_coverages", "")).split(" / "):
            bits = coverage_part.split("#")
            if not bits or not bits[0]:
                continue
            payload = {"scenario": "", "expert": "", "source": ""}
            for bit in bits[1:]:
                if "=" not in bit:
                    continue
                key, value = bit.split("=", 1)
                if key in payload:
                    payload[key] = value
            coverage_by_race[bits[0]] = payload
        for part in str(row.selected_horse_sets).split(" / "):
            if ":" not in part:
                continue
            race_id, horse_text = part.split(":", 1)
            race_coverage = coverage_by_race.get(race_id, {})
            for horse_id in _split_flags(horse_text):
                rows.append(
                    {
                        "policy": policy,
                        "day_id": str(row.date),
                        "race_id": str(race_id),
                        "horse_id": str(horse_id),
                        "candidate_source": race_coverage.get("source", str(row.source_coverage)),
                        "scenario": race_coverage.get("scenario", str(row.scenario_coverage)),
                        "expert": race_coverage.get("expert", str(row.expert_coverage)),
                    }
                )
    return pd.DataFrame(rows)


def annotate_selection_horse_structure(selections: pd.DataFrame, candidates: pd.DataFrame) -> pd.DataFrame:
    if selections.empty:
        return selections
    meta = candidates[["race_id", "horse_id", "candidate_source_flags", "candidate_type", *SCENARIO_COLUMNS, *EXPERT_COLUMNS]].copy()
    scenario_scores = meta[SCENARIO_COLUMNS]
    expert_scores = meta[EXPERT_COLUMNS]
    meta["dominant_scenario"] = scenario_scores.idxmax(axis=1)
    meta["dominant_scenario"] = meta["dominant_scenario"].where(scenario_scores.max(axis=1).gt(0), meta["candidate_type"])
    meta["dominant_expert"] = expert_scores.idxmax(axis=1)
    meta["dominant_expert"] = meta["dominant_expert"].where(expert_scores.max(axis=1).gt(0), "base_power_expert")
    meta = meta[["race_id", "horse_id", "candidate_source_flags", "dominant_scenario", "dominant_expert"]].drop_duplicates(["race_id", "horse_id"])
    out = selections.merge(meta, on=["race_id", "horse_id"], how="left")
    out["candidate_source"] = out["candidate_source_flags"].fillna(out["candidate_source"])
    out["scenario"] = out["dominant_scenario"].fillna(out["scenario"])
    out["expert"] = out["dominant_expert"].fillna(out["expert"])
    return out.drop(columns=["candidate_source_flags", "dominant_scenario", "dominant_expert"])


def evaluate_subset_options(race_options: pd.DataFrame) -> pd.DataFrame:
    if race_options.empty:
        return pd.DataFrame()
    out = (
        race_options.groupby("option_type", dropna=False)
        .agg(
            n_options=("selected_horse_set_hash", "count"),
            avg_heads=("n_heads", "mean"),
            winning_horse_included=("winning_horse_included", "mean"),
            subset_hit_probability=("subset_hit_probability", "mean"),
            subset_coverage_score=("subset_coverage_score", "mean"),
            subset_cost_efficiency=("subset_cost_efficiency", "mean"),
            duplicated_coverage_penalty=("duplicated_coverage_penalty", "mean"),
            non_contiguous_subset_rate=("non_contiguous_subset", "mean"),
            rank6_10_share=("rank6_10_share", "mean"),
        )
        .reset_index()
        .sort_values(["winning_horse_included", "subset_coverage_score"], ascending=False)
    )
    return out


def _comparison_row(policy: str, result: Any, budget: int) -> dict[str, Any]:
    row = {"policy": policy, "budget_points": int(budget)}
    row.update(result.overall_metrics.iloc[0].to_dict())
    row.update(result.robust_metrics.iloc[0].to_dict())
    row.update(result.dominance_metrics.iloc[0].to_dict())
    row.update(result.dynamic_metrics.iloc[0].to_dict())
    return row


def run_subset_slate_scoring(
    *,
    out_dir: str | Path = ROOT / "outputs",
    report_path: str | Path = ROOT / "reports/subset_slate_scorer_report.md",
    budgets: list[int] | None = None,
) -> SubsetSlateResult:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    budgets = DEFAULT_BUDGETS if budgets is None else budgets

    candidates = load_subset_scoring_candidates()
    race_options = build_race_subset_options(candidates)
    race_eval = evaluate_subset_options(race_options)
    day_options = build_day_slate_options(race_options, budgets=budgets)
    selections = annotate_selection_horse_structure(selections_from_day_slates(day_options), candidates)

    winners, payouts, meta = load_truth()
    candidate_meta_cols = [
        "race_id",
        "horse_id",
        "horse_power_rank",
        "rank_band",
        "candidate_source_flags",
        "candidate_type",
    ]
    candidate_meta = candidates[[c for c in candidate_meta_cols if c in candidates.columns]].drop_duplicates(["race_id", "horse_id"])
    meta = meta.merge(candidate_meta, on=["race_id", "horse_id"], how="left", suffixes=("", "_candidate"))

    day_results: list[pd.DataFrame] = []
    comparison_rows: list[dict[str, Any]] = []
    for budget in budgets:
        policy = f"subset_slate_budget{budget}"
        sel = selections[selections["policy"].eq(policy)].copy()
        result = evaluate_policy(sel, winners, payouts, horse_metadata=meta, policy_name=policy)
        day = result.day_results.copy()
        day.insert(0, "budget_points", budget)
        day_results.append(day)
        comparison_rows.append(_comparison_row(policy, result, budget))
    day_result_df = pd.concat(day_results, ignore_index=True) if day_results else pd.DataFrame()
    comparison = pd.DataFrame(comparison_rows)

    race_options.to_parquet(out_dir / "race_subset_options.parquet", index=False)
    race_eval.to_csv(out_dir / "race_subset_evaluation.csv", index=False, encoding="utf-8-sig")
    day_options.to_parquet(out_dir / "day_slate_options.parquet", index=False)
    selections.to_parquet(out_dir / "subset_scorer_policy_selections.parquet", index=False)
    day_result_df.to_csv(out_dir / "day_slate_results.csv", index=False, encoding="utf-8-sig")
    comparison.to_csv(out_dir / "day_slate_comparison.csv", index=False, encoding="utf-8-sig")

    by_year = []
    robust = []
    for budget in budgets:
        policy = f"subset_slate_budget{budget}"
        sel = selections[selections["policy"].eq(policy)].copy()
        result = evaluate_policy(sel, winners, payouts, horse_metadata=meta, policy_name=policy)
        y = result.yearly_metrics.copy()
        y.insert(0, "policy", policy)
        by_year.append(y)
        r = result.robust_metrics.copy()
        r.insert(0, "policy", policy)
        robust.append(r)
    if by_year:
        pd.concat(by_year, ignore_index=True).to_csv(out_dir / "day_slate_by_year.csv", index=False, encoding="utf-8-sig")
    if robust:
        pd.concat(robust, ignore_index=True).to_csv(out_dir / "day_slate_robust_metrics.csv", index=False, encoding="utf-8-sig")

    _write_report(report_path, candidates, race_options, race_eval, day_options, comparison)
    return SubsetSlateResult(race_options, race_eval, day_options, selections, day_result_df, comparison)


def _write_report(
    report_path: str | Path,
    candidates: pd.DataFrame,
    race_options: pd.DataFrame,
    race_eval: pd.DataFrame,
    day_options: pd.DataFrame,
    comparison: pd.DataFrame,
) -> None:
    lines = [
        "# Subset / Day Slate Scorer Report",
        "",
        "目的は、馬単体の final score ranking ではなく、race-level selected_horse_set と day-level slate を主出力にすること。",
        "",
        "## Inputs",
        "",
        f"- candidate rows: `{len(candidates)}`",
        f"- race subset options: `{len(race_options)}`",
        f"- day slate options kept: `{len(day_options)}`",
        "",
        "## Race-Level Subset Evaluation",
        "",
        race_eval.head(20).to_markdown(index=False) if not race_eval.empty else "_no rows_",
        "",
        "## Day-Level Slate Evaluation",
        "",
        comparison[
            [
                "policy",
                "budget_points",
                "hit_days",
                "avg_points",
                "ROI",
                "ROI_with_payout_cap_2M",
                "ROI_excluding_largest_payout_2",
                "worst_year_profit",
                "rank_dominance_ratio",
                "non_contiguous_pick_rate",
                "scenario_entropy",
                "expert_entropy",
            ]
        ].to_markdown(index=False)
        if not comparison.empty
        else "_no rows_",
        "",
        "## Leakage Note",
        "",
        "- Subset and slate scores use OOF prediction columns plus pre-race scenario/expert/source/context annotations.",
        "- Winner and payout columns are used only for subset/day evaluation after slates are selected.",
        "- The policy output is selected sets; candidate-level scores are only pruning inputs for option construction.",
    ]
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run_subset_slate_scoring()
