from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import prod
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.win5.evaluation import evaluate_policy
from src.win5.kaggle_pipeline import load_truth
from src.win5.optimizer import add_blend_scores


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BUDGETS: list[int | None] = [None, 400, 500, 600, 700, 1000, 1500]


@dataclass(frozen=True)
class SlateState:
    selected_keys: frozenset[tuple[str, str]]
    score: float
    source_coverage: frozenset[str]
    scenario_coverage: frozenset[str]
    expert_coverage: frozenset[str]


def _as_str(value: Any) -> str:
    if pd.isna(value):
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


def _normalise_day(day: pd.DataFrame, score_col: str) -> pd.DataFrame:
    out = day.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.date.astype(str)
    out["day_id"] = out["date"]
    out["race_id"] = out["race_id"].astype(str)
    out["horse_id"] = out["horse_id"].astype(str)
    out["in_base_heads"] = out["in_base_heads"].astype(bool)
    if score_col not in out.columns:
        raise ValueError(f"score column is missing: {score_col}")
    out[score_col] = pd.to_numeric(out[score_col], errors="coerce").fillna(0.0)
    if "candidate_source_flags" not in out.columns:
        out["candidate_source_flags"] = ""
    if "candidate_type" not in out.columns:
        out["candidate_type"] = ""
    if "rank_band" not in out.columns:
        out["rank_band"] = ""
    out["_key"] = list(zip(out["race_id"], out["horse_id"]))
    return out


def _keys(df: pd.DataFrame) -> set[tuple[str, str]]:
    return set(zip(df["race_id"].astype(str), df["horse_id"].astype(str)))


def _points_from_counts(counts: dict[str, int]) -> int:
    return int(prod(counts.values())) if counts else 0


def _points_from_keys(keys: set[tuple[str, str]] | frozenset[tuple[str, str]]) -> int:
    counts: dict[str, int] = {}
    for race_id, _horse_id in keys:
        counts[race_id] = counts.get(race_id, 0) + 1
    return _points_from_counts(counts)


def _selected_from_keys(day: pd.DataFrame, keys: set[tuple[str, str]] | frozenset[tuple[str, str]], policy: str) -> pd.DataFrame:
    key_index = pd.MultiIndex.from_tuples(list(keys), names=["race_id", "horse_id"])
    source = day.set_index(["race_id", "horse_id"], drop=False)
    selected = source.loc[source.index.intersection(key_index)].copy()
    selected["policy"] = policy
    selected["day_id"] = selected["date"].astype(str)
    selected["candidate_source"] = np.where(
        selected["in_base_heads"].astype(bool),
        "base_power_candidates",
        selected["candidate_source_flags"].map(_as_str),
    )
    selected["scenario"] = np.where(
        selected["in_base_heads"].astype(bool),
        "base_power",
        selected["candidate_type"].map(_as_str),
    )
    selected["expert"] = np.where(
        selected["in_base_heads"].astype(bool),
        "base_power_expert",
        "value_model_expert",
    )
    return selected[["policy", "day_id", "race_id", "horse_id", "candidate_source", "scenario", "expert"]]


def _base_keys(day: pd.DataFrame) -> set[tuple[str, str]]:
    return _keys(day[day["in_base_heads"]])


def _candidate_rows(day: pd.DataFrame, score_col: str, threshold: float, selected: set[tuple[str, str]] | frozenset[tuple[str, str]]) -> pd.DataFrame:
    if "_key" not in day.columns:
        day = day.copy()
        day["_key"] = list(zip(day["race_id"].astype(str), day["horse_id"].astype(str)))
    cand = day[~day["_key"].isin(selected)].copy()
    cand = cand[cand[score_col].gt(threshold)].copy()
    return cand.sort_values(score_col, ascending=False)


def _marginal_points(selected: set[tuple[str, str]] | frozenset[tuple[str, str]], race_id: str, horse_id: str) -> int:
    key = (str(race_id), str(horse_id))
    if key in selected:
        return 0
    counts: dict[str, int] = {}
    for r, _h in selected:
        counts[r] = counts.get(r, 0) + 1
    if str(race_id) not in counts:
        counts[str(race_id)] = 0
    other = {r: c for r, c in counts.items() if r != str(race_id)}
    return _points_from_counts(other) if other else 1


def greedy_marginal_optimizer(
    day: pd.DataFrame,
    *,
    budget_points: int | None,
    score_col: str = "value_score_blend",
    threshold: float = 0.0,
    policy: str = "greedy_marginal",
) -> pd.DataFrame:
    """Add the best value-per-new-point candidate while recalculating marginal cost."""
    day = _normalise_day(day, score_col)
    selected = _base_keys(day)
    if budget_points is None:
        return _selected_from_keys(day, selected, policy)

    candidates = _candidate_rows(day, score_col, threshold, selected).head(80)
    while True:
        best: tuple[float, float, tuple[str, str]] | None = None
        current_points = _points_from_keys(selected)
        for row in candidates.itertuples(index=False):
            key = (str(row.race_id), str(row.horse_id))
            if key in selected:
                continue
            marginal = _marginal_points(selected, row.race_id, row.horse_id)
            if marginal <= 0 or current_points + marginal > budget_points:
                continue
            value = float(getattr(row, score_col))
            efficiency = value / marginal
            if best is None or (efficiency, value) > (best[0], best[1]):
                best = (efficiency, value, key)
        if best is None:
            break
        selected.add(best[2])
    return _selected_from_keys(day, selected, policy)


def structure_aware_greedy_optimizer(
    day: pd.DataFrame,
    *,
    budget_points: int | None,
    score_col: str = "value_score_blend",
    threshold: float = 0.0,
    policy: str = "structure_aware_greedy",
    min_scenario_coverage: int = 3,
    min_expert_coverage: int = 2,
    max_rank1_3_share: float = 0.72,
) -> pd.DataFrame:
    """Greedy optimizer with explicit anti-rank-copy structure terms.

    This is a development optimizer, not a ROI-first optimizer. It keeps the
    common selected_horses policy interface but rewards source/scenario/expert
    diversity and penalizes rank1-3 concentration or contiguous rank slates.
    """
    day = _normalise_day(day, score_col)
    selected = _base_keys(day)
    if budget_points is None:
        return _selected_from_keys(day, selected, policy)

    candidates = _candidate_rows(day, score_col, threshold, selected).head(80)
    added_non_contiguous = False
    while True:
        best: tuple[float, float, tuple[str, str]] | None = None
        current_points = _points_from_keys(selected)
        for row in candidates.itertuples(index=False):
            key = (str(row.race_id), str(row.horse_id))
            if key in selected:
                continue
            marginal = _marginal_points(selected, row.race_id, row.horse_id)
            if marginal <= 0 or current_points + marginal > budget_points:
                continue
            base_value = float(getattr(row, score_col))
            if base_value <= threshold:
                continue
            adjustment = _structure_adjustment(
                day,
                selected,
                row,
                min_scenario_coverage=min_scenario_coverage,
                min_expert_coverage=min_expert_coverage,
                max_rank1_3_share=max_rank1_3_share,
            )
            rank_value = pd.to_numeric(pd.Series([getattr(row, "horse_power_rank", np.nan)]), errors="coerce").iloc[0]
            if not added_non_contiguous and pd.notna(rank_value) and float(rank_value) > 3:
                adjustment += 0.25
            adjusted_value = base_value + adjustment
            efficiency = adjusted_value / marginal
            if best is None or (efficiency, adjusted_value) > (best[0], best[1]):
                best = (efficiency, adjusted_value, key)
        if best is None:
            break
        selected.add(best[2])
        selected_rank = day[(day["race_id"].eq(best[2][0])) & (day["horse_id"].eq(best[2][1]))]["horse_power_rank"]
        if not selected_rank.empty:
            rank_value = pd.to_numeric(selected_rank, errors="coerce").iloc[0]
            if pd.notna(rank_value) and float(rank_value) > 3:
                added_non_contiguous = True
    return _selected_from_keys(day, selected, policy)


def _coverage_for_keys(day: pd.DataFrame, keys: set[tuple[str, str]]) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    if not keys:
        return frozenset(), frozenset(), frozenset()
    source = day.set_index(["race_id", "horse_id"], drop=False)
    rows = source.loc[source.index.intersection(pd.MultiIndex.from_tuples(list(keys), names=["race_id", "horse_id"]))]
    sources: set[str] = set()
    for value in rows.get("candidate_source_flags", pd.Series(dtype=str)):
        sources.update(_split_flags(value))
    scenarios = {v for v in rows.get("candidate_type", pd.Series(dtype=str)).map(_as_str) if v}
    experts = {"base_power_expert" if bool(v) else "value_model_expert" for v in rows.get("in_base_heads", pd.Series(dtype=bool))}
    return frozenset(sources), frozenset(scenarios), frozenset(experts)


def _coverage_bonus(sources: frozenset[str], scenarios: frozenset[str], experts: frozenset[str]) -> float:
    return 0.04 * len(sources) + 0.06 * len(scenarios) + 0.03 * len(experts)


def _rank_distribution(day: pd.DataFrame, keys: set[tuple[str, str]]) -> str:
    if not keys:
        return ""
    source = day.set_index(["race_id", "horse_id"], drop=False)
    rows = source.loc[source.index.intersection(pd.MultiIndex.from_tuples(list(keys), names=["race_id", "horse_id"]))]
    if "rank_band" not in rows.columns or rows.empty:
        return ""
    counts = rows["rank_band"].astype(str).value_counts().sort_index()
    return "|".join(f"{k}:{int(v)}" for k, v in counts.items())


def _rank1_3_share_for_keys(day: pd.DataFrame, keys: set[tuple[str, str]] | frozenset[tuple[str, str]]) -> float:
    if not keys:
        return 0.0
    source = day.set_index(["race_id", "horse_id"], drop=False)
    rows = source.loc[source.index.intersection(pd.MultiIndex.from_tuples(list(keys), names=["race_id", "horse_id"]))]
    if rows.empty:
        return 0.0
    ranks = pd.to_numeric(rows.get("horse_power_rank", pd.Series(dtype=float)), errors="coerce")
    return float(ranks.le(3).mean())


def _selected_rank_values(day: pd.DataFrame, keys: set[tuple[str, str]] | frozenset[tuple[str, str]], race_id: str) -> set[int]:
    if not keys:
        return set()
    source = day.set_index(["race_id", "horse_id"], drop=False)
    rows = source.loc[source.index.intersection(pd.MultiIndex.from_tuples(list(keys), names=["race_id", "horse_id"]))]
    rows = rows[rows["race_id"].astype(str).eq(str(race_id))]
    ranks = pd.to_numeric(rows.get("horse_power_rank", pd.Series(dtype=float)), errors="coerce").dropna()
    return {int(r) for r in ranks}


def _contiguous_rank_penalty(day: pd.DataFrame, keys: set[tuple[str, str]] | frozenset[tuple[str, str]], race_id: str, rank: Any) -> float:
    try:
        r = int(float(rank))
    except Exception:
        return 0.0
    selected_ranks = _selected_rank_values(day, keys, race_id)
    if not selected_ranks:
        return 0.0
    new_ranks = selected_ranks | {r}
    if new_ranks == set(range(1, max(new_ranks) + 1)):
        return 0.35 + 0.05 * len(new_ranks)
    if r <= 3:
        return 0.12
    return 0.0


def _structure_adjustment(
    day: pd.DataFrame,
    selected: set[tuple[str, str]] | frozenset[tuple[str, str]],
    row: Any,
    *,
    min_scenario_coverage: int = 3,
    min_expert_coverage: int = 2,
    max_rank1_3_share: float = 0.72,
) -> float:
    sources, scenarios, experts = _coverage_for_keys(day, set(selected))
    row_sources = _split_flags(getattr(row, "candidate_source_flags", ""))
    row_scenario = {_as_str(getattr(row, "candidate_type", ""))} - {""}
    row_experts = {"base_power_expert" if bool(getattr(row, "in_base_heads", False)) else "value_model_expert"}
    new_sources = set(row_sources) - set(sources)
    new_scenarios = set(row_scenario) - set(scenarios)
    new_experts = set(row_experts) - set(experts)
    key = (str(row.race_id), str(row.horse_id))
    new_keys = set(selected) | {key}
    rank1_3_share = _rank1_3_share_for_keys(day, new_keys)
    rank = getattr(row, "horse_power_rank", np.nan)
    rank_penalty = _contiguous_rank_penalty(day, selected, row.race_id, rank)
    try:
        rank_value = float(rank)
    except Exception:
        rank_value = np.nan
    mid_rank_bonus = 0.22 if pd.notna(rank_value) and 4 <= rank_value <= 10 else 0.0
    outside_base_bonus = 0.16 if not bool(getattr(row, "in_base_heads", False)) else 0.0
    coverage_pressure_bonus = 0.0
    if len(scenarios) < min_scenario_coverage:
        coverage_pressure_bonus += 0.18 * len(new_scenarios)
    if len(experts) < min_expert_coverage:
        coverage_pressure_bonus += 0.12 * len(new_experts)
    duplicate_scenario_penalty = 0.08 if row_scenario and not new_scenarios else 0.0
    rank_share_penalty = max(0.0, rank1_3_share - max_rank1_3_share) * 1.2
    return (
        0.15 * len(new_sources)
        + 0.24 * len(new_scenarios)
        + 0.16 * len(new_experts)
        + coverage_pressure_bonus
        + mid_rank_bonus
        + outside_base_bonus
        - duplicate_scenario_penalty
        - rank_penalty
        - rank_share_penalty
    )


def make_race_options(
    race: pd.DataFrame,
    *,
    score_col: str = "value_score_blend",
    threshold: float = 0.0,
    max_options: int = 6,
    max_extra_per_option: int = 3,
    top_candidates: int = 8,
) -> list[dict[str, Any]]:
    race = _normalise_day(race, score_col)
    base = _base_keys(race)
    if not base:
        base = set()
    race_by_key = race.set_index("_key", drop=False)
    score_by_key = race_by_key[score_col].to_dict()
    source_by_key = race_by_key["candidate_source_flags"].map(_split_flags).to_dict()
    scenario_by_key = race_by_key["candidate_type"].map(_as_str).to_dict()
    base_by_key = race_by_key["in_base_heads"].astype(bool).to_dict()
    rank_by_key = race_by_key["rank_band"].map(_as_str).to_dict()
    options: list[dict[str, Any]] = []

    def append_option(extra_keys: set[tuple[str, str]]) -> None:
        keys = set(base) | set(extra_keys)
        extra_score = float(sum(score_by_key.get(key, 0.0) for key in extra_keys))
        sources: set[str] = set()
        scenarios: set[str] = set()
        experts: set[str] = set()
        ranks: dict[str, int] = {}
        for key in keys:
            sources.update(source_by_key.get(key, set()))
            scenario = scenario_by_key.get(key, "")
            if scenario:
                scenarios.add(scenario)
            experts.add("base_power_expert" if base_by_key.get(key, False) else "value_model_expert")
            rank = rank_by_key.get(key, "")
            if rank:
                ranks[rank] = ranks.get(rank, 0) + 1
        rank_distribution = "|".join(f"{k}:{ranks[k]}" for k in sorted(ranks))
        options.append(
            {
                "selected_keys": frozenset(keys),
                "n_heads": len(keys),
                "option_score": extra_score + _coverage_bonus(sources, scenarios, experts),
                "raw_score": extra_score,
                "scenario_coverage": "|".join(sorted(scenarios)),
                "expert_coverage": "|".join(sorted(experts)),
                "source_coverage": "|".join(sorted(sources)),
                "rank_distribution": rank_distribution,
            }
        )

    append_option(set())
    selected = set(base)
    cand = _candidate_rows(race, score_col, threshold, selected).head(top_candidates)
    cand_keys = [(str(r.race_id), str(r.horse_id)) for r in cand.itertuples(index=False)]
    for size in range(1, min(max_extra_per_option, len(cand_keys)) + 1):
        append_option(set(cand_keys[:size]))
    for key in cand_keys[: max_options + 2]:
        append_option({key})
    for start in range(1, min(4, len(cand_keys))):
        append_option(set(cand_keys[start : start + min(max_extra_per_option, len(cand_keys) - start)]))

    dedup: dict[frozenset[tuple[str, str]], dict[str, Any]] = {}
    for opt in options:
        key = opt["selected_keys"]
        if key not in dedup or opt["option_score"] > dedup[key]["option_score"]:
            dedup[key] = opt
    ranked = sorted(dedup.values(), key=lambda x: (x["option_score"], -x["n_heads"]), reverse=True)
    base_option = next((opt for opt in ranked if opt["selected_keys"] == frozenset(base)), None)
    limited = ranked[:max_options]
    if base_option is not None and all(opt["selected_keys"] != base_option["selected_keys"] for opt in limited):
        limited[-1] = base_option
    return limited


def enumeration_optimizer(
    day: pd.DataFrame,
    *,
    budget_points: int | None,
    score_col: str = "value_score_blend",
    threshold: float = 0.0,
    max_options_per_race: int = 6,
    policy: str = "option_enumeration",
) -> pd.DataFrame:
    """Enumerate capped per-race options and choose the best 5-race slate under budget."""
    day = _normalise_day(day, score_col)
    base = _base_keys(day)
    if budget_points is None:
        return _selected_from_keys(day, base, policy)

    race_options = [
        make_race_options(race, score_col=score_col, threshold=threshold, max_options=max_options_per_race)
        for _race_id, race in day.groupby("race_id", sort=True)
    ]
    best_score = -np.inf
    best_keys = frozenset(base)
    for combo in product(*race_options):
        counts = {str(i): int(opt["n_heads"]) for i, opt in enumerate(combo)}
        points = _points_from_counts(counts)
        if points > budget_points:
            continue
        keys: set[tuple[str, str]] = set()
        sources: set[str] = set()
        scenarios: set[str] = set()
        experts: set[str] = set()
        raw_score = 0.0
        for opt in combo:
            keys.update(opt["selected_keys"])
            sources.update(_split_flags(opt["source_coverage"]))
            scenarios.update(_split_flags(opt["scenario_coverage"]))
            experts.update(_split_flags(opt["expert_coverage"]))
            raw_score += float(opt["raw_score"])
        day_score = raw_score + _coverage_bonus(frozenset(sources), frozenset(scenarios), frozenset(experts)) - 0.0005 * points
        if day_score > best_score:
            best_score = day_score
            best_keys = frozenset(keys)
    return _selected_from_keys(day, best_keys, policy)


def beam_search_optimizer(
    day: pd.DataFrame,
    *,
    budget_points: int | None,
    score_col: str = "value_score_blend",
    threshold: float = 0.0,
    beam_width: int = 24,
    policy: str = "beam_search",
) -> pd.DataFrame:
    """Beam search over candidate-add actions."""
    day = _normalise_day(day, score_col)
    base = frozenset(_base_keys(day))
    if budget_points is None:
        return _selected_from_keys(day, base, policy)

    sources, scenarios, experts = _coverage_for_keys(day, set(base))
    states = [SlateState(base, 0.0, sources, scenarios, experts)]
    cand = _candidate_rows(day, score_col, threshold, base).head(80)
    for row in cand.itertuples(index=False):
        key = (str(row.race_id), str(row.horse_id))
        value = float(getattr(row, score_col))
        next_states = list(states)
        row_sources = _split_flags(getattr(row, "candidate_source_flags", ""))
        row_scenario = {_as_str(getattr(row, "candidate_type", ""))} - {""}
        for state in states:
            if key in state.selected_keys:
                continue
            new_keys = frozenset(set(state.selected_keys) | {key})
            points = _points_from_keys(new_keys)
            if points > budget_points:
                continue
            new_sources = frozenset(set(state.source_coverage) | row_sources)
            new_scenarios = frozenset(set(state.scenario_coverage) | row_scenario)
            new_experts = frozenset(set(state.expert_coverage) | {"value_model_expert"})
            score = state.score + value + _coverage_bonus(new_sources, new_scenarios, new_experts) - 0.0005 * points
            next_states.append(SlateState(new_keys, score, new_sources, new_scenarios, new_experts))
        states = sorted(next_states, key=lambda s: (s.score, -_points_from_keys(s.selected_keys)), reverse=True)[:beam_width]
    best = max(states, key=lambda s: (s.score, -_points_from_keys(s.selected_keys)))
    return _selected_from_keys(day, best.selected_keys, policy)


def build_optimizer_selections(
    predictions: pd.DataFrame,
    *,
    optimizer: str,
    budget_points: int | None,
    score_col: str = "value_score_blend",
    threshold: float = 0.0,
    policy: str | None = None,
) -> pd.DataFrame:
    policy_name = policy or f"{optimizer}_b{budget_points or 'base'}"
    builders = {
        "base_only": greedy_marginal_optimizer,
        "greedy_marginal": greedy_marginal_optimizer,
        "structure_aware_greedy": structure_aware_greedy_optimizer,
        "option_enumeration": enumeration_optimizer,
        "beam_search": beam_search_optimizer,
    }
    if optimizer not in builders:
        raise ValueError(f"unknown optimizer: {optimizer}")
    rows = []
    for _day_id, day in predictions.groupby("date", sort=True):
        rows.append(
            builders[optimizer](
                day,
                budget_points=None if optimizer == "base_only" else budget_points,
                score_col=score_col,
                threshold=threshold,
                policy=policy_name,
            )
        )
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _comparison_row(
    *,
    optimizer: str,
    budget_points: int | None,
    threshold: float,
    result: Any,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "optimizer": optimizer,
        "budget_points": "base_only" if budget_points is None else int(budget_points),
        "threshold": threshold,
    }
    row.update(result.overall_metrics.iloc[0].to_dict())
    row.update(result.robust_metrics.iloc[0].to_dict())
    row.update(result.dominance_metrics.iloc[0].to_dict())
    row.update(result.dynamic_metrics.iloc[0].to_dict())
    if budget_points is not None:
        row["budget_violation_days"] = int(result.day_results["points"].gt(budget_points).sum())
        row["avg_budget_utilization"] = float((result.day_results["points"] / budget_points).mean())
    else:
        row["budget_violation_days"] = 0
        row["avg_budget_utilization"] = np.nan
    return row


def load_oof_predictions(path: str | Path = ROOT / "outputs/oof_candidate_predictions.parquet") -> pd.DataFrame:
    df = pd.read_parquet(path)
    if "value_score_blend" not in df.columns:
        df = add_blend_scores(df)
    df["date"] = pd.to_datetime(df["date"]).dt.date.astype(str)
    complete_dates = set(df.groupby("date")["race_id"].nunique().loc[lambda s: s.eq(5)].index.astype(str))
    df = df[df["date"].isin(complete_dates)].copy()
    if "improved_without_tuning_fixed" in df.columns:
        df = df[df["improved_without_tuning_fixed"].astype(bool)].copy()
    return df


def run_optimizer_comparison(
    *,
    prediction_path: str | Path = ROOT / "outputs/oof_candidate_predictions.parquet",
    out_path: str | Path = ROOT / "outputs/optimizer_comparison.csv",
    day_out_path: str | Path = ROOT / "outputs/optimizer_day_results.csv",
    score_col: str = "value_score_blend",
    threshold: float = 0.0,
    budgets: list[int | None] | None = None,
) -> pd.DataFrame:
    predictions = load_oof_predictions(prediction_path)
    winners, payouts, meta = load_truth()
    budgets = DEFAULT_BUDGETS if budgets is None else budgets
    configs: list[tuple[str, int | None]] = [("base_only", None)]
    for budget in budgets:
        if budget is None:
            continue
        configs.extend(
            [
                ("greedy_marginal", budget),
                ("structure_aware_greedy", budget),
                ("option_enumeration", budget),
                ("beam_search", budget),
            ]
        )

    rows: list[dict[str, Any]] = []
    day_rows: list[pd.DataFrame] = []
    for optimizer, budget in configs:
        policy = f"slate_{optimizer}_b{budget or 'base'}"
        selections = build_optimizer_selections(
            predictions,
            optimizer=optimizer,
            budget_points=budget,
            score_col=score_col,
            threshold=threshold,
            policy=policy,
        )
        result = evaluate_policy(selections, winners, payouts, horse_metadata=meta)
        rows.append(_comparison_row(optimizer=optimizer, budget_points=budget, threshold=threshold, result=result))
        day_result = result.day_results.copy()
        day_result.insert(0, "optimizer", optimizer)
        day_result.insert(1, "budget_points", "base_only" if budget is None else int(budget))
        day_rows.append(day_result)

    comparison = pd.DataFrame(rows).sort_values(["ROI", "profit"], ascending=False)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(out_path, index=False, encoding="utf-8-sig")
    if day_rows:
        Path(day_out_path).parent.mkdir(parents=True, exist_ok=True)
        pd.concat(day_rows, ignore_index=True).to_csv(day_out_path, index=False, encoding="utf-8-sig")
    return comparison


def main() -> None:
    run_optimizer_comparison()


if __name__ == "__main__":
    main()
