from __future__ import annotations

from dataclasses import dataclass
from math import prod
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.win5.evaluation import evaluate_policy
from src.win5.kaggle_pipeline import load_truth
from src.win5.optimizer import add_blend_scores
from src.win5.slate_optimizer import build_optimizer_selections, load_oof_predictions


ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class GeneratorState:
    selected_keys: frozenset[tuple[str, str]]
    score: float
    selected_candidate_sources: frozenset[str]
    scenario_coverage: frozenset[str]
    expert_coverage: frozenset[str]
    action_log: tuple[dict[str, Any], ...]
    skipped_races: frozenset[str]
    stopped: bool = False


def _split(value: Any) -> set[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return set()
    text = str(value)
    if not text:
        return set()
    for sep in ["|", ",", ";"]:
        if sep in text:
            return {part.strip() for part in text.split(sep) if part.strip()}
    return {text}


def _points(keys: frozenset[tuple[str, str]] | set[tuple[str, str]]) -> int:
    counts: dict[str, int] = {}
    for race_id, _horse_id in keys:
        counts[str(race_id)] = counts.get(str(race_id), 0) + 1
    return int(prod(counts.values())) if counts else 0


def _marginal_points(keys: frozenset[tuple[str, str]], race_id: str, horse_id: str) -> int:
    key = (str(race_id), str(horse_id))
    if key in keys:
        return 0
    counts: dict[str, int] = {}
    for r, _h in keys:
        counts[str(r)] = counts.get(str(r), 0) + 1
    if str(race_id) not in counts:
        counts[str(race_id)] = 0
    other = {r: c for r, c in counts.items() if r != str(race_id)}
    return int(prod(other.values())) if other else 1


def _rank_band(rank: Any) -> str:
    try:
        r = float(rank)
    except Exception:
        return "unknown"
    if r <= 2:
        return "rank1_2"
    if r == 3:
        return "rank3"
    if 4 <= r <= 5:
        return "rank4_5"
    if 6 <= r <= 10:
        return "rank6_10"
    return "outside10"


def _base_state(day: pd.DataFrame) -> GeneratorState:
    base = day[day["in_base_heads"].astype(bool)]
    keys = frozenset(zip(base["race_id"].astype(str), base["horse_id"].astype(str)))
    sources = set()
    scenarios = set()
    experts = set()
    for row in base.itertuples(index=False):
        sources.update(_split(getattr(row, "candidate_source_flags", "")))
        scenarios.update(_split(getattr(row, "candidate_type", "base_power")))
        experts.update(_split(getattr(row, "expert", "base_power_expert")))
    if not experts:
        experts.add("base_power_expert")
    if not scenarios:
        scenarios.add("base_power")
    return GeneratorState(keys, 0.0, frozenset(sources), frozenset(scenarios), frozenset(experts), tuple(), frozenset())


def _rank6_10_action_share_after(state: GeneratorState, rank_band: str) -> float:
    add_actions = [a for a in state.action_log if a.get("action") == "add_horse"]
    rank6_count = sum(1 for a in add_actions if a.get("rank_band") == "rank6_10")
    total = len(add_actions)
    if rank_band == "rank6_10":
        rank6_count += 1
    total += 1
    return rank6_count / max(total, 1)


def _state_to_selection(day: pd.DataFrame, state: GeneratorState, policy: str) -> pd.DataFrame:
    idx = pd.MultiIndex.from_tuples(list(state.selected_keys), names=["race_id", "horse_id"])
    src = day.set_index(["race_id", "horse_id"], drop=False)
    out = src.loc[src.index.intersection(idx)].copy()
    out["policy"] = policy
    out["day_id"] = out["date"].astype(str)
    out["candidate_source"] = out["candidate_source_flags"].fillna("")
    out["scenario"] = out["candidate_type"].fillna("")
    out["expert"] = out["expert"].fillna("")
    return out[["policy", "day_id", "race_id", "horse_id", "candidate_source", "scenario", "expert"]]


def _prepare_generator_candidates(
    oof: pd.DataFrame,
    *,
    scenario_scores: pd.DataFrame | None,
    expert_candidates: pd.DataFrame | None,
) -> pd.DataFrame:
    df = oof.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.date.astype(str)
    df["race_id"] = df["race_id"].astype(str)
    df["horse_id"] = df["horse_id"].astype(str)
    df = add_blend_scores(df)
    if scenario_scores is not None and not scenario_scores.empty:
        scen = scenario_scores.copy()
        scen["date"] = pd.to_datetime(scen["date"]).dt.date.astype(str)
        scen["race_id"] = scen["race_id"].astype(str)
        scen["horse_id"] = scen["horse_id"].astype(str)
        keep = ["date", "race_id", "horse_id", "scenario_score_by_horse", "scenario_count", "top_scenarios"]
        df = df.merge(scen[[c for c in keep if c in scen.columns]], on=["date", "race_id", "horse_id"], how="left")
    if expert_candidates is not None and not expert_candidates.empty:
        exp = expert_candidates.copy()
        exp["date"] = pd.to_datetime(exp["date"]).dt.date.astype(str)
        exp["race_id"] = exp["race_id"].astype(str)
        exp["horse_id"] = exp["horse_id"].astype(str)
        exp_agg = (
            exp.groupby(["date", "race_id", "horse_id"], as_index=False)
            .agg(
                expert_score_by_horse=("expert_score", "max"),
                expert_count=("expert", "nunique"),
                top_experts=("expert", lambda s: "|".join(sorted(set(map(str, s))))),
            )
        )
        df = df.merge(exp_agg, on=["date", "race_id", "horse_id"], how="left")
    for col in ["scenario_score_by_horse", "scenario_count", "expert_score_by_horse", "expert_count"]:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    for col in ["top_scenarios", "top_experts"]:
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str)
    horse_win_score = pd.to_numeric(df.get("pred_rf_horse_win", df["value_score_blend"]), errors="coerce").fillna(0.0)
    conditional_rescue_score = pd.to_numeric(df.get("pred_rf_conditional_rescue", 0.0), errors="coerce").fillna(0.0)
    df["generator_value_score"] = (
        0.30 * horse_win_score
        + 0.24 * df["scenario_score_by_horse"]
        + 0.24 * df["expert_score_by_horse"]
        + 0.12 * conditional_rescue_score
        + 0.05 * df["scenario_count"]
        + 0.05 * df["expert_count"]
    )
    df["candidate_source_flags"] = df["candidate_source_flags"].fillna("").astype(str)
    df["candidate_type"] = np.where(
        df["top_scenarios"].astype(str).ne(""),
        df["top_scenarios"],
        df["candidate_type"].fillna("").astype(str),
    )
    df["expert"] = np.where(df["top_experts"].astype(str).ne(""), df["top_experts"], np.where(df["in_base_heads"].astype(bool), "base_power_expert", "value_model_expert"))
    return df


def _action_score(row: pd.Series, state: GeneratorState, marginal: int, budget_points: int) -> float:
    sources = _split(row.get("candidate_source_flags", ""))
    scenarios = _split(row.get("candidate_type", ""))
    experts = _split(row.get("expert", ""))
    new_source = len(sources - set(state.selected_candidate_sources))
    new_scenario = len(scenarios - set(state.scenario_coverage))
    new_expert = len(experts - set(state.expert_coverage))
    rank = pd.to_numeric(pd.Series([row.get("horse_power_rank")]), errors="coerce").iloc[0]
    mid_rank_bonus = 0.18 if pd.notna(rank) and 4 <= float(rank) <= 10 else 0.0
    non_contiguous_bonus = 0.12 if pd.notna(rank) and float(rank) > 3 else 0.0
    rank_copy_penalty = 0.20 if pd.notna(rank) and float(rank) <= 3 else 0.0
    duplicate_structure_penalty = 0.10 if new_source == 0 and new_scenario == 0 and new_expert == 0 else 0.0
    rescue_chaos_used = sum(
        1
        for action in state.action_log
        if "rescue" in str(action.get("candidate_source", "")) or "chaos" in str(action.get("candidate_source", ""))
    )
    is_rescue_chaos = any("rescue" in s or "chaos" in s for s in sources)
    overuse_rescue_chaos_penalty = 0.12 * max(0, rescue_chaos_used - 1) if is_rescue_chaos else 0.0
    scenario_coverage_bonus = 0.18 * new_scenario
    source_diversity_bonus = 0.10 * new_source
    expert_diversity_bonus = 0.08 * new_expert
    remaining_after = budget_points - (_points(state.selected_keys) + marginal)
    budget_pressure = 1.0 - max(0.0, remaining_after / max(budget_points, 1))
    return (
        float(row.get("generator_value_score", 0.0))
        + 0.30 * new_scenario
        + 0.22 * new_expert
        + 0.12 * new_source
        + scenario_coverage_bonus
        + source_diversity_bonus
        + expert_diversity_bonus
        + mid_rank_bonus
        + non_contiguous_bonus
        - 0.0025 * marginal
        - 0.08 * budget_pressure
        - rank_copy_penalty
        - duplicate_structure_penalty
        - overuse_rescue_chaos_penalty
    )


def generate_day_slate(
    day: pd.DataFrame,
    *,
    budget_points: int,
    beam_width: int = 24,
    max_actions: int = 48,
    max_rank6_10_action_share: float | None = None,
    policy: str = "constrained_slate_generator",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    day = day.copy()
    day["date"] = pd.to_datetime(day["date"]).dt.date.astype(str)
    day["race_id"] = day["race_id"].astype(str)
    day["horse_id"] = day["horse_id"].astype(str)
    base = _base_state(day)
    actions = day[~day.apply(lambda r: (str(r["race_id"]), str(r["horse_id"])) in base.selected_keys, axis=1)].copy()
    actions = actions.sort_values("generator_value_score", ascending=False).head(max_actions)
    states = [base]
    for row in actions.to_dict("records"):
        key = (str(row["race_id"]), str(row["horse_id"]))
        next_states = list(states)
        for state in states:
            if state.stopped or key in state.selected_keys or str(row["race_id"]) in state.skipped_races:
                continue
            marginal = _marginal_points(state.selected_keys, row["race_id"], row["horse_id"])
            if marginal <= 0 or _points(state.selected_keys) + marginal > budget_points:
                continue
            rank_band = _rank_band(row.get("horse_power_rank"))
            if max_rank6_10_action_share is not None and _rank6_10_action_share_after(state, rank_band) > max_rank6_10_action_share:
                continue
            sources = _split(row.get("candidate_source_flags", ""))
            scenarios = _split(row.get("candidate_type", ""))
            experts = _split(row.get("expert", ""))
            action_score = _action_score(pd.Series(row), state, marginal, budget_points)
            new_keys = frozenset(set(state.selected_keys) | {key})
            action = {
                "date": row["date"],
                "race_id": row["race_id"],
                "horse_id": row["horse_id"],
                "action": "add_horse",
                "marginal_points": marginal,
                "points_after": _points(new_keys),
                "remaining_budget": budget_points - _points(new_keys),
                "action_score": action_score,
                "candidate_source": row.get("candidate_source_flags", ""),
                "scenario": row.get("candidate_type", ""),
                "expert": row.get("expert", ""),
                "horse_power_rank": row.get("horse_power_rank"),
                "rank_band": rank_band,
            }
            next_states.append(
                GeneratorState(
                    new_keys,
                    state.score + action_score,
                    frozenset(set(state.selected_candidate_sources) | sources),
                    frozenset(set(state.scenario_coverage) | scenarios),
                    frozenset(set(state.expert_coverage) | experts),
                    state.action_log + (action,),
                    state.skipped_races,
                )
            )
            skip_penalty = -0.03 + 0.01 * len(state.scenario_coverage)
            next_states.append(
                GeneratorState(
                    state.selected_keys,
                    state.score + skip_penalty,
                    state.selected_candidate_sources,
                    state.scenario_coverage,
                    state.expert_coverage,
                    state.action_log
                    + (
                        {
                            "date": row["date"],
                            "race_id": row["race_id"],
                            "horse_id": "",
                            "action": "skip_expansion_for_race",
                            "marginal_points": 0,
                            "points_after": _points(state.selected_keys),
                            "remaining_budget": budget_points - _points(state.selected_keys),
                            "action_score": skip_penalty,
                            "candidate_source": "",
                            "scenario": "",
                            "expert": "",
                            "horse_power_rank": np.nan,
                            "rank_band": "",
                        },
                    ),
                    frozenset(set(state.skipped_races) | {str(row["race_id"])}),
                )
            )
        def beam_priority(state: GeneratorState) -> tuple[float, int, int, int]:
            diversity_bonus = (
                0.04 * len(state.selected_candidate_sources)
                + 0.08 * len(state.scenario_coverage)
                + 0.05 * len(state.expert_coverage)
            )
            return state.score + diversity_bonus, -_points(state.selected_keys), len(state.scenario_coverage), len(state.expert_coverage)

        states = sorted(next_states, key=beam_priority, reverse=True)[:beam_width]
    stop_states = [
        GeneratorState(
            state.selected_keys,
            state.score,
            state.selected_candidate_sources,
            state.scenario_coverage,
            state.expert_coverage,
            state.action_log
            + (
                {
                    "date": day["date"].iloc[0],
                    "race_id": "",
                    "horse_id": "",
                    "action": "stop",
                    "marginal_points": 0,
                    "points_after": _points(state.selected_keys),
                    "remaining_budget": budget_points - _points(state.selected_keys),
                    "action_score": 0.0,
                    "candidate_source": "",
                    "scenario": "|".join(sorted(state.scenario_coverage)),
                    "expert": "|".join(sorted(state.expert_coverage)),
                    "horse_power_rank": np.nan,
                    "rank_band": "",
                },
            ),
            state.skipped_races,
            True,
        )
        for state in states
    ]
    best = max(stop_states, key=lambda s: (s.score, -_points(s.selected_keys), len(s.scenario_coverage), len(s.expert_coverage)))
    selections = _state_to_selection(day, best, policy)
    log = pd.DataFrame(list(best.action_log))
    log.insert(0, "policy", policy)
    return selections, log


def build_generator_policy(
    candidates: pd.DataFrame,
    *,
    budget_points: int = 700,
    beam_width: int = 24,
    policy: str = "constrained_slate_generator",
    max_rank6_10_action_share: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    selections = []
    logs = []
    for _date, day in candidates.groupby("date", sort=True):
        sel, log = generate_day_slate(
            day,
            budget_points=budget_points,
            beam_width=beam_width,
            policy=policy,
            max_rank6_10_action_share=max_rank6_10_action_share,
        )
        selections.append(sel)
        logs.append(log)
    return pd.concat(selections, ignore_index=True), pd.concat(logs, ignore_index=True)


def _jaccard_vs_base(selections: pd.DataFrame, candidates: pd.DataFrame) -> float:
    base = candidates[candidates["in_base_heads"].astype(bool)]
    changes = []
    for (day_id, race_id), g in selections.groupby(["day_id", "race_id"]):
        s = set(g["horse_id"].astype(str))
        b = set(base[(base["date"].astype(str).eq(str(day_id))) & (base["race_id"].astype(str).eq(str(race_id)))]["horse_id"].astype(str))
        union = s | b
        if union:
            changes.append(1.0 - len(s & b) / len(union))
    return float(np.mean(changes)) if changes else np.nan


def _action_source_distribution(log: pd.DataFrame) -> pd.DataFrame:
    add = log[log["action"].eq("add_horse")].copy()
    if add.empty:
        return pd.DataFrame(columns=["candidate_source", "n_actions", "share"])
    exploded = add.assign(candidate_source=add["candidate_source"].astype(str).str.split("|")).explode("candidate_source")
    out = exploded.groupby("candidate_source", as_index=False).size().rename(columns={"size": "n_actions"})
    out["share"] = out["n_actions"] / out["n_actions"].sum()
    return out.sort_values("n_actions", ascending=False)


def _rank_distribution(selections: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    s = selections.merge(meta, on=["race_id", "horse_id"], how="left")
    s["rank_band"] = s["horse_power_rank"].map(_rank_band)
    out = s.groupby("rank_band", as_index=False).size().rename(columns={"size": "selected_horses"})
    out["share"] = out["selected_horses"] / out["selected_horses"].sum()
    return out.sort_values("rank_band")


def compare_generator(
    candidates: pd.DataFrame,
    truth: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    *,
    budget_points: int = 700,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    winners, payouts, meta = truth
    configs = [
        ("greedy_optimizer", "greedy_marginal"),
        ("race_option_enumeration", "option_enumeration"),
    ]
    rows = []
    action_logs = []
    generator_selections, generator_log = build_generator_policy(
        candidates, budget_points=budget_points, beam_width=24, policy=f"constrained_slate_generator_b{budget_points}"
    )
    eval_tables = [(f"constrained_slate_generator_b{budget_points}", generator_selections)]
    action_logs.append(generator_log)
    for policy, optimizer in configs:
        sel = build_optimizer_selections(
            candidates,
            optimizer=optimizer,
            budget_points=budget_points,
            score_col="generator_value_score",
            threshold=0.0,
            policy=f"{policy}_b{budget_points}",
        )
        eval_tables.append((f"{policy}_b{budget_points}", sel))
    for policy, sel in eval_tables:
        result = evaluate_policy(sel, winners, payouts, horse_metadata=meta)
        row: dict[str, Any] = {"policy": policy, "budget_points": budget_points, "jaccard_difference_vs_base_heads": _jaccard_vs_base(sel, candidates)}
        row.update(result.overall_metrics.iloc[0].to_dict())
        row.update(result.robust_metrics.iloc[0].to_dict())
        row.update(result.dominance_metrics.iloc[0].to_dict())
        row.update(result.dynamic_metrics.iloc[0].to_dict())
        rows.append(row)
    source_dist = _action_source_distribution(generator_log)
    rank_dist = _rank_distribution(generator_selections, meta)
    return pd.DataFrame(rows), pd.concat(action_logs, ignore_index=True), source_dist, rank_dist


def write_report(results: pd.DataFrame, action_dist: pd.DataFrame, rank_dist: pd.DataFrame, path: Path) -> None:
    cols = [
        "policy",
        "hit_days",
        "avg_points",
        "ROI",
        "profit",
        "worst_year_profit",
        "ROI_with_payout_cap_2M",
        "rank_dominance_ratio",
        "non_contiguous_pick_rate",
        "scenario_crossing_rate",
        "expert_entropy",
        "jaccard_difference_vs_base_heads",
    ]
    lines = [
        "# Constrained Slate Generator Prototype",
        "",
        "This is a structured generator prototype, not a natural-language LLM. It reads day context, keeps state, and generates additions under a point budget with beam search.",
        "",
        "## Comparison",
        "",
        results[[c for c in cols if c in results.columns]].to_markdown(index=False),
        "",
        "## Generated Action Source Distribution",
        "",
        action_dist.to_markdown(index=False),
        "",
        "## Generated Rank Distribution",
        "",
        rank_dist.to_markdown(index=False),
        "",
        "## Interpretation",
        "",
        "- A higher `jaccard_difference_vs_base_heads` means the generator is not just copying base heads.",
        "- `non_contiguous_pick_rate`, `scenario_crossing_rate`, and entropy show whether generation creates structurally different slates.",
        "- Poor ROI is not a failure by itself; the point is whether this generation mechanism has useful structural behavior under the current data.",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(
    *,
    prediction_path: Path = ROOT / "outputs/oof_candidate_predictions.parquet",
    scenario_path: Path = ROOT / "outputs/scenario_score_by_horse.parquet",
    expert_path: Path = ROOT / "outputs/moe_expert_candidates.parquet",
    output_dir: Path = ROOT / "outputs",
    report_path: Path = ROOT / "reports/slate_generator_report.md",
    budget_points: int = 700,
) -> None:
    oof = load_oof_predictions(prediction_path)
    if "improved_without_tuning_fixed" in oof.columns:
        oof = oof[oof["improved_without_tuning_fixed"].astype(bool)].copy()
    scenario = pd.read_parquet(scenario_path) if scenario_path.exists() else pd.DataFrame()
    expert = pd.read_parquet(expert_path) if expert_path.exists() else pd.DataFrame()
    candidates = _prepare_generator_candidates(oof, scenario_scores=scenario, expert_candidates=expert)
    truth = load_truth()
    results, action_log, action_dist, rank_dist = compare_generator(candidates, truth, budget_points=budget_points)
    output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_dir / "slate_generator_results.csv", index=False, encoding="utf-8-sig")
    action_log.to_csv(output_dir / "slate_generator_action_log.csv", index=False, encoding="utf-8-sig")
    action_dist.to_csv(output_dir / "slate_generator_action_source_distribution.csv", index=False, encoding="utf-8-sig")
    rank_dist.to_csv(output_dir / "slate_generator_rank_distribution.csv", index=False, encoding="utf-8-sig")
    write_report(results, action_dist, rank_dist, report_path)


if __name__ == "__main__":
    run()
