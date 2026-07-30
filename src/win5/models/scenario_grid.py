from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.win5.evaluation import evaluate_policy
from src.win5.kaggle_pipeline import load_truth
from src.win5.optimizer import add_blend_scores
from src.win5.slate_optimizer import build_optimizer_selections, load_oof_predictions


ROOT = Path(__file__).resolve().parents[3]
SCENARIOS = [
    "base_power",
    "slow_front",
    "middle_sustain",
    "high_pace_closer",
    "burst",
    "stamina",
    "chaos",
    "rescue",
]


@dataclass(frozen=True)
class ScenarioGridResult:
    scenario_candidates: pd.DataFrame
    scenario_score_by_horse: pd.DataFrame
    scenario_weight_by_race: pd.DataFrame


def _num(df: pd.DataFrame, col: str, default: float = 0.0) -> pd.Series:
    if col not in df.columns:
        return pd.Series(default, index=df.index, dtype=float)
    return pd.to_numeric(df[col], errors="coerce").fillna(default)


def _str(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series("", index=df.index, dtype=str)
    return df[col].fillna("").astype(str)


def _bool(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(False, index=df.index)
    s = df[col]
    if s.dtype == bool:
        return s.fillna(False)
    return s.astype(str).str.lower().isin(["true", "1", "yes"])


def _rank_score(df: pd.DataFrame) -> pd.Series:
    rank = _num(df, "horse_power_rank", 99.0)
    return ((20.0 - rank.clip(upper=20)).clip(lower=0.0) / 20.0).fillna(0.0)


def _front_role(df: pd.DataFrame) -> pd.Series:
    role = _str(df, "primary_running_role")
    return role.str.contains("front|cruise|逃げ|先行", case=False, regex=True)


def _closer_role(df: pd.DataFrame) -> pd.Series:
    role = _str(df, "primary_running_role")
    return role.str.contains("closer|burst|差|追", case=False, regex=True)


def _sustain_role(df: pd.DataFrame) -> pd.Series:
    role = _str(df, "primary_running_role")
    flow_type = _str(df, "flow_win_path_type")
    return role.str.contains("sustain|stamina|cruise", case=False, regex=True) | flow_type.str.contains(
        "sustain|track|stamina", case=False, regex=True
    )


def add_field_interactions(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["_front_role"] = _front_role(out)
    out["_closer_role"] = _closer_role(out)
    out["_sustain_role"] = _sustain_role(out)
    rank = _num(out, "horse_power_rank", 99.0)
    out["_top5"] = rank.le(5)
    race = (
        out.groupby("race_id", as_index=False)
        .agg(
            front_count=("_front_role", "sum"),
            closer_count=("_closer_role", "sum"),
            sustain_count=("_sustain_role", "sum"),
            field_candidate_count=("horse_id", "count"),
            top5_candidate_count=("_top5", "sum"),
            top5_front_count=("_front_role", lambda s: int(s[out.loc[s.index, "_top5"]].sum())),
            popularity_std=("popularity", lambda s: float(pd.to_numeric(s, errors="coerce").std(skipna=True) or 0.0)),
        )
    )
    race["front_pressure"] = race["front_count"] / race["field_candidate_count"].replace(0, np.nan)
    race["closer_pressure"] = race["closer_count"] / race["field_candidate_count"].replace(0, np.nan)
    race["top5_front_share"] = race["top5_front_count"] / race["top5_candidate_count"].replace(0, np.nan)
    out = out.drop(columns=["_front_role", "_closer_role", "_sustain_role", "_top5"]).merge(race, on="race_id", how="left")
    return out


def scenario_weight_by_race(df: pd.DataFrame) -> pd.DataFrame:
    race = df.drop_duplicates("race_id").copy()
    front_pressure = _num(race, "front_pressure", 0.0)
    closer_pressure = _num(race, "closer_pressure", 0.0)
    chaos = _num(race, "race_level_chaos_score", _num(race, "race_chaos_score", 0.0))
    need = _num(race, "race_need4plus_risk_score", _num(race, "need4plus_risk_score", 0.0))
    top5_strong = _num(race, "top5_strong_count", 0.0)
    top10_strong = _num(race, "top10_strong_count", 0.0)
    outside10 = _num(race, "outside10_danger_count", 0.0)
    field_size = _num(race, "field_size", _num(race, "field_candidate_count", 0.0))

    weights = pd.DataFrame(
        {
            "date": race["date"].astype(str),
            "race_id": race["race_id"].astype(str),
            "base_power": 1.00 + 0.08 * top5_strong.clip(upper=5),
            "slow_front": 0.85 + (1.0 - front_pressure).clip(lower=0.0) * 0.65 + _num(race, "flow_control_index", 0.0) * 0.25,
            "middle_sustain": 0.85 + _num(race, "flow_track_lap_score", 0.0) * 0.25 + field_size.ge(14).astype(float) * 0.15,
            "high_pace_closer": 0.80 + front_pressure * 0.65 + _num(race, "pace_collapse_risk", 0.0) * 0.35,
            "burst": 0.75 + closer_pressure * 0.25 + _num(race, "flow_close_into_pace_score", 0.0) * 0.25,
            "stamina": 0.75 + field_size.ge(14).astype(float) * 0.25 + _num(race, "surface_distance_fit_score", 0.0) * 0.15,
            "chaos": 0.60 + chaos * 0.55 + need * 0.35 + outside10 * 0.08 + (top10_strong - top5_strong).clip(lower=0) * 0.04,
            "rescue": 0.70 + _num(race, "rescue_6to10_count", 0.0) * 0.12 + chaos * 0.20,
        }
    )
    return weights.melt(["date", "race_id"], var_name="scenario", value_name="scenario_weight")


def _shape_match(df: pd.DataFrame, *patterns: str) -> pd.Series:
    text = (_str(df, "race_shape_fit") + "|" + _str(df, "best_shape_fit_type") + "|" + _str(df, "flow_win_path_type")).str.lower()
    mask = pd.Series(False, index=df.index)
    for pattern in patterns:
        mask = mask | text.str.contains(pattern, case=False, regex=True)
    return mask


def scenario_score_frame(df: pd.DataFrame, weights: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    work["date"] = pd.to_datetime(work["date"]).dt.date.astype(str)
    work["race_id"] = work["race_id"].astype(str)
    work["horse_id"] = work["horse_id"].astype(str)
    hp = _num(work, "horse_power_rank", 99.0)
    rank_light = _rank_score(work) * 0.25
    strong = _bool(work, "strong_win_path").astype(float)
    flow = _bool(work, "flow_path_signal").astype(float)
    shape = _num(work, "race_shape_fit_score", 0.0)
    source_count = _num(work, "candidate_source_count", 0.0)
    front_role = _front_role(work).astype(float)
    closer_role = _closer_role(work).astype(float)
    sustain_role = _sustain_role(work).astype(float)
    front_fit = (
        _num(work, "race_shape_front_control_score", 0.0)
        + _num(work, "horse_role_front_fit_score", 0.0)
        + _num(work, "flow_front_hold_score", 0.0)
        + _shape_match(work, "front|control|slow").astype(float)
    )
    closer_fit = (
        _num(work, "race_shape_closer_setup_score", 0.0)
        + _num(work, "horse_role_closer_fit_score", 0.0)
        + _num(work, "flow_close_into_pace_score", 0.0)
        + _num(work, "pace_collapse_risk", 0.0)
        + _shape_match(work, "closer|collapse|high").astype(float)
    )
    sustain_fit = (
        _num(work, "flow_track_lap_score", 0.0)
        + _num(work, "flow_finish_enough_score", 0.0)
        + _num(work, "front_sustain_power_score", 0.0)
        + _shape_match(work, "sustain|track|middle").astype(float)
    )
    burst_fit = (
        _num(work, "burst_speed_score", 0.0)
        + _num(work, "closer_burst_power_score", 0.0)
        + _shape_match(work, "burst|瞬発").astype(float)
    )
    stamina_fit = _num(work, "stamina_score", 0.0) + _num(work, "surface_distance_fit_score", 0.0) + _shape_match(
        work, "stamina|long"
    ).astype(float)
    chaos_risk = (
        _num(work, "race_level_chaos_score", _num(work, "race_chaos_score", 0.0))
        + _num(work, "race_need4plus_risk_score", _num(work, "need4plus_risk_score", 0.0))
        + _num(work, "outside10_danger_count", 0.0) * 0.10
    )
    mid_pop = _num(work, "popularity", 99.0).between(4, 12, inclusive="both").astype(float)

    frames = []
    scenario_scores = {
        "base_power": _rank_score(work) + 0.12 * source_count + 0.10 * strong + 0.08 * flow,
        "slow_front": front_role * 0.85 + front_fit * 0.35 + flow * 0.25 + (1.0 - _num(work, "front_pressure", 0.0)).clip(lower=0.0) * 0.45 + rank_light,
        "middle_sustain": sustain_role * 0.70 + sustain_fit * 0.35 + shape * 0.08 + _num(work, "surface_distance_fit_score", 0.0) * 0.20 + rank_light,
        "high_pace_closer": closer_role * 0.85 + closer_fit * 0.35 + _num(work, "front_pressure", 0.0) * 0.55 + chaos_risk * 0.12 + rank_light,
        "burst": closer_role * 0.55 + burst_fit * 0.45 + _num(work, "flow_close_into_pace_score", 0.0) * 0.25 + rank_light,
        "stamina": sustain_role * 0.45 + stamina_fit * 0.45 + _num(work, "field_size", 0.0).ge(14).astype(float) * 0.20 + rank_light,
        "chaos": chaos_risk * 0.55 + mid_pop * 0.25 + _num(work, "top10_strong_count", 0.0) * 0.05 + (1.0 - _rank_score(work)) * 0.20,
        "rescue": hp.between(6, 10, inclusive="both").astype(float) * 0.80
        + (~_bool(work, "in_base_heads")).astype(float) * 0.35
        + (_bool(work, "rescue_6to10") | _bool(work, "source_rescue_6to10_candidates")).astype(float) * 0.55
        + (strong + flow + shape.clip(upper=5) / 5.0) * 0.18,
    }
    weight_lookup = weights.pivot(index="race_id", columns="scenario", values="scenario_weight")
    for scenario, score in scenario_scores.items():
        part = work[
            [
                "date",
                "race_id",
                "horse_id",
                "horse_power_rank",
                "rank_band",
                "in_base_heads",
                "base_heads",
                "candidate_source_flags",
                "candidate_type",
            ]
        ].copy()
        part["scenario"] = scenario
        part["scenario_weight"] = part["race_id"].map(weight_lookup[scenario]).fillna(1.0)
        part["scenario_score"] = pd.to_numeric(score, errors="coerce").fillna(0.0) * part["scenario_weight"]
        frames.append(part)
    out = pd.concat(frames, ignore_index=True)
    out["scenario_rank"] = out.groupby(["race_id", "scenario"])["scenario_score"].rank(ascending=False, method="first")
    out["scenario_top_candidates"] = out["scenario_rank"].le(
        np.where(out["scenario"].eq("base_power"), out["base_heads"].clip(lower=1), 2)
    )
    return out


def build_scenario_grid(df: pd.DataFrame) -> ScenarioGridResult:
    base = add_field_interactions(df)
    weights = scenario_weight_by_race(base)
    scores = scenario_score_frame(base, weights)
    candidates = scores[scores["scenario_top_candidates"]].copy()
    score_wide = (
        scores.pivot_table(
            index=["date", "race_id", "horse_id"],
            columns="scenario",
            values="scenario_score",
            aggfunc="max",
        )
        .reset_index()
        .rename_axis(None, axis=1)
    )
    score_cols = [c for c in SCENARIOS if c in score_wide.columns]
    score_wide["scenario_score_by_horse"] = score_wide[score_cols].max(axis=1)
    top_scenarios = (
        candidates.groupby(["date", "race_id", "horse_id"], as_index=False)
        .agg(
            scenario_count=("scenario", "nunique"),
            top_scenarios=("scenario", lambda s: "|".join(sorted(set(map(str, s))))),
        )
    )
    by_horse = score_wide.merge(top_scenarios, on=["date", "race_id", "horse_id"], how="left")
    by_horse["scenario_count"] = by_horse["scenario_count"].fillna(0).astype(int)
    by_horse["top_scenarios"] = by_horse["top_scenarios"].fillna("")
    return ScenarioGridResult(candidates, by_horse, weights)


def collapse_for_optimizer(source_df: pd.DataFrame, scenario_candidates: pd.DataFrame, *, include_base: bool) -> pd.DataFrame:
    top = scenario_candidates.copy()
    top["scenario"] = top["scenario"].astype(str)
    collapsed = (
        top.groupby(["date", "race_id", "horse_id"], as_index=False)
        .agg(
            scenario_value_score=("scenario_score", "max"),
            scenario_count=("scenario", "nunique"),
            candidate_source_flags=("scenario", lambda s: "|".join(sorted(set(f"scenario_{x}" for x in s)))),
            candidate_type=("scenario", lambda s: "|".join(sorted(set(map(str, s))))),
        )
    )
    meta_cols = [
        "date",
        "race_id",
        "horse_id",
        "horse_power_rank",
        "rank_band",
        "in_base_heads",
        "base_heads",
        "improved_without_tuning_fixed",
    ]
    out = source_df[[c for c in meta_cols if c in source_df.columns]].drop_duplicates(["date", "race_id", "horse_id"]).merge(
        collapsed, on=["date", "race_id", "horse_id"], how="inner"
    )
    if include_base:
        base = source_df[source_df["in_base_heads"].astype(bool)].copy()
        base = base[[c for c in meta_cols if c in base.columns]].drop_duplicates(["date", "race_id", "horse_id"])
        base["scenario_value_score"] = _rank_score(base) + 0.10
        base["scenario_count"] = 1
        base["candidate_source_flags"] = "scenario_base_power"
        base["candidate_type"] = "base_power"
        out = pd.concat([out, base], ignore_index=True).drop_duplicates(["date", "race_id", "horse_id"], keep="first")
    else:
        out["in_base_heads"] = False
    return out


def _points(selection: pd.DataFrame) -> int:
    counts = selection.groupby("race_id")["horse_id"].nunique()
    return int(np.prod(counts.tolist())) if len(counts) else 0


def union_policy(df: pd.DataFrame, policy: str) -> pd.DataFrame:
    out = df.copy()
    out["policy"] = policy
    out["day_id"] = out["date"].astype(str)
    out["candidate_source"] = out["candidate_source_flags"]
    out["scenario"] = out["candidate_type"]
    out["expert"] = "scenario_grid"
    return out[["policy", "day_id", "race_id", "horse_id", "candidate_source", "scenario", "expert"]]


def evaluate_scenario_policies(
    source_df: pd.DataFrame,
    scenario_candidates: pd.DataFrame,
    *,
    truth: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    winners, payouts, meta = truth
    configs: list[tuple[str, bool, int | None]] = [
        ("scenario_only", False, None),
        ("base_plus_scenario", True, None),
        ("base_plus_scenario_budget500", True, 500),
        ("base_plus_scenario_budget700", True, 700),
        ("base_plus_scenario_budget1000", True, 1000),
    ]
    rows = []
    coverage_rows = []
    for name, include_base, budget in configs:
        opt_df = collapse_for_optimizer(source_df, scenario_candidates, include_base=include_base)
        if budget is None:
            selections = union_policy(opt_df, f"scenario_grid_{name}")
        else:
            selections = build_optimizer_selections(
                opt_df,
                optimizer="greedy_marginal",
                budget_points=budget,
                score_col="scenario_value_score",
                threshold=0.0,
                policy=f"scenario_grid_{name}",
            )
        result = evaluate_policy(selections, winners, payouts, horse_metadata=meta)
        row: dict[str, Any] = {"policy": f"scenario_grid_{name}", "budget_points": budget or "none"}
        row.update(result.overall_metrics.iloc[0].to_dict())
        row.update(result.robust_metrics.iloc[0].to_dict())
        row.update(result.dominance_metrics.iloc[0].to_dict())
        row.update(result.dynamic_metrics.iloc[0].to_dict())
        rows.append(row)
        cov = (
            selections.assign(scenario=selections["scenario"].astype(str).str.split("|"))
            .explode("scenario")
            .groupby("scenario", as_index=False)
            .agg(selected_horses=("horse_id", "count"), selected_races=("race_id", "nunique"), selected_days=("day_id", "nunique"))
        )
        cov.insert(0, "policy", f"scenario_grid_{name}")
        coverage_rows.append(cov)
    return pd.DataFrame(rows), pd.concat(coverage_rows, ignore_index=True)


def scenario_candidate_recall(scenario_candidates: pd.DataFrame, truth: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]) -> pd.DataFrame:
    winners, _payouts, meta = truth
    winners = winners.copy()
    winners["race_id"] = winners["race_id"].astype(str)
    winners["winner_horse_id"] = winners["winner_horse_id"].astype(str)
    race_ids = set(scenario_candidates["race_id"].astype(str))
    winners = winners[winners["race_id"].isin(race_ids)].copy()
    rows = []
    selected_keys = set(zip(scenario_candidates["race_id"].astype(str), scenario_candidates["horse_id"].astype(str)))
    winner_meta = winners.merge(
        meta[["race_id", "horse_id", "horse_power_rank"]].drop_duplicates(["race_id", "horse_id"]),
        left_on=["race_id", "winner_horse_id"],
        right_on=["race_id", "horse_id"],
        how="left",
    )
    rows.append(
        {
            "scenario": "all_scenarios",
            "candidate_races": int(scenario_candidates["race_id"].nunique()),
            "avg_candidates_per_race": float(scenario_candidates.groupby("race_id")["horse_id"].nunique().mean()),
            "winner_recall": float(
                winner_meta.apply(lambda r: (str(r["race_id"]), str(r["winner_horse_id"])) in selected_keys, axis=1).mean()
            ),
            "rank4_10_winner_recall": float(
                winner_meta[pd.to_numeric(winner_meta["horse_power_rank"], errors="coerce").between(4, 10, inclusive="both")].apply(
                    lambda r: (str(r["race_id"]), str(r["winner_horse_id"])) in selected_keys, axis=1
                ).mean()
            ),
        }
    )
    for scenario, g in scenario_candidates.groupby("scenario", sort=True):
        keys = set(zip(g["race_id"].astype(str), g["horse_id"].astype(str)))
        rows.append(
            {
                "scenario": scenario,
                "candidate_races": int(g["race_id"].nunique()),
                "avg_candidates_per_race": float(g.groupby("race_id")["horse_id"].nunique().mean()),
                "winner_recall": float(winner_meta.apply(lambda r: (str(r["race_id"]), str(r["winner_horse_id"])) in keys, axis=1).mean()),
                "rank4_10_winner_recall": float(
                    winner_meta[pd.to_numeric(winner_meta["horse_power_rank"], errors="coerce").between(4, 10, inclusive="both")].apply(
                        lambda r: (str(r["race_id"]), str(r["winner_horse_id"])) in keys, axis=1
                    ).mean()
                ),
            }
        )
    return pd.DataFrame(rows)


def write_report(results: pd.DataFrame, recall: pd.DataFrame, coverage: pd.DataFrame, path: Path) -> None:
    lines = [
        "# Scenario Grid Model Report",
        "",
        "The scenario grid keeps separate candidate sets for `base_power`, `slow_front`, `middle_sustain`, `high_pace_closer`, `burst`, `stamina`, `chaos`, and `rescue`.",
        "",
        "No single `final_score` or `final_rank` is produced. Scenario candidates are collapsed only as optimizer input, retaining scenario coverage metadata.",
        "",
        "## Policy Comparison",
        "",
        results[
            [
                "policy",
                "budget_points",
                "n_days",
                "hit_days",
                "avg_points",
                "ROI",
                "profit",
                "worst_year_profit",
                "ROI_with_payout_cap_2M",
                "rank_dominance_ratio",
                "non_contiguous_pick_rate",
                "scenario_crossing_rate",
            ]
        ].to_markdown(index=False),
        "",
        "## Candidate Recall",
        "",
        recall.to_markdown(index=False),
        "",
        "## Selected Scenario Coverage",
        "",
        coverage.head(80).to_markdown(index=False),
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(
    *,
    prediction_path: Path = ROOT / "outputs/oof_candidate_predictions.parquet",
    output_dir: Path = ROOT / "outputs",
    report_path: Path = ROOT / "reports/scenario_grid_report.md",
) -> None:
    df = load_oof_predictions(prediction_path)
    df = add_blend_scores(df)
    if "improved_without_tuning_fixed" in df.columns:
        df = df[df["improved_without_tuning_fixed"].astype(bool)].copy()
    truth = load_truth()
    grid = build_scenario_grid(df)
    output_dir.mkdir(parents=True, exist_ok=True)
    grid.scenario_candidates.to_parquet(output_dir / "scenario_candidates.parquet", index=False)
    grid.scenario_score_by_horse.to_parquet(output_dir / "scenario_score_by_horse.parquet", index=False)
    grid.scenario_weight_by_race.to_csv(output_dir / "scenario_weight_by_race.csv", index=False, encoding="utf-8-sig")
    recall = scenario_candidate_recall(grid.scenario_candidates, truth)
    results, coverage = evaluate_scenario_policies(df, grid.scenario_candidates, truth=truth)
    recall.to_csv(output_dir / "scenario_candidate_recall.csv", index=False, encoding="utf-8-sig")
    results.to_csv(output_dir / "scenario_grid_results.csv", index=False, encoding="utf-8-sig")
    coverage.to_csv(output_dir / "scenario_selected_coverage.csv", index=False, encoding="utf-8-sig")
    write_report(results, recall, coverage, report_path)


if __name__ == "__main__":
    run()
