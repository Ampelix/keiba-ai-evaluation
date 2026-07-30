from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.win5.evaluation import evaluate_policy
from src.win5.kaggle_pipeline import load_truth
from src.win5.models.scenario_grid import _bool, _closer_role, _front_role, _num, _rank_score, _shape_match, _str, _sustain_role, add_field_interactions
from src.win5.optimizer import add_blend_scores
from src.win5.slate_optimizer import build_optimizer_selections, load_oof_predictions


ROOT = Path(__file__).resolve().parents[3]
EXPERTS = [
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
class MixtureOfExpertsResult:
    expert_weights: pd.DataFrame
    learned_expert_weights: pd.DataFrame
    expert_candidates: pd.DataFrame


def _race_context(df: pd.DataFrame) -> pd.DataFrame:
    base = add_field_interactions(df)
    race = base.drop_duplicates("race_id").copy()
    race["date"] = pd.to_datetime(race["date"]).dt.date.astype(str)
    race["race_id"] = race["race_id"].astype(str)
    race["race_year"] = pd.to_numeric(race.get("race_year", race["date"].str[:4]), errors="coerce").fillna(
        race["date"].str[:4].astype(int)
    ).astype(int)
    return race


def rule_gate_weights(df: pd.DataFrame) -> pd.DataFrame:
    race = _race_context(df)
    chaos = _num(race, "race_level_chaos_score", _num(race, "race_chaos_score", 0.0))
    need = _num(race, "race_need4plus_risk_score", _num(race, "need4plus_risk_score", 0.0))
    top5 = _num(race, "top5_strong_count", 0.0)
    top10 = _num(race, "top10_strong_count", 0.0)
    outside10 = _num(race, "outside10_danger_count", 0.0)
    field_size = _num(race, "field_size", _num(race, "field_candidate_count", 0.0))
    front_pressure = _num(race, "front_pressure", 0.0)
    closer_pressure = _num(race, "closer_pressure", 0.0)
    flow_pressure = _num(race, "flow_pressure_index", front_pressure)
    pace_collapse = _num(race, "pace_collapse_risk", 0.0)
    rescue_count = _num(race, "rescue_6to10_count", 0.0)
    top_thin = (5.0 - top5.clip(upper=5)) / 5.0
    wide_field = field_size.ge(14).astype(float)
    surface = _str(race, "surface")
    distance = _str(race, "distance_group")

    weights = pd.DataFrame(
        {
            "date": race["date"],
            "race_id": race["race_id"],
            "race_year": race["race_year"],
            "base_power_expert": 1.15 + top5.clip(upper=5) * 0.07 - chaos * 0.15 - need * 0.10,
            "slow_front_expert": 0.70 + (1.0 - front_pressure).clip(lower=0.0) * 0.75 + _num(race, "flow_control_index", 0.0) * 0.35,
            "high_pace_closer_expert": 0.65 + front_pressure * 0.55 + flow_pressure * 0.35 + pace_collapse * 0.40 + chaos * 0.15,
            "sustain_expert": 0.70
            + _num(race, "flow_track_lap_score", 0.0) * 0.35
            + wide_field * 0.20
            + distance.str.contains("middle|long|stamina|中|長", case=False, regex=True).astype(float) * 0.15,
            "burst_expert": 0.65
            + closer_pressure * 0.25
            + _num(race, "flow_close_into_pace_score", 0.0) * 0.35
            + surface.str.contains("turf|芝", case=False, regex=True).astype(float) * 0.10,
            "rescue_6to10_expert": 0.60 + rescue_count * 0.16 + chaos * 0.20 + top_thin * 0.25,
            "chaos_expert": 0.45 + chaos * 0.65 + need * 0.45 + outside10 * 0.08 + top_thin * 0.35 + (top10 - top5).clip(lower=0) * 0.04,
            "skip_expert": 0.10 + outside10 * 0.10 + chaos * 0.35 + need * 0.25 + field_size.ge(16).astype(float) * 0.20,
        }
    )
    long = weights.melt(["date", "race_id", "race_year"], var_name="expert", value_name="expert_weight")
    long["expert_weight"] = pd.to_numeric(long["expert_weight"], errors="coerce").fillna(0.0).clip(lower=0.0)
    total = long.groupby("race_id")["expert_weight"].transform("sum").replace(0, np.nan)
    long["expert_weight_normalized"] = (long["expert_weight"] / total).fillna(1.0 / len(EXPERTS))
    return long


def _expert_score_frame(df: pd.DataFrame, weights: pd.DataFrame, *, rank_mode: str = "base_only") -> pd.DataFrame:
    work = add_field_interactions(df)
    work["date"] = pd.to_datetime(work["date"]).dt.date.astype(str)
    work["race_id"] = work["race_id"].astype(str)
    work["horse_id"] = work["horse_id"].astype(str)
    hp = _num(work, "horse_power_rank", 99.0)
    rank = _rank_score(work)
    rank_light = rank * (0.22 if rank_mode == "all_experts" else 0.0)
    strong = _bool(work, "strong_win_path").astype(float)
    flow = _bool(work, "flow_path_signal").astype(float)
    shape = _num(work, "race_shape_fit_score", 0.0).clip(upper=5) / 5.0
    source_count = _num(work, "candidate_source_count", 0.0)
    front = _front_role(work).astype(float)
    closer = _closer_role(work).astype(float)
    sustain = _sustain_role(work).astype(float)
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
        + _shape_match(work, "sustain|track|middle|stamina").astype(float)
    )
    burst_fit = _num(work, "burst_speed_score", 0.0) + _num(work, "closer_burst_power_score", 0.0) + _shape_match(
        work, "burst|瞬発"
    ).astype(float)
    chaos_risk = (
        _num(work, "race_level_chaos_score", _num(work, "race_chaos_score", 0.0))
        + _num(work, "race_need4plus_risk_score", _num(work, "need4plus_risk_score", 0.0))
        + _num(work, "outside10_danger_count", 0.0) * 0.10
    )
    mid_pop = _num(work, "popularity", 99.0).between(4, 12, inclusive="both").astype(float)
    base_miss = (~_bool(work, "in_base_heads")).astype(float)

    scores = {
        "base_power_expert": rank * 1.05 + strong * 0.12 + flow * 0.08 + source_count * 0.08,
        "slow_front_expert": front * 0.85 + front_fit * 0.35 + flow * 0.20 + (1.0 - _num(work, "front_pressure", 0.0)).clip(lower=0) * 0.45 + rank_light,
        "high_pace_closer_expert": closer * 0.85 + closer_fit * 0.35 + _num(work, "front_pressure", 0.0) * 0.50 + chaos_risk * 0.12 + rank_light,
        "sustain_expert": sustain * 0.75 + sustain_fit * 0.35 + _num(work, "surface_distance_fit_score", 0.0) * 0.25 + rank_light,
        "burst_expert": closer * 0.45 + burst_fit * 0.45 + _num(work, "flow_close_into_pace_score", 0.0) * 0.25 + rank_light,
        "rescue_6to10_expert": hp.between(6, 10, inclusive="both").astype(float) * 0.85
        + base_miss * 0.40
        + (_bool(work, "rescue_6to10") | _bool(work, "source_rescue_6to10_candidates")).astype(float) * 0.55
        + (strong + flow + shape) * 0.18
        + (rank * 0.20 if rank_mode == "all_experts" else 0.0),
        "chaos_expert": chaos_risk * 0.55 + mid_pop * 0.28 + base_miss * 0.25 + (1.0 - rank) * 0.18 + source_count * 0.08,
        "skip_expert": _num(work, "outside10_danger_count", 0.0) * 0.20
        + chaos_risk * 0.25
        + _num(work, "field_size", 0.0).ge(16).astype(float) * 0.25,
    }
    weight_lookup = weights.pivot(index="race_id", columns="expert", values="expert_weight_normalized")
    frames = []
    for expert, score in scores.items():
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
                "horse_win_label",
            ]
        ].copy()
        part["expert"] = expert
        part["expert_weight"] = part["race_id"].map(weight_lookup[expert]).fillna(1.0 / len(EXPERTS))
        part["expert_score_raw"] = pd.to_numeric(score, errors="coerce").fillna(0.0)
        part["expert_score"] = part["expert_score_raw"] * (1.0 + part["expert_weight"])
        frames.append(part)
    out = pd.concat(frames, ignore_index=True)
    out["expert_rank"] = out.groupby(["race_id", "expert"])["expert_score"].rank(ascending=False, method="first")
    out["expert_top_candidates"] = out["expert_rank"].le(
        np.where(out["expert"].eq("base_power_expert"), out["base_heads"].clip(lower=1), 2)
    )
    # skip_expert is a race/day-narrowing signal, not a horse candidate generator.
    out.loc[out["expert"].eq("skip_expert"), "expert_top_candidates"] = False
    return out


def learned_gate_weights(rule_weights: pd.DataFrame, expert_candidates: pd.DataFrame) -> pd.DataFrame:
    cand = expert_candidates[expert_candidates["expert_top_candidates"]].copy()
    cand["race_year"] = pd.to_numeric(cand["date"].astype(str).str[:4], errors="coerce").astype(int)
    cand["horse_win_label"] = pd.to_numeric(cand.get("horse_win_label", 0), errors="coerce").fillna(0.0)
    yearly = (
        cand.groupby(["race_year", "expert"], as_index=False)
        .agg(expert_win_rate=("horse_win_label", "mean"), n_candidates=("horse_id", "count"))
    )
    years = sorted(rule_weights["race_year"].dropna().astype(int).unique())
    rows = []
    global_rate = cand.groupby("expert")["horse_win_label"].mean().reindex(EXPERTS).fillna(cand["horse_win_label"].mean() or 0.0)
    for year in years:
        hist = yearly[yearly["race_year"].lt(year)]
        if hist.empty:
            rates = global_rate
        else:
            rates = hist.groupby("expert").apply(lambda g: np.average(g["expert_win_rate"], weights=g["n_candidates"])).reindex(EXPERTS)
            rates = rates.fillna(global_rate)
        centered = rates / max(float(rates.mean()), 1e-9)
        for expert in EXPERTS:
            rows.append({"race_year": year, "expert": expert, "learned_gate_multiplier": float(np.clip(centered[expert], 0.70, 1.35))})
    mult = pd.DataFrame(rows)
    out = rule_weights.merge(mult, on=["race_year", "expert"], how="left")
    out["learned_gate_multiplier"] = out["learned_gate_multiplier"].fillna(1.0)
    out["expert_weight"] = out["expert_weight"] * out["learned_gate_multiplier"]
    total = out.groupby("race_id")["expert_weight"].transform("sum").replace(0, np.nan)
    out["expert_weight_normalized"] = (out["expert_weight"] / total).fillna(1.0 / len(EXPERTS))
    return out


def build_mixture_of_experts(df: pd.DataFrame, *, gate: str = "rule", rank_mode: str = "base_only") -> MixtureOfExpertsResult:
    rule_weights = rule_gate_weights(df)
    rule_candidates = _expert_score_frame(df, rule_weights, rank_mode=rank_mode)
    if gate == "learned":
        weights = learned_gate_weights(rule_weights, rule_candidates)
        candidates = _expert_score_frame(df, weights, rank_mode=rank_mode)
    elif gate == "rule":
        weights = rule_weights
        candidates = rule_candidates
    else:
        raise ValueError(f"unknown gate: {gate}")
    return MixtureOfExpertsResult(rule_weights, weights, candidates[candidates["expert_top_candidates"]].copy())


def collapse_for_optimizer(source_df: pd.DataFrame, expert_candidates: pd.DataFrame, *, include_base: bool = True) -> pd.DataFrame:
    top = expert_candidates.copy()
    collapsed = (
        top.groupby(["date", "race_id", "horse_id"], as_index=False)
        .agg(
            moe_value_score=("expert_score", "max"),
            expert_count=("expert", "nunique"),
            candidate_source_flags=("expert", lambda s: "|".join(sorted(set(f"expert_{x}" for x in s)))),
            candidate_type=("expert", lambda s: "|".join(sorted(set(map(str, s))))),
            expert=("expert", lambda s: "|".join(sorted(set(map(str, s))))),
        )
    )
    meta_cols = ["date", "race_id", "horse_id", "horse_power_rank", "rank_band", "in_base_heads", "base_heads", "improved_without_tuning_fixed"]
    out = source_df[[c for c in meta_cols if c in source_df.columns]].drop_duplicates(["date", "race_id", "horse_id"]).merge(
        collapsed, on=["date", "race_id", "horse_id"], how="inner"
    )
    if include_base:
        base = source_df[source_df["in_base_heads"].astype(bool)].copy()
        base = base[[c for c in meta_cols if c in base.columns]].drop_duplicates(["date", "race_id", "horse_id"])
        base["moe_value_score"] = _rank_score(base) + 0.15
        base["expert_count"] = 1
        base["candidate_source_flags"] = "expert_base_power_expert"
        base["candidate_type"] = "base_power_expert"
        base["expert"] = "base_power_expert"
        out = pd.concat([out, base], ignore_index=True).drop_duplicates(["date", "race_id", "horse_id"], keep="first")
    return out


def union_policy(df: pd.DataFrame, policy: str) -> pd.DataFrame:
    out = df.copy()
    out["policy"] = policy
    out["day_id"] = out["date"].astype(str)
    out["candidate_source"] = out["candidate_source_flags"]
    out["scenario"] = out["candidate_type"]
    return out[["policy", "day_id", "race_id", "horse_id", "candidate_source", "scenario", "expert"]]


def _enrich_expert(selections: pd.DataFrame, opt_df: pd.DataFrame) -> pd.DataFrame:
    meta = opt_df[["date", "race_id", "horse_id", "expert", "candidate_type", "candidate_source_flags"]].drop_duplicates(
        ["date", "race_id", "horse_id"]
    )
    out = selections.merge(
        meta,
        left_on=["day_id", "race_id", "horse_id"],
        right_on=["date", "race_id", "horse_id"],
        how="left",
        suffixes=("", "_moe"),
    )
    out["expert"] = out["expert_moe"].fillna(out.get("expert", ""))
    out["scenario"] = out["candidate_type"].fillna(out.get("scenario", ""))
    out["candidate_source"] = out["candidate_source_flags"].fillna(out.get("candidate_source", ""))
    return out[["policy", "day_id", "race_id", "horse_id", "candidate_source", "scenario", "expert"]]


def evaluate_moe_policies(
    source_df: pd.DataFrame,
    *,
    truth: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    winners, payouts, meta = truth
    configs: list[dict[str, Any]] = [
        {"name": "base_power_expert_only", "gate": "rule", "rank_mode": "base_only", "base_only": True, "budget": None},
        {"name": "rule_moe", "gate": "rule", "rank_mode": "base_only", "base_only": False, "budget": None},
        {"name": "learned_moe", "gate": "learned", "rank_mode": "base_only", "base_only": False, "budget": None},
        {"name": "learned_moe_budget500", "gate": "learned", "rank_mode": "base_only", "base_only": False, "budget": 500},
        {"name": "learned_moe_budget700", "gate": "learned", "rank_mode": "base_only", "base_only": False, "budget": 700},
        {"name": "learned_moe_budget1000", "gate": "learned", "rank_mode": "base_only", "base_only": False, "budget": 1000},
        {"name": "rule_moe_rank_all_experts_budget700", "gate": "rule", "rank_mode": "all_experts", "base_only": False, "budget": 700},
        {"name": "rule_moe_rank_base_only_budget700", "gate": "rule", "rank_mode": "base_only", "base_only": False, "budget": 700},
    ]
    rows = []
    coverage_rows = []
    all_selections = []
    for cfg in configs:
        if cfg["base_only"]:
            base = source_df[source_df["in_base_heads"].astype(bool)].copy()
            base["expert"] = "base_power_expert"
            base["candidate_type"] = "base_power_expert"
            base["candidate_source_flags"] = "expert_base_power_expert"
            selections = union_policy(base, f"moe_{cfg['name']}")
            opt_df = base
        else:
            moe = build_mixture_of_experts(source_df, gate=cfg["gate"], rank_mode=cfg["rank_mode"])
            opt_df = collapse_for_optimizer(source_df, moe.expert_candidates, include_base=True)
            if cfg["budget"] is None:
                selections = union_policy(opt_df, f"moe_{cfg['name']}")
            else:
                raw = build_optimizer_selections(
                    opt_df,
                    optimizer="greedy_marginal",
                    budget_points=cfg["budget"],
                    score_col="moe_value_score",
                    threshold=0.0,
                    policy=f"moe_{cfg['name']}",
                )
                selections = _enrich_expert(raw, opt_df)
        result = evaluate_policy(selections, winners, payouts, horse_metadata=meta)
        row: dict[str, Any] = {
            "policy": f"moe_{cfg['name']}",
            "gate": cfg["gate"],
            "rank_mode": cfg["rank_mode"],
            "budget_points": cfg["budget"] or "none",
        }
        row.update(result.overall_metrics.iloc[0].to_dict())
        row.update(result.robust_metrics.iloc[0].to_dict())
        row.update(result.dominance_metrics.iloc[0].to_dict())
        row.update(result.dynamic_metrics.iloc[0].to_dict())
        rows.append(row)
        cov = (
            selections.assign(expert=selections["expert"].astype(str).str.split("|"))
            .explode("expert")
            .groupby("expert", as_index=False)
            .agg(selected_horses=("horse_id", "count"), selected_races=("race_id", "nunique"), selected_days=("day_id", "nunique"))
        )
        cov.insert(0, "policy", f"moe_{cfg['name']}")
        coverage_rows.append(cov)
        all_selections.append(selections)
    return pd.DataFrame(rows), pd.concat(coverage_rows, ignore_index=True), pd.concat(all_selections, ignore_index=True)


def write_report(results: pd.DataFrame, coverage: pd.DataFrame, path: Path) -> None:
    cols = [
        "policy",
        "gate",
        "rank_mode",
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
        "expert_entropy",
    ]
    lines = [
        "# Mixture Of Experts Model Report",
        "",
        "`horse_power_rank` is strong only inside `base_power_expert` in the default MoE. Other experts score candidates from scenario/flow/shape/chaos/rescue signals.",
        "",
        "## Policy Comparison",
        "",
        results[[c for c in cols if c in results.columns]].to_markdown(index=False),
        "",
        "## Selected By Expert",
        "",
        coverage.head(100).to_markdown(index=False),
        "",
        "## Notes",
        "",
        "- `rule_moe_rank_all_experts_budget700` is the diagnostic where rank is leaked into all experts.",
        "- `rule_moe_rank_base_only_budget700` is the default structural constraint where rank is limited to base power.",
        "- Learned gate uses prior-year expert candidate win rates only; payout is not used as a feature.",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(
    *,
    prediction_path: Path = ROOT / "outputs/oof_candidate_predictions.parquet",
    output_dir: Path = ROOT / "outputs",
    report_path: Path = ROOT / "reports/moe_report.md",
) -> None:
    df = load_oof_predictions(prediction_path)
    df = add_blend_scores(df)
    if "improved_without_tuning_fixed" in df.columns:
        df = df[df["improved_without_tuning_fixed"].astype(bool)].copy()
    truth = load_truth()
    moe = build_mixture_of_experts(df, gate="learned", rank_mode="base_only")
    output_dir.mkdir(parents=True, exist_ok=True)
    moe.expert_weights.to_csv(output_dir / "moe_expert_weights.csv", index=False, encoding="utf-8-sig")
    moe.learned_expert_weights.to_csv(output_dir / "moe_learned_expert_weights.csv", index=False, encoding="utf-8-sig")
    moe.expert_candidates.to_parquet(output_dir / "moe_expert_candidates.parquet", index=False)
    results, coverage, selections = evaluate_moe_policies(df, truth=truth)
    results.to_csv(output_dir / "moe_results.csv", index=False, encoding="utf-8-sig")
    coverage.to_csv(output_dir / "moe_selected_by_expert.csv", index=False, encoding="utf-8-sig")
    selections.to_parquet(output_dir / "moe_policy_selections.parquet", index=False)
    write_report(results, coverage, report_path)


if __name__ == "__main__":
    run()
