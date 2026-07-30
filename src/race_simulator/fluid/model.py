from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd


PHASES = ("start", "first_turn", "backstretch", "last_turn", "final_straight")
SCENARIOS = ("inner_front", "outer_closing", "front_remaining", "pace_collapse", "upset")
PatternKind = Literal["top3_ordered", "top3_unordered", "top5_ordered", "top5_unordered"]


@dataclass(frozen=True)
class FluidSimulationConfig:
    n_sims: int = 50_000
    seed: int = 20260530
    scenario_weights: dict[str, float] | None = None
    infer_scenario_weights: bool = True
    noise_scale: float = 1.0
    max_patterns: int = 30
    diverse_patterns: int = 12
    diverse_top3_max_overlap: int = 1
    diverse_top5_max_overlap: int = 2
    diverse_min_probability: float = 0.0001
    compress_candidates: bool = True
    compression_core_size: int = 6
    compression_satellite_size: int = 2
    compression_rescue_size: int = 1


@dataclass(frozen=True)
class FluidSimulationResult:
    race_id: str
    n_sims: int
    horse_states: pd.DataFrame
    simulation_log: pd.DataFrame
    pattern_summary: pd.DataFrame
    raw_pattern_summary: pd.DataFrame
    diverse_pattern_summary: pd.DataFrame
    counterfactual_pattern_summary: pd.DataFrame
    scenario_summary: pd.DataFrame
    race_structure_features: pd.DataFrame
    scenario_weights: dict[str, float]
    horse_candidate_stats: pd.DataFrame
    compressed_candidates: pd.DataFrame


def _num(series: pd.Series | None, default: float = 0.0) -> pd.Series:
    if series is None:
        return pd.Series(dtype=float)
    return pd.to_numeric(series, errors="coerce").fillna(default)


def _norm(series: pd.Series, default: float = 0.5, higher_is_better: bool = True) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    valid = s.notna()
    if valid.sum() == 0:
        return pd.Series(default, index=s.index, dtype=float)
    mn = s[valid].min()
    mx = s[valid].max()
    if mx == mn:
        out = pd.Series(default, index=s.index, dtype=float)
    else:
        out = (s - mn) / (mx - mn)
    if not higher_is_better:
        out = 1.0 - out
    return out.clip(0.0, 1.0).fillna(default)


def _style_from_row(row: pd.Series) -> str:
    raw = str(row.get("running_style") or row.get("horse_style_type") or "").strip()
    mapping = {
        "front_runner": "front",
        "逃げ": "front",
        "先行": "front",
        "closer": "closer",
        "追込": "closer",
        "差し": "closer",
        "late_speed": "closer",
        "balanced": "stalker",
    }
    if raw in mapping:
        return mapping[raw]
    front_rate = float(pd.to_numeric(pd.Series([row.get("front_runner_rate")]), errors="coerce").fillna(0.0).iloc[0])
    closer_rate = float(pd.to_numeric(pd.Series([row.get("deep_closer_rate")]), errors="coerce").fillna(0.0).iloc[0])
    if front_rate >= 0.45:
        return "front"
    if closer_rate >= 0.35:
        return "closer"
    return "stalker"


def build_horse_states(race_df: pd.DataFrame) -> pd.DataFrame:
    """Convert DB/model rows into the pseudo-fluid horse_state frame.

    This function is intentionally pure and does not write model artifacts. It only
    normalizes input columns so the simulator can run against DB views or CSVs.
    """
    if race_df.empty:
        raise ValueError("race_df is empty")
    out = race_df.copy()
    if "target_race_id" in out.columns and "race_id" not in out.columns:
        out["race_id"] = out["target_race_id"].astype(str)
    if "race_id" not in out.columns:
        out["race_id"] = "unknown"
    out["horse_id"] = out.get("horse_id", pd.Series(range(len(out)), index=out.index)).astype(str)
    out["horse_name"] = out.get("horse_name", out["horse_id"]).astype(str)
    out["horse_number"] = _num(out.get("horse_no"), 0.0)
    missing_no = out["horse_number"].le(0)
    out.loc[missing_no, "horse_number"] = np.arange(1, int(missing_no.sum()) + 1)
    out["frame_number"] = _num(out.get("frame_no"), out["horse_number"]).replace(0, np.nan).fillna(out["horse_number"])
    out["popularity"] = _num(out.get("popularity"), np.nan)
    out["odds"] = _num(out.get("odds"), np.nan)

    strength_raw = (
        0.42 * _num(out.get("combined_score"), 50.0)
        + 0.28 * _num(out.get("strength_deviation"), 50.0)
        + 0.20 * _num(out.get("race_absolute_time_field_deviation"), 50.0)
        + 0.10 * _num(out.get("recent_field_adjusted_score"), 50.0)
    )
    out["strength_index"] = _norm(strength_raw, default=0.55)
    out["stamina_score"] = _norm(
        0.55 * _num(out.get("avg_past_field_level_score"), 50.0)
        + 0.25 * _num(out.get("avg_gap_to_winner_sec"), 1.0).mul(-10.0)
        + 0.20 * _num(out.get("past_time_race_count"), 0.0),
        default=0.50,
    )
    out["closing_score"] = _norm(
        0.60 * _num(out.get("race_absolute_time_field_deviation"), 50.0)
        + 0.25 * _num(out.get("slow_pace_top3_rate"), 0.0).mul(100.0)
        + 0.15 * _num(out.get("closer_bias_top3_rate"), 0.0).mul(100.0),
        default=0.50,
    )
    out["acceleration_score"] = _norm(
        0.55 * _num(out.get("recent_field_adjusted_score"), 50.0)
        + 0.25 * _num(out.get("best_last_3f"), 35.0).mul(-1.0)
        + 0.20 * _num(out.get("model_win_prob"), 0.0).mul(100.0),
        default=0.50,
    )
    out["running_style"] = out.apply(_style_from_row, axis=1)
    field_size = len(out)
    style_pos = out["running_style"].map({"front": 0.78, "stalker": 0.52, "closer": 0.25}).fillna(0.45)
    gate_pos = 1.0 - ((out["horse_number"] - 1.0) / max(field_size - 1.0, 1.0)) * 0.12
    out["position_s"] = (style_pos + 0.08 * out["strength_index"] + 0.04 * gate_pos).clip(0.05, 0.95)
    out["lane_y"] = ((out["frame_number"] - 1.0) / max(field_size - 1.0, 1.0)).clip(0.0, 1.0)
    out["velocity"] = (0.55 + 0.35 * out["strength_index"] + 0.10 * out["acceleration_score"]).clip(0.2, 1.2)
    out["energy"] = (0.70 + 0.30 * out["stamina_score"]).clip(0.2, 1.0)

    keep = [
        "race_id",
        "horse_id",
        "horse_number",
        "frame_number",
        "horse_name",
        "strength_index",
        "popularity",
        "odds",
        "running_style",
        "stamina_score",
        "closing_score",
        "acceleration_score",
        "position_s",
        "lane_y",
        "velocity",
        "energy",
        "actual_finish_position",
    ]
    for col in keep:
        if col not in out.columns:
            out[col] = np.nan
    return out[keep].copy()


def default_scenario_weights() -> dict[str, float]:
    return {
        "inner_front": 0.22,
        "outer_closing": 0.24,
        "front_remaining": 0.22,
        "pace_collapse": 0.20,
        "upset": 0.12,
    }


def _weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    v = pd.to_numeric(values, errors="coerce").fillna(0.0).to_numpy(float)
    w = pd.to_numeric(weights, errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy(float)
    if w.sum() <= 0:
        return 0.0
    return float(np.dot(v, w) / w.sum())


def compute_race_structure_features(race_df: pd.DataFrame) -> pd.DataFrame:
    states = build_horse_states(race_df)
    race_id = str(states["race_id"].iloc[0]) if not states.empty else "unknown"
    field_size = max(len(states), 1)
    strength = pd.to_numeric(states["strength_index"], errors="coerce").fillna(0.5)
    lane = pd.to_numeric(states["lane_y"], errors="coerce").fillna(0.5)
    popularity = pd.to_numeric(states["popularity"], errors="coerce")
    styles = states["running_style"].astype(str)

    is_front = styles.eq("front").astype(float)
    is_closer = styles.eq("closer").astype(float)
    inner_pref = (1.0 - lane).clip(0.0, 1.0)
    outer_pref = lane.clip(0.0, 1.0)
    front_runner_density = float(is_front.mean())
    closer_density = float(is_closer.mean())
    inner_strength_density = _weighted_mean(inner_pref, strength)
    outer_strength_density = _weighted_mean(outer_pref, strength)

    valid_pop = popularity.dropna()
    if valid_pop.empty:
        popularity_concentration = 0.5
    else:
        pop_score = (field_size + 1.0 - popularity.clip(lower=1.0)) / field_size
        popularity_concentration = float(pop_score.sort_values(ascending=False).head(3).sum() / max(pop_score.sum(), 1e-9))
        popularity_concentration = float(np.clip(popularity_concentration, 0.0, 1.0))

    sorted_strength = strength.sort_values(ascending=False).to_numpy(float)
    strength_top_gap = float(sorted_strength[0] - sorted_strength[1]) if len(sorted_strength) >= 2 else 0.0
    strength_std = float(np.std(sorted_strength)) if len(sorted_strength) else 0.0

    frame_counts = pd.to_numeric(states["frame_number"], errors="coerce").fillna(states["horse_number"]).round().astype(int).value_counts()
    frame_cluster_score = float((frame_counts.max() - 1) / max(field_size - 1, 1)) if not frame_counts.empty else 0.0
    pace_pressure_score = float(np.clip(0.58 * front_runner_density + 0.24 * frame_cluster_score + 0.18 * inner_strength_density, 0.0, 1.0))
    upset_potential_score = float(
        np.clip(
            0.34 * (1.0 - popularity_concentration)
            + 0.26 * (1.0 - strength_top_gap)
            + 0.20 * strength_std
            + 0.20 * frame_cluster_score,
            0.0,
            1.0,
        )
    )

    return pd.DataFrame(
        [
            {
                "race_id": race_id,
                "field_size": field_size,
                "front_runner_density": front_runner_density,
                "closer_density": closer_density,
                "inner_strength_density": inner_strength_density,
                "outer_strength_density": outer_strength_density,
                "popularity_concentration": popularity_concentration,
                "strength_top_gap": strength_top_gap,
                "strength_std": strength_std,
                "frame_cluster_score": frame_cluster_score,
                "pace_pressure_score": pace_pressure_score,
                "upset_potential_score": upset_potential_score,
            }
        ]
    )


def infer_scenario_weights_from_features(features: pd.Series | dict[str, object]) -> dict[str, float]:
    f = pd.Series(features, dtype=object)
    get = lambda key, default=0.0: float(pd.to_numeric(pd.Series([f.get(key, default)]), errors="coerce").fillna(default).iloc[0])
    front = get("front_runner_density")
    closer = get("closer_density")
    inner_strength = get("inner_strength_density")
    outer_strength = get("outer_strength_density")
    pop_conc = get("popularity_concentration", 0.5)
    top_gap = get("strength_top_gap")
    strength_std = get("strength_std")
    frame_cluster = get("frame_cluster_score")
    pace_pressure = get("pace_pressure_score")
    upset_potential = get("upset_potential_score")

    weights = default_scenario_weights()
    weights["inner_front"] += 0.22 * inner_strength + 0.12 * front - 0.08 * closer
    weights["outer_closing"] += 0.22 * outer_strength + 0.18 * closer + 0.08 * pace_pressure
    weights["front_remaining"] += 0.28 * front + 0.16 * pop_conc + 0.12 * top_gap - 0.22 * pace_pressure
    weights["pace_collapse"] += 0.34 * pace_pressure + 0.18 * closer + 0.12 * frame_cluster - 0.10 * top_gap
    weights["upset"] += 0.34 * upset_potential + 0.14 * strength_std + 0.08 * frame_cluster - 0.18 * pop_conc - 0.12 * top_gap
    weights = {key: max(value, 0.04) for key, value in weights.items()}
    total = sum(weights.values())
    return {key: float(value / total) for key, value in weights.items()}


def infer_scenario_weights(race_df: pd.DataFrame) -> dict[str, float]:
    features = compute_race_structure_features(race_df)
    return infer_scenario_weights_from_features(features.iloc[0])


def _scenario_probabilities(config: FluidSimulationConfig, scenario_weights: dict[str, float] | None = None) -> np.ndarray:
    weights = scenario_weights or config.scenario_weights or default_scenario_weights()
    values = np.array([max(float(weights.get(s, 0.0)), 0.0) for s in SCENARIOS], dtype=float)
    if values.sum() <= 0:
        values[:] = 1.0
    return values / values.sum()


def _field_for_phase(scenario: np.ndarray, phase: str, rng: np.random.Generator, noise_scale: float) -> dict[str, np.ndarray]:
    n = len(scenario)
    inner = np.full(n, 0.38)
    outer = np.full(n, 0.36)
    front_density = np.full(n, 0.42)
    closing_flow = np.full(n, 0.38)
    front_flow = np.full(n, 0.40)
    pace_collapse = np.full(n, 0.34)
    rail = np.full(n, 0.45)
    turn_loss = np.full(n, 0.32)
    drafting = np.full(n, 0.38)

    sc = {name: scenario == name for name in SCENARIOS}
    if phase == "start":
        front_flow += 0.12
        rail += 0.08
        inner += 0.05
    elif phase == "first_turn":
        inner += 0.15
        turn_loss += 0.18
        drafting += 0.08
    elif phase == "backstretch":
        front_density += 0.10
        drafting += 0.10
    elif phase == "last_turn":
        inner += 0.18
        outer += 0.12
        turn_loss += 0.22
        pace_collapse += 0.10
    else:
        closing_flow += 0.18
        front_flow -= 0.06

    rail[sc["inner_front"]] += 0.18
    front_flow[sc["inner_front"]] += 0.12
    inner[sc["inner_front"]] -= 0.06
    closing_flow[sc["outer_closing"]] += 0.22
    outer[sc["outer_closing"]] -= 0.08
    front_flow[sc["front_remaining"]] += 0.24
    pace_collapse[sc["front_remaining"]] -= 0.12
    pace_collapse[sc["pace_collapse"]] += 0.30
    front_density[sc["pace_collapse"]] += 0.16
    closing_flow[sc["pace_collapse"]] += 0.16
    inner[sc["upset"]] += 0.10
    outer[sc["upset"]] += 0.10

    jitter = lambda scale: rng.normal(0.0, scale * noise_scale, size=n)
    return {
        "inner_pressure": np.clip(inner + jitter(0.055), 0.0, 1.0),
        "outer_pressure": np.clip(outer + jitter(0.055), 0.0, 1.0),
        "front_density": np.clip(front_density + jitter(0.060), 0.0, 1.0),
        "closing_flow": np.clip(closing_flow + jitter(0.070), 0.0, 1.0),
        "front_flow": np.clip(front_flow + jitter(0.070), 0.0, 1.0),
        "pace_collapse_risk": np.clip(pace_collapse + jitter(0.070), 0.0, 1.0),
        "rail_advantage": np.clip(rail + jitter(0.050), 0.0, 1.0),
        "turn_loss": np.clip(turn_loss + jitter(0.050), 0.0, 1.0),
        "drafting_effect": np.clip(drafting + jitter(0.050), 0.0, 1.0),
    }


def simulate_race(race_df: pd.DataFrame, config: FluidSimulationConfig | None = None) -> FluidSimulationResult:
    config = config or FluidSimulationConfig()
    states = build_horse_states(race_df)
    if len(states) < 3:
        raise ValueError("at least 3 horses are required")
    race_structure_features = compute_race_structure_features(race_df)
    scenario_weights = (
        config.scenario_weights
        if config.scenario_weights is not None
        else infer_scenario_weights_from_features(race_structure_features.iloc[0])
        if config.infer_scenario_weights
        else default_scenario_weights()
    )

    rng = np.random.default_rng(config.seed)
    n = int(config.n_sims)
    h = len(states)
    scenario_idx = rng.choice(len(SCENARIOS), size=n, p=_scenario_probabilities(config, scenario_weights))
    scenario = np.array(SCENARIOS, dtype=object)[scenario_idx]

    strength = states["strength_index"].to_numpy(float)[None, :]
    stamina = states["stamina_score"].to_numpy(float)[None, :]
    closing = states["closing_score"].to_numpy(float)[None, :]
    accel = states["acceleration_score"].to_numpy(float)[None, :]
    lane = np.tile(states["lane_y"].to_numpy(float), (n, 1))
    position = np.tile(states["position_s"].to_numpy(float), (n, 1))
    velocity = np.tile(states["velocity"].to_numpy(float), (n, 1))
    energy = np.tile(states["energy"].to_numpy(float), (n, 1))
    style = states["running_style"].to_numpy(str)
    is_front = np.isin(style, ["front"])[None, :]
    is_closer = np.isin(style, ["closer"])[None, :]
    popularity = pd.to_numeric(states["popularity"], errors="coerce")
    if popularity.notna().any():
        longshot = _norm(popularity, default=0.5, higher_is_better=True).to_numpy(float)[None, :]
    else:
        longshot = np.full((1, h), 0.5)
    inner_pref_base = (1.0 - states["lane_y"].to_numpy(float))[None, :]
    outer_pref_base = states["lane_y"].to_numpy(float)[None, :]

    flow_log: list[dict[str, object]] = []
    for phase in PHASES:
        field = _field_for_phase(scenario, phase, rng, config.noise_scale)
        inner_lane = 1.0 - lane
        outer_lane = lane
        pressure = field["front_density"][:, None] * (position > np.quantile(position, 0.58, axis=1)[:, None])
        pressure += field["inner_pressure"][:, None] * inner_lane * (position < 0.72)
        pressure += field["outer_pressure"][:, None] * outer_lane * (phase in {"first_turn", "last_turn"})
        lane_force = (is_closer * (field["closing_flow"][:, None] - 0.38) * 0.15) - (is_front * field["rail_advantage"][:, None] * 0.08)
        lane_force += rng.normal(0.0, 0.035 * config.noise_scale, size=(n, h))
        lane = np.clip(lane + lane_force, 0.0, 1.0)
        turn_penalty = field["turn_loss"][:, None] * lane * (phase in {"first_turn", "last_turn"})
        draft_bonus = field["drafting_effect"][:, None] * np.clip(1.0 - np.abs(position - 0.58) * 1.8, 0.0, 1.0) * 0.09
        front_bonus = field["front_flow"][:, None] * is_front * (1.0 - field["pace_collapse_risk"][:, None] * 0.75)
        closing_bonus = field["closing_flow"][:, None] * is_closer * (0.45 + field["pace_collapse_risk"][:, None])
        upset_bonus = (scenario == "upset")[:, None] * rng.normal(0.03, 0.12, size=(n, h))
        scenario_shape = (
            (scenario == "inner_front")[:, None] * (0.20 * inner_pref_base + 0.16 * is_front + 0.08 * strength)
            + (scenario == "outer_closing")[:, None] * (0.20 * outer_pref_base + 0.20 * is_closer + 0.12 * closing)
            + (scenario == "front_remaining")[:, None] * (0.24 * is_front + 0.10 * strength + 0.08 * stamina)
            + (scenario == "pace_collapse")[:, None] * (0.26 * is_closer + 0.18 * stamina + 0.12 * closing - 0.16 * is_front)
        + (scenario == "upset")[:, None] * (0.34 * longshot + rng.normal(0.0, 0.20 * config.noise_scale, size=(n, h)))
        )

        velocity = (
            0.30 * velocity
            + 0.36 * strength
            + 0.15 * stamina * energy
            + 0.13 * accel
            + 0.16 * front_bonus
            + 0.18 * closing_bonus
            + draft_bonus
            + upset_bonus
            + 0.42 * scenario_shape
            - 0.24 * pressure
            - 0.18 * turn_penalty
            + rng.normal(0.0, 0.035 * config.noise_scale, size=(n, h))
        )
        velocity = np.clip(velocity, 0.02, 1.55)
        energy = np.clip(energy - 0.08 * velocity - 0.07 * pressure - 0.06 * turn_penalty + 0.035 * draft_bonus, 0.0, 1.0)
        position = position + velocity * {"start": 0.20, "first_turn": 0.18, "backstretch": 0.24, "last_turn": 0.19, "final_straight": 0.27}[phase]

        flow_log.append(
            {
                "phase": phase,
                "inner_pressure": float(np.mean(field["inner_pressure"])),
                "outer_pressure": float(np.mean(field["outer_pressure"])),
                "front_density": float(np.mean(field["front_density"])),
                "closing_flow": float(np.mean(field["closing_flow"])),
                "front_flow": float(np.mean(field["front_flow"])),
                "pace_collapse_risk": float(np.mean(field["pace_collapse_risk"])),
                "rail_advantage": float(np.mean(field["rail_advantage"])),
                "turn_loss": float(np.mean(field["turn_loss"])),
                "drafting_effect": float(np.mean(field["drafting_effect"])),
            }
        )

    final_shape = (
        (scenario == "inner_front")[:, None] * (0.28 * inner_pref_base + 0.20 * is_front)
        + (scenario == "outer_closing")[:, None] * (0.28 * outer_pref_base + 0.26 * is_closer + 0.14 * closing)
        + (scenario == "front_remaining")[:, None] * (0.30 * is_front + 0.12 * strength)
        + (scenario == "pace_collapse")[:, None] * (0.32 * is_closer + 0.20 * stamina - 0.20 * is_front)
        + (scenario == "upset")[:, None] * (0.45 * longshot + rng.normal(0.0, 0.28 * config.noise_scale, size=(n, h)))
    )
    finish_score = (
        position
        + 0.18 * accel
        + 0.16 * energy
        + 0.40 * final_shape
        + rng.normal(0.0, 0.070 * config.noise_scale, size=(n, h))
    )
    order_idx = np.argsort(-finish_score, axis=1)
    horse_numbers = states["horse_number"].astype(int).astype(str).to_numpy()
    orders = horse_numbers[order_idx]

    sim_log = pd.DataFrame(
        {
            "simulation_id": np.arange(n),
            "scenario": scenario,
            "dominant_flow": np.select(
                [
                    scenario == "inner_front",
                    scenario == "outer_closing",
                    scenario == "front_remaining",
                    scenario == "pace_collapse",
                    scenario == "upset",
                ],
                ["inner_front", "outer_closing", "front_remaining", "pace_collapse", "upset"],
                default="balanced",
            ),
            "top3_ordered": ["-".join(row[:3]) for row in orders],
            "top3_unordered": ["-".join(sorted(row[:3], key=lambda x: int(x))) for row in orders],
            "top5_ordered": ["-".join(row[:5]) for row in orders],
            "top5_unordered": ["-".join(sorted(row[:5], key=lambda x: int(x))) for row in orders],
        }
    )
    raw_pattern_summary = aggregate_patterns(sim_log, max(config.max_patterns * 6, config.max_patterns))
    horse_candidate_stats = build_horse_candidate_stats(states, sim_log, raw_pattern_summary, top_pattern_limit=20)
    compressed_candidates = select_compressed_candidates(
        horse_candidate_stats,
        core_size=config.compression_core_size,
        satellite_size=config.compression_satellite_size,
        rescue_size=config.compression_rescue_size,
    )
    pattern_summary = (
        apply_candidate_compression(raw_pattern_summary, compressed_candidates)
        if config.compress_candidates
        else raw_pattern_summary.copy()
    )
    diverse_pattern_summary = aggregate_diverse_patterns(
        sim_log,
        max_patterns=config.diverse_patterns,
        top3_max_overlap=config.diverse_top3_max_overlap,
        top5_max_overlap=config.diverse_top5_max_overlap,
        min_probability=config.diverse_min_probability,
    )
    counterfactual_pattern_summary = aggregate_counterfactual_patterns(
        states=states,
        finish_score=finish_score,
        rng=rng,
        max_patterns=config.diverse_patterns,
        noise_scale=config.noise_scale,
    )
    scenario_summary = sim_log.groupby(["scenario", "dominant_flow"], as_index=False).size()
    scenario_summary["probability"] = scenario_summary["size"] / float(n)
    scenario_summary = scenario_summary.sort_values("probability", ascending=False)
    race_id = str(states["race_id"].iloc[0])
    return FluidSimulationResult(
        race_id=race_id,
        n_sims=n,
        horse_states=states,
        simulation_log=sim_log,
        pattern_summary=pattern_summary,
        raw_pattern_summary=raw_pattern_summary,
        diverse_pattern_summary=diverse_pattern_summary,
        counterfactual_pattern_summary=counterfactual_pattern_summary,
        scenario_summary=scenario_summary,
        race_structure_features=race_structure_features,
        scenario_weights=scenario_weights,
        horse_candidate_stats=horse_candidate_stats,
        compressed_candidates=compressed_candidates,
    )


def _split_pattern(pattern: object) -> list[str]:
    return [part for part in str(pattern or "").split("-") if part]


def _pattern_contains(pattern: object, horse_number: str) -> bool:
    return str(horse_number) in set(_split_pattern(pattern))


def build_horse_candidate_stats(
    states: pd.DataFrame,
    simulation_log: pd.DataFrame,
    pattern_summary: pd.DataFrame,
    top_pattern_limit: int = 20,
) -> pd.DataFrame:
    n = max(len(simulation_log), 1)
    horse_numbers = states["horse_number"].astype(int).astype(str).tolist()
    top3_lists = simulation_log["top3_unordered"].astype(str).map(_split_pattern)
    top5_lists = simulation_log["top5_unordered"].astype(str).map(_split_pattern)
    stress_scenarios = {"upset", "pace_collapse", "outer_closing"}

    rows: list[dict[str, object]] = []
    for horse_number in horse_numbers:
        in_top3 = top3_lists.map(lambda nums: horse_number in nums)
        in_top5 = top5_lists.map(lambda nums: horse_number in nums)
        scenario_when_top3 = simulation_log.loc[in_top3, "scenario"].astype(str)
        scenario_counts = scenario_when_top3.value_counts()
        stress_count = int(scenario_when_top3.isin(stress_scenarios).sum())
        ordered_top = pattern_summary[
            pattern_summary["pattern_type"].eq("top3_ordered") & pattern_summary["pattern"].map(lambda p: _pattern_contains(p, horse_number))
        ].head(top_pattern_limit)
        unordered_top = pattern_summary[
            pattern_summary["pattern_type"].eq("top3_unordered") & pattern_summary["pattern"].map(lambda p: _pattern_contains(p, horse_number))
        ].head(top_pattern_limit)
        state_row = states[states["horse_number"].astype(int).astype(str).eq(horse_number)].iloc[0]
        popularity = pd.to_numeric(pd.Series([state_row.get("popularity")]), errors="coerce").iloc[0]
        odds = pd.to_numeric(pd.Series([state_row.get("odds")]), errors="coerce").iloc[0]
        strength_index = pd.to_numeric(pd.Series([state_row.get("strength_index")]), errors="coerce").iloc[0]
        frame_number = pd.to_numeric(pd.Series([state_row.get("frame_number")]), errors="coerce").iloc[0]
        is_longshot = bool(pd.isna(popularity) or popularity >= 8)
        top3_prob = float(in_top3.sum() / n)
        top5_prob = float(in_top5.sum() / n)
        scenario_count = int(scenario_counts.size)
        scenario_diversity_bonus = min(scenario_count / max(len(SCENARIOS), 1), 1.0)
        longshot_bonus = 0.10 if is_longshot and (top3_prob >= 0.035 or top5_prob >= 0.16) else 0.0
        weak_single_scenario_penalty = 0.10 if scenario_count <= 1 and top3_prob < 0.05 else 0.0
        candidate_score = float(
            np.clip(
                top3_prob
                + 0.45 * top5_prob
                + 0.12 * scenario_diversity_bonus
                + longshot_bonus
                - weak_single_scenario_penalty,
                0.0,
                2.0,
            )
        )
        rows.append(
            {
                "race_id": state_row.get("race_id"),
                "horse_number": horse_number,
                "horse_id": state_row.get("horse_id"),
                "horse_name": state_row.get("horse_name"),
                "odds": odds,
                "implied_win_prob": float(1.0 / odds) if pd.notna(odds) and float(odds) > 0 else np.nan,
                "popularity": popularity,
                "strength_index": strength_index,
                "frame_number": frame_number,
                "longshot_flag": is_longshot,
                "horse_candidate_score": candidate_score,
                "top3_marginal_prob": top3_prob,
                "top5_marginal_prob": top5_prob,
                "ordered_top_pattern_count": int(ordered_top["count"].sum()) if "count" in ordered_top.columns else int(len(ordered_top)),
                "unordered_top_pattern_count": int(unordered_top["count"].sum()) if "count" in unordered_top.columns else int(len(unordered_top)),
                "scenario_count": scenario_count,
                "upset_top3_rate": float((scenario_when_top3.eq("upset")).sum() / max((simulation_log["scenario"].astype(str).eq("upset")).sum(), 1)),
                "pace_collapse_top3_rate": float((scenario_when_top3.eq("pace_collapse")).sum() / max((simulation_log["scenario"].astype(str).eq("pace_collapse")).sum(), 1)),
                "outer_closing_top3_rate": float((scenario_when_top3.eq("outer_closing")).sum() / max((simulation_log["scenario"].astype(str).eq("outer_closing")).sum(), 1)),
                "scenario_diversity_bonus": scenario_diversity_bonus,
                "longshot_recall_bonus": longshot_bonus,
                "weak_single_scenario_penalty": weak_single_scenario_penalty,
                "candidate_score": candidate_score,
            }
        )
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["candidate_score", "top3_marginal_prob", "top5_marginal_prob"], ascending=False).reset_index(drop=True)
    return out


def select_compressed_candidates(stats: pd.DataFrame, core_size: int = 6, satellite_size: int = 2, rescue_size: int = 1) -> pd.DataFrame:
    if stats.empty:
        return pd.DataFrame()
    ordered = stats.sort_values(["candidate_score", "top3_marginal_prob", "top5_marginal_prob"], ascending=False).copy()
    core_size = int(np.clip(core_size, 5, 8))
    satellite_size = int(np.clip(satellite_size, 1, 3))
    rescue_size = int(np.clip(rescue_size, 0, 2))
    core = ordered.head(core_size).copy()
    core["candidate_layer"] = "core"
    core_numbers = set(core["horse_number"].astype(str))
    market_anchor = ordered[
        ~ordered["horse_number"].astype(str).isin(core_numbers)
        & pd.to_numeric(ordered["popularity"], errors="coerce").between(1, 3)
        & (ordered["candidate_score"].ge(0.18) | ordered["top5_marginal_prob"].ge(0.12))
    ].sort_values(["popularity", "candidate_score"], ascending=[True, False]).head(1).copy()
    market_anchor["candidate_layer"] = "market_anchor"
    protected_numbers = core_numbers | set(market_anchor["horse_number"].astype(str))
    satellites = ordered[
        ~ordered["horse_number"].astype(str).isin(protected_numbers)
        & ordered["longshot_flag"].astype(bool)
        & (ordered["candidate_score"].ge(0.22) | ordered["top3_marginal_prob"].ge(0.035) | ordered["top5_marginal_prob"].ge(0.16))
    ].head(satellite_size).copy()
    satellites["candidate_layer"] = "satellite_longshot"
    protected_numbers = protected_numbers | set(satellites["horse_number"].astype(str))

    rescue = pd.DataFrame()
    if rescue_size > 0:
        rescue_pool = ordered[~ordered["horse_number"].astype(str).isin(protected_numbers)].copy()
        if not rescue_pool.empty:
            popularity = pd.to_numeric(rescue_pool["popularity"], errors="coerce")
            top3_prob = pd.to_numeric(rescue_pool["top3_marginal_prob"], errors="coerce").fillna(0.0)
            top5_prob = pd.to_numeric(rescue_pool["top5_marginal_prob"], errors="coerce").fillna(0.0)
            scenario_count = pd.to_numeric(rescue_pool["scenario_count"], errors="coerce").fillna(0.0)
            candidate_score = pd.to_numeric(rescue_pool["candidate_score"], errors="coerce").fillna(0.0)
            ordered_count = pd.to_numeric(rescue_pool["ordered_top_pattern_count"], errors="coerce").fillna(0.0)
            unordered_count = pd.to_numeric(rescue_pool["unordered_top_pattern_count"], errors="coerce").fillna(0.0)
            pattern_count = ordered_count + unordered_count
            strength = pd.to_numeric(rescue_pool.get("strength_index"), errors="coerce")
            strength_floor = strength.median(skipna=True)
            if pd.isna(strength_floor):
                strength_ok = pd.Series(True, index=rescue_pool.index)
            else:
                strength_ok = strength.fillna(strength_floor).ge(max(float(strength_floor) - 0.10, 0.35))

            strong_raw_pattern = top3_prob.ge(0.10) & unordered_count.ge(150)
            market_partner = popularity.between(3, 6) & top5_prob.ge(0.11) & candidate_score.ge(0.18)
            broad_partner = popularity.between(5, 9) & top5_prob.ge(0.16) & scenario_count.ge(4) & unordered_count.ge(80)
            top5_lift_partner = top3_prob.lt(0.06) & top5_prob.ge(0.13) & scenario_count.ge(4) & popularity.between(3, 9)
            rescue_pool = rescue_pool[strength_ok & (strong_raw_pattern | market_partner | broad_partner | top5_lift_partner)].copy()

        if not rescue_pool.empty:
            popularity = pd.to_numeric(rescue_pool["popularity"], errors="coerce").fillna(99)
            top3_prob = pd.to_numeric(rescue_pool["top3_marginal_prob"], errors="coerce").fillna(0.0)
            top5_prob = pd.to_numeric(rescue_pool["top5_marginal_prob"], errors="coerce").fillna(0.0)
            ordered_count = pd.to_numeric(rescue_pool["ordered_top_pattern_count"], errors="coerce").fillna(0.0)
            unordered_count = pd.to_numeric(rescue_pool["unordered_top_pattern_count"], errors="coerce").fillna(0.0)
            pattern_count = ordered_count + unordered_count
            market_distance = (popularity - 4.0).abs().clip(0, 8)
            rescue_pool["rescue_raw_pattern_flag"] = (top3_prob.ge(0.10) & unordered_count.ge(150)).astype(int)
            rescue_pool["rescue_market_partner_flag"] = (popularity.between(3, 6) & top5_prob.ge(0.11)).astype(int)
            rescue_pool["rescue_reason"] = np.select(
                [
                    rescue_pool["rescue_raw_pattern_flag"].eq(1),
                    rescue_pool["rescue_market_partner_flag"].eq(1),
                    top3_prob.lt(0.06) & top5_prob.ge(0.13),
                ],
                ["raw_pattern_frequent", "market_partner", "top5_lift_partner"],
                default="broad_partner",
            )
            rescue_pool["rescue_score"] = (
                1.20 * top3_prob
                + 0.35 * top5_prob
                + 0.0006 * pattern_count
                + 0.05 * rescue_pool["rescue_raw_pattern_flag"]
                + 0.04 * rescue_pool["rescue_market_partner_flag"]
                - 0.015 * market_distance
            )
            strong = rescue_pool[rescue_pool["rescue_raw_pattern_flag"].eq(1)].sort_values(
                ["rescue_score", "top3_marginal_prob", "unordered_top_pattern_count"], ascending=False
            )
            market = rescue_pool[rescue_pool["rescue_raw_pattern_flag"].eq(0)].sort_values(
                ["popularity", "rescue_market_partner_flag", "rescue_score"], ascending=[True, False, False]
            )
            rescue = pd.concat([strong, market], ignore_index=True).drop_duplicates("horse_number").head(rescue_size).copy()
            rescue["candidate_layer"] = "rescue_partner"

    out = pd.concat([core, market_anchor, satellites, rescue], ignore_index=True)
    layer_order = {"core": 0, "market_anchor": 1, "satellite_longshot": 2, "rescue_partner": 3}
    out["_layer_order"] = out["candidate_layer"].map(layer_order).fillna(99)
    return out.sort_values(["_layer_order", "candidate_score"], ascending=[True, False]).drop(columns=["_layer_order"]).reset_index(drop=True)


def apply_candidate_compression(pattern_summary: pd.DataFrame, compressed_candidates: pd.DataFrame) -> pd.DataFrame:
    if pattern_summary.empty or compressed_candidates.empty:
        return pattern_summary.copy()
    allowed = set(compressed_candidates["horse_number"].astype(str))
    out = pattern_summary.copy()
    out["raw_probability"] = pd.to_numeric(out["probability"], errors="coerce").fillna(0.0)
    out["compressed_candidate_count"] = len(allowed)
    out["outside_candidate_count"] = out["pattern"].map(lambda p: len([num for num in _split_pattern(p) if num not in allowed]))
    penalty = out["outside_candidate_count"].map({0: 1.0, 1: 0.06, 2: 0.015, 3: 0.004, 4: 0.002, 5: 0.001}).fillna(0.001)
    out["compression_penalty"] = penalty.astype(float)
    out["compression_loss"] = out["raw_probability"] * (1.0 - out["compression_penalty"])
    out["probability"] = out["raw_probability"] * out["compression_penalty"]
    out["candidate_compressed"] = out["outside_candidate_count"].eq(0)
    out["reason"] = out["reason"].astype(str) + out["outside_candidate_count"].map(
        lambda n: " / 圧縮候補内" if int(n) == 0 else f" / 圧縮候補外{int(n)}頭を含むため降格"
    )
    return out.sort_values(["pattern_type", "probability", "raw_probability", "count"], ascending=[True, False, False, False]).reset_index(drop=True)


def aggregate_patterns(simulation_log: pd.DataFrame, max_patterns: int = 30) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    n = max(len(simulation_log), 1)
    for kind in ["top3_ordered", "top3_unordered", "top5_ordered", "top5_unordered"]:
        grouped = (
            simulation_log.groupby(kind)
            .agg(
                count=(kind, "size"),
                dominant_flow=("dominant_flow", lambda s: s.value_counts().index[0]),
                scenario_breakdown=("scenario", lambda s: dict(s.value_counts(normalize=True).round(4))),
            )
            .reset_index()
            .rename(columns={kind: "pattern"})
        )
        grouped["pattern_type"] = kind
        grouped["probability"] = grouped["count"] / float(n)
        grouped["reason"] = grouped.apply(_pattern_reason, axis=1)
        rows.append(grouped.sort_values(["probability", "count"], ascending=False).head(max_patterns))
    return pd.concat(rows, ignore_index=True)[
        ["pattern_type", "pattern", "probability", "count", "dominant_flow", "scenario_breakdown", "reason"]
    ]


def aggregate_diverse_patterns(
    simulation_log: pd.DataFrame,
    max_patterns: int = 12,
    top3_max_overlap: int = 1,
    top5_max_overlap: int = 2,
    min_probability: float = 0.001,
) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    n = max(len(simulation_log), 1)
    for kind in ["top3_ordered", "top3_unordered", "top5_ordered", "top5_unordered"]:
        grouped = (
            simulation_log.groupby(kind)
            .agg(
                count=(kind, "size"),
                dominant_flow=("dominant_flow", lambda s: s.value_counts().index[0]),
                scenario_breakdown=("scenario", lambda s: dict(s.value_counts(normalize=True).round(4))),
            )
            .reset_index()
            .rename(columns={kind: "pattern"})
        )
        grouped["pattern_type"] = kind
        grouped["probability"] = grouped["count"] / float(n)
        grouped = grouped[grouped["probability"].ge(min_probability)].sort_values(["probability", "count"], ascending=False)
        max_overlap = top3_max_overlap if "top3" in kind else top5_max_overlap
        selected = _select_diverse(grouped, max_patterns=max_patterns, max_overlap=max_overlap)
        if not selected.empty:
            selected["reason"] = selected.apply(_diverse_pattern_reason, axis=1)
            rows.append(selected)
    if not rows:
        return pd.DataFrame(
            columns=[
                "pattern_type",
                "pattern",
                "probability",
                "count",
                "dominant_flow",
                "scenario_breakdown",
                "diversity_rank",
                "max_overlap_with_previous",
                "reason",
            ]
        )
    return pd.concat(rows, ignore_index=True)[
        [
            "pattern_type",
            "pattern",
            "probability",
            "count",
            "dominant_flow",
            "scenario_breakdown",
            "diversity_rank",
            "max_overlap_with_previous",
            "reason",
        ]
    ]


def _pattern_set(pattern: object) -> set[str]:
    return {p for p in str(pattern).split("-") if p}


def _select_diverse(grouped: pd.DataFrame, max_patterns: int, max_overlap: int) -> pd.DataFrame:
    selected: list[pd.Series] = []
    selected_sets: list[set[str]] = []
    for _, row in grouped.iterrows():
        current = _pattern_set(row["pattern"])
        overlap = max((len(current & prev) for prev in selected_sets), default=0)
        if overlap <= max_overlap:
            item = row.copy()
            item["diversity_rank"] = len(selected) + 1
            item["max_overlap_with_previous"] = overlap
            selected.append(item)
            selected_sets.append(current)
        if len(selected) >= max_patterns:
            break

    # If the field is small or the model is genuinely concentrated, provide the
    # best remaining scenario representatives while labeling their overlap.
    if len(selected) < max_patterns:
        used = {str(row["pattern"]) for row in selected}
        for _, row in grouped.iterrows():
            if str(row["pattern"]) in used:
                continue
            current = _pattern_set(row["pattern"])
            overlap = max((len(current & prev) for prev in selected_sets), default=0)
            item = row.copy()
            item["diversity_rank"] = len(selected) + 1
            item["max_overlap_with_previous"] = overlap
            selected.append(item)
            selected_sets.append(current)
            used.add(str(row["pattern"]))
            if len(selected) >= max_patterns:
                break
    return pd.DataFrame(selected)


def _diverse_pattern_reason(row: pd.Series) -> str:
    overlap = int(row.get("max_overlap_with_previous", 0))
    base = _pattern_reason(row)
    if overlap == 0:
        return f"既出代表と馬が重ならない別筋。{base}"
    if overlap == 1:
        return f"既出代表と重なる馬が1頭だけの別筋。{base}"
    return f"完全別筋ではないが、確率上位以外の代表候補。既出代表との最大重なりは{overlap}頭。{base}"


def aggregate_counterfactual_patterns(
    states: pd.DataFrame,
    finish_score: np.ndarray,
    rng: np.random.Generator,
    max_patterns: int = 12,
    noise_scale: float = 1.0,
) -> pd.DataFrame:
    """Create stress-branch pattern summaries.

    These are not mixed into the base probability. They answer a different
    question: "what does the top-three look like when the main axis is blocked
    or the flow flips hard enough to create a different race?"
    """
    if finish_score.size == 0:
        return pd.DataFrame()
    n, h = finish_score.shape
    horse_numbers = states["horse_number"].astype(int).astype(str).to_numpy()
    mean_rank_source = finish_score.mean(axis=0)
    anchors = np.argsort(-mean_rank_source)[: max(2, min(3, h))]
    style = states["running_style"].to_numpy(str)
    is_front = np.isin(style, ["front"])[None, :]
    is_closer = np.isin(style, ["closer"])[None, :]
    inner = (1.0 - states["lane_y"].to_numpy(float))[None, :]
    outer = states["lane_y"].to_numpy(float)[None, :]
    stamina = states["stamina_score"].to_numpy(float)[None, :]
    closing = states["closing_score"].to_numpy(float)[None, :]
    strength = states["strength_index"].to_numpy(float)[None, :]
    popularity = pd.to_numeric(states["popularity"], errors="coerce")
    longshot = _norm(popularity, default=0.5, higher_is_better=True).to_numpy(float)[None, :] if popularity.notna().any() else np.full((1, h), 0.5)

    branches = {
        "axis_blocked": (
            "軸馬が内外の圧力で進路を失う分岐",
            lambda score: _with_anchor_penalty(score, anchors, rng, 0.95, noise_scale),
        ),
        "outer_sweep": (
            "外差しが一気に届く分岐",
            lambda score: score - 0.35 * inner - 0.12 * is_front + 0.48 * outer + 0.42 * is_closer + 0.20 * closing,
        ),
        "pace_meltdown": (
            "前総崩れで差し持久力に寄る分岐",
            lambda score: score - 0.58 * is_front + 0.50 * is_closer + 0.32 * stamina + 0.18 * closing,
        ),
        "front_breakaway": (
            "前が隊列を作って後続を封じる分岐",
            lambda score: score + 0.52 * is_front + 0.30 * inner + 0.10 * strength - 0.18 * is_closer,
        ),
        "chaos_longshot": (
            "接触・進路変更が多く穴馬が浮上する分岐",
            lambda score: score - 0.10 * strength + 0.60 * longshot + rng.normal(0.0, 0.34 * noise_scale, size=score.shape),
        ),
    }

    rows: list[pd.DataFrame] = []
    for branch, (branch_reason, transform) in branches.items():
        score = transform(finish_score.copy())
        score = score + rng.normal(0.0, 0.10 * noise_scale, size=score.shape)
        order_idx = np.argsort(-score, axis=1)
        orders = horse_numbers[order_idx]
        log = pd.DataFrame(
            {
                "branch": branch,
                "branch_reason": branch_reason,
                "top3_ordered": ["-".join(row[:3]) for row in orders],
                "top3_unordered": ["-".join(sorted(row[:3], key=lambda x: int(x))) for row in orders],
                "top5_ordered": ["-".join(row[:5]) for row in orders],
                "top5_unordered": ["-".join(sorted(row[:5], key=lambda x: int(x))) for row in orders],
            }
        )
        for kind in ["top3_ordered", "top3_unordered", "top5_ordered", "top5_unordered"]:
            grouped = (
                log.groupby(kind)
                .agg(count=(kind, "size"), branch_reason=("branch_reason", "first"))
                .reset_index()
                .rename(columns={kind: "pattern"})
                .sort_values("count", ascending=False)
                .head(max_patterns)
            )
            grouped["branch"] = branch
            grouped["pattern_type"] = kind
            grouped["branch_probability"] = grouped["count"] / float(n)
            grouped["reason"] = grouped["branch_reason"]
            rows.append(grouped)
    out = pd.concat(rows, ignore_index=True)
    return out[
        ["branch", "pattern_type", "pattern", "branch_probability", "count", "reason"]
    ].sort_values(["pattern_type", "branch", "branch_probability"], ascending=[True, True, False])


def _with_anchor_penalty(
    score: np.ndarray,
    anchors: np.ndarray,
    rng: np.random.Generator,
    penalty: float,
    noise_scale: float,
) -> np.ndarray:
    out = score.copy()
    out[:, anchors] -= rng.normal(penalty, 0.18 * noise_scale, size=(score.shape[0], len(anchors)))
    out += rng.normal(0.0, 0.12 * noise_scale, size=score.shape)
    return out


def _pattern_reason(row: pd.Series) -> str:
    flow = str(row.get("dominant_flow") or "")
    if flow == "pace_collapse":
        return "前方密度と前崩れリスクが高く、差し流れが優勢なシナリオで頻出"
    if flow == "outer_closing":
        return "外の詰まりが緩み、外差しの進路が開くシナリオで頻出"
    if flow == "front_remaining":
        return "前残り流れが強く、先行馬のエネルギー消費が抑えられるシナリオで頻出"
    if flow == "inner_front":
        return "内ラチ有利とドラフティング効果が効き、内先行の隊列が残るシナリオで頻出"
    if flow == "upset":
        return "圧力ノイズが大きく、進路詰まりとランダムな加減速で荒れるシナリオで頻出"
    return "複数シナリオで安定して出現"
