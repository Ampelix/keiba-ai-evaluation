from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


CANDIDATE_SOURCES = [
    "base_power_candidates",
    "rank3_candidates",
    "rank4_5_candidates",
    "rescue_6to10_candidates",
    "slow_front_candidates",
    "high_pace_closer_candidates",
    "sustain_candidates",
    "burst_candidates",
    "chaos_candidates",
    "skip_candidates",
]


@dataclass(frozen=True)
class CandidateGenerationResult:
    candidate_table: pd.DataFrame
    source_recall: pd.DataFrame


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _bool(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.fillna(False)
    return s.astype(str).str.lower().isin(["true", "1", "yes"])


def _date_str(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s).dt.date.astype(str)


def _safe_col(df: pd.DataFrame, col: str, default: Any = np.nan) -> pd.Series:
    if col in df.columns:
        return df[col]
    return pd.Series(default, index=df.index)


def prepare_candidate_base(
    runners: pd.DataFrame,
    race_matrix: pd.DataFrame,
    proxy_races: pd.DataFrame | None = None,
    days: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build a runner-level frame with base_heads and race/day context."""
    df = runners.copy()
    df["date"] = _date_str(df["race_date"])
    df["race_id"] = df["race_id"].astype(str)
    df["horse_id"] = df["horse_id"].astype(str)
    for col in [
        "horse_power_rank",
        "popularity",
        "odds",
        "race_chaos_score",
        "need4plus_risk_score",
        "race_shape_front_control_score",
        "race_shape_closer_setup_score",
        "race_shape_pressure_score",
        "horse_role_front_fit_score",
        "horse_role_closer_fit_score",
        "horse_role_fit_score",
        "pace_interaction_rank",
        "flow_win_path_v2_rank",
        "flow_front_hold_score",
        "flow_close_into_pace_score",
        "flow_track_lap_score",
        "flow_finish_enough_score",
        "flow_foot_shortage_risk",
        "burst_speed_score",
        "stamina_score",
        "front_sustain_power_score",
        "closer_burst_power_score",
        "pace_collapse_risk",
        "field_size",
    ]:
        if col in df.columns:
            df[col] = _num(df[col])
    for col in ["is_winner", "strong_win_path", "flow_path_signal", "rescue_6to10"]:
        if col in df.columns:
            df[col] = _bool(df[col])

    race_cols = [
        "race_id",
        "race_date",
        "race_year",
        "assigned_heads",
        "need4plus_risk_score",
        "race_chaos_score",
        "difficulty_score",
    ]
    race = race_matrix[[c for c in race_cols if c in race_matrix.columns]].copy()
    race["race_id"] = race["race_id"].astype(str)
    race = race.rename(
        columns={
            "assigned_heads": "base_heads",
            "need4plus_risk_score": "race_need4plus_risk_score",
            "race_chaos_score": "race_level_chaos_score",
        }
    )
    df = df.merge(race.drop(columns=[c for c in ["race_date", "race_year"] if c in race.columns]), on="race_id", how="left")
    df["base_heads"] = _num(df["base_heads"]).fillna(0).astype(int)
    df["in_base_heads"] = df["horse_power_rank"].le(df["base_heads"])

    if proxy_races is not None and not proxy_races.empty:
        proxy = proxy_races.copy()
        proxy["race_id"] = proxy["race_id"].astype(str)
        proxy = proxy.rename(
            columns={
                "top5_strong_win_path_count": "top5_strong_count",
                "top10_strong_win_path_count": "top10_strong_count",
                "rescue_6to10_strong_count": "rescue_6to10_count",
            }
        )
        keep = [
            "race_id",
            "race_precover_proxy",
            "outside10_danger_count",
            "top5_strong_count",
            "top10_strong_count",
            "rescue_6to10_count",
            "top5_signal_mean",
            "top10_signal_mean",
        ]
        df = df.merge(proxy[[c for c in keep if c in proxy.columns]].drop_duplicates("race_id"), on="race_id", how="left")

    if days is not None and not days.empty:
        day = days.copy()
        day["date"] = _date_str(day["race_date"])
        for col in ["improved_without_tuning_fixed", "practical_high_buy", "high_chaos_q70", "day_precover_proxy_5of5"]:
            if col in day.columns:
                day[col] = _bool(day[col])
        day_keep = [
            "date",
            "improved_without_tuning_fixed",
            "practical_high_buy",
            "high_chaos_q70",
            "day_precover_proxy_5of5",
        ]
        df = df.merge(day[[c for c in day_keep if c in day.columns]].drop_duplicates("date"), on="date", how="left")

    if "field_size" not in df.columns or df["field_size"].isna().all():
        df["field_size"] = df.groupby("race_id")["horse_id"].transform("nunique")
    return df


def add_candidate_source_flags(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    hp = out["horse_power_rank"]
    popularity = _num(_safe_col(out, "popularity"))
    race_chaos = _num(_safe_col(out, "race_level_chaos_score", _safe_col(out, "race_chaos_score")))
    need = _num(_safe_col(out, "race_need4plus_risk_score", _safe_col(out, "need4plus_risk_score")))
    strong = _bool(_safe_col(out, "strong_win_path", False))
    flow = _bool(_safe_col(out, "flow_path_signal", False))
    shape_score = _num(_safe_col(out, "race_shape_fit_score", 0)).fillna(0)
    shape_fit = _safe_col(out, "race_shape_fit", "").astype(str)
    role = _safe_col(out, "primary_running_role", "").astype(str)
    flow_type = _safe_col(out, "flow_win_path_type", "").astype(str)
    projected_pace = _safe_col(out, "projected_pace_type", "").astype(str)

    front_role = role.isin(["front_sustain", "cruise"]) | role.str.contains("front|逃げ|先行", case=False, regex=True)
    closer_role = role.isin(["burst", "closer_burst"]) | role.str.contains("closer|burst|差|追", case=False, regex=True)
    sustain_role = role.isin(["stamina", "front_sustain", "cruise"]) | flow_type.str.contains("sustain|track", case=False, regex=True)
    burst_role = role.str.contains("burst|closer", case=False, regex=True) | flow_type.str.contains("burst|pace_collapse", case=False, regex=True)

    front_fit = (
        (_num(_safe_col(out, "race_shape_front_control_score", 0)).ge(0.55))
        | (_num(_safe_col(out, "horse_role_front_fit_score", 0)).ge(0.50))
        | (_num(_safe_col(out, "flow_front_hold_score", 0)).ge(0.55))
    )
    closer_fit = (
        (_num(_safe_col(out, "race_shape_closer_setup_score", 0)).ge(0.55))
        | (_num(_safe_col(out, "horse_role_closer_fit_score", 0)).ge(0.50))
        | (_num(_safe_col(out, "flow_close_into_pace_score", 0)).ge(0.55))
        | (_num(_safe_col(out, "pace_collapse_risk", 0)).ge(0.50))
    )
    sustain_fit = (
        (_num(_safe_col(out, "race_shape_pressure_score", 0)).ge(0.55))
        | (_num(_safe_col(out, "flow_track_lap_score", 0)).ge(0.55))
        | (_num(_safe_col(out, "flow_finish_enough_score", 0)).ge(0.45))
        | (_num(_safe_col(out, "stamina_score", 0)).ge(0.50))
        | (_num(_safe_col(out, "front_sustain_power_score", 0)).ge(0.50))
    )
    burst_fit = (
        (_num(_safe_col(out, "burst_speed_score", 0)).ge(0.50))
        | (_num(_safe_col(out, "closer_burst_power_score", 0)).ge(0.50))
        | (_num(_safe_col(out, "flow_required_burst_score", 0)).ge(0.50))
        | (_num(_safe_col(out, "flow_close_into_pace_score", 0)).ge(0.58))
    )
    high_pace = (
        projected_pace.str.contains("pressure|high|collapse", case=False, regex=True)
        | (_num(_safe_col(out, "flow_pressure_index", 0)).ge(0.55))
        | (_num(_safe_col(out, "pace_collapse_risk", 0)).ge(0.50))
    )
    slow_front = (
        projected_pace.str.contains("slow|front|control", case=False, regex=True)
        | (_num(_safe_col(out, "flow_control_index", 0)).ge(0.55))
        | (_num(_safe_col(out, "race_shape_front_control_score", 0)).ge(0.55))
    )
    rescue_count = _num(_safe_col(out, "rescue_6to10_count", 0)).fillna(0)
    top10_strong_count = _num(_safe_col(out, "top10_strong_count", 0)).fillna(0)

    out["source_base_power_candidates"] = hp.le(out["base_heads"])
    out["source_rank3_candidates"] = hp.eq(3) & ~out["in_base_heads"]
    out["source_rank4_5_candidates"] = hp.between(4, 5, inclusive="both") & ~out["in_base_heads"]
    out["source_rescue_6to10_candidates"] = (
        hp.between(6, 10, inclusive="both")
        & (
            _bool(_safe_col(out, "rescue_6to10", False))
            | (rescue_count > 0)
            | (strong & flow)
            | shape_fit.isin(["A", "B"])
            | shape_score.ge(4)
        )
    )
    out["source_slow_front_candidates"] = hp.le(10) & front_role & (front_fit | flow | slow_front)
    out["source_high_pace_closer_candidates"] = hp.le(10) & closer_role & (closer_fit | high_pace | flow)
    out["source_sustain_candidates"] = hp.le(10) & sustain_role & (sustain_fit | shape_score.ge(4) | flow_type.str.contains("sustain|track", case=False, regex=True))
    out["source_burst_candidates"] = hp.le(10) & burst_role & (burst_fit | shape_score.ge(4) | flow_type.str.contains("burst|collapse", case=False, regex=True))
    out["source_chaos_candidates"] = (
        hp.between(4, 10, inclusive="both")
        & (
            race_chaos.ge(race_chaos.quantile(0.70))
            | need.ge(need.quantile(0.70))
            | _bool(_safe_col(out, "high_chaos_q70", False))
        )
        & (popularity.ge(4) | popularity.isna())
        & (strong | flow | shape_score.ge(3) | top10_strong_count.ge(6))
    )
    out["source_skip_candidates"] = (
        _bool(_safe_col(out, "practical_high_buy", False))
        & ~_bool(_safe_col(out, "improved_without_tuning_fixed", False))
    )
    return out


def build_candidate_table(
    runners: pd.DataFrame,
    race_matrix: pd.DataFrame,
    proxy_races: pd.DataFrame | None = None,
    days: pd.DataFrame | None = None,
) -> CandidateGenerationResult:
    base = prepare_candidate_base(runners, race_matrix, proxy_races=proxy_races, days=days)
    flagged = add_candidate_source_flags(base)
    source_cols = [f"source_{name}" for name in CANDIDATE_SOURCES]
    candidate_mask = flagged[source_cols].any(axis=1)
    out = flagged[candidate_mask].copy()

    def flag_list(row: pd.Series) -> str:
        return "|".join(name for name in CANDIDATE_SOURCES if bool(row[f"source_{name}"]))

    out["candidate_source_flags"] = out.apply(flag_list, axis=1)
    out["candidate_source_count"] = out[source_cols].sum(axis=1).astype(int)
    out["candidate_type"] = np.select(
        [
            out["source_base_power_candidates"],
            out["source_rescue_6to10_candidates"],
            out["source_chaos_candidates"],
            out["source_rank3_candidates"] | out["source_rank4_5_candidates"],
            out["source_slow_front_candidates"] | out["source_high_pace_closer_candidates"],
            out["source_sustain_candidates"] | out["source_burst_candidates"],
            out["source_skip_candidates"],
        ],
        ["base_power", "rescue", "chaos", "rank_leak", "scenario_flow", "shape_expert", "skip_signal"],
        default="other",
    )

    preferred = [
        "date",
        "race_id",
        "race_year",
        "horse_id",
        "horse_name",
        "candidate_source_flags",
        "candidate_source_count",
        "candidate_type",
        "in_base_heads",
        "base_heads",
        "horse_power_rank",
        "popularity",
        "odds",
        "strong_win_path",
        "flow_path_signal",
        "rescue_6to10",
        "race_shape_fit",
        "race_shape_fit_score",
        "primary_running_role",
        "flow_win_path_type",
        "projected_pace_type",
        "surface",
        "distance",
        "distance_group",
        "field_size",
        "race_level_chaos_score",
        "race_need4plus_risk_score",
        "difficulty_score",
        "outside10_danger_count",
        "top5_strong_count",
        "top10_strong_count",
        "rescue_6to10_count",
        "top5_signal_mean",
        "top10_signal_mean",
        "race_precover_proxy",
        "improved_without_tuning_fixed",
        "practical_high_buy",
        *source_cols,
    ]
    extra = [
        c
        for c in [
            "horse_power_score",
            "surface_distance_fit_score",
            "running_power_score",
            "reproducibility_score",
            "longshot_viability_score",
            "uncertainty_score",
            "pace_interaction_score",
            "advantage_disadvantage_score",
            "system_candidate_score",
            "flow_win_path_score",
            "flow_win_path_v2_score",
            "flow_front_hold_score",
            "flow_close_into_pace_score",
            "flow_track_lap_score",
            "flow_finish_enough_score",
            "flow_foot_shortage_risk",
            "flow_pressure_index",
            "flow_control_index",
            "pace_collapse_risk",
            "burst_speed_score",
            "stamina_score",
            "front_sustain_power_score",
            "closer_burst_power_score",
        ]
        if c in out.columns
    ]
    ordered = [c for c in preferred + extra if c in out.columns]
    out = out[ordered].sort_values(["date", "race_id", "horse_power_rank", "horse_id"]).reset_index(drop=True)
    recall = evaluate_candidate_source_recall(out, flagged)
    return CandidateGenerationResult(candidate_table=out, source_recall=recall)


def evaluate_candidate_source_recall(candidate_table: pd.DataFrame, all_runners: pd.DataFrame) -> pd.DataFrame:
    winners = all_runners[_bool(all_runners["is_winner"])].copy()
    rows: list[dict[str, Any]] = []
    all_candidate_keys = set(zip(candidate_table["race_id"].astype(str), candidate_table["horse_id"].astype(str)))
    for source in CANDIDATE_SOURCES + ["any_candidate"]:
        if source == "any_candidate":
            cand = candidate_table
        else:
            col = f"source_{source}"
            cand = candidate_table[candidate_table[col].astype(bool)] if col in candidate_table.columns else candidate_table.iloc[0:0]
        keys = set(zip(cand["race_id"].astype(str), cand["horse_id"].astype(str)))
        capture = winners.apply(lambda r: (str(r["race_id"]), str(r["horse_id"])) in keys, axis=1)
        rank = _num(winners["horse_power_rank"])
        rank4_10 = rank.between(4, 10, inclusive="both")
        outside10 = rank.gt(10)
        races = cand.groupby("race_id")["horse_id"].nunique() if not cand.empty else pd.Series(dtype=float)
        rows.append(
            {
                "candidate_source": source,
                "candidate_rows": int(len(cand)),
                "candidate_races": int(cand["race_id"].nunique()) if not cand.empty else 0,
                "avg_candidates_per_race": float(races.mean()) if len(races) else 0.0,
                "max_candidates_per_race": int(races.max()) if len(races) else 0,
                "winner_recall": float(capture.mean()) if len(capture) else np.nan,
                "winner_captured": int(capture.sum()),
                "winner_total": int(len(winners)),
                "rank4_10_winner_recall": float(capture[rank4_10].mean()) if int(rank4_10.sum()) else np.nan,
                "rank4_10_winner_captured": int(capture[rank4_10].sum()) if int(rank4_10.sum()) else 0,
                "rank4_10_winner_total": int(rank4_10.sum()),
                "outside10_winner_recall": float(capture[outside10].mean()) if int(outside10.sum()) else np.nan,
                "outside10_winner_captured": int(capture[outside10].sum()) if int(outside10.sum()) else 0,
                "outside10_winner_total": int(outside10.sum()),
                "share_of_all_candidate_rows": float(len(cand) / len(candidate_table)) if len(candidate_table) else np.nan,
            }
        )
    base_keys = set(
        zip(
            candidate_table.loc[candidate_table["source_base_power_candidates"], "race_id"].astype(str),
            candidate_table.loc[candidate_table["source_base_power_candidates"], "horse_id"].astype(str),
        )
    )
    non_base_added = len(all_candidate_keys - base_keys)
    rows.append(
        {
            "candidate_source": "non_base_increment",
            "candidate_rows": non_base_added,
            "candidate_races": int(candidate_table.loc[~candidate_table["in_base_heads"], "race_id"].nunique()),
            "avg_candidates_per_race": float(
                candidate_table.loc[~candidate_table["in_base_heads"]].groupby("race_id")["horse_id"].nunique().mean()
            ),
            "max_candidates_per_race": int(
                candidate_table.loc[~candidate_table["in_base_heads"]].groupby("race_id")["horse_id"].nunique().max()
            ),
            "winner_recall": np.nan,
            "winner_captured": np.nan,
            "winner_total": np.nan,
            "rank4_10_winner_recall": np.nan,
            "rank4_10_winner_captured": np.nan,
            "rank4_10_winner_total": np.nan,
            "outside10_winner_recall": np.nan,
            "outside10_winner_captured": np.nan,
            "outside10_winner_total": np.nan,
            "share_of_all_candidate_rows": float(non_base_added / len(candidate_table)) if len(candidate_table) else np.nan,
        }
    )
    return pd.DataFrame(rows)


def write_candidate_outputs(result: CandidateGenerationResult, out_dir: str | Path = "outputs") -> tuple[Path, Path]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    table_path = out_path / "candidate_table.parquet"
    recall_path = out_path / "candidate_source_recall.csv"
    result.candidate_table.to_parquet(table_path, index=False)
    result.source_recall.to_csv(recall_path, index=False, encoding="utf-8-sig")
    return table_path, recall_path
