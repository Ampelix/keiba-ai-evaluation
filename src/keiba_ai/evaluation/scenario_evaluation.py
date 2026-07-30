from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from keiba_ai.evaluation.common import write_structured_outputs


def _numeric_series(values: object, index: pd.Index) -> pd.Series:
    if isinstance(values, pd.Series):
        series = values.reindex(index)
    else:
        series = pd.Series(values, index=index, dtype=object)
    return pd.to_numeric(series, errors="coerce").fillna(0.0)


def _normalize_by_race(group: pd.DataFrame, values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce").fillna(0.0).clip(lower=0.0)
    total = float(numeric.sum())
    if total <= 0:
        return pd.Series(1.0 / max(len(group), 1), index=group.index, dtype=float)
    return numeric / total


def derive_scenario_conditional_probabilities(scored: pd.DataFrame, scenario_name: str) -> pd.Series:
    if scored.empty:
        return pd.Series(dtype=float)
    work = scored.reset_index(drop=True)
    base = _numeric_series(work.get("probability_active", work.get("probability", 0.0)), work.index)
    leader = _numeric_series(work.get("pace_leader_probability", 0.0), work.index)
    expected_position = _numeric_series(work.get("pace_expected_position", 0.0), work.index)
    pace_score = _numeric_series(work.get("expert_pace", 0.0), work.index)
    front = work.assign(_leader=leader).groupby("race_id", sort=False)["_leader"].rank(method="average", pct=True)
    closer = work.assign(_expected=expected_position).groupby("race_id", sort=False)["_expected"].rank(method="average", pct=True)
    front = (front.fillna(0.5) - 0.5) * 2.0
    closer = (closer.fillna(0.5) - 0.5) * 2.0
    if scenario_name in {"high_pace", "front_collapse"}:
        adjustment = 0.60 * closer - 0.50 * front + 0.25 * pace_score
    elif scenario_name in {"slow_pace", "lone_leader", "slow_sprint"}:
        adjustment = 0.55 * front - 0.45 * closer + 0.20 * pace_score
    elif scenario_name == "pace_duel":
        adjustment = 0.45 * closer - 0.35 * front + 0.15 * pace_score.abs()
    else:
        adjustment = 0.15 * pace_score + 0.10 * front - 0.05 * closer
    shifted = base * np.exp(adjustment.clip(lower=-1.5, upper=1.5))
    totals = work.assign(_shifted=shifted).groupby("race_id", sort=False)["_shifted"].transform("sum")
    counts = work.groupby("race_id", sort=False)["horse_id"].transform("count").clip(lower=1)
    normalized = (shifted / totals.clip(lower=1e-8)).where(totals > 0, 1.0 / counts)
    return pd.Series(normalized.to_numpy(dtype=float), index=scored.index, dtype=float)


def generate_scenario_evaluation(scored: pd.DataFrame, output_dir: str | Path) -> list[dict[str, object]]:
    work = scored.copy()
    scenario_probability_columns = sorted(column for column in work.columns if column.startswith("scenario_prob__"))
    rows: list[dict[str, object]] = []
    for probability_column in scenario_probability_columns:
        scenario_name = probability_column.replace("scenario_prob__", "")
        conditional = derive_scenario_conditional_probabilities(work, scenario_name)
        race_rows: list[dict[str, object]] = []
        for race_id, group in work.groupby("race_id", sort=False):
            scenario_probability = float(pd.to_numeric(group[probability_column], errors="coerce").fillna(0.0).iloc[0])
            conditional_group = pd.to_numeric(conditional.loc[group.index], errors="coerce").fillna(0.0)
            active = _numeric_series(group.get("probability_active", group.get("probability", 0.0)), group.index)
            top_horse = str(group.loc[conditional_group.idxmax(), "horse_id"])
            winner = str(group[group["is_winner"].eq(1)].iloc[0]["horse_id"])
            active_top = str(group.loc[active.idxmax(), "horse_id"])
            conflict_distance = float(0.5 * (conditional_group - active).abs().sum())
            race_rows.append(
                {
                    "race_id": race_id,
                    "scenario_probability": scenario_probability,
                    "winner_probability_under_scenario": float(conditional_group.loc[group["is_winner"].eq(1)].iloc[0]),
                    "scenario_top_probability": float(conditional_group.max()),
                    "top_choice_hit": int(top_horse == winner),
                    "top_choice_changed": int(top_horse != active_top),
                    "conflict_distance": conflict_distance,
                }
            )
        frame = pd.DataFrame(race_rows)
        conflict_rate = float(frame["conflict_distance"].mean()) if not frame.empty else 0.0
        miss_cases = frame.loc[frame["top_choice_hit"].eq(0) & frame["scenario_probability"].gt(frame["scenario_probability"].median() if not frame.empty else 0.0), "race_id"].astype(str).tolist()[:5]
        rows.append(
            {
                "scenario_name": scenario_name,
                "scenario_frequency_predicted": float(frame["scenario_probability"].mean()) if not frame.empty else 0.0,
                "scenario_win_probability_mass": float(frame["scenario_top_probability"].mean()) if not frame.empty else 0.0,
                "scenario_conditional_variance": float(frame["winner_probability_under_scenario"].var(ddof=0)) if len(frame) >= 2 else 0.0,
                "scenario_top_choice_hit_rate": None,
                "scenario_sensitivity_vs_hit": None,
                "scenario_conflict_rate": conflict_rate,
                "top_choice_changed_by_scenario": float(frame["top_choice_changed"].mean()) if not frame.empty else 0.0,
                "scenario_miss_cases": ",".join(miss_cases),
                "true_scenario_accuracy": None,
                "evaluation_status": "labels_unavailable",
                "dummy_evaluation": False,
                "note": "true scenario labels unavailable; hit_rate and accuracy are suppressed and scenario conflict is distributional-only",
            }
        )
    frame = pd.DataFrame(rows)
    if not frame.empty:
        conflict_unique = int(frame["scenario_conflict_rate"].nunique(dropna=True)) if "scenario_conflict_rate" in frame.columns else 0
        mass_unique = int(frame["scenario_win_probability_mass"].nunique(dropna=True)) if "scenario_win_probability_mass" in frame.columns else 0
        conditional_unique = int(frame["scenario_conditional_variance"].nunique(dropna=True)) if "scenario_conditional_variance" in frame.columns else 0
        derived_conditionals = pd.DataFrame(
            {
                row["scenario_name"]: derive_scenario_conditional_probabilities(work, str(row["scenario_name"]))
                for row in rows
            }
        ) if rows else pd.DataFrame()
        identical_conditionals = bool((derived_conditionals.nunique(axis=1) <= 1).all()) if not derived_conditionals.empty else False
        dummy = (conflict_unique <= 1 and mass_unique <= 1 and conditional_unique <= 1) or identical_conditionals
        if dummy:
            frame["evaluation_status"] = "fail_dummy_evaluation"
            frame["dummy_evaluation"] = True
            frame["note"] = "true labels unavailable and scenario diagnostics or conditional probabilities are constant across scenarios"
        rows = frame.to_dict(orient="records")
    output_root = Path(output_dir)
    write_structured_outputs(
        rows,
        output_root,
        "scenario_evaluation",
        "Scenario Evaluation",
        summary_lines=[
            "true scenario labels unavailable; scenario accuracy and hit_rate are not emitted as evaluation metrics",
            "constant diagnostic outputs across scenarios are marked as fail_dummy_evaluation",
        ],
    )
    shutil.copyfile(output_root / "scenario_evaluation.md", output_root / "scenario_report.md")
    shutil.copyfile(output_root / "scenario_evaluation.html", output_root / "scenario_report.html")
    return rows
