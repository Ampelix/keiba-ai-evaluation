from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from keiba_ai.review_ai.common import (
    dump_json,
    load_artifact_frame,
    review_root,
    save_artifact_frame,
)
from keiba_ai.review_ai.race_class_normalization import build_race_class_map
from keiba_ai.review_ai.schemas import ReviewLabel


def _horse_role_label(row: pd.Series) -> str:
    leader = pd.to_numeric(pd.Series([row.get("pace_leader_probability")]), errors="coerce").iloc[0]
    closing = pd.to_numeric(pd.Series([row.get("pace_closing_setup_probability")]), errors="coerce").iloc[0]
    if pd.notna(leader) and leader >= 0.6:
        return "front_runner"
    if pd.notna(closing) and closing >= 0.6:
        return "closer"
    return "stalker_or_unknown"


def _condition_fit_label(row: pd.Series) -> str:
    score = pd.to_numeric(pd.Series([row.get("horse_condition_match_score")]), errors="coerce").iloc[0]
    if pd.isna(score):
        return "unknown"
    if score >= 0.55:
        return "favorable"
    if score >= 0.40:
        return "neutral"
    return "adverse"


def _race_archetype(winner: pd.Series, race_rows: pd.DataFrame) -> str:
    popularity = pd.to_numeric(pd.Series([winner.get("popularity")]), errors="coerce").iloc[0]
    market_rank = pd.to_numeric(pd.Series([winner.get("market_rank")]), errors="coerce").iloc[0]
    no_market_rank = pd.to_numeric(pd.Series([winner.get("no_market_rank")]), errors="coerce").iloc[0]
    field_size = pd.to_numeric(pd.Series([winner.get("field_size")]), errors="coerce").iloc[0]
    if pd.notna(popularity) and popularity <= 3 and pd.notna(market_rank) and market_rank <= 3:
        return "favorite_stable"
    if pd.notna(market_rank) and market_rank <= 3 and pd.notna(no_market_rank) and no_market_rank > 5:
        return "market_dominant"
    if pd.notna(no_market_rank) and no_market_rank <= 3 and pd.notna(market_rank) and market_rank > 5:
        return "no_market_opportunity"
    if pd.notna(popularity) and popularity >= 7 and pd.notna(market_rank) and market_rank > 5:
        return "upset"
    if pd.notna(field_size) and field_size <= 10 and race_rows["active_rank"].max() <= 5:
        return "small_field_obvious"
    if pd.notna(field_size) and field_size >= 16:
        return "large_field_uncertain"
    if pd.notna(winner.get("pace_closing_setup_probability")) and float(winner["pace_closing_setup_probability"]) >= 0.65:
        return "closer_friendly_like"
    if pd.notna(winner.get("pace_leader_probability")) and float(winner["pace_leader_probability"]) >= 0.65:
        return "front_running_like"
    return "unknown"


def _winner_win_path(row: pd.Series) -> str:
    if not bool(row.get("is_winner", False)):
        return "unknown"
    if pd.to_numeric(pd.Series([row.get("no_market_rank")]), errors="coerce").iloc[0] <= 3:
        if pd.to_numeric(pd.Series([row.get("horse_condition_match_score")]), errors="coerce").iloc[0] >= 0.55:
            return "condition_match"
        return "ability_superior"
    if pd.to_numeric(pd.Series([row.get("market_rank")]), errors="coerce").iloc[0] <= 3 and pd.to_numeric(pd.Series([row.get("no_market_rank")]), errors="coerce").iloc[0] > 5:
        return "market_only_signal"
    if pd.to_numeric(pd.Series([row.get("horse_distance_band_top3_rate_prior")]), errors="coerce").iloc[0] >= 0.55:
        return "distance_match"
    if pd.to_numeric(pd.Series([row.get("horse_surface_top3_rate_prior")]), errors="coerce").iloc[0] >= 0.55:
        return "surface_match"
    if pd.to_numeric(pd.Series([row.get("horse_going_top3_rate_prior")]), errors="coerce").iloc[0] >= 0.55:
        return "going_match"
    if pd.to_numeric(pd.Series([row.get("horse_freshness_top3_rate_prior")]), errors="coerce").iloc[0] >= 0.55:
        return "freshness_or_rotation"
    return "unknown"


def _previsible_level(row: pd.Series) -> str:
    no_market_rank = pd.to_numeric(pd.Series([row.get("no_market_rank")]), errors="coerce").iloc[0]
    market_rank = pd.to_numeric(pd.Series([row.get("market_rank")]), errors="coerce").iloc[0]
    if pd.notna(no_market_rank) and no_market_rank <= 3:
        return "high"
    if pd.notna(no_market_rank) and no_market_rank <= 5:
        return "medium"
    if pd.notna(market_rank) and market_rank <= 3 and (pd.isna(no_market_rank) or no_market_rank > 5):
        return "low"
    if pd.notna(market_rank) and market_rank > 8 and (pd.isna(no_market_rank) or no_market_rank > 8):
        return "impossible_or_noise"
    return "unknown"


def _missing_signal_type(row: pd.Series) -> str:
    if pd.isna(row.get("track_same_day_front_bias")) and pd.isna(row.get("track_inside_bias")):
        return "track_bias_missing"
    if pd.isna(row.get("horse_recent_speed_proxy_mean")):
        return "sectionals_missing"
    if pd.isna(row.get("form_recent_pace_load")):
        return "current_form_missing"
    return "none"


def _no_market_failure_mode(row: pd.Series) -> str:
    no_market_rank = pd.to_numeric(pd.Series([row.get("no_market_rank")]), errors="coerce").iloc[0]
    market_rank = pd.to_numeric(pd.Series([row.get("market_rank")]), errors="coerce").iloc[0]
    no_market_prob = pd.to_numeric(pd.Series([row.get("probability_no_market")]), errors="coerce").iloc[0]
    active_rank = pd.to_numeric(pd.Series([row.get("active_rank")]), errors="coerce").iloc[0]
    if not bool(row.get("is_winner", False)):
        return "unknown"
    if pd.notna(no_market_rank) and no_market_rank == 1:
        return "no_market_hit"
    if pd.notna(no_market_rank) and no_market_rank <= 3 and pd.notna(active_rank) and active_rank > 1:
        return "top_choice_lost_but_top3_hit"
    if pd.notna(no_market_rank) and no_market_rank > 5:
        if pd.notna(market_rank) and market_rank <= 3:
            return "market_only_information"
        if pd.to_numeric(pd.Series([row.get("horse_condition_match_score")]), errors="coerce").iloc[0] < 0.35:
            return "suitability_missing"
        if pd.to_numeric(pd.Series([row.get("pace_front_runner_count")]), errors="coerce").iloc[0] >= 4:
            return "pace_structure_missing"
        return "under_ranked_winner"
    if pd.notna(no_market_prob) and no_market_prob < 0.03:
        return "winner_low_probability"
    return "unknown"


def _market_gap_reason(row: pd.Series) -> str:
    if not bool(row.get("is_winner", False)):
        return "not_market_advantage"
    if not _is_market_gap_case(row):
        return "not_market_advantage"
    missing = _missing_signal_type(row)
    if missing == "sectionals_missing" and pd.to_numeric(pd.Series([row.get("pace_front_runner_count")]), errors="coerce").iloc[0] >= 4:
        return "sectionals_missing"
    if missing == "track_bias_missing" and pd.to_numeric(pd.Series([row.get("track_same_day_front_bias")]), errors="coerce").isna().iloc[0]:
        return "track_bias_missing"
    if missing == "current_form_missing" and pd.isna(pd.to_numeric(pd.Series([row.get("horse_recent_form_trend")]), errors="coerce").iloc[0]):
        return "current_form_missing"
    if pd.to_numeric(pd.Series([row.get("horse_condition_match_score")]), errors="coerce").iloc[0] < 0.35:
        return "condition_suitability_missing"
    if pd.to_numeric(pd.Series([row.get("pace_front_runner_count")]), errors="coerce").iloc[0] >= 4:
        return "pace_structure_missing"
    if pd.to_numeric(pd.Series([row.get("horse_freshness_top3_rate_prior")]), errors="coerce").iloc[0] >= 0.55:
        return "rotation_freshness_missing"
    if pd.to_numeric(pd.Series([row.get("horse_class_level_top3_rate_prior")]), errors="coerce").iloc[0] < 0.25:
        return "class_transition_missing"
    if pd.isna(row.get("race_class_normalized")) or str(row.get("race_class_normalized")) == "unknown":
        return "data_quality_issue"
    return "no_market_structural_underfit"


def _is_market_gap_case(row: pd.Series) -> bool:
    if not bool(row.get("is_winner", False)):
        return False
    market_rank = pd.to_numeric(pd.Series([row.get("market_rank")]), errors="coerce").iloc[0]
    no_market_rank = pd.to_numeric(pd.Series([row.get("no_market_rank")]), errors="coerce").iloc[0]
    market_prob = pd.to_numeric(pd.Series([row.get("market_probability")]), errors="coerce").iloc[0]
    no_market_prob = pd.to_numeric(pd.Series([row.get("no_market_probability")]), errors="coerce").iloc[0]
    rank_gap = (no_market_rank - market_rank) if pd.notna(no_market_rank) and pd.notna(market_rank) else None
    prob_gap = (market_prob - no_market_prob) if pd.notna(market_prob) and pd.notna(no_market_prob) else None
    return bool(
        (pd.notna(market_rank) and market_rank <= 3 and pd.notna(no_market_rank) and no_market_rank > 5)
        or (rank_gap is not None and rank_gap >= 3)
        or (prob_gap is not None and prob_gap >= 0.12)
    )


def _winner_gap_severity(row: pd.Series) -> str:
    if not _is_market_gap_case(row):
        return "none"
    rank_gap = pd.to_numeric(pd.Series([row.get("market_no_market_rank_gap")]), errors="coerce").iloc[0]
    prob_gap = pd.to_numeric(pd.Series([row.get("market_no_market_prob_gap")]), errors="coerce").iloc[0]
    rank_gap = abs(rank_gap) if pd.notna(rank_gap) else 0
    prob_gap = abs(prob_gap) if pd.notna(prob_gap) else 0
    if rank_gap >= 8 or prob_gap >= 0.35:
        return "severe"
    if rank_gap >= 5 or prob_gap >= 0.20:
        return "moderate"
    return "mild"


def _gap_case_reason(row: pd.Series) -> str:
    if not _is_market_gap_case(row):
        return "not_gap_case"
    reason = _market_gap_reason(row)
    return reason if reason != "not_market_advantage" else "unknown"


def generate_review_labels(output_dir: str | Path) -> pd.DataFrame:
    out_root = review_root(output_dir)
    review = load_artifact_frame(out_root, "review_dataset_v1", low_memory=False)
    profile = load_artifact_frame(out_root, "horse_profile_features_v1", low_memory=False)
    race_class_map = build_race_class_map(out_root)
    frame = review.merge(profile, on=["race_id", "horse_id"], how="left")
    frame = frame.merge(race_class_map, on="race_id", how="left")
    frame["race_class_raw"] = frame["race_class_raw"].fillna(frame["race_class"])
    frame["race_class_normalized"] = frame["race_class_normalized"].fillna("unknown")
    race_archetypes: dict[str, str] = {}
    for race_id, group in frame.groupby("race_id", sort=False):
        winner = group.sort_values(["is_winner", "finish_position"], ascending=[False, True]).iloc[0]
        race_archetypes[str(race_id)] = _race_archetype(winner, group)
    frame["race_archetype_posthoc"] = frame["race_id"].map(race_archetypes).fillna("unknown")
    frame["winner_win_path_label"] = frame.apply(_winner_win_path, axis=1)
    frame["horse_role_label"] = frame.apply(_horse_role_label, axis=1)
    frame["condition_fit_label"] = frame.apply(_condition_fit_label, axis=1)
    frame["previsible_level"] = frame.apply(_previsible_level, axis=1)
    frame["missing_signal_type"] = frame.apply(_missing_signal_type, axis=1)
    frame["no_market_failure_mode"] = frame.apply(_no_market_failure_mode, axis=1)
    frame["market_gap_reason"] = frame.apply(_market_gap_reason, axis=1)
    frame["is_market_gap_case"] = frame.apply(_is_market_gap_case, axis=1)
    frame["gap_case_reason"] = frame.apply(_gap_case_reason, axis=1)
    frame["winner_gap_severity"] = frame.apply(_winner_gap_severity, axis=1)
    frame["no_market_under_ranked_winner"] = (
        frame["is_winner"].astype(bool)
        & pd.to_numeric(frame["no_market_rank"], errors="coerce").gt(5)
    )
    frame["market_helped_winner"] = (
        frame["is_winner"].astype(bool)
        & pd.to_numeric(frame["market_rank"], errors="coerce").le(3)
        & frame["is_market_gap_case"].astype(bool)
    )
    frame["review_confidence"] = (
        1.0
        - pd.to_numeric(frame["horse_profile_uncertainty"], errors="coerce").fillna(1.0) * 0.5
        - frame["missing_signal_type"].ne("none").astype(float) * 0.2
    ).clip(lower=0.1, upper=0.95)
    frame["review_uncertainty_reason"] = frame["missing_signal_type"].where(frame["missing_signal_type"].ne("none"), "rule_based_v1")
    frame["label_source"] = "rule_based_v1"
    frame["uses_postrace_info"] = True
    frame["allowed_as_training_label"] = True
    frame["allowed_as_prerace_feature"] = False
    columns = list(ReviewLabel.model_fields)
    labels = frame.reindex(columns=columns).copy()
    save_artifact_frame(labels, out_root, "review_labels_v1")
    coverage = pd.DataFrame(
        [
            {"label_name": column, "coverage": float(labels[column].notna().mean())}
            for column in [
                "race_archetype_posthoc",
                "winner_win_path_label",
                "condition_fit_label",
                "previsible_level",
                "no_market_failure_mode",
                "market_gap_reason",
                "is_market_gap_case",
                "gap_case_reason",
                "winner_gap_severity",
                "missing_signal_type",
            ]
        ]
    )
    save_artifact_frame(coverage, out_root, "review_label_coverage_v1")
    gap_breakdown = (
        labels.loc[labels["is_market_gap_case"].astype(bool)]
        .groupby("gap_case_reason", dropna=False)
        .size()
        .reset_index(name="case_count")
        .sort_values("case_count", ascending=False)
    )
    save_artifact_frame(gap_breakdown, out_root, "market_gap_reason_breakdown_v1")
    dump_json(out_root / "market_gap_reason_breakdown_v1.json", gap_breakdown.to_dict(orient="records"))
    return labels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="artifacts/review_ai_v1")
    args = parser.parse_args()
    labels = generate_review_labels(args.output_dir)
    print({"review_label_coverage": float(labels["race_archetype_posthoc"].notna().mean())})


if __name__ == "__main__":
    main()
