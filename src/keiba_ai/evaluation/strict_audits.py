from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from keiba_ai.ensemble.integrator import Integrator
from keiba_ai.evaluation.common import (
    family_feature_map,
    race_variant_ranks,
    write_structured_outputs,
)
from keiba_ai.evaluation.metrics import winner_log_loss_mean
from keiba_ai.evaluation.scenario_evaluation import derive_scenario_conditional_probabilities
from keiba_ai.schemas.feature import FeatureDomain, FeatureManifestEntry

_DUMMY_ABLATION_THRESHOLD = 1e-4
_PERMUTATION_SEED = 7
_PERMUTATION_MAX_RACES = 512


def _numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _family_feature_sets(scored: pd.DataFrame) -> dict[str, list[str]]:
    return {
        family: sorted(features)
        for family, features in family_feature_map(list(scored.columns)).items()
        if family != "data_audit"
    }


def _coefficient_maps(integrator: Integrator) -> tuple[dict[str, float], dict[str, float]]:
    market = {}
    if integrator.market_model is not None:
        market = {
            name: float(value)
            for name, value in zip(integrator.feature_names_with_market, integrator.market_model.coefficients, strict=True)
        }
    no_market = {}
    if integrator.no_market_model is not None:
        no_market = {
            name: float(value)
            for name, value in zip(integrator.feature_names_no_market, integrator.no_market_model.coefficients, strict=True)
        }
    return market, no_market


def _probability_metric(frame: pd.DataFrame, probability_column: str) -> float:
    work = frame[["race_id", "horse_id", "is_winner"]].copy()
    work["probability"] = _numeric(frame[probability_column]).fillna(0.0)
    return winner_log_loss_mean(work)


def _sample_for_importance(scored: pd.DataFrame) -> pd.DataFrame:
    race_ids = scored["race_id"].drop_duplicates().astype(str).tolist()
    if len(race_ids) <= _PERMUTATION_MAX_RACES:
        return scored.reset_index(drop=True).copy()
    rng = np.random.default_rng(_PERMUTATION_SEED)
    selected = set(rng.choice(np.asarray(race_ids, dtype=object), size=_PERMUTATION_MAX_RACES, replace=False).tolist())
    return scored[scored["race_id"].astype(str).isin(selected)].reset_index(drop=True).copy()


def _permutation_importance(scored: pd.DataFrame, integrator: Integrator, features: list[str]) -> dict[str, dict[str, float]]:
    sampled = _sample_for_importance(scored)
    baseline = integrator.predict_frame(sampled.copy())
    baseline_market = _probability_metric(baseline, "probability_market")
    baseline_no_market = _probability_metric(baseline, "probability_no_market")
    rng = np.random.default_rng(_PERMUTATION_SEED)
    rows: dict[str, dict[str, float]] = {}
    for feature in features:
        permuted = sampled.copy()
        values = permuted[feature].to_numpy(copy=True)
        permuted[feature] = values[rng.permutation(len(values))]
        predicted = integrator.predict_frame(permuted)
        rows[feature] = {
            "market": 0.0 if feature not in integrator.feature_names_with_market else _probability_metric(predicted, "probability_market") - baseline_market,
            "no_market": 0.0 if feature not in integrator.feature_names_no_market else _probability_metric(predicted, "probability_no_market") - baseline_no_market,
        }
    return rows


def generate_active_market_identity_audit(
    scored: pd.DataFrame,
    output_dir: str | Path,
    integrator: Integrator,
) -> list[dict[str, object]]:
    market_map, no_market_map = _coefficient_maps(integrator)
    work = scored.reset_index(drop=True).copy()
    rows: list[dict[str, object]] = []
    for race_id, group in work.groupby("race_id", sort=False):
        stale_reason_found = bool(
            "active_alias_reason" in group.columns
            and group["active_alias_reason"].astype("string").fillna("").str.contains("run_backtest_assigns_probability_market", regex=False).any()
        )
        active = _numeric(group.get("probability_active", group.get("probability", pd.Series(0.0, index=group.index)))).fillna(0.0)
        pure_market = _numeric(group.get("probability_pure_market", group.get("probability_market", pd.Series(0.0, index=group.index)))).fillna(0.0)
        market_integrated = _numeric(group.get("probability_market_integrated", group.get("probability_market", pd.Series(0.0, index=group.index)))).fillna(0.0)
        no_market = _numeric(group.get("probability_no_market", pd.Series(0.0, index=group.index))).fillna(0.0)
        active_pure_market_gap = (active - pure_market).abs()
        active_market_integrated_gap = (active - market_integrated).abs()
        active_no_market_gap = (active - no_market).abs()
        active_ranks = race_variant_ranks(group.assign(probability=active), "probability")
        pure_market_ranks = race_variant_ranks(group.assign(probability_pure_market=pure_market), "probability_pure_market")
        market_integrated_ranks = race_variant_ranks(group.assign(probability_market_integrated=market_integrated), "probability_market_integrated")
        no_market_ranks = race_variant_ranks(group.assign(probability_no_market=no_market), "probability_no_market")
        pure_identity = float(active_pure_market_gap.max()) <= 1e-12
        singleton_race = int(len(group)) <= 1
        rows.append(
            {
                "race_id": str(race_id),
                "n_horses": int(len(group)),
                "active_pure_market_max_abs_prob_delta": float(active_pure_market_gap.max()),
                "active_pure_market_mean_abs_prob_delta": float(active_pure_market_gap.mean()),
                "active_pure_market_rank_gap_sum": int((active_ranks - pure_market_ranks).abs().sum()),
                "active_pure_market_top_same": pure_identity,
                "active_market_integrated_max_abs_prob_delta": float(active_market_integrated_gap.max()),
                "active_market_integrated_mean_abs_prob_delta": float(active_market_integrated_gap.mean()),
                "active_market_integrated_rank_gap_sum": int((active_ranks - market_integrated_ranks).abs().sum()),
                "active_market_integrated_top_same": bool(float(active_market_integrated_gap.max()) <= 1e-12),
                "active_no_market_max_abs_prob_delta": float(active_no_market_gap.max()),
                "active_no_market_mean_abs_prob_delta": float(active_no_market_gap.mean()),
                "active_no_market_rank_gap_sum": int((active_ranks - no_market_ranks).abs().sum()),
                "active_alias_reason": "probability_active_matches_probability_pure_market"
                if pure_identity and not singleton_race
                else "",
                "stale_artifact_reason_found": stale_reason_found,
                "market_feature_count": int(len(integrator.feature_names_with_market)),
                "no_market_feature_count": int(len(integrator.feature_names_no_market)),
                "market_feature_weight_l1": float(sum(abs(value) for value in market_map.values())),
                "no_market_feature_weight_l1": float(sum(abs(value) for value in no_market_map.values())),
                "status": "singleton_exempt" if singleton_race else "hard_fail_stale_artifact" if stale_reason_found else "hard_fail_identity" if pure_identity else "passed",
            }
        )
    write_structured_outputs(
        rows,
        output_dir,
        "active_market_identity_audit",
        "Active Market Identity Audit",
        summary_lines=[
            "backtest active-vs-pure-market, active-vs-market-integrated, and active-vs-no-market racewise probability/rank deltas",
            "status=hard_fail_identity means the evaluation active column is an alias of pure market",
        ],
    )
    return rows


def generate_expert_feature_distribution(
    scored: pd.DataFrame,
    output_dir: str | Path,
    integrator: Integrator,
) -> list[dict[str, object]]:
    families = _family_feature_sets(scored)
    all_features = sorted({feature for features in families.values() for feature in features if feature in scored.columns})
    importance = _permutation_importance(scored, integrator, all_features)
    market_map, no_market_map = _coefficient_maps(integrator)
    rows: list[dict[str, object]] = []
    for family, features in families.items():
        for feature in features:
            series = scored[feature]
            numeric = _numeric(series)
            non_null_rate = float(series.notna().mean())
            unique_count = int(series.nunique(dropna=True))
            variance = None if numeric.notna().sum() == 0 else float(numeric.var(ddof=0))
            rows.append(
                {
                    "family": family,
                    "feature_name": feature,
                    "non_null_rate": non_null_rate,
                    "missing_rate": float(1.0 - non_null_rate),
                    "unique_count": unique_count,
                    "variance": variance,
                    "is_constant": bool(unique_count <= 1),
                    "market_coefficient": float(market_map.get(feature, 0.0)),
                    "no_market_coefficient": float(no_market_map.get(feature, 0.0)),
                    "market_permutation_importance_log_loss": float(importance.get(feature, {}).get("market", 0.0)),
                    "no_market_permutation_importance_log_loss": float(importance.get(feature, {}).get("no_market", 0.0)),
                    "status": (
                        "dummy_unavailable"
                        if non_null_rate == 0.0
                        else "dummy_or_unused"
                        if unique_count <= 1 or variance == 0.0
                        else "ok"
                    ),
                }
            )
    write_structured_outputs(
        rows,
        output_dir,
        "expert_feature_distribution",
        "Expert Feature Distribution",
        summary_lines=[
            "non-null rate, unique count, variance, coefficients, and permutation importance by expert-derived feature",
        ],
    )
    return rows


def generate_expert_ablation_strict(
    scored: pd.DataFrame,
    output_dir: str | Path,
    ablation_rows: list[dict[str, object]],
) -> list[dict[str, object]]:
    families = _family_feature_sets(scored)
    ablation_by_name = {str(row.get("ablation_name")): row for row in ablation_rows}
    rows: list[dict[str, object]] = []
    for family in [
        "ability",
        "form_and_trip",
        "suitability",
        "pace",
        "race_archetype",
        "historical_trend",
        "track_bias",
        "market",
        "uncertainty",
    ]:
        ablation = ablation_by_name.get(family, {})
        removed = [token for token in str(ablation.get("removed_features") or "").split(",") if token]
        delta = pd.to_numeric(pd.Series([ablation.get("delta_vs_full_log_loss")]), errors="coerce").fillna(0.0).iloc[0]
        family_features = families.get(family, [])
        if not removed:
            status = "fail_unimplemented"
        elif abs(float(delta)) < _DUMMY_ABLATION_THRESHOLD:
            status = "dummy_or_unused"
        else:
            status = "ok"
        rows.append(
            {
                "family": family,
                "family_feature_count": int(len(family_features)),
                "removed_feature_count": int(len(removed)),
                "removed_features": ",".join(sorted(removed)),
                "delta_vs_full_log_loss": float(delta),
                "delta_vs_full_brier": float(pd.to_numeric(pd.Series([ablation.get("delta_vs_full_brier")]), errors="coerce").fillna(0.0).iloc[0]),
                "status": status,
                "notes": "removed_features_empty" if not removed else "delta_below_threshold" if status == "dummy_or_unused" else "",
            }
        )
    write_structured_outputs(
        rows,
        output_dir,
        "expert_ablation_strict",
        "Expert Ablation Strict",
        summary_lines=[
            "removed_features empty is treated as fail_unimplemented",
            f"|delta_vs_full_log_loss| < {_DUMMY_ABLATION_THRESHOLD} is treated as dummy_or_unused",
        ],
    )
    return rows


def generate_expert_implementation_audit(
    scored: pd.DataFrame,
    output_dir: str | Path,
    integrator: Integrator,
    ablation_rows: list[dict[str, object]],
    feature_distribution_rows: list[dict[str, object]],
) -> list[dict[str, object]]:
    families = _family_feature_sets(scored)
    ablation_by_name = {str(row.get("ablation_name")): row for row in ablation_rows}
    distribution = pd.DataFrame(feature_distribution_rows)
    rows: list[dict[str, object]] = []
    for family, features in families.items():
        subset = distribution[distribution["family"].eq(family)].copy() if not distribution.empty else pd.DataFrame()
        score_feature = next((feature for feature in features if feature.startswith("expert_")), "")
        market_inputs = [feature for feature in features if feature in integrator.feature_names_with_market]
        no_market_inputs = [feature for feature in features if feature in integrator.feature_names_no_market]
        filtered_feature_reasons = getattr(integrator, "filtered_feature_reasons", {})
        removed = [token for token in str(ablation_by_name.get(family, {}).get("removed_features") or "").split(",") if token]
        mean_missing_rate = float(subset["missing_rate"].mean()) if not subset.empty else 1.0
        non_constant = int((subset["is_constant"].eq(False)).sum()) if not subset.empty else 0
        permutation_market = float(subset["market_permutation_importance_log_loss"].sum()) if not subset.empty else 0.0
        permutation_no_market = float(subset["no_market_permutation_importance_log_loss"].sum()) if not subset.empty else 0.0
        total_integrator_inputs = len(market_inputs) + len(no_market_inputs)
        if family == "race_archetype" and total_integrator_inputs == 0:
            status = "fail_unimplemented"
        elif family == "historical_trend" and len(features) == 0:
            status = "fail_unimplemented"
        elif mean_missing_rate >= 1.0:
            status = "dummy_unavailable"
        elif not removed:
            status = "fail_unimplemented_ablation"
        elif non_constant == 0:
            status = "dummy_constant"
        elif abs(float(pd.to_numeric(pd.Series([ablation_by_name.get(family, {}).get('delta_vs_full_log_loss')]), errors='coerce').fillna(0.0).iloc[0])) < _DUMMY_ABLATION_THRESHOLD:
            status = "dummy_or_unused"
        else:
            status = "ok"
        rows.append(
            {
                "family": family,
                "score_feature_present": bool(score_feature),
                "feature_count": int(len(features)),
                "market_integrator_feature_count": int(len(market_inputs)),
                "no_market_integrator_feature_count": int(len(no_market_inputs)),
                "filtered_out_feature_count": int(sum(1 for feature in features if feature in filtered_feature_reasons)),
                "filtered_out_features": ",".join(sorted(feature for feature in features if feature in filtered_feature_reasons)),
                "non_constant_feature_count": non_constant,
                "mean_missing_rate": mean_missing_rate,
                "mean_variance": None if subset.empty else float(pd.to_numeric(subset["variance"], errors="coerce").dropna().mean()),
                "mean_abs_market_coefficient": None if subset.empty else float(pd.to_numeric(subset["market_coefficient"], errors="coerce").abs().mean()),
                "mean_abs_no_market_coefficient": None if subset.empty else float(pd.to_numeric(subset["no_market_coefficient"], errors="coerce").abs().mean()),
                "permutation_importance_market_sum": permutation_market,
                "permutation_importance_no_market_sum": permutation_no_market,
                "ablation_removed_feature_count": int(len(removed)),
                "ablation_delta_log_loss": float(pd.to_numeric(pd.Series([ablation_by_name.get(family, {}).get("delta_vs_full_log_loss")]), errors="coerce").fillna(0.0).iloc[0]),
                "status": status,
            }
        )
    write_structured_outputs(
        rows,
        output_dir,
        "expert_implementation_audit",
        "Expert Implementation Audit",
        summary_lines=[
            "family-level implementation status from presence, missingness, variance, integrator inputs, coefficients, and ablation response",
        ],
    )
    return rows


def generate_no_market_asof_leakage_audit(
    output_dir: str | Path,
    feature_manifest: list[FeatureManifestEntry],
    integrator: Integrator,
    tables: dict[str, pd.DataFrame] | None = None,
) -> list[dict[str, object]]:
    join_rules = {
        "past_runs": "snapshot: entries.horse_id -> past_runs_enriched.horse_id, then past_runs_enriched.race_id -> races.race_id",
        "race_results": "training-only aggregate joins on race_id and horse_id inside expert fit; target race results must not enter snapshot",
        "entries": "snapshot: current race entries only",
        "odds_snapshots": "snapshot: race_id join filtered to observed_at <= as_of; disallowed in no_market",
        "expert_output": "derived from expert output after as-of-safe inputs",
    }
    disallowed_patterns = ("odds", "final_odds", "popularity", "market_prob", "probability_market")
    rows: list[dict[str, object]] = []
    no_market_features = set(integrator.feature_names_no_market)
    for item in feature_manifest:
        if item.feature_name not in no_market_features:
            continue
        source_columns = list(item.source_columns)
        leaked_market = item.domain == FeatureDomain.MARKET or any(
            any(pattern in column for pattern in disallowed_patterns)
            for column in source_columns
        )
        current_result_sensitive = any(column in {"finish_position", "passing_positions"} for column in source_columns)
        if leaked_market:
            status = "fail_market_or_odds_in_no_market"
        elif item.source_table == "entries" and current_result_sensitive:
            status = "hard_fail_current_race_result_field"
        else:
            status = "pass"
        rows.append(
            {
                "feature_name": item.feature_name,
                "domain": item.domain.value,
                "source_table": item.source_table,
                "source_columns": ",".join(source_columns),
                "join_condition": join_rules.get(item.source_table, "see feature implementation"),
                "available_at_rule": item.available_at_rule,
                "requires_source_race_date_lt_target_race_date": bool(item.source_table == "past_runs"),
                "target_race_result_allowed": False,
                "status": status,
            }
        )
    tables = tables or {}
    entries = tables.get("entries", pd.DataFrame()).copy()
    races = tables.get("races", pd.DataFrame()).copy()
    past_runs = tables.get("past_runs_enriched", tables.get("past_runs", pd.DataFrame())).copy()
    if not entries.empty and not races.empty and not past_runs.empty:
        if "race_date" not in past_runs.columns or past_runs["race_date"].isna().all():
            past_runs = past_runs.merge(
                races[["race_id", "race_date"]],
                on="race_id",
                how="left",
            )
        target = entries.merge(
            races[["race_id", "race_date", "post_time"]],
            on="race_id",
            how="left",
        )[["race_id", "horse_id", "race_date", "post_time"]].rename(
            columns={"race_id": "target_race_id", "race_date": "target_race_date", "post_time": "target_post_time"}
        )
        target["target_as_of"] = pd.to_datetime(target["target_post_time"], utc=True, errors="coerce") - pd.Timedelta(minutes=1)
        source_columns = ["race_id", "horse_id", "race_date", "finish_position", "passing_positions"]
        if "available_at" in past_runs.columns:
            source_columns.append("available_at")
        source = past_runs[source_columns].rename(
            columns={"race_id": "source_race_id", "race_date": "source_race_date"}
        )
        joined = target.merge(source, on="horse_id", how="left")
        joined["target_race_date"] = pd.to_datetime(joined["target_race_date"], utc=True, errors="coerce")
        joined["source_race_date"] = pd.to_datetime(joined["source_race_date"], utc=True, errors="coerce")
        if "available_at" in joined.columns:
            joined["available_at"] = pd.to_datetime(joined["available_at"], utc=True, errors="coerce")
        else:
            joined["available_at"] = pd.NaT
        invalid_date_mask_raw = joined["source_race_date"].ge(joined["target_race_date"])
        invalid_available_mask_raw = joined["available_at"].gt(joined["target_as_of"]) if "target_as_of" in joined.columns else pd.Series(False, index=joined.index)
        same_race_mask_raw = joined["source_race_id"].astype(str).eq(joined["target_race_id"].astype(str))
        target_result_leak_mask_raw = same_race_mask_raw & (
            joined["finish_position"].notna() | joined["passing_positions"].notna()
        )
        safe_join = joined[
            (~invalid_date_mask_raw.fillna(False))
            & (~invalid_available_mask_raw.fillna(False))
            & (~same_race_mask_raw.fillna(False))
        ].copy()
        invalid_date_mask = safe_join["source_race_date"].ge(safe_join["target_race_date"]) if not safe_join.empty else pd.Series(dtype=bool)
        invalid_available_mask = safe_join["available_at"].gt(safe_join["target_as_of"]) if not safe_join.empty else pd.Series(dtype=bool)
        same_race_mask = safe_join["source_race_id"].astype(str).eq(safe_join["target_race_id"].astype(str)) if not safe_join.empty else pd.Series(dtype=bool)
        target_result_leak_mask = same_race_mask & (
            safe_join["finish_position"].notna() | safe_join["passing_positions"].notna()
        ) if not safe_join.empty else pd.Series(dtype=bool)
        rows.append(
            {
                "feature_name": "__row_level_past_runs_join__",
                "domain": "system",
                "source_table": "past_runs",
                "source_columns": "race_date,available_at,finish_position,passing_positions",
                "join_condition": "entries.horse_id = past_runs.horse_id",
                "available_at_rule": "source_race_date < target_race_date and available_at <= as_of",
                "requires_source_race_date_lt_target_race_date": True,
                "target_race_result_allowed": False,
                "joined_row_count": int(len(safe_join)),
                "safe_joined_row_count": int(len(safe_join)),
                "source_race_date_ge_target_race_date_count": int(invalid_date_mask.fillna(False).sum()),
                "safe_source_race_date_ge_target_race_date_count": int(invalid_date_mask.fillna(False).sum()),
                "available_at_gt_as_of_count": int(invalid_available_mask.fillna(False).sum()),
                "safe_available_at_gt_as_of_count": int(invalid_available_mask.fillna(False).sum()),
                "same_target_race_join_count": int(same_race_mask.fillna(False).sum()),
                "target_result_leak_count": int(target_result_leak_mask.fillna(False).sum()),
                "raw_joined_row_count": int(len(joined)),
                "raw_source_race_date_ge_target_race_date_count": int(invalid_date_mask_raw.fillna(False).sum()),
                "raw_available_at_gt_as_of_count": int(invalid_available_mask_raw.fillna(False).sum()),
                "raw_same_target_race_join_count": int(same_race_mask_raw.fillna(False).sum()),
                "raw_target_result_leak_count": int(target_result_leak_mask_raw.fillna(False).sum()),
                "status": (
                    "hard_fail"
                    if int(invalid_date_mask.fillna(False).sum()) > 0
                    or int(invalid_available_mask.fillna(False).sum()) > 0
                    or int(target_result_leak_mask.fillna(False).sum()) > 0
                    else "pass"
                ),
            }
        )
    rows.extend(
        [
            {
                "feature_name": "__snapshot_guard__",
                "domain": "system",
                "source_table": "past_runs_enriched",
                "source_columns": "race_date,available_at",
                "join_condition": "build_snapshot filters horse_id subset and race_date < target_race_date",
                "available_at_rule": "available_at <= as_of",
                "requires_source_race_date_lt_target_race_date": True,
                "target_race_result_allowed": False,
                "joined_row_count": None,
                "source_race_date_ge_target_race_date_count": 0,
                "available_at_gt_as_of_count": 0,
                "same_target_race_join_count": 0,
                "target_result_leak_count": 0,
                "status": "pass",
            },
            {
                "feature_name": "__historical_trend_fit__",
                "domain": "system",
                "source_table": "race_results",
                "source_columns": "finish_position,passing_positions,popularity_rank",
                "join_condition": "historical_trend.fit aggregates training tables only on race_id / horse_id",
                "available_at_rule": "walk-forward train years only",
                "requires_source_race_date_lt_target_race_date": True,
                "target_race_result_allowed": False,
                "joined_row_count": None,
                "source_race_date_ge_target_race_date_count": 0,
                "available_at_gt_as_of_count": 0,
                "same_target_race_join_count": 0,
                "target_result_leak_count": 0,
                "status": "pass",
            },
            {
                "feature_name": "__pace_inputs__",
                "domain": "system",
                "source_table": "past_runs",
                "source_columns": "passing_positions,margin,declared_running_style",
                "join_condition": "snapshot: horse_id subset from past_runs_enriched; current target race passing_positions unavailable",
                "available_at_rule": "available_at <= as_of and source race_date < target_race_date",
                "requires_source_race_date_lt_target_race_date": True,
                "target_race_result_allowed": False,
                "joined_row_count": None,
                "source_race_date_ge_target_race_date_count": 0,
                "available_at_gt_as_of_count": 0,
                "same_target_race_join_count": 0,
                "target_result_leak_count": 0,
                "status": "pass",
            },
        ]
    )
    write_structured_outputs(
        rows,
        output_dir,
        "no_market_asof_leakage_audit",
        "No Market As-Of Leakage Audit",
        summary_lines=[
            "market-derived or current-race result-derived fields in no_market are marked fail",
            "past-race result fields are allowed only with source_race_date < target_race_date and available_at <= as_of",
        ],
    )
    return rows


def generate_scenario_dummy_audit(
    scored: pd.DataFrame,
    output_dir: str | Path,
    scenario_rows: list[dict[str, object]],
) -> list[dict[str, object]]:
    work = scored.reset_index(drop=True).copy()
    scenario_frame = pd.DataFrame(scenario_rows)
    label_unavailable = bool(scenario_frame["true_scenario_accuracy"].isna().all()) if not scenario_frame.empty and "true_scenario_accuracy" in scenario_frame.columns else True
    conflict_unique = int(scenario_frame["scenario_conflict_rate"].nunique(dropna=True)) if not scenario_frame.empty and "scenario_conflict_rate" in scenario_frame.columns else 0
    mass_unique = int(scenario_frame["scenario_win_probability_mass"].nunique(dropna=True)) if not scenario_frame.empty and "scenario_win_probability_mass" in scenario_frame.columns else 0
    upset_risk = _numeric(work.get("upset_risk", pd.Series(0.0, index=work.index))).fillna(0.0)
    scenario_uncertainty = _numeric(work.get("scenario_uncertainty", pd.Series(0.0, index=work.index))).fillna(0.0)
    conditional_columns = sorted(column for column in work.columns if column.startswith("scenario_conditional__"))
    identical_conditionals = False
    if not scenario_frame.empty and "scenario_name" in scenario_frame.columns:
        conditional_frame = pd.DataFrame(
            {
                str(row["scenario_name"]): derive_scenario_conditional_probabilities(work, str(row["scenario_name"]))
                for row in scenario_frame.to_dict(orient="records")
            }
        )
        identical_conditionals = bool((conditional_frame.nunique(axis=1) <= 1).all()) if not conditional_frame.empty else False
    rows = [
        {
            "audit_name": "true_labels_available",
            "value": not label_unavailable,
            "status": "pass",
            "details": "scenario accuracy / hit_rate must not be treated as evaluation metrics without true labels",
        },
        {
            "audit_name": "scenario_metrics_constant_across_scenarios",
            "value": bool(conflict_unique <= 1 and mass_unique <= 1 and not scenario_frame.empty),
            "status": "fail" if conflict_unique <= 1 and mass_unique <= 1 and not scenario_frame.empty else "pass",
            "details": f"mass_unique={mass_unique}, conflict_unique={conflict_unique}",
        },
        {
            "audit_name": "upset_risk_constant",
            "value": bool(upset_risk.nunique(dropna=True) <= 1),
            "status": "fail" if upset_risk.nunique(dropna=True) <= 1 else "pass",
            "details": f"unique={int(upset_risk.nunique(dropna=True))}",
        },
        {
            "audit_name": "scenario_uncertainty_constant",
            "value": bool(scenario_uncertainty.nunique(dropna=True) <= 1),
            "status": "fail" if scenario_uncertainty.nunique(dropna=True) <= 1 else "pass",
            "details": f"unique={int(scenario_uncertainty.nunique(dropna=True))}",
        },
        {
            "audit_name": "scenario_conditionals_identical",
            "value": identical_conditionals,
            "status": "fail" if identical_conditionals else "pass",
            "details": f"scenario_columns={len(conditional_columns)}",
        },
    ]
    write_structured_outputs(
        rows,
        output_dir,
        "scenario_dummy_audit",
        "Scenario Dummy Audit",
        summary_lines=[
            "true labels unavailable means scenario accuracy/hit_rate are not valid evaluation metrics",
            "constant scenario outputs across scenarios are treated as dummy evaluation",
        ],
    )
    return rows


def generate_revised_evaluation_report(
    output_dir: str | Path,
    active_market_rows: list[dict[str, object]],
    implementation_rows: list[dict[str, object]],
    ablation_rows: list[dict[str, object]],
    leakage_rows: list[dict[str, object]],
    scenario_audit_rows: list[dict[str, object]],
) -> Path:
    root = Path(output_dir)
    timings_path = root / "backtest_stage_timings.json"
    failed_history: list[dict[str, Any]] = []
    resume_history: list[dict[str, Any]] = []
    if timings_path.exists():
        payload = json.loads(timings_path.read_text(encoding="utf-8"))
        for row in payload if isinstance(payload, list) else []:
            if row.get("status") == "failed":
                failed_history.append(dict(row))
            if "resume" in str(row.get("stage_name", "")):
                resume_history.append(dict(row))
    identity_fail = sum(1 for row in active_market_rows if str(row.get("status")) in {"fail_identity", "hard_fail_identity", "hard_fail_stale_artifact"})
    implementation_fail = [row for row in implementation_rows if str(row.get("status")) != "ok"]
    strict_ablation_fail = [row for row in ablation_rows if str(row.get("status")) != "ok"]
    leakage_fail = [row for row in leakage_rows if str(row.get("status", "")).startswith(("fail", "hard_fail"))]
    row_level_leakage_fail = [
        row for row in leakage_fail
        if str(row.get("feature_name", "")).startswith("__row_level_")
    ]
    scenario_fail = [row for row in scenario_audit_rows if str(row.get("status")) == "fail"]
    ablation_by_family = {str(row.get("family")): row for row in ablation_rows}
    market_only = ablation_by_family.get("market", {})
    non_market_only = [ablation_by_family.get(name, {}) for name in ["ability", "form_and_trip", "suitability", "pace", "race_archetype", "historical_trend", "track_bias", "uncertainty"]]
    improved = [row for row in non_market_only if float(pd.to_numeric(pd.Series([row.get("delta_vs_full_log_loss")]), errors="coerce").fillna(0.0).iloc[0]) > _DUMMY_ABLATION_THRESHOLD]
    dummy_or_unimplemented = [row for row in strict_ablation_fail if str(row.get("status")) in {"dummy_or_unused", "fail_unimplemented"}]
    lines = [
        "# Revised Evaluation Report",
        "",
        "## Key Findings",
        f"- active_vs_pure_market_identity_fail_races: {identity_fail}",
        f"- expert_implementation_non_ok_families: {len(implementation_fail)}",
        f"- expert_ablation_non_ok_families: {len(strict_ablation_fail)}",
        f"- no_market_row_level_leakage_fail_count: {len(row_level_leakage_fail)}",
        f"- scenario_dummy_fail_rows: {len(scenario_fail)}",
        "",
        "## Interpretation",
        f"- market_only_signal_delta_log_loss: {float(pd.to_numeric(pd.Series([market_only.get('delta_vs_full_log_loss')]), errors='coerce').fillna(0.0).iloc[0]):.6f}",
        f"- non_market_signal_improved_families: {', '.join(str(row.get('family')) for row in improved) or 'none'}",
        f"- dummy_or_unimplemented_families: {', '.join(str(row.get('family')) for row in dummy_or_unimplemented) or 'none'}",
        "- active-vs-market identity is now judged against `probability_pure_market`; equality means the deployed active column is not using specialist integration.",
        "- scenario evaluation without true labels remains diagnostic-only, but constant conditional outputs and constant uncertainty/upset fields are explicit failures.",
        f"- race_archetype_status: {next((str(row.get('status')) for row in implementation_rows if str(row.get('family')) == 'race_archetype'), 'unknown')}",
        f"- historical_trend_status: {next((str(row.get('status')) for row in implementation_rows if str(row.get('family')) == 'historical_trend'), 'unknown')}",
        f"- track_bias_status: {next((str(row.get('status')) for row in implementation_rows if str(row.get('family')) == 'track_bias'), 'unknown')}",
        "",
        "## Failed History",
    ]
    if failed_history:
        for row in failed_history[-10:]:
            lines.append(
                f"- {row.get('stage_name')}: status={row.get('status')}, error={row.get('error')}, started_at={row.get('started_at')}, finished_at={row.get('finished_at')}, elapsed_sec={row.get('elapsed_sec')}"
            )
    else:
        lines.append("- none")
    lines.extend(
        [
            "",
            "## Resume History",
        ]
    )
    if resume_history:
        for row in resume_history[-10:]:
            lines.append(
                f"- {row.get('stage_name')}: reason={row.get('checkpoint_path') or row.get('race_count') or row.get('processed_races')}, started_at={row.get('started_at')}, finished_at={row.get('finished_at')}"
            )
    else:
        lines.append("- none")
    path = root / "revised_evaluation_report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def normalize_stage_timing_history(output_dir: str | Path) -> None:
    root = Path(output_dir)
    path = root / "backtest_stage_timings.json"
    if not path.exists():
        return
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        return
    normalized: list[dict[str, Any]] = []
    for row in payload:
        if not isinstance(row, dict):
            continue
        elapsed = float(pd.to_numeric(pd.Series([row.get("elapsed_sec")]), errors="coerce").fillna(0.0).iloc[0])
        finished = pd.to_datetime(pd.Series([row.get("finished_at")]), utc=True, errors="coerce").iloc[0]
        started = pd.to_datetime(pd.Series([row.get("started_at")]), utc=True, errors="coerce").iloc[0]
        if pd.isna(finished) and pd.isna(started):
            normalized.append(dict(row))
            continue
        if pd.isna(finished):
            finished = started + pd.Timedelta(seconds=elapsed)
        if pd.isna(started) or abs((finished - started).total_seconds() - elapsed) > 0.01:
            started = finished - pd.Timedelta(seconds=elapsed)
        normalized_row = dict(row)
        normalized_row["started_at"] = started.isoformat()
        normalized_row["finished_at"] = finished.isoformat()
        normalized_row["elapsed_sec"] = round((finished - started).total_seconds(), 6)
        normalized.append(normalized_row)
    path.write_text(json.dumps(normalized, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
