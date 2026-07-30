from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import pandas as pd

from keiba_ai.config import AppConfig
from keiba_ai.experts.base import Expert, build_prediction, make_evidence
from keiba_ai.features.manifest import manifest_entry
from keiba_ai.schemas.expert import ExpertOutput, Hypothesis
from keiba_ai.schemas.feature import FeatureDomain
from keiba_ai.schemas.race import PastRunRecord, RaceSnapshot


def _ability_proxy(records: Sequence[PastRunRecord]) -> float:
    if not records:
        return 0.0
    finish = pd.Series([record.finish_position for record in records], dtype="float64")
    return float(((12.0 - finish.clip(lower=1.0, upper=18.0)) / 12.0).mean(skipna=True) or 0.0)


class HistoricalTrendExpert(Expert):
    name = "historical_trend"

    def __init__(self) -> None:
        self.race_stats = pd.DataFrame()
        self.entry_stats = pd.DataFrame()
        self.market_history = pd.DataFrame()
        self.min_sample_size = 4

    def feature_manifest(self) -> list:
        manifest = [
            manifest_entry(
                feature_name="historical_current_factor_match_score",
                domain=FeatureDomain.FUNDAMENTAL,
                source_table="entries",
                source_columns=["declared_running_style", "gate"],
                description="Horse-specific match score against historically recurring structural factors.",
            ),
            manifest_entry(
                feature_name="historical_uncertainty",
                domain=FeatureDomain.METADATA,
                source_table="expert_output",
                source_columns=["historical_current_factor_match_score"],
                description="Historical trend uncertainty after shrinkage and sample-size checks.",
            ),
        ]
        for feature_name, domain, description in [
            ("historical_named_race_residual", FeatureDomain.FUNDAMENTAL, "Shrunk named-race residual carried as context."),
            ("historical_condition_upset_rate", FeatureDomain.FUNDAMENTAL, "General structural upset tendency under matching conditions."),
            ("historical_shrinkage_strength", FeatureDomain.METADATA, "Strength of shrinkage from named race to structural baseline."),
            ("historical_sample_size", FeatureDomain.RESULT_HISTORY, "Effective sample size for horse-level historical gating."),
        ]:
            manifest.append(
                manifest_entry(
                    feature_name=feature_name,
                    domain=domain,
                    source_table="race_results",
                    source_columns=["finish_position"],
                    description=description,
                )
            )
        return manifest

    def fit(self, training_data: dict[str, pd.DataFrame], context: dict[str, object] | None = None) -> HistoricalTrendExpert:
        super().fit(training_data, context)
        config = None if context is None else context.get("config")
        app_config = config if isinstance(config, AppConfig) else None
        if app_config is not None:
            self.min_sample_size = int(app_config.experiments.historical_min_sample_size)
        races = training_data["races"].copy()
        results = training_data["race_results"].copy()
        entries = training_data["entries"].copy()
        past_runs = training_data.get("past_runs", pd.DataFrame()).copy()
        if races.empty or results.empty or entries.empty:
            self.race_stats = pd.DataFrame()
            self.entry_stats = pd.DataFrame()
            self.market_history = pd.DataFrame()
            return self
        race_frame = races.copy()
        race_frame["field_size_band"] = pd.cut(race_frame["field_size"], bins=[0, 10, 14, 18], labels=["small", "medium", "large"], include_lowest=True)
        ordered_results = results.sort_values(["race_id", "finish_position"]).reset_index(drop=True)
        race_counts: defaultdict[str, int] = defaultdict(int)
        finish_rank_in_race: list[int] = []
        for race_id in ordered_results["race_id"].astype(str):
            race_counts[race_id] += 1
            finish_rank_in_race.append(race_counts[race_id])
        ordered_results["_finish_rank_in_race"] = finish_rank_in_race
        top2_share = (
            ordered_results.loc[ordered_results["_finish_rank_in_race"].le(2)]
            .groupby("race_id")
            .size()
            / race_frame.set_index("race_id")["field_size"].clip(lower=1)
        )
        race_frame["top2_share"] = race_frame["race_id"].map(top2_share).fillna(0.0)
        winner_rows = ordered_results.drop_duplicates(subset=["race_id"], keep="first")[["race_id", "horse_id", "finish_position"]]
        race_frame = race_frame.merge(winner_rows, on="race_id", how="left")
        self.race_stats = race_frame
        entry_frame = entries.merge(race_frame[["race_id", "race_name", "course", "surface", "distance_m", "race_class", "field_size_band"]], on="race_id", how="left")
        entry_frame = entry_frame.merge(results[["race_id", "horse_id", "finish_position"]], on=["race_id", "horse_id"], how="left")
        entry_frame["is_winner"] = pd.to_numeric(entry_frame["finish_position"], errors="coerce").eq(1).astype(float)
        entry_frame["is_top3"] = pd.to_numeric(entry_frame["finish_position"], errors="coerce").le(3).astype(float)
        self.entry_stats = entry_frame
        if not past_runs.empty:
            market_frame = past_runs.merge(
                races[["race_id", "race_name", "course", "surface", "distance_m", "race_class", "field_size"]],
                on="race_id",
                how="left",
            )
            market_frame["is_favorite"] = pd.to_numeric(market_frame["popularity_rank"], errors="coerce").eq(1).astype(float)
            market_frame["is_longshot"] = pd.to_numeric(market_frame["popularity_rank"], errors="coerce").ge(6).astype(float)
            market_frame["is_winner"] = pd.to_numeric(market_frame["finish_position"], errors="coerce").eq(1).astype(float)
            market_frame["market_surprise"] = (
                pd.to_numeric(market_frame["popularity_rank"], errors="coerce").fillna(10.0)
                - pd.to_numeric(market_frame["finish_position"], errors="coerce").fillna(10.0)
            )
            self.market_history = market_frame
        else:
            self.market_history = pd.DataFrame()
        return self

    def predict(self, race_snapshot: RaceSnapshot) -> ExpertOutput:
        if self.race_stats.empty or self.entry_stats.empty:
            predictions = [build_prediction(entry.horse_id, None, 0.95, warnings=["historical_trend_unfitted"]) for entry in race_snapshot.entries]
            return ExpertOutput(
                expert_name=self.name,
                expert_version=self.version,
                race_id=race_snapshot.race.race_id,
                as_of=race_snapshot.as_of,
                status="warning",
                trained=self.trained,
                predictions=predictions,
                warnings=["historical_trend_unfitted"],
                metadata={"horse_level_feature_enabled": False},
                feature_manifest=self.feature_manifest(),
            )

        same_name = self.race_stats[self.race_stats["race_name"].eq(race_snapshot.race.race_name)].copy()
        same_structure = self.race_stats[
            self.race_stats["course"].eq(race_snapshot.race.course)
            & self.race_stats["surface"].eq(race_snapshot.race.surface)
            & self.race_stats["distance_m"].eq(race_snapshot.race.distance_m)
            & self.race_stats["race_class"].fillna("unknown").eq(race_snapshot.race.race_class or "unknown")
        ].copy()
        field_size_band = pd.cut(
            pd.Series([len(race_snapshot.entries)]),
            bins=[0, 10, 14, 18],
            labels=["small", "medium", "large"],
            include_lowest=True,
        ).iloc[0]
        same_field_band = self.race_stats[self.race_stats["field_size_band"].eq(field_size_band)].copy()
        structure_upset_rate = float((same_structure["top2_share"] < 0.25).mean()) if len(same_structure) else 0.0
        named_rate = float(len(same_name) / max(len(same_structure), 1))
        shrinkage_strength = float(min(1.0, len(same_name) / max(len(same_name) + 5, 1)))
        named_race_residual = float((named_rate - 0.5) * 0.2)
        general_condition_trend = float(structure_upset_rate - 0.25)
        posterior_mean = float((1 - shrinkage_strength) * structure_upset_rate + shrinkage_strength * max(0.0, min(1.0, 0.5 + named_race_residual)))
        credible_interval = [max(0.0, posterior_mean - 0.18), min(1.0, posterior_mean + 0.18)]
        current_matching = [
            f"course={race_snapshot.race.course}",
            f"surface={race_snapshot.race.surface}",
            f"distance_m={race_snapshot.race.distance_m}",
        ]
        current_nonmatching = [] if len(same_field_band) else [f"field_size_band={field_size_band}"]
        same_entries = self.entry_stats[
            self.entry_stats["course"].eq(race_snapshot.race.course)
            & self.entry_stats["surface"].eq(race_snapshot.race.surface)
            & self.entry_stats["distance_m"].eq(race_snapshot.race.distance_m)
            & self.entry_stats["race_class"].fillna("unknown").eq(race_snapshot.race.race_class or "unknown")
        ].copy()
        style_win_rate = same_entries.groupby("declared_running_style")["is_winner"].mean() if not same_entries.empty else pd.Series(dtype="float64")
        gate_success = same_entries.groupby("gate")["is_top3"].mean() if not same_entries.empty else pd.Series(dtype="float64")
        warnings: list[str] = []
        if len(same_name) < 3:
            warnings.append("same_name_sample_too_small")
        if len(same_structure) < 5:
            warnings.append("general_structure_sample_small")
        same_market = self.market_history[
            self.market_history["course"].eq(race_snapshot.race.course)
            & self.market_history["surface"].eq(race_snapshot.race.surface)
            & self.market_history["distance_m"].eq(race_snapshot.race.distance_m)
            & self.market_history["race_class"].fillna("unknown").eq(race_snapshot.race.race_class or "unknown")
        ].copy()
        market_data_available = (
            not same_market.empty
            and pd.to_numeric(same_market.get("popularity_rank"), errors="coerce").notna().any()
        )
        if not market_data_available:
            market_dependent_upset_history = None
            warnings.append("historical_market_history_unavailable")
        else:
            favorite_rows = same_market[same_market["is_favorite"].eq(1.0)]
            longshot_rows = same_market[same_market["is_longshot"].eq(1.0)]
            surprise_series = pd.to_numeric(same_market["market_surprise"], errors="coerce").dropna()
            market_surprise_mean = float(surprise_series.mean()) if not surprise_series.empty else None
            surprise_std = float(surprise_series.std(ddof=0)) if len(surprise_series) > 1 else 0.0
            ci_radius = None if market_surprise_mean is None else float(1.96 * surprise_std / max(len(surprise_series), 1) ** 0.5)
            market_dependent_upset_history = {
                "favorite_loss_rate": None if favorite_rows.empty else float(1.0 - favorite_rows["is_winner"].mean()),
                "longshot_win_rate": None if longshot_rows.empty else float(longshot_rows["is_winner"].mean()),
                "market_surprise_mean": market_surprise_mean,
                "market_surprise_ci": None if market_surprise_mean is None or ci_radius is None else [market_surprise_mean - ci_radius, market_surprise_mean + ci_radius],
                "sample_size": int(len(same_market)),
            }
        market_independent_volatility_history = {
            "ability_concentration_volatility": float(same_structure["top2_share"].std(ddof=0)) if len(same_structure) >= 2 else None,
            "field_size_volatility": float(same_structure["field_size"].std(ddof=0)) if len(same_structure) >= 2 else None,
            "pace_composition_volatility": float(style_win_rate.std(ddof=0)) if len(style_win_rate) >= 2 else None,
            "structural_uncertainty": float(max(0.0, 1.0 - min(len(same_structure), 12) / 12.0)),
            "sample_size": int(len(same_structure)),
        }
        predictions = []
        integrator_features_by_horse: dict[str, dict[str, float | None]] = {}
        horse_details: list[dict[str, object]] = []
        for entry in race_snapshot.entries:
            horse_history = [record for record in race_snapshot.past_runs if record.horse_id == entry.horse_id]
            ability = _ability_proxy(horse_history)
            ability_values = pd.Series([_ability_proxy([record for record in race_snapshot.past_runs if record.horse_id == other.horse_id]) for other in race_snapshot.entries], dtype="float64")
            ability_percentile = float((ability_values <= ability).mean()) if not ability_values.empty else 0.5
            style_score = float(style_win_rate.get(entry.declared_running_style, style_win_rate.mean() if not style_win_rate.empty else 0.0))
            gate_score = float(gate_success.get(entry.gate, gate_success.mean() if not gate_success.empty else 0.0))
            pace_fit = 1.0 if entry.declared_running_style in {"front", "stalk"} else 0.6
            match_score = float((0.35 * ability_percentile) + (0.30 * style_score) + (0.20 * gate_score) + (0.15 * pace_fit))
            uncertainty = float(max(0.2, 1.0 - shrinkage_strength * 0.5 + (0.1 if len(same_structure) < 8 else 0.0)))
            score = match_score if len(same_entries) >= self.min_sample_size else None
            horse_warnings = ["historical_trend_race_level_only"] if score is None else []
            predictions.append(
                build_prediction(
                    entry.horse_id,
                    score,
                    uncertainty,
                    {
                        "ability_percentile": ability_percentile,
                        "style_match": style_score,
                        "gate_fit": gate_score,
                        "pace_fit": pace_fit,
                    },
                    warnings=horse_warnings,
                )
            )
            integrator_features_by_horse[entry.horse_id] = {
                "historical_current_factor_match_score": score,
                "historical_uncertainty": uncertainty,
                "historical_named_race_residual": named_race_residual,
                "historical_condition_upset_rate": posterior_mean,
                "historical_shrinkage_strength": shrinkage_strength,
                "historical_sample_size": float(len(same_structure)),
            }
            horse_details.append(
                {
                    "horse_id": entry.horse_id,
                    "ability_percentile": ability_percentile,
                    "style_match": style_score,
                    "gate_fit": gate_score,
                    "pace_fit": pace_fit,
                    "score": score,
                    "warnings": horse_warnings,
                }
            )
        evidence = [
            make_evidence(
                evidence_id=f"historical::{race_snapshot.race.race_id}",
                evidence_type="named_race_trend",
                source_id="historical_trend",
                race_id=race_snapshot.race.race_id,
                summary=f"Historical trend used {len(same_name)} same-name races and {len(same_structure)} structure-matched races.",
            )
        ]
        return ExpertOutput(
            expert_name=self.name,
            expert_version=self.version,
            race_id=race_snapshot.race.race_id,
            as_of=race_snapshot.as_of,
            status="warning" if warnings else "ok",
            trained=self.trained,
            predictions=predictions,
            evidence=evidence,
            hypotheses=[
                Hypothesis(
                    hypothesis_id="named_race_trend",
                    statement="Named-race tendency is shrunk toward a general structural baseline and only horse-conditioned components produce horse-level features.",
                    probability=posterior_mean,
                    break_conditions=["same_name_sample_too_small", "general_structure_sample_small"],
                )
            ],
            effective_sample_size=float(len(same_structure)),
            uncertainty=float(max(0.2, 1.0 - shrinkage_strength * 0.6)),
            warnings=warnings or ["historical_trend_race_level_only"],
            metadata={
                "horse_level_feature_enabled": True,
                "general_condition_trend": general_condition_trend,
                "named_race_residual": named_race_residual,
                "field_size_effect": float((same_field_band["top2_share"] < 0.25).mean() - structure_upset_rate) if len(same_field_band) else None,
                "pace_composition_effect": float(style_win_rate.max() - style_win_rate.min()) if len(style_win_rate) >= 2 else None,
                "ability_concentration_effect": float(same_structure["top2_share"].mean()) if len(same_structure) else None,
                "surface_distance_class_effect": general_condition_trend,
                "posterior_mean": posterior_mean,
                "credible_interval": credible_interval,
                "shrinkage_strength": shrinkage_strength,
                "named_race_sample_size": int(len(same_name)),
                "general_sample_size": int(len(same_structure)),
                "current_matching_factors": current_matching,
                "current_nonmatching_factors": current_nonmatching,
                "market_dependent_upset_history": market_dependent_upset_history,
                "market_independent_volatility_history": market_independent_volatility_history,
                "horse_details": horse_details,
                "integrator_features_by_horse": integrator_features_by_horse,
                "min_sample_size": self.min_sample_size,
            },
            feature_manifest=self.feature_manifest(),
        )
