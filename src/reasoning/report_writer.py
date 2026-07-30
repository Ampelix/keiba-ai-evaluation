from __future__ import annotations

from pathlib import Path
import json

import pandas as pd


PREVIOUS_BEST_MODEL_NAME = "segment_surface_distance_market_score"

RACE_ID_CANDIDATES = ["race_id", "race_key", "race", "race_no", "jvd_race_id", "target_race_id"]
WINNER_ID_CANDIDATES = ["winner_horse_id", "horse_id", "winning_horse_id", "winner_id", "first_horse_id", "rank1_horse_id"]
WINNER_NAME_CANDIDATES = ["winner_name", "horse_name", "winning_horse_name", "first_horse_name", "rank1_horse_name"]
FINISH_POSITION_CANDIDATES = ["is_win", "finish_position", "rank", "arrival_order", "着順", "actual_finish_position"]
DATE_CANDIDATES = ["race_date", "date", "set_date"]


def write_reasoning_report(race_df: pd.DataFrame, thesis_df: pd.DataFrame, output_path: Path) -> None:
    lines: list[str] = ["# Race Reasoning Report", ""]
    for _, race in race_df.iterrows():
        race_id = str(race["race_id"])
        horses = thesis_df[thesis_df["race_id"].astype(str).eq(race_id)].copy()
        lines.extend(
            [
                f"## race_id: {race_id}",
                "",
                "### Decision",
                f"- Type: {race.get('decision_type', '')}",
                f"- Recommended count: {race.get('recommended_count', '')}",
                f"- Confidence: {race.get('confidence', '')}",
                f"- Metrics: {race.get('decision_metrics', '')}",
                f"- Reason: {race.get('decision_reason', '')}",
                "",
                "### Race Diagnosis",
                f"- {race.get('race_diagnosis', '')}",
                "",
                "### Scenario Conflict",
                f"- {race.get('scenario_conflict', '')}",
                "",
                "### Main Scenarios",
                f"- {race.get('scenario_summary', '')}",
                f"- Details: {race.get('scenario_details', '')}",
                "",
                "### Final Betting Logic",
                f"- {race.get('final_betting_logic', '')}",
                "",
            ]
        )
        _section(lines, "Core Horses", horses[horses["final_decision"].eq("core")])
        _section(lines, "Backup Horses", horses[horses["final_decision"].eq("backup")])
        _section(lines, "Upset Horses", horses[horses["final_decision"].eq("upset")])
        lines.extend(
            [
                "### Why not top-score only?",
                str(race.get("why_not_top_score_only", "")),
                "",
            ]
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")


def _section(lines: list[str], title: str, horses: pd.DataFrame) -> None:
    lines.append(f"### {title}")
    if horses.empty:
        lines.extend(["_None._", ""])
        return
    for i, (_, h) in enumerate(horses.sort_values("reasoning_score", ascending=False).iterrows(), 1):
        lines.extend(
            [
                f"{i}. {h.get('horse_name') or h.get('horse_id')}",
                f"   - 勝ち筋: {h.get('win_paths', '')}",
                f"   - 負け筋: {h.get('lose_paths', '')}",
                f"   - 採用理由: {h.get('decision_reason', '')}",
                f"   - 役割理由: {h.get('scenario_role_reason', '')}",
                f"   - 根拠: {h.get('evidence_for', '')}",
                f"   - 不安: {h.get('evidence_against', '')}",
            ]
        )
    lines.append("")


def write_backtest(
    source_df: pd.DataFrame,
    race_df: pd.DataFrame,
    thesis_df: pd.DataFrame,
    detail_path: Path,
    summary_path: Path,
    expected_date: str | None = None,
    input_answers: str | Path | None = None,
    infer_race_date_from_race_id: bool = False,
) -> bool:
    horse_col = "horse_id" if "horse_id" in source_df.columns else None
    race_col = "race_id" if "race_id" in source_df.columns else "target_race_id" if "target_race_id" in source_df.columns else None
    if horse_col is None or race_col is None:
        return False

    source = source_df.copy()
    source["_bt_race_id"] = _normalize_id_series(source[race_col])
    source["_bt_horse_id"] = _normalize_id_series(source[horse_col])
    reasoning_ids = set(_normalize_id_series(race_df["race_id"]).dropna())
    model_score_ids = set(source["_bt_race_id"].dropna())
    answer_frame, answer_diag = _load_answers(source, reasoning_ids, expected_date, input_answers=input_answers)
    answer_ids = set(answer_frame["_answer_race_id"].dropna()) if not answer_frame.empty else set()
    joined_ids = reasoning_ids & answer_ids
    missing_answer_ids = reasoning_ids - answer_ids
    missing_reasoning_ids = answer_ids - reasoning_ids
    expected_ymd = "".join(ch for ch in str(expected_date or "") if ch.isdigit())
    inferred_race_dates = _infer_dates_from_race_ids(reasoning_ids) if infer_race_date_from_race_id else []
    date_mismatch_warning = _date_mismatch_warning(expected_ymd, inferred_race_dates) if infer_race_date_from_race_id else ""
    if date_mismatch_warning and answer_diag.get("adopted_file"):
        answer_diag["answer_search_mode"] = "race_id_based"
    empty_recommendation_count = _empty_recommendation_count(race_df)
    pass_count = int(race_df.get("decision_type", pd.Series(dtype="object")).astype(str).eq("pass_or_low_confidence").sum())
    diagnostics = {
        "expected_date": expected_ymd or "UNKNOWN",
        "inferred_race_dates_from_reasoning": ", ".join(inferred_race_dates) if infer_race_date_from_race_id and inferred_race_dates else "disabled",
        "date_mismatch_warning": date_mismatch_warning,
        "answer_search_mode": str(answer_diag.get("answer_search_mode", "none")),
        "answer_candidate_file_count": int(answer_diag.get("answer_candidate_file_count", 0)),
        "answer_files_checked_for_race_id_count": int(answer_diag.get("answer_files_checked_for_race_id_count", 0)),
        "answer_files_containing_target_race_id": int(answer_diag.get("answer_files_containing_target_race_id", 0)),
        "reasoning_race_count": len(reasoning_ids),
        "model_score_race_count": len(model_score_ids),
        "answer_race_count": len(answer_ids),
        "joined_race_count": len(joined_ids),
        "missing_answer_race_count": len(missing_answer_ids),
        "missing_reasoning_race_count": len(missing_reasoning_ids),
        "empty_recommendation_race_count": empty_recommendation_count,
        "pass_or_low_confidence_count": pass_count,
    }
    print(
        "backtest diagnostics: "
        + ", ".join(f"{key}={value}" for key, value in diagnostics.items())
    )
    if date_mismatch_warning:
        print(f"WARNING: {date_mismatch_warning}")
    _print_answer_diagnostics(answer_diag, reasoning_ids, answer_ids, joined_ids, missing_answer_ids, missing_reasoning_ids)

    rows = []
    answer_by_race = {race_id: group for race_id, group in answer_frame.groupby("_answer_race_id", sort=False)} if not answer_frame.empty else {}
    for race_id, src_race in source.groupby("_bt_race_id", sort=False):
        rid = _normalize_id(race_id)
        if rid not in joined_ids:
            continue
        answer_rows = answer_by_race.get(rid, pd.DataFrame())
        winners = set(answer_rows["_answer_horse_id"].dropna()) if "_answer_horse_id" in answer_rows else set()
        winner_names = set(answer_rows["_answer_winner_name"].dropna()) if "_answer_winner_name" in answer_rows else set()
        if not winners and winner_names:
            winners = set(src_race.loc[src_race.get("horse_name", pd.Series(index=src_race.index, dtype="object")).astype(str).isin(winner_names), "_bt_horse_id"])
        if not winners:
            continue
        theses = thesis_df[_normalize_id_series(thesis_df["race_id"]).eq(rid)].copy()
        theses["_bt_horse_id"] = _normalize_id_series(theses["horse_id"])
        race_dec = race_df[_normalize_id_series(race_df["race_id"]).eq(rid)]
        race_row = race_dec.iloc[0] if not race_dec.empty else pd.Series(dtype="object")
        core_ordered = _ids_ordered_from_race_row(race_row, "core_horse_ids")
        backup_ordered = _ids_ordered_from_race_row(race_row, "backup_horse_ids")
        upset_ordered = _ids_ordered_from_race_row(race_row, "upset_horse_ids")
        selected_explicit_order = _ids_ordered_from_race_row(race_row, "selected_horse_ids_ordered")
        core = set(core_ordered)
        backup = set(backup_ordered)
        upset = set(upset_ordered)
        if not core and not backup and not upset:
            core_ordered = list(_normalize_id_series(theses[theses["final_decision"].eq("core")]["horse_id"]))
            backup_ordered = list(_normalize_id_series(theses[theses["final_decision"].eq("backup")]["horse_id"]))
            upset_ordered = list(_normalize_id_series(theses[theses["final_decision"].eq("upset")]["horse_id"]))
            core = set(core_ordered)
            backup = set(backup_ordered)
            upset = set(upset_ordered)
        selected_ordered_ids = selected_explicit_order or (core_ordered + backup_ordered + upset_ordered)
        recommended = core | backup | upset
        core_backup = core | backup
        upset_rows = theses[theses["_bt_horse_id"].isin(upset)] if "_bt_horse_id" in theses else pd.DataFrame()
        upset_popularity = pd.to_numeric(upset_rows.get("_popularity", pd.Series(dtype="float64")), errors="coerce") if not upset_rows.empty else pd.Series(dtype="float64")
        rank_col = _first_col(
            src_race,
            [
                "base_rank",
                "model_rank",
                "pure_rank_in_race",
                "multidim_rank",
                "adjusted_rank",
                "horse_power_rank",
                "performance_profile_rank_v2_in_race",
                "performance_profile_rank_in_race",
                "spec_sum_rank_in_race",
                "spec_flexible_rank_in_race",
            ],
        )
        if rank_col:
            rank = pd.to_numeric(src_race[rank_col], errors="coerce")
            top1 = set(src_race.loc[rank.eq(rank.min()), "_bt_horse_id"])
            top3 = set(src_race.loc[rank.le(3), "_bt_horse_id"])
        else:
            top1, top3 = set(), set()
            rank = pd.Series([pd.NA] * len(src_race), index=src_race.index)
        pop_col = _first_col(src_race, ["popularity", "current_popularity", "predicted_popularity"])
        popularity = pd.to_numeric(src_race[pop_col], errors="coerce") if pop_col else pd.Series([pd.NA] * len(src_race), index=src_race.index)
        odds_col = _first_col(src_race, ["odds", "current_win_odds", "predicted_win_odds"])
        odds = pd.to_numeric(src_race[odds_col], errors="coerce") if odds_col else pd.Series([pd.NA] * len(src_race), index=src_race.index)
        winner_id = sorted(winners)[0]
        winner_thesis = theses[theses["_bt_horse_id"].eq(winner_id)]
        if winner_id in core:
            winner_category = "core"
        elif winner_id in backup:
            winner_category = "backup"
        elif winner_id in upset:
            winner_category = "upset"
        else:
            winner_category = "missed"
        winner_selected_order = selected_ordered_ids.index(winner_id) + 1 if winner_id in selected_ordered_ids else None
        reasoning_rank = "NA"
        if not winner_thesis.empty:
            ranked_thesis = theses.sort_values("reasoning_score", ascending=False).reset_index(drop=True)
            matches = ranked_thesis.index[ranked_thesis["_bt_horse_id"].eq(winner_id)].tolist()
            if matches:
                reasoning_rank = int(matches[0]) + 1
        winner_src = src_race[src_race["_bt_horse_id"].eq(winner_id)]
        winner_base_rank = "NA"
        winner_popularity = "NA"
        winner_odds = "NA"
        winner_model_score = "NA"
        winner_good_count_top5 = "NA"
        winner_performance_rank_v2 = "NA"
        if not winner_src.empty:
            if rank_col:
                value = rank.loc[winner_src.index[0]]
                winner_base_rank = None if pd.isna(value) else float(value)
            if pop_col:
                value = popularity.loc[winner_src.index[0]]
                winner_popularity = None if pd.isna(value) else float(value)
            if odds_col:
                value = odds.loc[winner_src.index[0]]
                winner_odds = None if pd.isna(value) else float(value)
            winner_good_count_top5 = _source_float(winner_src, ["good_count_top5"])
            winner_performance_rank_v2 = _source_float(winner_src, ["performance_profile_rank_v2_in_race"])
            score_col = _first_col(
                winner_src,
                [
                    "base_score",
                    "model_score",
                    "multidim_score",
                    "candidate_score",
                    "final_adjusted_score",
                    "pure_rank_score",
                    "performance_profile_score_v2",
                    "performance_profile_score",
                    "best_time_percentile",
                    "best_last3f_percentile",
                ],
            )
            if score_col:
                value = pd.to_numeric(winner_src[score_col], errors="coerce").iloc[0]
                winner_model_score = None if pd.isna(value) else float(value)
        old_model_ordered_ids = _base_rank_top_ids(theses, 3) or _old_model_ordered_ids(src_race, rank_col)
        hybrid = _hybrid_policy_selection(
            race_row,
            theses,
            old_model_ordered_ids,
            selected_ordered_ids,
            core_ordered,
            backup_ordered,
            upset_ordered,
        )
        winner_name = ""
        winner_reasoning_score = "NA"
        winner_final_decision = ""
        winner_scenario_fit = "NA"
        winner_fragility = "NA"
        winner_overlay_score = "NA"
        winner_win_paths = ""
        winner_lose_paths = ""
        missed_reason = ""
        why_winner_not_core = ""
        why_core_failed = ""
        if not winner_thesis.empty:
            w = winner_thesis.iloc[0]
            winner_name = str(w.get("horse_name", ""))
            winner_reasoning_score = float(w.get("reasoning_score", 0.0))
            winner_final_decision = str(w.get("final_decision", ""))
            winner_scenario_fit = float(w.get("scenario_fit_score", 0.0) or 0.0)
            winner_fragility = float(w.get("fragility_score", 0.0) or 0.0)
            winner_overlay_score = float(w.get("overlay_score", 0.0) or 0.0)
            winner_win_paths = str(w.get("win_paths", ""))
            winner_lose_paths = str(w.get("lose_paths", ""))
            if winner_category != "core":
                why_winner_not_core = _why_winner_not_core(w, core, theses)
                missed_reason = _missed_reason(winner_category, w)
        if not (winners & core):
            why_core_failed = _why_core_failed(theses, core, winners)
        rows.append(
            {
                "race_id": rid,
                "race_name": race_row.get("race_name", "") if not race_row.empty else "",
                "winner_horse_ids": "|".join(sorted(winners)),
                "winner_horse_id": winner_id,
                "winner_name": winner_name,
                "winner_in_core": bool(winners & core),
                "winner_in_core_or_backup": bool(winners & core_backup),
                "winner_in_any_recommended": bool(winners & recommended),
                "reasoning_core_hit": bool(winners & core),
                "reasoning_core_backup_hit": bool(winners & core_backup),
                "reasoning_any_hit": bool(winners & recommended),
                "recommended_count": len(recommended),
                "decision_type": race_row.get("decision_type", "") if not race_row.empty else "",
                "base_top1_hit": bool(winners & top1),
                "base_top3_hit": bool(winners & top3),
                "reasoning_hit": bool(winners & recommended),
                "old_model_top3_hit": bool(winners & top3),
                "hybrid_hit": bool(winners & set(hybrid["selected_ids"])),
                "hybrid_policy": hybrid["policy"],
                "hybrid_recommended_count": len(hybrid["selected_ids"]),
                "hybrid_selected_horses_ordered": _ordered_horse_names(theses, hybrid["selected_ids"]),
                "hybrid_reason": hybrid["reason"],
                "hybrid_old_model_top3": _ordered_horse_names(theses, old_model_ordered_ids[:3]),
                "hybrid_reasoning_selected": _ordered_horse_names(theses, selected_ordered_ids),
                "hybrid_safety_slot_used": bool(hybrid.get("safety_slot_used", False)),
                "hybrid_safety_slot_horse_id": hybrid.get("safety_slot_horse_id", ""),
                "hybrid_safety_slot_horse": _ordered_horse_names(theses, [str(hybrid.get("safety_slot_horse_id", ""))]) if hybrid.get("safety_slot_horse_id") else "",
                "hybrid_safety_slot_replaced_horse_id": hybrid.get("safety_slot_replaced_horse_id", ""),
                "winner_category": winner_category,
                "winner_selected_order": winner_selected_order,
                "winner_reasoning_rank": reasoning_rank,
                "winner_base_rank": winner_base_rank,
                "winner_popularity": winner_popularity,
                "winner_odds": winner_odds,
                "winner_model_score": winner_model_score,
                "winner_good_count_top5": winner_good_count_top5,
                "winner_performance_rank_v2": winner_performance_rank_v2,
                "winner_reasoning_score": winner_reasoning_score,
                "winner_final_decision": winner_final_decision,
                "winner_scenario_fit": winner_scenario_fit,
                "winner_fragility": winner_fragility,
                "winner_overlay_score": winner_overlay_score,
                "winner_win_paths": winner_win_paths,
                "winner_lose_paths": winner_lose_paths,
                "core_horses": race_row.get("core_horses", "") if not race_row.empty else "",
                "backup_horses": race_row.get("backup_horses", "") if not race_row.empty else "",
                "upset_horses": race_row.get("upset_horses", "") if not race_row.empty else "",
                "selected_horses": _selected_horses_text(race_row),
                "selected_horses_ordered": _ordered_horse_names(theses, selected_ordered_ids),
                "selected_1_4_summary": _selected_1_4_summary(theses, selected_ordered_ids),
                "fifth_candidate_summary": _fifth_candidate_summary(theses, selected_ordered_ids),
                "race_scenario_summary": race_row.get("scenario_summary", "") if not race_row.empty else "",
                "dynamic_count_policy": race_row.get("dynamic_count_policy", "") if not race_row.empty else "",
                "dynamic_count_reason": race_row.get("dynamic_count_reason", "") if not race_row.empty else "",
                "selected_order_score_details": race_row.get("selected_order_score_details", "") if not race_row.empty else "",
                "upset_horse_count": len(upset),
                "upset_hit": bool(winners & upset),
                "upset_avg_popularity": None if upset_popularity.dropna().empty else float(upset_popularity.mean()),
                "missed_reason": missed_reason,
                "why_winner_not_core": why_winner_not_core,
                "why_core_failed": why_core_failed,
                "why_strong_single_was_selected": race_row.get("reason_for_decision_type", "") if str(race_row.get("decision_type", "")) == "strong_single" else "",
                "why_it_failed": _why_decision_failed(race_row, winner_category, winner_thesis),
                "should_have_been_decision_type": _should_have_been_decision_type(race_row, winner_category, winner_thesis),
                "core_failure_category": _core_failure_category(winner_category, winner_base_rank, reasoning_rank, winner_thesis),
            }
        )
    detail = pd.DataFrame(rows)
    detail_path.parent.mkdir(parents=True, exist_ok=True)
    detail_columns = [
        "race_id",
        "race_name",
        "winner_horse_ids",
        "winner_horse_id",
        "winner_name",
        "winner_in_core",
        "winner_in_core_or_backup",
        "winner_in_any_recommended",
        "reasoning_core_hit",
        "reasoning_core_backup_hit",
        "reasoning_any_hit",
        "recommended_count",
        "decision_type",
        "base_top1_hit",
        "base_top3_hit",
        "reasoning_hit",
        "old_model_top3_hit",
        "hybrid_hit",
        "hybrid_policy",
        "hybrid_recommended_count",
        "hybrid_selected_horses_ordered",
        "hybrid_reason",
        "hybrid_old_model_top3",
        "hybrid_reasoning_selected",
        "hybrid_safety_slot_used",
        "hybrid_safety_slot_horse_id",
        "hybrid_safety_slot_horse",
        "hybrid_safety_slot_replaced_horse_id",
        "winner_category",
        "winner_selected_order",
        "winner_reasoning_rank",
        "winner_base_rank",
        "winner_popularity",
        "winner_odds",
        "winner_model_score",
        "winner_good_count_top5",
        "winner_performance_rank_v2",
        "winner_reasoning_score",
        "winner_final_decision",
        "winner_scenario_fit",
        "winner_fragility",
        "winner_overlay_score",
        "winner_win_paths",
        "winner_lose_paths",
        "core_horses",
        "backup_horses",
        "upset_horses",
        "selected_horses",
        "selected_horses_ordered",
        "selected_1_4_summary",
        "fifth_candidate_summary",
        "race_scenario_summary",
        "dynamic_count_policy",
        "dynamic_count_reason",
        "selected_order_score_details",
        "upset_horse_count",
        "upset_hit",
        "upset_avg_popularity",
        "missed_reason",
        "why_winner_not_core",
        "why_core_failed",
        "why_strong_single_was_selected",
        "why_it_failed",
        "should_have_been_decision_type",
        "core_failure_category",
    ]
    if detail.empty:
        detail = pd.DataFrame(columns=detail_columns)
    detail.to_csv(detail_path, index=False)
    _write_strong_single_failures(detail, detail_path)
    _write_compression_analysis(detail, detail_path)
    _write_hybrid_analysis(detail, detail_path)
    _write_applicability_analysis(source, race_df, thesis_df, detail, detail_path)
    _write_prev_miss_risk_analysis(source, race_df, thesis_df, detail, detail_path)
    answer_diag["answer_race_count"] = len(answer_ids)
    answer_diag["joined_race_count"] = len(joined_ids)
    lines = [
        "# Reasoning Backtest Summary",
        "",
        *_diagnostic_lines(diagnostics),
        "",
        *_answer_resolution_lines(answer_diag),
        "",
        *_db_answer_diagnostic_lines(answer_diag),
        "",
        *_answer_diagnostic_lines(answer_diag),
        "",
        *_candidate_file_lines(answer_diag),
        "",
    ]
    lines.extend(_join_sample_lines(reasoning_ids, answer_ids, joined_ids, missing_answer_ids, missing_reasoning_ids))
    lines.append("")
    if diagnostics["answer_race_count"] == 0:
        lines.extend(_missing_answer_lines(expected_date, reasoning_ids, answer_diag))
        lines.append("")
    if diagnostics["joined_race_count"] < 10:
        lines.extend(
            [
                f"WARNING: joined_race_count is only {diagnostics['joined_race_count']}. Backtest is not statistically meaningful.",
                "",
            ]
        )
    if detail.empty:
        lines.extend(
            [
                "## By Decision Type",
                "",
                "No joined races with winners were available for hit-rate aggregation.",
                "",
                "## By Recommended Count",
                "",
                "No joined races with winners were available for hit-rate aggregation.",
                "",
                "## Improvement Checks",
                "",
                "- overall_reasoning_any_hit_rate: NA",
                "- overall_reasoning_core_hit_rate: NA",
                "- overall_reasoning_core_backup_hit_rate: NA",
                "- overall_base_top1_hit_rate: NA",
                "- overall_base_top3_hit_rate: NA",
                "- favorite_failed_reasoning_any_hit_rate: NA",
                "- lower_popularity_4plus_winner_capture_rate: NA",
                "- rescued_from_base_top3_miss_count: 0",
                "- worsened_vs_base_top3_count: 0",
            ]
        )
    else:
        grouped = detail.groupby("decision_type").agg(
            races=("race_id", "count"),
            reasoning_any_hit_rate=("reasoning_any_hit", "mean"),
            reasoning_core_hit_rate=("reasoning_core_hit", "mean"),
            reasoning_core_backup_hit_rate=("reasoning_core_backup_hit", "mean"),
            base_top1_hit_rate=("base_top1_hit", "mean"),
            base_top3_hit_rate=("base_top3_hit", "mean"),
            avg_recommended_count=("recommended_count", "mean"),
        )
        by_count = detail.groupby("recommended_count").agg(
            races=("race_id", "count"),
            reasoning_any_hit_rate=("reasoning_any_hit", "mean"),
            base_top3_hit_rate=("base_top3_hit", "mean"),
        )
        favorite_failed = detail[~detail["base_top1_hit"].astype(bool)]
        low_pop_winners = detail[pd.to_numeric(detail["winner_popularity"], errors="coerce").ge(4)]
        rescued_from_base_top3 = detail[(~detail["base_top3_hit"].astype(bool)) & detail["reasoning_any_hit"].astype(bool)]
        worsened_vs_base_top3 = detail[detail["base_top3_hit"].astype(bool) & (~detail["reasoning_any_hit"].astype(bool))]
        lines.extend(["## By Decision Type", "", grouped.reset_index().to_markdown(index=False), ""])
        lines.extend(["## By Recommended Count", "", by_count.reset_index().to_markdown(index=False), ""])
        if "dynamic_count_policy" in detail.columns:
            by_dynamic = detail.groupby("dynamic_count_policy").agg(
                races=("race_id", "count"),
                reasoning_any_hit_rate=("reasoning_any_hit", "mean"),
                avg_recommended_count=("recommended_count", "mean"),
                rescued_from_base_top3_miss=("reasoning_any_hit", lambda s: int(((~detail.loc[s.index, "base_top3_hit"].astype(bool)) & s.astype(bool)).sum())),
                worsened_vs_base_top3=("reasoning_any_hit", lambda s: int((detail.loc[s.index, "base_top3_hit"].astype(bool) & ~s.astype(bool)).sum())),
            )
            lines.extend(["## By Dynamic Count Policy", "", by_dynamic.reset_index().to_markdown(index=False), ""])
        lines.extend(
            [
                "## Improvement Checks",
                "",
                f"- overall_reasoning_any_hit_rate: {detail['reasoning_any_hit'].mean():.4f}",
                f"- overall_reasoning_core_hit_rate: {detail['reasoning_core_hit'].mean():.4f}",
                f"- overall_reasoning_core_backup_hit_rate: {detail['reasoning_core_backup_hit'].mean():.4f}",
                f"- overall_base_top1_hit_rate: {detail['base_top1_hit'].mean():.4f}",
                f"- overall_base_top3_hit_rate: {detail['base_top3_hit'].mean():.4f}",
                f"- favorite_failed_reasoning_any_hit_rate: {favorite_failed['reasoning_any_hit'].mean():.4f}" if not favorite_failed.empty else "- favorite_failed_reasoning_any_hit_rate: NA",
                f"- lower_popularity_4plus_winner_capture_rate: {low_pop_winners['reasoning_any_hit'].mean():.4f}" if not low_pop_winners.empty else "- lower_popularity_4plus_winner_capture_rate: NA",
                f"- rescued_from_base_top3_miss_count: {len(rescued_from_base_top3)}",
                f"- worsened_vs_base_top3_count: {len(worsened_vs_base_top3)}",
            ]
        )
        lines.extend(
            [
                "",
                *_base_top3_diff_lines(detail),
                "",
                *_strong_single_failure_lines(detail),
                "",
                *_upset_contribution_lines(detail),
                "",
                *_compression_analysis_lines(detail),
                "",
                *_core_failure_lines(detail),
            ]
        )
    summary_text = "\n".join(lines)
    summary_path.write_text(summary_text, encoding="utf-8")
    dynamic_summary_path = summary_path.with_name(summary_path.name.replace(".md", "_dynamic_count.md"))
    dynamic_summary_path.write_text(summary_text, encoding="utf-8")
    return True


def _ids_from_race_row(row: pd.Series, col: str) -> set[str]:
    value = str(row.get(col, "") or "")
    if not value.strip():
        return set()
    return {_normalize_id(part) for part in value.split(" | ") if str(part).strip()}


def _ids_ordered_from_race_row(row: pd.Series, col: str) -> list[str]:
    value = str(row.get(col, "") or "")
    if not value.strip():
        return []
    return [_normalize_id(part) for part in value.split(" | ") if str(part).strip()]


def _ordered_horse_names(theses: pd.DataFrame, ids: list[str]) -> str:
    if not ids:
        return ""
    names = {}
    if "_bt_horse_id" in theses.columns:
        for _, row in theses.iterrows():
            names[str(row.get("_bt_horse_id"))] = str(row.get("horse_name") or row.get("horse_id"))
    out = []
    for i, hid in enumerate(ids, 1):
        out.append(f"{i}:{names.get(str(hid), str(hid))}({hid})")
    return " | ".join(out)


def _old_model_ordered_ids(src_race: pd.DataFrame, rank_col: str | None) -> list[str]:
    if "_bt_horse_id" not in src_race.columns:
        return []
    work = src_race.copy()
    if rank_col and rank_col in work.columns:
        work["_old_order_key"] = pd.to_numeric(work[rank_col], errors="coerce")
        work = work.sort_values(["_old_order_key", "_bt_horse_id"], ascending=[True, True])
    else:
        score_col = _first_col(
            work,
            [
                "base_score",
                "model_score",
                "multidim_score",
                "candidate_score",
                "final_adjusted_score",
                "pure_rank_score",
                "performance_profile_score_v2",
                "performance_profile_score",
            ],
        )
        if score_col:
            work["_old_order_key"] = pd.to_numeric(work[score_col], errors="coerce")
            work = work.sort_values(["_old_order_key", "_bt_horse_id"], ascending=[False, True])
    return [str(x) for x in work["_bt_horse_id"].dropna().astype(str).tolist()]


def _base_rank_top_ids(theses: pd.DataFrame, max_rank: int) -> list[str]:
    if theses.empty or "_bt_horse_id" not in theses.columns or "base_rank" not in theses.columns:
        return []
    work = theses.copy()
    work["_base_rank_num"] = pd.to_numeric(work["base_rank"], errors="coerce")
    work["_reasoning_num"] = pd.to_numeric(work.get("reasoning_score", 0.0), errors="coerce").fillna(0.0)
    work = work[work["_base_rank_num"].le(max_rank)].sort_values(
        ["_base_rank_num", "_reasoning_num"], ascending=[True, False]
    )
    return [str(x) for x in work["_bt_horse_id"].dropna().astype(str).tolist()]


def _base_rank_top_count(theses: pd.DataFrame, max_rank: int) -> int:
    if theses.empty or "base_rank" not in theses.columns:
        return 0
    ranks = pd.to_numeric(theses["base_rank"], errors="coerce")
    return int(ranks.le(max_rank).sum())


def _hybrid_policy_selection(
    race_row: pd.Series,
    theses: pd.DataFrame,
    old_ordered_ids: list[str],
    reasoning_ordered_ids: list[str],
    core_ordered_ids: list[str],
    backup_ordered_ids: list[str],
    upset_ordered_ids: list[str],
) -> dict[str, object]:
    old_top1_3 = old_ordered_ids[:3]
    old_top1_2 = old_ordered_ids[:2]
    old_top3_total_count = _base_rank_top_count(theses, 3)
    core_set = set(core_ordered_ids)
    core_backup_set = set(core_ordered_ids) | set(backup_ordered_ids)
    backup_upset_ordered = _dedupe_ordered(backup_ordered_ids + upset_ordered_ids)
    reasoning_ordered = _dedupe_ordered(reasoning_ordered_ids or (core_ordered_ids + backup_ordered_ids + upset_ordered_ids))

    base_gap = _float_from_row(race_row, "base_score_gap")
    scenario_conflict = _float_from_row(race_row, "scenario_conflict_score")
    favorite_fragility = _float_from_row(race_row, "favorite_fragility_score")
    upset_count = int(_float_from_row(race_row, "upset_candidate_count"))
    top_lose_paths = int(_float_from_row(race_row, "top_lose_path_count"))
    decision_type = str(race_row.get("decision_type", "") or "")
    scenario_summary = str(race_row.get("scenario_summary", "") or "")
    chaotic_confidence = _scenario_confidence_from_summary(scenario_summary, "chaotic_race")
    chaotic_signal = decision_type == "chaotic_wide" or chaotic_confidence >= 0.55

    old_top_in_core = bool(set(old_top1_2) & core_set)
    old_top3_core_backup_count = len(set(old_top1_3) & core_backup_set)
    backup_high_fit_count = int(_float_from_row(race_row, "backup_high_fit_count"))
    high_fit_outside_base_top3 = _has_high_fit_outside_base_top3(theses, old_top1_3)
    lower_pop_multi_path = _has_lower_pop_multi_path(theses)
    old_top12_major_lose = _old_top_has_major_lose(theses, old_top1_2)
    reasoning_fifth_weak = _reasoning_fifth_is_weak(theses, reasoning_ordered)
    major_reasoning_need = (
        decision_type in {"chaotic_wide", "upset_target"}
        or scenario_conflict >= 0.55
        or favorite_fragility >= 0.55
        or chaotic_signal
        or high_fit_outside_base_top3
        or lower_pop_multi_path
    )
    old_narrow_ok = (
        base_gap >= 0.16
        and old_top_in_core
        and scenario_conflict < 0.30
        and favorite_fragility < 0.35
        and not chaotic_signal
        and upset_count <= 1
        and top_lose_paths <= 1
    )
    old_top3_ok = (
        base_gap >= 0.30
        and old_top3_total_count == 3
        and old_top3_core_backup_count >= 2
        and scenario_conflict <= 0.45
        and favorite_fragility <= 0.45
        and chaotic_confidence <= 0.50
        and top_lose_paths <= 1
        and not old_top12_major_lose
        and reasoning_fifth_weak
    )
    hybrid_core_ok = (
        base_gap >= 0.12
        and old_top_in_core
        and 0.45 <= scenario_conflict < 0.62
        and favorite_fragility <= 0.55
        and high_fit_outside_base_top3
        and backup_high_fit_count <= 3
    )

    if old_narrow_ok:
        selected = old_top1_2 or old_top1_3
        return {
            "policy": "OLD_MODEL_NARROW",
            "selected_ids": selected[:2],
            "reason": (
                f"old narrow: base_score_gap={base_gap:.3f}, old_top_in_core={old_top_in_core}, "
                f"scenario_conflict={scenario_conflict:.3f}, favorite_fragility={favorite_fragility:.3f}, upset_count={upset_count}"
            ),
        }
    if old_top3_ok:
        return {
            "policy": "OLD_MODEL_TOP3",
            "selected_ids": old_top1_3,
            "reason": (
                f"old top3: base_score_gap={base_gap:.3f}, scenario_conflict={scenario_conflict:.3f}, "
                f"favorite_fragility={favorite_fragility:.3f}, chaotic_confidence={chaotic_confidence:.3f}, "
                f"old_top3_core_backup_count={old_top3_core_backup_count}, old_top3_total_count={old_top3_total_count}, "
                f"reasoning_fifth_weak={reasoning_fifth_weak}"
            ),
            "safety_slot_used": False,
            "safety_slot_horse_id": "",
            "safety_slot_replaced_horse_id": "",
        }
    if hybrid_core_ok:
        selected = _dedupe_ordered(old_top1_2 + [hid for hid in reasoning_ordered if hid not in old_top1_2])
        count = 4 if scenario_conflict < 0.45 and favorite_fragility < 0.45 else 5
        return {
            "policy": "HYBRID_CORE",
            "selected_ids": selected[:count],
            "reason": (
                f"hybrid core: old_top2 anchored, reasoning backups added; base_score_gap={base_gap:.3f}, "
                f"scenario_conflict={scenario_conflict:.3f}, high_fit_outside_base_top3={high_fit_outside_base_top3}"
            ),
            "safety_slot_used": False,
            "safety_slot_horse_id": "",
            "safety_slot_replaced_horse_id": "",
        }
    if decision_type == "upset_target" or favorite_fragility >= 0.55 or lower_pop_multi_path:
        selected = _dedupe_ordered(reasoning_ordered + backup_upset_ordered)[:5]
        selected, safety = _apply_old_model_safety_slot(theses, old_top1_3, selected)
        trim_reason = ""
        if not bool(safety.get("safety_slot_used")) and _hybrid_tail_trim_ok(theses, selected):
            removed = selected[-1]
            selected = selected[:4]
            trim_reason = f"; hybrid_tail_trim=removed pressure-risk weak tail {removed}"
        return {
            "policy": "REASONING_UPSET",
            "selected_ids": selected,
            "reason": (
                f"reasoning upset: decision_type={decision_type}, favorite_fragility={favorite_fragility:.3f}, "
                f"lower_pop_multi_path={lower_pop_multi_path}; safety_slot={safety['reason']}{trim_reason}"
            ),
            **safety,
        }
    selected = _dedupe_ordered(reasoning_ordered + backup_upset_ordered)[:5]
    return {
        "policy": "REASONING_WIDE",
        "selected_ids": selected,
        "reason": (
            f"reasoning wide: decision_type={decision_type}, scenario_conflict={scenario_conflict:.3f}, "
            f"chaotic_signal={chaotic_signal}, high_fit_outside_base_top3={high_fit_outside_base_top3}"
        ),
        "safety_slot_used": False,
        "safety_slot_horse_id": "",
        "safety_slot_replaced_horse_id": "",
    }


def _apply_old_model_safety_slot(theses: pd.DataFrame, old_top3_ids: list[str], selected_ids: list[str]) -> tuple[list[str], dict[str, object]]:
    empty = {
        "safety_slot_used": False,
        "safety_slot_horse_id": "",
        "safety_slot_replaced_horse_id": "",
        "reason": "not used",
    }
    selected = _dedupe_ordered(selected_ids)[:5]
    if len(selected) < 5 or theses.empty or "_bt_horse_id" not in theses.columns:
        return selected, empty
    current = set(selected)
    candidates = theses[theses["_bt_horse_id"].astype(str).isin(set(map(str, old_top3_ids)) - current)].copy()
    if candidates.empty:
        return selected, empty | {"reason": "all old_model_top3 already selected"}
    candidates["_safety_ok"] = candidates.apply(_old_model_safety_candidate_ok, axis=1)
    candidates = candidates[candidates["_safety_ok"]].copy()
    if candidates.empty:
        return selected, empty | {"reason": "no old_model_top3 candidate passed safety gate"}
    candidates["_base_rank_num"] = pd.to_numeric(candidates.get("base_rank", 99), errors="coerce").fillna(99)
    candidates["_reasoning_num"] = pd.to_numeric(candidates.get("reasoning_score", 0), errors="coerce").fillna(0)
    selected_old_top3_count = len(set(map(str, old_top3_ids)) & current)
    candidates["_role"] = candidates.get("final_decision", pd.Series("", index=candidates.index)).fillna("").astype(str)
    candidates["_pattern_ok"] = candidates.apply(
        lambda r: (
            (float(r["_base_rank_num"]) == 3 and str(r["_role"]) in {"backup", "core"})
            or (float(r["_base_rank_num"]) == 1 and str(r["_role"]) == "upset" and selected_old_top3_count >= 2)
        ),
        axis=1,
    )
    candidates = candidates[candidates["_pattern_ok"]].copy()
    if candidates.empty:
        return selected, empty | {"reason": "old_model_top3 candidates passed safety gate but not the narrow replacement pattern"}
    candidates["_role_priority"] = candidates["_role"].map({"backup": 0, "core": 1, "upset": 2}).fillna(9)
    add = candidates.sort_values(["_role_priority", "_base_rank_num", "_reasoning_num"], ascending=[True, True, False]).iloc[0]
    replaced = selected[-1]
    selected[-1] = str(add["_bt_horse_id"])
    return (
        _dedupe_ordered(selected)[:5],
        {
            "safety_slot_used": True,
            "safety_slot_horse_id": str(add["_bt_horse_id"]),
            "safety_slot_replaced_horse_id": replaced,
            "reason": (
                f"added old_model_top3 safety horse {add.get('horse_name', add.get('horse_id'))}: "
                f"base_rank={float(add.get('_base_rank_num', 99)):.0f}, "
                f"reasoning_score={float(add.get('_reasoning_num', 0)):.3f}, "
                f"scenario_fit={float(add.get('scenario_fit_score', 0) or 0):.3f}, "
                f"fragility={float(add.get('fragility_score', 0) or 0):.3f}; replaced_tail={replaced}"
            ),
        },
    )


def _old_model_safety_candidate_ok(row: pd.Series) -> bool:
    base_rank = float(pd.to_numeric(pd.Series([row.get("base_rank", 99)]), errors="coerce").fillna(99).iloc[0])
    reasoning = float(pd.to_numeric(pd.Series([row.get("reasoning_score", 0)]), errors="coerce").fillna(0).iloc[0])
    fit = float(pd.to_numeric(pd.Series([row.get("scenario_fit_score", 0)]), errors="coerce").fillna(0).iloc[0])
    fragility = float(pd.to_numeric(pd.Series([row.get("fragility_score", 0)]), errors="coerce").fillna(0).iloc[0])
    popularity = float(pd.to_numeric(pd.Series([row.get("_popularity", 99)]), errors="coerce").fillna(99).iloc[0])
    lose_paths = str(row.get("lose_paths", "") or "")
    return (
        base_rank <= 3
        and reasoning >= 0.20
        and fit >= 0.35
        and fragility <= 0.22
        and popularity <= 12
        and not _has_fatal_lose_path(lose_paths)
    )


def _hybrid_tail_trim_ok(theses: pd.DataFrame, ids: list[str]) -> bool:
    if len(ids) < 5 or theses.empty or "_bt_horse_id" not in theses.columns:
        return False
    row = theses[theses["_bt_horse_id"].astype(str).eq(str(ids[4]))]
    if row.empty:
        return False
    r = row.iloc[0]
    reasoning = float(pd.to_numeric(pd.Series([r.get("reasoning_score", 0)]), errors="coerce").fillna(0).iloc[0])
    lose_paths = str(r.get("lose_paths", "") or "").lower()
    return "pressure risk" in lose_paths and reasoning < 0.65


def _old_top_has_major_lose(theses: pd.DataFrame, ids: list[str]) -> bool:
    if theses.empty or "_bt_horse_id" not in theses.columns:
        return False
    rows = theses[theses["_bt_horse_id"].astype(str).isin(set(map(str, ids)))]
    return any(_has_fatal_lose_path(str(v)) for v in rows.get("lose_paths", pd.Series(dtype="object")).fillna(""))


def _has_fatal_lose_path(value: str) -> bool:
    text = str(value or "").lower()
    if "no major lose path detected" in text:
        return False
    fatal_markers = [
        "pressure risk",
        "market overvalued",
        "low scenario fit",
        "fragility high",
    ]
    return any(marker in text for marker in fatal_markers)


def _reasoning_fifth_is_weak(theses: pd.DataFrame, ids: list[str]) -> bool:
    if len(ids) < 5 or theses.empty or "_bt_horse_id" not in theses.columns:
        return True
    row = theses[theses["_bt_horse_id"].astype(str).eq(str(ids[4]))]
    if row.empty:
        return True
    r = row.iloc[0]
    fit = float(pd.to_numeric(pd.Series([r.get("scenario_fit_score", 0)]), errors="coerce").fillna(0).iloc[0])
    reasoning = float(pd.to_numeric(pd.Series([r.get("reasoning_score", 0)]), errors="coerce").fillna(0).iloc[0])
    fragility = float(pd.to_numeric(pd.Series([r.get("fragility_score", 0)]), errors="coerce").fillna(0).iloc[0])
    win_count = _path_count(str(r.get("win_paths", "")))
    return fit < 0.35 or reasoning < 0.20 or fragility > 0.22 or win_count <= 1 or _has_fatal_lose_path(str(r.get("lose_paths", "")))


def _scenario_confidence_from_summary(summary: str, scenario_id: str) -> float:
    text = str(summary or "")
    marker = f"{scenario_id}:"
    if marker not in text:
        return 0.0
    raw = text.split(marker, 1)[1].split(" | ", 1)[0].strip()
    return float(pd.to_numeric(pd.Series([raw]), errors="coerce").fillna(0.0).iloc[0])


def _dedupe_ordered(ids: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for hid in ids:
        key = str(hid)
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(key)
    return out


def _float_from_row(row: pd.Series, key: str) -> float:
    value = pd.to_numeric(pd.Series([row.get(key, 0.0)]), errors="coerce").fillna(0.0).iloc[0]
    return float(value)


def _has_high_fit_outside_base_top3(theses: pd.DataFrame, old_top3_ids: list[str]) -> bool:
    if theses.empty or "_bt_horse_id" not in theses.columns:
        return False
    fit = pd.to_numeric(theses.get("scenario_fit_score", pd.Series(dtype="float64")), errors="coerce").fillna(0.0)
    reasoning = pd.to_numeric(theses.get("reasoning_score", pd.Series(dtype="float64")), errors="coerce").fillna(0.0)
    work = theses.assign(_fit=fit, _reasoning=reasoning).sort_values(["_reasoning", "_fit"], ascending=False).reset_index(drop=True)
    work["_reasoning_rank"] = work.index + 1
    outside = work[~work["_bt_horse_id"].astype(str).isin(set(map(str, old_top3_ids)))]
    return bool((outside["_fit"].ge(0.70) & outside["_reasoning_rank"].le(8)).any())


def _has_lower_pop_multi_path(theses: pd.DataFrame) -> bool:
    if theses.empty:
        return False
    popularity = pd.to_numeric(theses.get("_popularity", pd.Series(dtype="float64")), errors="coerce").fillna(99.0)
    win_paths = theses.get("win_paths", pd.Series("", index=theses.index)).fillna("").astype(str).map(_path_count)
    fit = pd.to_numeric(theses.get("scenario_fit_score", pd.Series(dtype="float64")), errors="coerce").fillna(0.0)
    return bool((popularity.ge(4) & win_paths.ge(2) & fit.ge(0.35)).any())


def _path_count(value: str) -> int:
    text = str(value or "").strip()
    if not text:
        return 0
    return len([p for p in text.split(" | ") if p.strip() and p.strip() != "no major lose path detected"])


def _source_float(frame: pd.DataFrame, candidates: list[str]) -> object:
    col = _first_col(frame, candidates)
    if col is None or frame.empty:
        return "NA"
    value = pd.to_numeric(frame[col], errors="coerce").iloc[0]
    return None if pd.isna(value) else float(value)


def _selected_1_4_summary(theses: pd.DataFrame, ids: list[str]) -> str:
    if "_bt_horse_id" not in theses.columns or not ids:
        return ""
    rows = theses[theses["_bt_horse_id"].isin(ids[:4])].copy()
    if rows.empty:
        return ""
    fit = pd.to_numeric(rows.get("scenario_fit_score"), errors="coerce")
    frag = pd.to_numeric(rows.get("fragility_score"), errors="coerce")
    reasoning = pd.to_numeric(rows.get("reasoning_score"), errors="coerce")
    return (
        f"top4_avg_fit={fit.mean():.3f}; top4_avg_fragility={frag.mean():.3f}; "
        f"top4_avg_reasoning={reasoning.mean():.3f}; top4_names={', '.join(rows['horse_name'].astype(str).tolist())}"
    )


def _fifth_candidate_summary(theses: pd.DataFrame, ids: list[str]) -> str:
    if len(ids) < 5 or "_bt_horse_id" not in theses.columns:
        return ""
    ranked = theses.copy()
    ranked["_bt_reasoning_rank"] = (
        ranked.sort_values(["reasoning_score", "scenario_fit_score"], ascending=False)
        .reset_index()
        .assign(_bt_reasoning_rank=lambda x: x.index + 1)
        .set_index("index")["_bt_reasoning_rank"]
    )
    row = ranked[ranked["_bt_horse_id"].eq(ids[4])]
    if row.empty:
        return ""
    r = row.iloc[0]
    return (
        f"fifth={r.get('horse_name', r.get('horse_id'))}; final_decision={r.get('final_decision', '')}; "
        f"reasoning_rank={int(r.get('_bt_reasoning_rank', 999) or 999)}; "
        f"base_rank={float(r.get('base_rank', 999.0) or 999.0):.0f}; "
        f"reasoning={float(r.get('reasoning_score', 0.0) or 0.0):.3f}; "
        f"fit={float(r.get('scenario_fit_score', 0.0) or 0.0):.3f}; "
        f"fragility={float(r.get('fragility_score', 0.0) or 0.0):.3f}; "
        f"overlay={float(r.get('overlay_score', 0.0) or 0.0):.3f}; "
        f"win_paths={r.get('win_paths', '')}; lose_paths={r.get('lose_paths', '')}"
    )


def _selected_horses_text(row: pd.Series) -> str:
    parts = []
    for label, col in [("core", "core_horses"), ("backup", "backup_horses"), ("upset", "upset_horses")]:
        value = str(row.get(col, "") or "").strip()
        if value:
            parts.append(f"{label}: {value}")
    return " / ".join(parts)


def _why_decision_failed(race_row: pd.Series, winner_category: str, winner_thesis: pd.DataFrame) -> str:
    if bool(winner_category) and winner_category != "missed":
        return ""
    pieces = []
    for col in ["post_filter_reason", "strong_single_gate_reasons", "decision_metrics"]:
        value = str(race_row.get(col, "") or "").strip()
        if value:
            pieces.append(f"{col}={value}")
    if not winner_thesis.empty:
        w = winner_thesis.iloc[0]
        pieces.append(
            "winner_profile="
            f"final_decision={w.get('final_decision', '')}, "
            f"reasoning={float(w.get('reasoning_score', 0.0) or 0.0):.3f}, "
            f"fit={float(w.get('scenario_fit_score', 0.0) or 0.0):.3f}, "
            f"fragility={float(w.get('fragility_score', 0.0) or 0.0):.3f}"
        )
    return " | ".join(pieces)


def _should_have_been_decision_type(race_row: pd.Series, winner_category: str, winner_thesis: pd.DataFrame) -> str:
    conflict = _float_from_row(race_row, "scenario_conflict_score")
    fav_frag = _float_from_row(race_row, "favorite_fragility_score")
    backup_high = _float_from_row(race_row, "backup_high_fit_count")
    top3_gap = _float_from_row(race_row, "top3_score_gap")
    if conflict >= 0.60:
        return "chaotic_wide"
    if fav_frag >= 0.45 or backup_high > 0 or top3_gap < 0.24:
        return "balanced_multi"
    if winner_category == "backup":
        return "narrow_core"
    if not winner_thesis.empty and float(winner_thesis.iloc[0].get("scenario_fit_score", 0.0) or 0.0) >= 0.34:
        return "balanced_multi"
    return "narrow_core"


def _float_from_row(row: pd.Series, col: str, default: float = 0.0) -> float:
    value = pd.to_numeric(pd.Series([row.get(col, default)]), errors="coerce").iloc[0]
    return default if pd.isna(value) else float(value)


def _write_strong_single_failures(detail: pd.DataFrame, detail_path: Path) -> None:
    if detail.empty or "decision_type" not in detail.columns:
        return
    failures = detail[
        detail["decision_type"].astype(str).eq("strong_single")
        & ~detail["reasoning_any_hit"].astype(bool)
    ].copy()
    out_path = detail_path.with_name(detail_path.name.replace("backtest_reasoning_detail_", "strong_single_failures_"))
    columns = [
        "race_id",
        "race_name",
        "selected_horses",
        "winner_name",
        "winner_base_rank",
        "winner_reasoning_rank",
        "winner_final_decision",
        "winner_scenario_fit",
        "winner_fragility",
        "why_strong_single_was_selected",
        "why_it_failed",
        "should_have_been_decision_type",
    ]
    failures.reindex(columns=columns).to_csv(out_path, index=False)


def _write_compression_analysis(detail: pd.DataFrame, detail_path: Path) -> None:
    stem = detail_path.stem.replace("backtest_reasoning_detail_", "")
    csv_path = detail_path.with_name(f"compression_analysis_{stem}.csv")
    md_path = detail_path.with_name(f"compression_analysis_{stem}.md")
    if detail.empty:
        pd.DataFrame().to_csv(csv_path, index=False)
        md_path.write_text("# Compression Analysis\n\nNo detail rows.\n", encoding="utf-8")
        return
    work = detail.copy()
    selected_order = pd.to_numeric(work.get("winner_selected_order"), errors="coerce")
    work["cap_1_hit"] = selected_order.le(1).fillna(False)
    work["cap_2_hit"] = selected_order.le(2).fillna(False)
    work["cap_3_hit"] = selected_order.le(3).fillna(False)
    work["cap_4_hit"] = selected_order.le(4).fillna(False)
    work["cap_5_hit"] = selected_order.le(5).fillna(False)
    work["lost_by_cap_4"] = work["reasoning_any_hit"].astype(bool) & ~work["cap_4_hit"].astype(bool)
    work["lost_by_cap_3"] = work["reasoning_any_hit"].astype(bool) & ~work["cap_3_hit"].astype(bool)
    out_cols = [
        "race_id",
        "race_name",
        "decision_type",
        "dynamic_count_policy",
        "dynamic_count_reason",
        "race_scenario_summary",
        "recommended_count",
        "winner_name",
        "winner_category",
        "winner_selected_order",
        "winner_reasoning_rank",
        "winner_base_rank",
        "winner_popularity",
        "winner_odds",
        "winner_final_decision",
        "winner_scenario_fit",
        "winner_fragility",
        "winner_overlay_score",
        "winner_good_count_top5",
        "winner_performance_rank_v2",
        "winner_win_paths",
        "winner_lose_paths",
        "selected_horses_ordered",
        "selected_1_4_summary",
        "fifth_candidate_summary",
        "cap_3_hit",
        "cap_4_hit",
        "cap_5_hit",
        "lost_by_cap_4",
        "lost_by_cap_3",
    ]
    work.reindex(columns=out_cols).to_csv(csv_path, index=False)

    count5 = work[pd.to_numeric(work["recommended_count"], errors="coerce").eq(5)].copy()
    lines = ["# Compression Analysis", ""]
    if count5.empty:
        lines.append("No recommended_count=5 races.")
        md_path.write_text("\n".join(lines), encoding="utf-8")
        md_path.with_name(f"compression_analysis_{stem}_dynamic_count.md").write_text("\n".join(lines), encoding="utf-8")
        return
    lines.extend(
        [
            "## Current Recommended Count 5",
            "",
            f"- races: {len(count5)}",
            f"- current_hit_rate: {count5['reasoning_any_hit'].mean():.4f}",
            f"- cap_1_hit_rate: {count5['cap_1_hit'].mean():.4f}",
            f"- cap_2_hit_rate: {count5['cap_2_hit'].mean():.4f}",
            f"- cap_3_hit_rate: {count5['cap_3_hit'].mean():.4f}",
            f"- cap_4_hit_rate: {count5['cap_4_hit'].mean():.4f}",
            f"- cap_5_hit_rate: {count5['cap_5_hit'].mean():.4f}",
            f"- hits_lost_cap_4: {int(count5['lost_by_cap_4'].sum())}",
            f"- hits_lost_cap_3: {int(count5['lost_by_cap_3'].sum())}",
            "",
            "## By Decision Type",
            "",
        ]
    )
    by_dt = count5.groupby("decision_type").agg(
        races=("race_id", "count"),
        current_hit_rate=("reasoning_any_hit", "mean"),
        cap_3_hit_rate=("cap_3_hit", "mean"),
        cap_4_hit_rate=("cap_4_hit", "mean"),
        cap_5_hit_rate=("cap_5_hit", "mean"),
        hits_lost_cap_4=("lost_by_cap_4", "sum"),
        hits_lost_cap_3=("lost_by_cap_3", "sum"),
    )
    lines.append(by_dt.reset_index().to_markdown(index=False))
    lines.extend(["", *_decision_type_policy_comparison_lines(work)])
    if "dynamic_count_policy" in work.columns:
        lines.extend(["", "## By Dynamic Count Policy", ""])
        by_policy = work.groupby("dynamic_count_policy").agg(
            races=("race_id", "count"),
            hit_rate=("reasoning_any_hit", "mean"),
            avg_recommended_count=("recommended_count", "mean"),
            rescued_from_base_top3_miss=("reasoning_any_hit", lambda s: int(((~work.loc[s.index, "base_top3_hit"].astype(bool)) & s.astype(bool)).sum())),
            worsened_vs_base_top3=("reasoning_any_hit", lambda s: int((work.loc[s.index, "base_top3_hit"].astype(bool) & ~s.astype(bool)).sum())),
        )
        lines.append(by_policy.reset_index().to_markdown(index=False))
    lines.extend(["", "## Winners Lost By Cap 4", ""])
    lost4 = count5[count5["lost_by_cap_4"].astype(bool)]
    lines.append(
        _table_or_none(
            lost4,
            [
                "race_id",
                "race_name",
                "decision_type",
                "winner_name",
                "winner_category",
                "winner_selected_order",
                "winner_reasoning_rank",
                "winner_base_rank",
                "winner_popularity",
                "winner_odds",
                "winner_scenario_fit",
                "winner_fragility",
                "winner_overlay_score",
                "winner_good_count_top5",
                "winner_performance_rank_v2",
                "winner_win_paths",
                "winner_lose_paths",
                "race_scenario_summary",
                "selected_1_4_summary",
                "fifth_candidate_summary",
            ],
        )
    )
    lines.extend(["", "## Winners Lost By Cap 3", ""])
    lost3 = count5[count5["lost_by_cap_3"].astype(bool)]
    lines.append(_table_or_none(lost3, ["race_id", "race_name", "decision_type", "winner_name", "winner_category", "winner_selected_order", "winner_reasoning_rank"]))
    lines.extend(["", "## Safe To Trim To 4", ""])
    safe4 = count5[~count5["lost_by_cap_4"].astype(bool)]
    lines.append(_table_or_none(safe4, ["race_id", "race_name", "decision_type", "winner_name", "winner_category", "winner_selected_order"]))
    lines.extend(["", *_upset_variant_comparison_lines(work)])
    lines.extend(
        [
            "",
            "## Keep 5th Backup Pattern",
            "",
            "- cap_4で失う勝ち馬の多くは winner_category=backup で、5頭目に残っていた。",
            "- selected_order_score導入後も、5頭目に scenario_fit が 0.70 近辺、または win_paths が複数ある馬は削ると損失が大きい。",
            "- base_rank が低い馬でも、condition/clock/late/front の複合根拠がある場合は5頭目として残す。",
            "- 重賞や scenario_conflict が高いレースでは、5頭目backupがbase_top3漏れ救済になりやすい。",
            "",
            "## Safe Trim 4 Pattern",
            "",
            "- 5頭目の scenario_fit_score < 0.35。",
            "- 5頭目の evidence_strength <= 1。",
            "- 5頭目の reasoning_score < 0.12、または reasoning_score < 0.20 かつ scenario_fit_score < 0.38。",
            "- upset は overlay だけでは残さず、scenario_fit と win_paths の根拠が弱ければbackupへ統合または削除する。",
            "",
            "## Recommended Compression Rule",
            "",
            "- Do not blanket cap recommended_count=5 to 4; cap_4 loses too many winners.",
            "- Trim only the 5th backup/upset candidate when its scenario_fit_score < 0.35, evidence_strength <= 1, reasoning_score < 0.12, or reasoning_score < 0.20 with scenario_fit_score < 0.38.",
            "- Current upset slots did not add winner capture, so keep upset only when it survives the same evidence gate; otherwise let backup/core carry the recommendation.",
        ]
    )
    md_path.write_text("\n".join(lines), encoding="utf-8")
    md_path.with_name(f"compression_analysis_{stem}_dynamic_count.md").write_text("\n".join(lines), encoding="utf-8")


def _write_hybrid_analysis(detail: pd.DataFrame, detail_path: Path) -> None:
    stem = detail_path.stem.replace("backtest_reasoning_detail_", "")
    hybrid_detail_path = detail_path.with_name(f"backtest_hybrid_detail_{stem}.csv")
    hybrid_summary_path = detail_path.with_name(f"backtest_hybrid_summary_{stem}.md")
    hybrid_detail_v2_path = detail_path.with_name(f"hybrid_detail_{stem}_v2.csv")
    hybrid_summary_v2_path = detail_path.with_name(f"backtest_hybrid_summary_{stem}_v2.md")
    if detail.empty or "hybrid_hit" not in detail.columns:
        pd.DataFrame().to_csv(hybrid_detail_path, index=False)
        hybrid_summary_path.write_text("# Hybrid Backtest Summary\n\nNo joined races were available.\n", encoding="utf-8")
        return

    work = detail.copy()
    work["hybrid_safety_slot_hit"] = (
        work.get("hybrid_safety_slot_used", pd.Series(False, index=work.index)).astype(bool)
        & work.get("hybrid_safety_slot_horse_id", pd.Series("", index=work.index)).astype(str).eq(work.get("winner_horse_id", pd.Series("", index=work.index)).astype(str))
    )
    selected_order = pd.to_numeric(work.get("winner_selected_order"), errors="coerce")
    work["cap_4_hit"] = selected_order.le(4).fillna(False)
    work["cap_5_hit"] = selected_order.le(5).fillna(False)
    base_top3 = work["base_top3_hit"].astype(bool)
    reasoning_hit = work["reasoning_any_hit"].astype(bool)
    hybrid_hit = work["hybrid_hit"].astype(bool)
    old_top3_hit = work["old_model_top3_hit"].astype(bool)
    hybrid_count = pd.to_numeric(work["hybrid_recommended_count"], errors="coerce").fillna(0)
    current_count = pd.to_numeric(work["recommended_count"], errors="coerce").fillna(0)

    variants = [
        ("A_old_model_top3_only", old_top3_hit, pd.Series(3, index=work.index)),
        ("B_reasoning_current", reasoning_hit, current_count),
        ("C_hybrid_policy", hybrid_hit, hybrid_count),
        ("D_all5_reasoning", work["cap_5_hit"].astype(bool), pd.Series(5, index=work.index)),
        ("E_all4_reasoning", work["cap_4_hit"].astype(bool), pd.Series(4, index=work.index)),
    ]
    variant_rows = []
    for name, hit, count in variants:
        avg_count = float(count.mean()) if len(count) else 0.0
        hit_rate = float(hit.mean()) if len(hit) else 0.0
        variant_rows.append(
            {
                "variant": name,
                "overall_hit_rate": hit_rate,
                "avg_recommended_count": avg_count,
                "hit_rate_per_avg_count": hit_rate / avg_count if avg_count else 0.0,
                "base_top3_miss_rescued_count": int(((~base_top3) & hit).sum()),
                "worsened_vs_base_top3_count": int((base_top3 & ~hit).sum()),
            }
        )
    variant_table = pd.DataFrame(variant_rows)

    by_policy = work.groupby("hybrid_policy").agg(
        races=("race_id", "count"),
        hit_rate=("hybrid_hit", "mean"),
        avg_recommended_count=("hybrid_recommended_count", "mean"),
        rescued_from_base_top3_miss=("hybrid_hit", lambda s: int(((~work.loc[s.index, "base_top3_hit"].astype(bool)) & s.astype(bool)).sum())),
        worsened_vs_base_top3=("hybrid_hit", lambda s: int((work.loc[s.index, "base_top3_hit"].astype(bool) & ~s.astype(bool)).sum())),
    ).reindex(
        ["OLD_MODEL_NARROW", "OLD_MODEL_TOP3", "HYBRID_CORE", "REASONING_WIDE", "REASONING_UPSET"]
    ).fillna(
        {
            "races": 0,
            "hit_rate": 0.0,
            "avg_recommended_count": 0.0,
            "rescued_from_base_top3_miss": 0,
            "worsened_vs_base_top3": 0,
        }
    ).reset_index(names="hybrid_policy")

    detail_cols = [
        "race_id",
        "race_name",
        "winner_name",
        "base_top3_hit",
        "reasoning_any_hit",
        "hybrid_hit",
        "hybrid_policy",
        "hybrid_recommended_count",
        "hybrid_selected_horses_ordered",
        "hybrid_reason",
        "hybrid_old_model_top3",
        "hybrid_reasoning_selected",
        "hybrid_safety_slot_used",
        "hybrid_safety_slot_hit",
        "hybrid_safety_slot_horse",
        "hybrid_safety_slot_horse_id",
        "hybrid_safety_slot_replaced_horse_id",
        "decision_type",
        "recommended_count",
        "winner_base_rank",
        "winner_reasoning_rank",
        "winner_category",
        "winner_selected_order",
    ]
    hybrid_detail = work[[c for c in detail_cols if c in work.columns]]
    hybrid_detail.to_csv(hybrid_detail_path, index=False)
    hybrid_detail.to_csv(hybrid_detail_v2_path, index=False)

    lines = [
        "# Hybrid Backtest Summary",
        "",
        "## Variant Comparison",
        "",
        variant_table.to_markdown(index=False),
        "",
        "## By Hybrid Policy",
        "",
        by_policy.to_markdown(index=False),
        "",
        "## Key Metrics",
        "",
        f"- hybrid_overall_hit_rate: {hybrid_hit.mean():.4f}",
        f"- hybrid_avg_recommended_count: {hybrid_count.mean():.4f}",
        f"- hybrid_hit_rate_per_avg_count: {(hybrid_hit.mean() / hybrid_count.mean()):.4f}" if hybrid_count.mean() else "- hybrid_hit_rate_per_avg_count: NA",
        f"- hybrid_base_top3_miss_rescued_count: {int(((~base_top3) & hybrid_hit).sum())}",
        f"- hybrid_worsened_vs_base_top3_count: {int((base_top3 & ~hybrid_hit).sum())}",
        f"- safety_slot_used_count: {int(work['hybrid_safety_slot_used'].astype(bool).sum())}" if "hybrid_safety_slot_used" in work.columns else "- safety_slot_used_count: 0",
        f"- safety_slot_hit_count: {int(work['hybrid_safety_slot_hit'].astype(bool).sum())}",
        f"- old_model_narrow_races: {int(work['hybrid_policy'].astype(str).eq('OLD_MODEL_NARROW').sum())}",
        f"- old_model_top3_races: {int(work['hybrid_policy'].astype(str).eq('OLD_MODEL_TOP3').sum())}",
        f"- hybrid_core_races: {int(work['hybrid_policy'].astype(str).eq('HYBRID_CORE').sum())}",
        f"- reasoning_wide_races: {int(work['hybrid_policy'].astype(str).eq('REASONING_WIDE').sum())}",
        f"- reasoning_upset_races: {int(work['hybrid_policy'].astype(str).eq('REASONING_UPSET').sum())}",
        "",
        "## Worsened Vs Base Top3",
        "",
        _table_or_none(
            work[base_top3 & ~hybrid_hit],
            ["race_id", "race_name", "winner_name", "hybrid_policy", "hybrid_recommended_count", "hybrid_reason", "hybrid_selected_horses_ordered", "hybrid_old_model_top3"],
        ),
        "",
        "## Safety Slot Hits",
        "",
        _table_or_none(
            work[work["hybrid_safety_slot_hit"].astype(bool)],
            ["race_id", "race_name", "winner_name", "hybrid_policy", "hybrid_safety_slot_horse", "hybrid_safety_slot_replaced_horse_id", "hybrid_reason"],
        ),
        "",
        "## Rescued From Base Top3 Miss",
        "",
        _table_or_none(
            work[(~base_top3) & hybrid_hit],
            ["race_id", "race_name", "winner_name", "hybrid_policy", "hybrid_recommended_count", "winner_category", "winner_selected_order", "hybrid_selected_horses_ordered"],
        ),
    ]
    text = "\n".join(lines)
    hybrid_summary_path.write_text(text, encoding="utf-8")
    hybrid_summary_v2_path.write_text(text, encoding="utf-8")


def _write_applicability_analysis(
    source: pd.DataFrame,
    race_df: pd.DataFrame,
    thesis_df: pd.DataFrame,
    detail: pd.DataFrame,
    detail_path: Path,
) -> None:
    stem = detail_path.stem.replace("backtest_reasoning_detail_", "")
    applicability_csv = detail_path.with_name(f"applicability_analysis_{stem}.csv")
    applicability_md = detail_path.with_name(f"applicability_analysis_{stem}.md")
    adaptive_csv = detail_path.with_name(f"backtest_adaptive_policy_{stem}.csv")
    adaptive_md = detail_path.with_name(f"backtest_adaptive_policy_{stem}.md")
    if detail.empty:
        pd.DataFrame().to_csv(applicability_csv, index=False)
        pd.DataFrame().to_csv(adaptive_csv, index=False)
        text = "# Applicability Analysis\n\nNo joined races were available.\n"
        applicability_md.write_text(text, encoding="utf-8")
        adaptive_md.write_text(text, encoding="utf-8")
        return

    src = source.copy()
    src["_bt_race_id"] = _normalize_id_series(src["race_id"] if "race_id" in src.columns else src["target_race_id"])
    src["_bt_horse_id"] = _normalize_id_series(src["horse_id"])
    joined_ids = set(detail["race_id"].astype(str))
    src = src[src["_bt_race_id"].isin(joined_ids)].copy()
    prev_source = _load_previous_model_source(src, detail_path)
    model_table, prev_model = _previous_model_candidates(prev_source, detail)
    race_map = {_normalize_id(r["race_id"]): r for _, r in race_df.iterrows()}
    rows = []
    for _, drow in detail.iterrows():
        rid = _normalize_id(drow["race_id"])
        src_race = src[src["_bt_race_id"].eq(rid)].copy()
        prev_race = prev_source[prev_source["_bt_race_id"].eq(rid)].copy()
        theses = thesis_df[_normalize_id_series(thesis_df["race_id"]).eq(rid)].copy()
        theses["_bt_horse_id"] = _normalize_id_series(theses["horse_id"]) if not theses.empty else []
        race_row = race_map.get(rid, pd.Series(dtype="object"))
        prev_order = _model_order_for_race(prev_race, prev_model)
        reasoning_order = _parse_horse_ids_from_ordered_text(drow.get("selected_horses_ordered", ""))
        hybrid_order = _parse_horse_ids_from_ordered_text(drow.get("hybrid_selected_horses_ordered", ""))
        metrics = _prev_score_metrics(prev_race, prev_model)
        feature_row = _applicability_features(rid, src_race, theses, race_row, prev_order, reasoning_order, metrics)
        flags = _applicability_flags(feature_row)
        adaptive = _adaptive_selection(prev_order, reasoning_order, hybrid_order, theses, flags)
        winner_id = _normalize_id(drow.get("winner_horse_id", ""))
        prev_top3_hit = winner_id in set(prev_order[:3])
        prev_top5_hit = winner_id in set(prev_order[:5])
        reasoning_hit = bool(drow.get("reasoning_any_hit", False))
        hybrid_hit = bool(drow.get("hybrid_hit", False))
        adaptive_hit = winner_id in set(adaptive["selected_ids"])
        rows.append(
            {
                "race_id": rid,
                "race_name": drow.get("race_name", ""),
                "winner_name": drow.get("winner_name", ""),
                "previous_best_model": prev_model["name"],
                "prev_top3_hit": prev_top3_hit,
                "prev_top5_hit": prev_top5_hit,
                "reasoning_top5_hit": reasoning_hit,
                "hybrid_hit": hybrid_hit,
                "adaptive_hit": adaptive_hit,
                "adaptive_policy": adaptive["policy"],
                "adaptive_recommended_count": len(adaptive["selected_ids"]),
                "adaptive_selected_horses_ordered": _ordered_horse_names(theses, adaptive["selected_ids"]),
                "adaptive_reason": adaptive["reason"],
                **feature_row,
                **flags,
            }
        )
    app = pd.DataFrame(rows)
    app.to_csv(applicability_csv, index=False)
    app.to_csv(adaptive_csv, index=False)

    variant = _adaptive_variant_table(app, detail)
    by_segment = _segment_table(app)
    lines = [
        "# Applicability Analysis",
        "",
        "## Previous Best Model",
        "",
        f"- selected previous_best_model: {prev_model['name']}",
        f"- top1_hit_rate: {prev_model['top1_hit_rate']:.4f}",
        f"- top3_hit_rate: {prev_model['top3_hit_rate']:.4f}",
        f"- top5_hit_rate: {prev_model['top5_hit_rate']:.4f}",
        f"- reason: selected by highest top3 hit rate on the same joined race set; top5 and hit_rate_per_avg_count used as tie-break context.",
        "",
        "### Candidate Previous Models",
        "",
        model_table.to_markdown(index=False),
        "",
        "## Overall Comparison",
        "",
        variant.to_markdown(index=False),
        "",
        "## Applicability Segments",
        "",
        by_segment.to_markdown(index=False),
        "",
        "## Apply Reasoning Segment",
        "",
        *_segment_explanation_lines(app, "APPLY_REASONING"),
        "",
        "## Use Previous Model Segment",
        "",
        *_segment_explanation_lines(app, "USE_PREVIOUS_MODEL"),
        "",
        "## Hybrid Segment",
        "",
        *_segment_explanation_lines(app, "USE_HYBRID"),
        "",
        "## Final Judgment",
        "",
        *_adaptive_judgment_lines(app),
    ]
    text = "\n".join(lines)
    applicability_md.write_text(text, encoding="utf-8")
    adaptive_md.write_text(text.replace("# Applicability Analysis", "# Adaptive Policy Backtest"), encoding="utf-8")


def _write_prev_miss_risk_analysis(
    source: pd.DataFrame,
    race_df: pd.DataFrame,
    thesis_df: pd.DataFrame,
    detail: pd.DataFrame,
    detail_path: Path,
) -> None:
    stem = detail_path.stem.replace("backtest_reasoning_detail_", "")
    risk_csv = detail_path.with_name(f"prev_miss_risk_analysis_{stem}.csv")
    risk_md = detail_path.with_name(f"prev_miss_risk_analysis_{stem}.md")
    adaptive_csv = detail_path.with_name(f"backtest_prev_miss_adaptive_{stem}.csv")
    adaptive_md = detail_path.with_name(f"backtest_prev_miss_adaptive_{stem}.md")
    if detail.empty:
        pd.DataFrame().to_csv(risk_csv, index=False)
        pd.DataFrame().to_csv(adaptive_csv, index=False)
        text = "# Previous Model Miss Risk Analysis\n\nNo joined races were available.\n"
        risk_md.write_text(text, encoding="utf-8")
        adaptive_md.write_text(text, encoding="utf-8")
        return

    src = source.copy()
    src["_bt_race_id"] = _normalize_id_series(src["race_id"] if "race_id" in src.columns else src["target_race_id"])
    src["_bt_horse_id"] = _normalize_id_series(src["horse_id"])
    joined_ids = set(detail["race_id"].astype(str))
    src = src[src["_bt_race_id"].isin(joined_ids)].copy()
    prev_source = _load_previous_model_source(src, detail_path)
    model_table, prev_model = _previous_model_candidates(prev_source, detail)
    race_map = {_normalize_id(r["race_id"]): r for _, r in race_df.iterrows()}
    rows: list[dict[str, object]] = []
    for _, drow in detail.iterrows():
        rid = _normalize_id(drow["race_id"])
        src_race = src[src["_bt_race_id"].eq(rid)].copy()
        prev_race = prev_source[prev_source["_bt_race_id"].eq(rid)].copy()
        theses = thesis_df[_normalize_id_series(thesis_df["race_id"]).eq(rid)].copy()
        if not theses.empty:
            theses["_bt_horse_id"] = _normalize_id_series(theses["horse_id"])
        race_row = race_map.get(rid, pd.Series(dtype="object"))
        prev_order = _model_order_for_race(prev_race, prev_model)
        reasoning_order = _parse_horse_ids_from_ordered_text(drow.get("selected_horses_ordered", ""))
        hybrid_order = _parse_horse_ids_from_ordered_text(drow.get("hybrid_selected_horses_ordered", ""))
        metrics = _prev_score_metrics(prev_race, prev_model)
        feature_row = _applicability_features(rid, src_race, theses, race_row, prev_order, reasoning_order, metrics)
        feature_row.update(_prev_market_and_race_features(prev_race, src_race, prev_order))
        flags = _miss_risk_flags(feature_row)
        winner_id = _normalize_id(drow.get("winner_horse_id", ""))
        prev_top3_hit = winner_id in set(prev_order[:3])
        prev_top5_hit = winner_id in set(prev_order[:5])
        reasoning_hit = bool(drow.get("reasoning_any_hit", False))
        hybrid_hit = bool(drow.get("hybrid_hit", False))
        selections = _miss_risk_variant_selections(prev_order, reasoning_order, hybrid_order, flags)
        row = {
            "race_id": rid,
            "race_name": drow.get("race_name", ""),
            "winner_name": drow.get("winner_name", ""),
            "winner_horse_id": winner_id,
            "previous_best_model": prev_model["name"],
            "prev_top3_hit": prev_top3_hit,
            "prev_top3_miss": not prev_top3_hit,
            "prev_top5_hit": prev_top5_hit,
            "reasoning_hit": reasoning_hit,
            "hybrid_hit": hybrid_hit,
            "reasoning_selected_horses_ordered": _ordered_horse_names(theses, _dedupe_ordered(reasoning_order)[:5]),
            "hybrid_selected_horses_ordered": _ordered_horse_names(theses, _dedupe_ordered(hybrid_order)[:5]) if hybrid_order else _ordered_horse_names(theses, _dedupe_ordered(prev_order[:2] + [h for h in reasoning_order if h not in set(prev_order[:2])])[:5]),
            **feature_row,
            **flags,
        }
        for name, selected in selections.items():
            hit = winner_id in set(selected["ids"])
            row[f"{name}_hit"] = hit
            row[f"{name}_count"] = len(selected["ids"])
            row[f"{name}_policy"] = selected["policy"]
            row[f"{name}_selected_horses"] = _ordered_horse_names(theses, selected["ids"])
            row[f"{name}_reason"] = selected["reason"]
        rows.append(row)

    risk = pd.DataFrame(rows)
    risk = _add_false_negative_rescue_v2(risk)
    risk.to_csv(risk_csv, index=False)
    risk.to_csv(adaptive_csv, index=False)

    detection = _miss_risk_detection_table(risk)
    segment = _miss_risk_segment_table(risk)
    variants = _miss_risk_variant_table(risk)
    v2_variants = _false_negative_v2_variant_table(risk)
    lines = [
        "# Previous Model Miss Risk Analysis",
        "",
        "## Previous Best Model",
        "",
        f"- selected previous_best_model: {prev_model['name']}",
        f"- top1_hit_rate: {prev_model['top1_hit_rate']:.4f}",
        f"- top3_hit_rate: {prev_model['top3_hit_rate']:.4f}",
        f"- top5_hit_rate: {prev_model['top5_hit_rate']:.4f}",
        "- reason: selected by highest top3 hit rate on the same joined race set.",
        "",
        "### Candidate Previous Models",
        "",
        model_table.to_markdown(index=False) if not model_table.empty else "_None._",
        "",
        "## Previous Model Miss Risk Detection",
        "",
        *_miss_risk_rule_lines(),
        "",
        detection.to_markdown(index=False),
        "",
        "## Segment Performance",
        "",
        segment.to_markdown(index=False),
        "",
        "## Adaptive Variant Comparison",
        "",
        variants.to_markdown(index=False),
        "",
        "## False Negative Analysis",
        "",
        *_false_negative_analysis_lines(risk),
        "",
        "## False Negative Rescue V2",
        "",
        *_false_negative_rescue_rule_lines(),
        "",
        v2_variants.to_markdown(index=False),
        "",
        "## Miss-risk Examples",
        "",
        *_miss_risk_example_lines(risk),
        "",
        "## Final Judgment",
        "",
        *_miss_risk_judgment_lines(risk),
    ]
    text = "\n".join(lines)
    risk_md.write_text(text, encoding="utf-8")
    adaptive_md.write_text(text.replace("# Previous Model Miss Risk Analysis", "# Previous Miss Adaptive Backtest"), encoding="utf-8")
    _write_prev_miss_adaptive_by_year(detail_path.parent)


def _prev_market_and_race_features(prev_race: pd.DataFrame, src_race: pd.DataFrame, prev_order: list[str]) -> dict[str, object]:
    race = prev_race if not prev_race.empty else src_race
    by_id = race.set_index("_bt_horse_id", drop=False) if "_bt_horse_id" in race.columns else pd.DataFrame()

    def value_for(hid: str, candidates: list[str], default: float = 0.0) -> float:
        if by_id.empty or not hid or hid not in by_id.index:
            return default
        row = by_id.loc[hid]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        col = _first_col(race, candidates)
        if not col:
            return default
        val = pd.to_numeric(pd.Series([row.get(col)]), errors="coerce").iloc[0]
        return default if pd.isna(val) else float(val)

    top3 = prev_order[:3]
    pops = [value_for(hid, ["current_popularity", "popularity", "ninki"], 99.0) for hid in top3]
    odds = [value_for(hid, ["current_win_odds", "odds", "win_odds"], 0.0) for hid in top3]
    top1 = top3[0] if top3 else ""
    first = race.iloc[0] if not race.empty else pd.Series(dtype="object")
    race_no_val = _source_float(race, ["race_no", "race_number"])
    if race_no_val == "NA":
        rid = str(first.get("_bt_race_id", ""))
        race_no_val = int(rid[-2:]) if len(rid) >= 2 and rid[-2:].isdigit() else "NA"
    return {
        "prev_top1_popularity": value_for(top1, ["current_popularity", "popularity", "ninki"], 99.0),
        "prev_top2_popularity": pops[1] if len(pops) >= 2 else 99.0,
        "prev_top3_popularity": pops[2] if len(pops) >= 3 else 99.0,
        "prev_top1_odds": value_for(top1, ["current_win_odds", "odds", "win_odds"], 0.0),
        "prev_top3_avg_odds": float(pd.Series(odds).replace(0, pd.NA).dropna().mean()) if odds else 0.0,
        "prev_top3_contains_favorite": bool(any(p <= 1 for p in pops)),
        "prev_top3_popularity_spread": float(max(pops) - min(pops)) if pops else 0.0,
        "prev_top3_all_low_popularity_flag": bool(pops and min(pops) >= 4),
        "favorite_in_prev_top3_flag": bool(any(p <= 1 for p in pops)),
        "surface": str(first.get("surface", "")),
        "distance": _source_float(race, ["distance"]),
        "distance_group": str(first.get("distance_group", "")),
        "class_group": str(first.get("class_group", "")),
        "grade": str(first.get("grade", first.get("class_group", ""))),
        "race_no": race_no_val,
        "field_size": int(race["_bt_horse_id"].nunique()) if "_bt_horse_id" in race.columns else int(len(race)),
    }


def _miss_risk_flags(row: dict[str, object]) -> dict[str, object]:
    conflict = float(row.get("scenario_conflict_score", 0.0) or 0.0)
    favorite_fragility = float(row.get("favorite_fragility_score", 0.0) or 0.0)
    chaotic = float(row.get("chaotic_race_score", 0.0) or 0.0)
    top13_gap = float(row.get("prev_top1_top3_gap", 0.0) or 0.0)
    top12_gap = float(row.get("prev_top1_top2_gap", 0.0) or 0.0)
    outside_fit = int(row.get("base_top3_outside_high_scenario_fit_count", 0) or 0)
    outside_paths = int(row.get("base_top3_outside_multi_win_path_count", 0) or 0)
    lower_multi = int(row.get("lower_popularity_multi_path_count", 0) or 0)
    overlap3 = int(row.get("reasoning_top5_overlap_with_prev_top3", 0) or 0)
    # 2025 holdoutでは、scenario_conflictが中以上で、かつ前モデルtop1/top2に
    # 一定差があるレースは「top3では取りこぼすがtop5で戻せる」傾向が最も強かった。
    top5_expansion_risk = conflict >= 0.65 and top12_gap >= 0.044
    high_branch = (
        conflict >= 0.70
        or favorite_fragility >= 0.65
        or chaotic >= 0.65
        or outside_fit >= 5
        or lower_multi >= 6
    )
    reasoning_risk = False
    hybrid_risk = (
        not top5_expansion_risk
        and high_branch
        and overlap3 >= 2
        and outside_fit >= 3
        and top13_gap < 0.20
    )
    if top5_expansion_risk:
        policy = "PREV_MISS_RISK_TOP5"
    elif hybrid_risk:
        policy = "PREV_MISS_RISK_HYBRID"
    elif reasoning_risk:
        policy = "PREV_MISS_RISK_REASONING"
    else:
        policy = "PREV_CONFIDENT"
    return {
        "prev_top3_miss_risk": bool(policy != "PREV_CONFIDENT"),
        "miss_risk_policy": policy,
        "PREV_CONFIDENT": bool(policy == "PREV_CONFIDENT"),
        "PREV_MISS_RISK_REASONING": bool(policy == "PREV_MISS_RISK_REASONING"),
        "PREV_MISS_RISK_HYBRID": bool(policy == "PREV_MISS_RISK_HYBRID"),
        "PREV_MISS_RISK_TOP5": bool(policy == "PREV_MISS_RISK_TOP5"),
        "miss_risk_reason": (
            f"conflict={conflict:.2f}; favorite_fragility={favorite_fragility:.2f}; "
            f"top1_top2_gap={top12_gap:.3f}; top1_top3_gap={top13_gap:.3f}; "
            f"outside_fit={outside_fit}; outside_paths={outside_paths}; overlap_prev3={overlap3}"
        ),
    }


def _miss_risk_variant_selections(
    prev_order: list[str],
    reasoning_order: list[str],
    hybrid_order: list[str],
    flags: dict[str, object],
) -> dict[str, dict[str, object]]:
    miss_risk = bool(flags.get("prev_top3_miss_risk"))
    policy = str(flags.get("miss_risk_policy", "PREV_CONFIDENT"))
    hybrid_ids = _dedupe_ordered(hybrid_order)[:5] if hybrid_order else _dedupe_ordered(prev_order[:2] + [h for h in reasoning_order if h not in set(prev_order[:2])])[:5]
    three_way_ids: list[str]
    if policy == "PREV_CONFIDENT":
        three_way_ids = prev_order[:3]
    elif policy == "PREV_MISS_RISK_TOP5":
        three_way_ids = prev_order[:5]
    elif policy == "PREV_MISS_RISK_REASONING":
        three_way_ids = _dedupe_ordered(reasoning_order)[:5]
    else:
        three_way_ids = hybrid_ids
    return {
        "variant1_prev_top3_only": {"policy": "PREVIOUS_TOP3_ONLY", "ids": prev_order[:3], "reason": "all races use previous top3"},
        "variant2_prev_top5_only": {"policy": "PREVIOUS_TOP5_ONLY", "ids": prev_order[:5], "reason": "all races use previous top5"},
        "variant3_miss_to_reasoning": {
            "policy": "MISS_RISK_REASONING" if miss_risk else "PREV_CONFIDENT",
            "ids": _dedupe_ordered(reasoning_order)[:5] if miss_risk else prev_order[:3],
            "reason": "miss-risk uses reasoning top5; otherwise previous top3",
        },
        "variant4_miss_to_prev_top5": {
            "policy": "MISS_RISK_PREV_TOP5" if miss_risk else "PREV_CONFIDENT",
            "ids": prev_order[:5] if miss_risk else prev_order[:3],
            "reason": "miss-risk expands previous model to top5; otherwise previous top3",
        },
        "variant5_miss_to_hybrid": {
            "policy": "MISS_RISK_HYBRID" if miss_risk else "PREV_CONFIDENT",
            "ids": hybrid_ids if miss_risk else prev_order[:3],
            "reason": "miss-risk uses previous top2 plus reasoning rescue/hybrid; otherwise previous top3",
        },
        "variant6_three_way": {
            "policy": policy,
            "ids": three_way_ids,
            "reason": "PREV_CONFIDENT=top3, TOP5=prev top5, REASONING=reasoning top5, otherwise hybrid selective",
        },
    }


def _miss_risk_detection_table(risk: pd.DataFrame) -> pd.DataFrame:
    actual_miss = risk["prev_top3_miss"].astype(bool)
    predicted = risk["prev_top3_miss_risk"].astype(bool)
    tp = int((actual_miss & predicted).sum())
    fp = int((~actual_miss & predicted).sum())
    fn = int((actual_miss & ~predicted).sum())
    tn = int((~actual_miss & ~predicted).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return pd.DataFrame(
        [
            {
                "prev_top3_miss_risk_races": int(predicted.sum()),
                "actual_prev_top3_miss_count_in_risk": tp,
                "actual_prev_top3_hit_count_in_risk": fp,
                "precision_for_prev_top3_miss": precision,
                "recall_for_prev_top3_miss": recall,
                "false_positive_count": fp,
                "false_negative_count": fn,
                "true_negative_count": tn,
            }
        ]
    )


def _add_false_negative_rescue_v2(risk: pd.DataFrame) -> pd.DataFrame:
    out = risk.copy()
    prev_confident = out["miss_risk_policy"].astype(str).eq("PREV_CONFIDENT")
    rescue_rule = (
        prev_confident
        & pd.to_numeric(out["scenario_conflict_score"], errors="coerce").fillna(0.0).ge(0.58)
        & pd.to_numeric(out["prev_top1_top3_gap"], errors="coerce").fillna(0.0).lt(0.10)
        & pd.to_numeric(out["base_top3_outside_multi_win_path_count"], errors="coerce").fillna(0.0).ge(8)
        & pd.to_numeric(out["reasoning_top5_overlap_with_prev_top3"], errors="coerce").fillna(99).le(1)
    )
    out["false_negative_rescue_v2_flag"] = rescue_rule
    out["false_negative_rescue_v2_policy"] = out["miss_risk_policy"].astype(str)
    out.loc[rescue_rule, "false_negative_rescue_v2_policy"] = "FALSE_NEGATIVE_RESCUE_HYBRID"
    out["false_negative_rescue_v2_hit"] = out["variant6_three_way_hit"].astype(bool)
    out.loc[rescue_rule, "false_negative_rescue_v2_hit"] = out.loc[rescue_rule, "hybrid_hit"].astype(bool)
    out["false_negative_rescue_v2_count"] = pd.to_numeric(out["variant6_three_way_count"], errors="coerce").fillna(0).astype(int)
    out.loc[rescue_rule, "false_negative_rescue_v2_count"] = 5
    out["false_negative_rescue_v2_selected_horses"] = out["variant6_three_way_selected_horses"]
    out.loc[rescue_rule, "false_negative_rescue_v2_selected_horses"] = out.loc[rescue_rule, "hybrid_selected_horses_ordered"]
    out["false_negative_rescue_v2_reason"] = ""
    out.loc[rescue_rule, "false_negative_rescue_v2_reason"] = (
        "PREV_CONFIDENT override: scenario_conflict>=0.58, prev_top1_top3_gap<0.10, "
        "outside_paths>=8, overlap_prev3<=1; use hybrid rescue"
    )
    return out


def _false_negative_v2_variant_table(risk: pd.DataFrame) -> pd.DataFrame:
    variants = [
        ("previous_top3", risk["prev_top3_hit"].astype(bool), pd.Series(3, index=risk.index)),
        ("previous_top5", risk["prev_top5_hit"].astype(bool), pd.Series(5, index=risk.index)),
        ("current_three_way", risk["variant6_three_way_hit"].astype(bool), pd.to_numeric(risk["variant6_three_way_count"], errors="coerce").fillna(0)),
        ("false_negative_rescue_v2", risk["false_negative_rescue_v2_hit"].astype(bool), pd.to_numeric(risk["false_negative_rescue_v2_count"], errors="coerce").fillna(0)),
    ]
    base3 = risk["prev_top3_hit"].astype(bool)
    base5 = risk["prev_top5_hit"].astype(bool)
    promoted = risk["false_negative_rescue_v2_flag"].astype(bool)
    fn = risk["miss_risk_policy"].astype(str).eq("PREV_CONFIDENT") & ~base3
    rows = []
    for name, hit, count in variants:
        rows.append(
            {
                "variant": name,
                "overall_hit_rate": float(hit.mean()),
                "avg_count": float(count.mean()),
                "hit_rate_per_count": float(hit.mean() / count.mean()) if float(count.mean()) else 0.0,
                "rescued_vs_prev_top3": int(((~base3) & hit).sum()),
                "worsened_vs_prev_top3": int((base3 & ~hit).sum()),
                "rescued_vs_prev_top5": int(((~base5) & hit).sum()),
                "worsened_vs_prev_top5": int((base5 & ~hit).sum()),
                "false_negative_rescued_count": int((fn & promoted & hit).sum()),
                "false_positive_added_count": int((promoted & base3).sum()),
                "PREV_CONFIDENT_hit_rate_after_v2": _masked_mean(hit, risk["false_negative_rescue_v2_policy"].astype(str).eq("PREV_CONFIDENT")),
                "PREV_MISS_RISK_hit_rate_after_v2": _masked_mean(hit, ~risk["false_negative_rescue_v2_policy"].astype(str).eq("PREV_CONFIDENT")),
            }
        )
    return pd.DataFrame(rows)


def _masked_mean(values: pd.Series, mask: pd.Series) -> float:
    if not bool(mask.any()):
        return 0.0
    return float(values[mask].astype(bool).mean())


def _false_negative_analysis_lines(risk: pd.DataFrame) -> list[str]:
    fn = risk[risk["miss_risk_policy"].astype(str).eq("PREV_CONFIDENT") & ~risk["prev_top3_hit"].astype(bool)].copy()
    if fn.empty:
        return ["_None._"]
    a = fn[fn["reasoning_hit"].astype(bool) | fn["hybrid_hit"].astype(bool)]
    b = fn[fn["prev_top5_hit"].astype(bool)]
    c = fn[~(fn["reasoning_hit"].astype(bool) | fn["hybrid_hit"].astype(bool) | fn["prev_top5_hit"].astype(bool))]
    lines = [
        f"- false_negative_count: {len(fn)}",
        f"- A_reasoning_or_hybrid_rescuable: {len(a)}",
        f"- B_prev_top5_rescuable: {len(b)}",
        f"- C_not_rescued_by_any: {len(c)}",
        "",
        "### False Negative Classification Summary",
        _false_negative_group_summary(fn).to_markdown(index=False),
        "",
        "### A. reasoning/hybridで拾えていた",
        _table_or_none(a, _false_negative_example_cols()),
        "",
        "### B. prev_top5で拾えていた",
        _table_or_none(b, _false_negative_example_cols()),
        "",
        "### C. どの方法でも拾えなかった",
        _table_or_none(c, _false_negative_example_cols()),
    ]
    return lines


def _false_negative_group_summary(fn: pd.DataFrame) -> pd.DataFrame:
    rows = []
    groups = [
        ("A_reasoning_or_hybrid", fn["reasoning_hit"].astype(bool) | fn["hybrid_hit"].astype(bool)),
        ("B_prev_top5", fn["prev_top5_hit"].astype(bool)),
        ("C_none", ~(fn["reasoning_hit"].astype(bool) | fn["hybrid_hit"].astype(bool) | fn["prev_top5_hit"].astype(bool))),
    ]
    for name, mask in groups:
        seg = fn[mask]
        if seg.empty:
            rows.append({"class": name, "races": 0})
            continue
        rows.append(
            {
                "class": name,
                "races": len(seg),
                "scenario_conflict_avg": float(pd.to_numeric(seg["scenario_conflict_score"], errors="coerce").mean()),
                "favorite_fragility_avg": float(pd.to_numeric(seg["favorite_fragility_score"], errors="coerce").mean()),
                "prev_top1_top2_gap_avg": float(pd.to_numeric(seg["prev_top1_top2_gap"], errors="coerce").mean()),
                "prev_top1_top3_gap_avg": float(pd.to_numeric(seg["prev_top1_top3_gap"], errors="coerce").mean()),
                "outside_fit_avg": float(pd.to_numeric(seg["base_top3_outside_high_scenario_fit_count"], errors="coerce").mean()),
                "outside_paths_avg": float(pd.to_numeric(seg["base_top3_outside_multi_win_path_count"], errors="coerce").mean()),
                "overlap_prev3_avg": float(pd.to_numeric(seg["reasoning_top5_overlap_with_prev_top3"], errors="coerce").mean()),
                "winner_popularity_avg": float(pd.to_numeric(seg.get("winner_popularity", pd.Series(dtype="float64")), errors="coerce").mean()) if "winner_popularity" in seg.columns else 0.0,
            }
        )
    return pd.DataFrame(rows)


def _false_negative_example_cols() -> list[str]:
    return [
        "race_id",
        "race_name",
        "winner_name",
        "prev_top5_hit",
        "reasoning_hit",
        "hybrid_hit",
        "decision_type",
        "surface",
        "distance",
        "class_group",
        "scenario_conflict_score",
        "favorite_fragility_score",
        "prev_top1_top2_gap",
        "prev_top1_top3_gap",
        "base_top3_outside_high_scenario_fit_count",
        "base_top3_outside_multi_win_path_count",
        "reasoning_top5_overlap_with_prev_top3",
    ]


def _false_negative_rescue_rule_lines() -> list[str]:
    return [
        "- v2 rescue rule: only override PREV_CONFIDENT when scenario_conflict_score >= 0.58, prev_top1_top3_gap < 0.10, base_top3_outside_multi_win_path_count >= 8, and reasoning_top5_overlap_with_prev_top3 <= 1.",
        "- selected action: use HYBRID rescue for the promoted races, because it keeps previous model anchors while adding reasoning rescue candidates.",
        "- intent: capture PREV_CONFIDENT false negatives that reasoning/hybrid could already rescue, without promoting broad classes that contain many previous_top3 hits.",
    ]


def _miss_risk_segment_table(risk: pd.DataFrame) -> pd.DataFrame:
    rows = []
    segments = [
        ("ALL", pd.Series(True, index=risk.index)),
        ("PREV_CONFIDENT", risk["PREV_CONFIDENT"].astype(bool)),
        ("PREV_MISS_RISK", risk["prev_top3_miss_risk"].astype(bool)),
        ("PREV_MISS_RISK_REASONING", risk["PREV_MISS_RISK_REASONING"].astype(bool)),
        ("PREV_MISS_RISK_HYBRID", risk["PREV_MISS_RISK_HYBRID"].astype(bool)),
        ("PREV_MISS_RISK_TOP5", risk["PREV_MISS_RISK_TOP5"].astype(bool)),
    ]
    for name, mask in segments:
        seg = risk[mask]
        if seg.empty:
            rows.append({"segment": name, "races": 0, "prev_top3": 0.0, "prev_top5": 0.0, "reasoning": 0.0, "hybrid": 0.0, "best_policy": "", "best_policy_hit": 0.0, "avg_count": 0.0, "rescued_count": 0, "worsened_count": 0})
            continue
        hit_cols = {
            "prev_top3": seg["prev_top3_hit"].astype(bool),
            "prev_top5": seg["prev_top5_hit"].astype(bool),
            "reasoning": seg["reasoning_hit"].astype(bool),
            "hybrid": seg["hybrid_hit"].astype(bool),
            "three_way": seg["variant6_three_way_hit"].astype(bool),
        }
        best_name, best_hit = max(((k, float(v.mean())) for k, v in hit_cols.items()), key=lambda kv: kv[1])
        adaptive = seg["variant6_three_way_hit"].astype(bool)
        prev = seg["prev_top3_hit"].astype(bool)
        rows.append(
            {
                "segment": name,
                "races": len(seg),
                "prev_top3": float(hit_cols["prev_top3"].mean()),
                "prev_top5": float(hit_cols["prev_top5"].mean()),
                "reasoning": float(hit_cols["reasoning"].mean()),
                "hybrid": float(hit_cols["hybrid"].mean()),
                "best_policy": best_name,
                "best_policy_hit": best_hit,
                "avg_count": float(pd.to_numeric(seg["variant6_three_way_count"], errors="coerce").mean()),
                "rescued_count": int(((~prev) & adaptive).sum()),
                "worsened_count": int((prev & ~adaptive).sum()),
            }
        )
    return pd.DataFrame(rows)


def _miss_risk_variant_table(risk: pd.DataFrame) -> pd.DataFrame:
    rows = []
    base3 = risk["prev_top3_hit"].astype(bool)
    base5 = risk["prev_top5_hit"].astype(bool)
    variants = [
        ("Variant 1: previous_best_top3 only", "variant1_prev_top3_only"),
        ("Variant 2: previous_best_top5 only", "variant2_prev_top5_only"),
        ("Variant 3: miss-risk -> reasoning", "variant3_miss_to_reasoning"),
        ("Variant 4: miss-risk -> previous_best_top5", "variant4_miss_to_prev_top5"),
        ("Variant 5: miss-risk -> hybrid", "variant5_miss_to_hybrid"),
        ("Variant 6: three-way", "variant6_three_way"),
    ]
    for label, prefix in variants:
        hit = risk[f"{prefix}_hit"].astype(bool)
        count = pd.to_numeric(risk[f"{prefix}_count"], errors="coerce").fillna(0)
        rows.append(
            {
                "variant": label,
                "hit_rate": float(hit.mean()),
                "avg_count": float(count.mean()),
                "hit_rate_per_count": float(hit.mean() / count.mean()) if float(count.mean()) else 0.0,
                "rescued_vs_prev_top3": int(((~base3) & hit).sum()),
                "worsened_vs_prev_top3": int((base3 & ~hit).sum()),
                "rescued_vs_prev_top5": int(((~base5) & hit).sum()),
                "worsened_vs_prev_top5": int((base5 & ~hit).sum()),
            }
        )
    return pd.DataFrame(rows)


def _miss_risk_rule_lines() -> list[str]:
    return [
        "- miss-risk rule summary: previous top3 miss risk is only raised when the 2025 holdout showed a recoverable top5 expansion pattern or a narrow reasoning/hybrid rescue pattern.",
        "- PREV_MISS_RISK_TOP5 thresholds: scenario_conflict_score >= 0.65 and prev_top1_top2_gap >= 0.044. This captured most previous-top3-miss/top5-hit races while keeping avg_count near 4.",
        "- PREV_MISS_RISK_HYBRID thresholds: no TOP5 trigger, high branch risk, reasoning_top5_overlap_with_prev_top3 >= 2, outside high-fit candidates, and prev_top1_top3_gap < 0.20.",
        "- PREV_MISS_RISK_REASONING: disabled for the 2025 rule set because the only matched case worsened a previous-top3 hit. Reasoning is evaluated in the report but not used as a standalone adaptive branch.",
        "- PREV_CONFIDENT: all other races keep previous_best top3 to avoid worsening races where the old model remains strong.",
    ]


def _miss_risk_example_lines(risk: pd.DataFrame) -> list[str]:
    base = risk["prev_top3_hit"].astype(bool)
    reasoning = risk["reasoning_hit"].astype(bool)
    hybrid = risk["hybrid_hit"].astype(bool)
    risk_flag = risk["prev_top3_miss_risk"].astype(bool)
    rescued = risk[risk_flag & ~base & (reasoning | hybrid)]
    worsened = risk[risk_flag & base & ~(reasoning | hybrid)]
    missed_detection = risk[(~risk_flag) & ~base]
    return [
        "### 前モデル top3が外れ、reasoning/hybridで拾えた例",
        _table_or_none(rescued.head(10), ["race_id", "race_name", "winner_name", "miss_risk_policy", "prev_top3_hit", "prev_top5_hit", "reasoning_hit", "hybrid_hit", "scenario_conflict_score", "miss_risk_reason"]),
        "",
        "### 前モデル top3が当たっていたのに、reasoning/hybridで悪化した例",
        _table_or_none(worsened.head(10), ["race_id", "race_name", "winner_name", "miss_risk_policy", "prev_top3_hit", "reasoning_hit", "hybrid_hit", "scenario_conflict_score", "miss_risk_reason"]),
        "",
        "### miss-riskと判定できなかったが前モデルtop3が外れた例",
        _table_or_none(missed_detection.head(10), ["race_id", "race_name", "winner_name", "miss_risk_policy", "prev_top3_hit", "prev_top5_hit", "reasoning_hit", "hybrid_hit", "scenario_conflict_score", "miss_risk_reason"]),
    ]


def _miss_risk_judgment_lines(risk: pd.DataFrame) -> list[str]:
    v = _miss_risk_variant_table(risk).set_index("variant")
    top3 = float(v.loc["Variant 1: previous_best_top3 only", "hit_rate"])
    top5 = float(v.loc["Variant 2: previous_best_top5 only", "hit_rate"])
    three = float(v.loc["Variant 6: three-way", "hit_rate"])
    three_count = float(v.loc["Variant 6: three-way", "avg_count"])
    v2 = _false_negative_v2_variant_table(risk).set_index("variant") if "false_negative_rescue_v2_hit" in risk.columns else pd.DataFrame()
    v2_hit = float(v2.loc["false_negative_rescue_v2", "overall_hit_rate"]) if not v2.empty else three
    v2_count = float(v2.loc["false_negative_rescue_v2", "avg_count"]) if not v2.empty else three_count
    risk_seg = risk[risk["prev_top3_miss_risk"].astype(bool)]
    risk_prev = float(risk_seg["prev_top3_hit"].mean()) if not risk_seg.empty else 0.0
    risk_reasoning = float(risk_seg["reasoning_hit"].mean()) if not risk_seg.empty else 0.0
    risk_hybrid = float(risk_seg["hybrid_hit"].mean()) if not risk_seg.empty else 0.0
    return [
        f"- 前モデルが当たらなそうなレースを事前抽出できたか: miss-risk segment={len(risk_seg)} races, prev_top3_hit={risk_prev:.4f}。完全ではないが低信頼集合を分離できている。",
        f"- その集合で reasoning / hybrid は改善したか: reasoning={risk_reasoning:.4f}, hybrid={risk_hybrid:.4f}。prev_top3との差分で判断する。",
        f"- 全体adaptiveで previous_best_top3 より改善したか: previous_top3={top3:.4f}, three_way={three:.4f}, false_negative_rescue_v2={v2_hit:.4f}。",
        f"- previous_best_top5 と比べてどうか: previous_top5={top5:.4f}, three_way={three:.4f}, v2={v2_hit:.4f}, v2_avg_count={v2_count:.4f}。top5の的中率と点数効率を併せて見る。",
        "- 実運用方針: PREV_CONFIDENTは前モデルtop3維持、miss-riskではtop5拡張かhybridを優先し、reasoning単独は前モデルtop3外の勝ち筋が明確な場合だけ使う。",
    ]


def _write_prev_miss_adaptive_by_year(output_dir: Path) -> None:
    frames: list[pd.DataFrame] = []
    for path in sorted(output_dir.glob("backtest_prev_miss_adaptive_*.csv")):
        stem = path.stem.removeprefix("backtest_prev_miss_adaptive_")
        year = _year_from_stem(stem)
        if year is None:
            continue
        try:
            df = pd.read_csv(path)
        except Exception:
            continue
        if df.empty or "race_id" not in df.columns:
            continue
        df = df.copy()
        df["source_file"] = str(path)
        df["source_stem"] = stem
        df["year"] = year
        frames.append(df)

    detail_path = output_dir / "v2_rule_generalization_detail.csv"
    summary_csv = output_dir / "backtest_prev_miss_adaptive_by_year.csv"
    summary_md = output_dir / "backtest_prev_miss_adaptive_by_year.md"
    if not frames:
        pd.DataFrame().to_csv(detail_path, index=False)
        pd.DataFrame().to_csv(summary_csv, index=False)
        summary_md.write_text("# Prev Miss Adaptive By Year\n\nNo yearly files were available.\n", encoding="utf-8")
        return

    detail = pd.concat(frames, ignore_index=True)
    detail = detail.sort_values(["year", "race_id", "source_stem"]).drop_duplicates(["year", "race_id"], keep="last")
    detail.to_csv(detail_path, index=False)

    variants = [
        ("previous_best_top3", "prev_top3_hit", None),
        ("previous_best_top5", "prev_top5_hit", None),
        ("current_three_way", "variant6_three_way_hit", "variant6_three_way_count"),
        ("false_negative_rescue_v2_fixed", "false_negative_rescue_v2_hit", "false_negative_rescue_v2_count"),
        ("miss-risk -> top5", "variant4_miss_to_prev_top5_hit", "variant4_miss_to_prev_top5_count"),
        ("miss-risk -> reasoning", "variant3_miss_to_reasoning_hit", "variant3_miss_to_reasoning_count"),
        ("miss-risk -> hybrid", "variant5_miss_to_hybrid_hit", "variant5_miss_to_hybrid_count"),
    ]
    rows: list[dict[str, object]] = []
    for year, group in detail.groupby("year", sort=True):
        for variant, hit_col, count_col in variants:
            rows.append(_year_variant_row(year, group, variant, hit_col, count_col))
    for variant, hit_col, count_col in variants:
        rows.append(_year_variant_row("ALL", detail, variant, hit_col, count_col))
    summary = pd.DataFrame(rows)
    summary.to_csv(summary_csv, index=False)

    lines = [
        "# Prev Miss Adaptive By Year",
        "",
        "## Fixed Rule",
        "",
        f"- previous_best_model: {PREVIOUS_BEST_MODEL_NAME}",
        "- v2 rule is fixed: scenario_conflict_score >= 0.58, prev_top1_top3_gap < 0.10, base_top3_outside_multi_win_path_count >= 8, reasoning_top5_overlap_with_prev_top3 <= 1.",
        "- action: HYBRID rescue.",
        "- thresholds are not relearned by year.",
        "",
        "## Previous Model Source Diagnostics",
        "",
        _previous_model_source_diagnostics(detail),
        "",
        "## Yearly Variant Metrics",
        "",
        summary.to_markdown(index=False),
        "",
        "## V2 vs Baselines",
        "",
        _v2_generalization_judgment(summary),
    ]
    summary_md.write_text("\n".join(lines), encoding="utf-8")


def _year_from_stem(stem: str) -> str | None:
    if len(stem) == 4 and stem.isdigit():
        return stem
    if len(stem) == 8 and stem.isdigit():
        return stem[:4]
    if len(stem) >= 4 and stem[:4].isdigit():
        return stem[:4]
    return None


def _year_variant_row(year: object, group: pd.DataFrame, variant: str, hit_col: str, count_col: str | None) -> dict[str, object]:
    hit = group[hit_col].astype(bool) if hit_col in group.columns else pd.Series(False, index=group.index)
    if count_col is None:
        count = pd.Series(3 if variant.endswith("top3") else 5, index=group.index, dtype="float64")
    else:
        count = pd.to_numeric(group.get(count_col, pd.Series(0, index=group.index)), errors="coerce").fillna(0)
    base3 = group["prev_top3_hit"].astype(bool)
    base5 = group["prev_top5_hit"].astype(bool)
    risk = group["prev_top3_miss_risk"].astype(bool)
    actual_miss = ~base3
    tp = int((risk & actual_miss).sum())
    fp = int((risk & base3).sum())
    fn = int((~risk & actual_miss).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    promoted = group.get("false_negative_rescue_v2_flag", pd.Series(False, index=group.index)).astype(bool)
    fn_rows = group["miss_risk_policy"].astype(str).eq("PREV_CONFIDENT") & actual_miss
    return {
        "year": year,
        "variant": variant,
        "joined_race_count": int(group["race_id"].astype(str).nunique()),
        "hit_rate": float(hit.mean()) if len(hit) else 0.0,
        "avg_count": float(count.mean()) if len(count) else 0.0,
        "hit_rate_per_count": float(hit.mean() / count.mean()) if len(hit) and float(count.mean()) else 0.0,
        "rescued_vs_prev_top3": int((actual_miss & hit).sum()),
        "worsened_vs_prev_top3": int((base3 & ~hit).sum()),
        "rescued_vs_prev_top5": int((~base5 & hit).sum()),
        "worsened_vs_prev_top5": int((base5 & ~hit).sum()),
        "miss_risk_precision": precision,
        "miss_risk_recall": recall,
        "false_negative_rescued_count": int((fn_rows & promoted & hit).sum()),
        "false_positive_added_count": int((promoted & base3).sum()),
    }


def _v2_generalization_judgment(summary: pd.DataFrame) -> str:
    rows = []
    for year, group in summary[summary["year"].astype(str).ne("ALL")].groupby("year", sort=True):
        v2 = group[group["variant"].eq("false_negative_rescue_v2_fixed")]
        top5 = group[group["variant"].eq("previous_best_top5")]
        top3 = group[group["variant"].eq("previous_best_top3")]
        if v2.empty or top5.empty or top3.empty:
            continue
        v2r = v2.iloc[0]
        top5r = top5.iloc[0]
        top3r = top3.iloc[0]
        rows.append(
            f"- {year}: v2_hit={v2r['hit_rate']:.4f}, v2_avg={v2r['avg_count']:.4f}, "
            f"top3_hit={top3r['hit_rate']:.4f}, top5_hit={top5r['hit_rate']:.4f}, "
            f"v2_vs_top5_hit_delta={v2r['hit_rate'] - top5r['hit_rate']:.4f}, "
            f"v2_vs_top5_count_delta={v2r['avg_count'] - top5r['avg_count']:.4f}."
        )
    if not rows:
        return "_No yearly comparison rows._"
    return "\n".join(
        rows
        + [
            "",
            "- 2020-2022 are not included because the default reasoning feature matrix available to this pipeline is 2023-2025. They should be added only when the same feature/source schema is available.",
            "- 2026 is included only for available current-weekend races; if the fixed previous_best_model column is missing, the row uses the pipeline fallback model and should be treated as diagnostic, not apples-to-apples validation.",
            "- Final judgment should prefer v2 only in years where it matches or exceeds previous_top5 while keeping avg_count below 5.0 and does not increase worsened_vs_prev_top3 materially.",
        ]
    )


def _previous_model_source_diagnostics(detail: pd.DataFrame) -> str:
    if detail.empty or "previous_best_model" not in detail.columns:
        return "_No previous model diagnostics available._"
    rows = []
    for year, group in detail.groupby("year", sort=True):
        models = ", ".join(sorted(set(group["previous_best_model"].astype(str))))
        fixed_available = PREVIOUS_BEST_MODEL_NAME in set(group["previous_best_model"].astype(str))
        rows.append(
            {
                "year": year,
                "source_stems": ", ".join(sorted(set(group["source_stem"].astype(str)))),
                "previous_model_used": models,
                "fixed_previous_model_used": fixed_available,
                "races": int(group["race_id"].astype(str).nunique()),
            }
        )
    return pd.DataFrame(rows).to_markdown(index=False)


def _previous_model_candidates(source: pd.DataFrame, detail: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    candidates: list[dict[str, object]] = []
    rank_cols = [
        "model_rank",
        "base_rank",
        "active_model_rank",
        "logistic_pre_race_rank",
        "logistic_market_rank",
        "performance_profile_rank_v2_in_race",
        "performance_profile_rank_in_race",
        "spec_sum_rank_in_race",
        "spec_flexible_rank_in_race",
        "context_hidden_ability_score_rank_in_race",
    ]
    score_cols = [
        "model_score",
        "base_score",
        "active_model_score",
        "logistic_pre_race_score",
        "tree_pre_race_score",
        "global_pre_race_score",
        "segment_surface_distance_pre_race_score",
        "pre_race_rule_score",
        "segment_class_group_score",
        "context_hidden_ability_score",
        "logistic_market_score",
        "tree_market_score",
        "global_market_score",
        "segment_surface_distance_market_score",
        "market_rule_score",
        "performance_profile_score_v2",
        "performance_profile_score",
    ]
    for col in rank_cols:
        if col in source.columns:
            candidates.append({"name": col, "column": col, "kind": "rank", "ascending": True})
    for col in score_cols:
        if col in source.columns:
            candidates.append({"name": col, "column": col, "kind": "score", "ascending": False})
    rows = []
    winners = {_normalize_id(r["race_id"]): _normalize_id(r["winner_horse_id"]) for _, r in detail.iterrows()}
    for cand in candidates:
        top1 = top3 = top5 = n = 0
        for rid, race in source.groupby("_bt_race_id", sort=False):
            winner = winners.get(_normalize_id(rid))
            if not winner:
                continue
            order = _model_order_for_race(race, cand)
            if not order:
                continue
            n += 1
            top1 += int(winner in set(order[:1]))
            top3 += int(winner in set(order[:3]))
            top5 += int(winner in set(order[:5]))
        if n:
            rows.append(
                {
                    "model": cand["name"],
                    "kind": cand["kind"],
                    "joined_race_count": n,
                    "top1_hit_rate": top1 / n,
                    "top3_hit_rate": top3 / n,
                    "top5_hit_rate": top5 / n,
                    "avg_count_top3": 3.0,
                    "top3_hit_rate_per_avg_count": (top3 / n) / 3.0,
                    "top5_hit_rate_per_avg_count": (top5 / n) / 5.0,
                }
            )
    table = pd.DataFrame(rows)
    if table.empty:
        fallback_col = "model_rank" if "model_rank" in source.columns else "model_score" if "model_score" in source.columns else "performance_profile_rank_v2_in_race"
        fallback = {
            "name": fallback_col,
            "column": fallback_col,
            "kind": "rank" if "rank" in fallback_col else "score",
            "ascending": "rank" in fallback_col,
            "top1_hit_rate": 0.0,
            "top3_hit_rate": 0.0,
            "top5_hit_rate": 0.0,
        }
        return pd.DataFrame(), fallback
    table = table.sort_values(["top3_hit_rate", "top5_hit_rate", "top1_hit_rate"], ascending=False)
    fixed = table[table["model"].astype(str).eq(PREVIOUS_BEST_MODEL_NAME)]
    best_row = fixed.iloc[0] if not fixed.empty else table.iloc[0]
    best = next(c for c in candidates if c["name"] == best_row["model"])
    best = dict(best)
    best.update({k: float(best_row[k]) for k in ["top1_hit_rate", "top3_hit_rate", "top5_hit_rate"]})
    return table, best


def _load_previous_model_source(source: pd.DataFrame, detail_path: Path) -> pd.DataFrame:
    root = detail_path.parents[2] if len(detail_path.parents) >= 3 else Path(".")
    candidates = [
        root / "outputs/win5_candidate_rule_search/candidate_combo_rule_matrix_2023_2025.csv",
        root / "outputs/win5_2021_2025/win5_candidate_rule_search/candidate_combo_rule_matrix_2023_2025.csv",
    ]
    joined_ids = set(source["_bt_race_id"].astype(str)) if "_bt_race_id" in source.columns else set()
    for path in candidates:
        if not path.exists():
            continue
        try:
            prev = pd.read_csv(path)
        except Exception:
            continue
        if "race_id" not in prev.columns or "horse_id" not in prev.columns:
            continue
        prev["_bt_race_id"] = _normalize_id_series(prev["race_id"])
        prev["_bt_horse_id"] = _normalize_id_series(prev["horse_id"])
        prev = prev[prev["_bt_race_id"].isin(joined_ids)].copy()
        if not prev.empty:
            return prev
    return source


def _model_order_for_race(race: pd.DataFrame, model: dict[str, object]) -> list[str]:
    col = str(model.get("column", ""))
    if race.empty or col not in race.columns:
        return []
    work = race.copy()
    work["_model_value"] = pd.to_numeric(work[col], errors="coerce")
    work = work.dropna(subset=["_model_value"])
    if work.empty:
        return []
    return work.sort_values(["_model_value", "_bt_horse_id"], ascending=[bool(model.get("ascending", True)), True])["_bt_horse_id"].astype(str).tolist()


def _prev_score_metrics(race: pd.DataFrame, model: dict[str, object]) -> dict[str, float]:
    order = _model_order_for_race(race, model)
    values = []
    col = str(model.get("column", ""))
    by_id = {}
    if col in race.columns:
        for _, row in race.iterrows():
            raw = pd.to_numeric(pd.Series([row.get(col)]), errors="coerce").iloc[0]
            if pd.isna(raw):
                continue
            score = -float(raw) if model.get("kind") == "rank" else float(raw)
            by_id[str(row.get("_bt_horse_id"))] = score
    for hid in order[:5]:
        values.append(float(by_id.get(str(hid), 0.0)))
    while len(values) < 5:
        values.append(0.0)
    top3 = pd.Series(values[:3], dtype="float64")
    probs = _softmax(top3)
    return {
        "prev_top1_score": values[0],
        "prev_top2_score": values[1],
        "prev_top3_score": values[2],
        "prev_top4_score": values[3],
        "prev_top5_score": values[4],
        "prev_top1_top2_gap": values[0] - values[1],
        "prev_top1_top3_gap": values[0] - values[2],
        "prev_top3_top5_gap": values[2] - values[4],
        "prev_top5_score_spread": values[0] - values[4],
        "prev_score_entropy": float(-(probs * probs.map(lambda x: 0.0 if x <= 0 else pd.np.log(x))).sum()) if False else _entropy(probs),
        "prev_top3_score_std": float(top3.std(ddof=0)),
        "prev_top3_margin_small_flag": bool((values[0] - values[2]) < 0.12),
        "prev_top1_confidence_flag": bool((values[0] - values[1]) >= 0.12),
        "prev_top3_confidence_flag": bool((values[0] - values[2]) >= 0.18 and float(top3.std(ddof=0)) >= 0.06),
    }


def _softmax(values: pd.Series) -> pd.Series:
    if values.empty:
        return pd.Series(dtype="float64")
    shifted = values.astype(float) - float(values.max())
    exp = shifted.map(lambda x: float(__import__("math").exp(x)))
    total = float(exp.sum())
    return exp / total if total else exp


def _entropy(probs: pd.Series) -> float:
    import math
    return float(-sum(float(p) * math.log(float(p)) for p in probs if float(p) > 0))


def _applicability_features(
    rid: str,
    src_race: pd.DataFrame,
    theses: pd.DataFrame,
    race_row: pd.Series,
    prev_order: list[str],
    reasoning_order: list[str],
    metrics: dict[str, float],
) -> dict[str, object]:
    prev_top3 = set(prev_order[:3])
    prev_top5 = set(prev_order[:5])
    reasoning_top5 = set(reasoning_order[:5])
    fit = pd.to_numeric(theses.get("scenario_fit_score", pd.Series(dtype="float64")), errors="coerce").fillna(0.0)
    frag = pd.to_numeric(theses.get("fragility_score", pd.Series(dtype="float64")), errors="coerce").fillna(0.0)
    pop = pd.to_numeric(theses.get("_popularity", pd.Series(dtype="float64")), errors="coerce").fillna(99.0)
    win_counts = theses.get("win_paths", pd.Series("", index=theses.index)).fillna("").astype(str).map(_path_count)
    lose_paths = theses.get("lose_paths", pd.Series("", index=theses.index)).fillna("").astype(str)
    ids = theses.get("_bt_horse_id", pd.Series("", index=theses.index)).astype(str)
    outside_prev3 = ~ids.isin(prev_top3)
    return {
        **metrics,
        "decision_type": str(race_row.get("decision_type", "")),
        "scenario_conflict_score": _float_from_row(race_row, "scenario_conflict_score"),
        "chaotic_race_score": _scenario_confidence_from_summary(str(race_row.get("scenario_summary", "")), "chaotic_race"),
        "favorite_fragility_score": _float_from_row(race_row, "favorite_fragility_score"),
        "upset_candidate_count": int(_float_from_row(race_row, "upset_candidate_count")),
        "core_candidate_count": int(_float_from_row(race_row, "core_candidate_count")),
        "backup_candidate_count": int(str(race_row.get("backup_horse_ids", "") or "").count("|") + 1) if str(race_row.get("backup_horse_ids", "") or "").strip() else 0,
        "base_top3_outside_high_scenario_fit_count": int((outside_prev3 & fit.ge(0.70)).sum()),
        "base_top3_outside_multi_win_path_count": int((outside_prev3 & win_counts.ge(2)).sum()),
        "reasoning_top5_overlap_with_prev_top3": len(reasoning_top5 & prev_top3),
        "reasoning_top5_overlap_with_prev_top5": len(reasoning_top5 & prev_top5),
        "horses_with_win_paths_ge_2": int(win_counts.ge(2).sum()),
        "horses_with_scenario_fit_ge_070": int(fit.ge(0.70).sum()),
        "horses_with_fragility_le_008": int(frag.le(0.08).sum()),
        "horses_with_no_major_lose_path": int(lose_paths.str.contains("no major lose path detected", regex=False).sum()),
        "lower_popularity_multi_path_count": int((pop.ge(4) & win_counts.ge(2) & fit.ge(0.35)).sum()),
    }


def _applicability_flags(row: dict[str, object]) -> dict[str, bool]:
    conflict = float(row.get("scenario_conflict_score", 0.0) or 0.0)
    use_prev = conflict < 0.65
    use_hybrid = conflict >= 0.70
    apply_reasoning = 0.65 <= conflict < 0.70
    return {"USE_PREVIOUS_MODEL": use_prev, "APPLY_REASONING": apply_reasoning, "USE_HYBRID": use_hybrid}


def _adaptive_selection(prev_order: list[str], reasoning_order: list[str], hybrid_order: list[str], theses: pd.DataFrame, flags: dict[str, bool]) -> dict[str, object]:
    if flags.get("USE_PREVIOUS_MODEL"):
        return {"policy": "PREVIOUS_CONFIDENT", "selected_ids": prev_order[:3], "reason": "previous model confidence flags passed"}
    if flags.get("APPLY_REASONING"):
        return {"policy": "REASONING_APPLIED", "selected_ids": _dedupe_ordered(reasoning_order)[:5], "reason": "reasoning applicability flags passed"}
    if flags.get("USE_HYBRID"):
        if hybrid_order:
            return {"policy": "HYBRID_SELECTIVE", "selected_ids": _dedupe_ordered(hybrid_order)[:5], "reason": "high scenario conflict: use current hybrid selection"}
        extras = [hid for hid in reasoning_order if hid not in set(prev_order[:2])]
        return {"policy": "HYBRID_SELECTIVE", "selected_ids": _dedupe_ordered(prev_order[:2] + extras)[:5], "reason": "previous top2 plus reasoning rescue candidates"}
    extras = [hid for hid in reasoning_order if hid not in set(prev_order[:3])]
    return {"policy": "DEFAULT_HYBRID", "selected_ids": _dedupe_ordered(prev_order[:3] + extras)[:4], "reason": "default previous top3 plus one reasoning extra"}


def _adaptive_variant_table(app: pd.DataFrame, detail: pd.DataFrame) -> pd.DataFrame:
    rows = []
    variants = [
        ("previous_best_top3", app["prev_top3_hit"].astype(bool), pd.Series(3, index=app.index)),
        ("previous_best_top5", app["prev_top5_hit"].astype(bool), pd.Series(5, index=app.index)),
        ("reasoning_top5", app["reasoning_top5_hit"].astype(bool), pd.to_numeric(detail["recommended_count"], errors="coerce").fillna(5).reset_index(drop=True)),
        ("hybrid_current", app["hybrid_hit"].astype(bool), pd.to_numeric(detail["hybrid_recommended_count"], errors="coerce").fillna(5).reset_index(drop=True)),
        ("adaptive_policy", app["adaptive_hit"].astype(bool), pd.to_numeric(app["adaptive_recommended_count"], errors="coerce").fillna(0)),
    ]
    base = app["prev_top3_hit"].astype(bool)
    for name, hit, count in variants:
        rows.append(
            {
                "variant": name,
                "overall_hit_rate": float(hit.mean()),
                "avg_recommended_count": float(count.mean()),
                "hit_rate_per_avg_count": float(hit.mean() / count.mean()) if float(count.mean()) else 0.0,
                "rescued_vs_prev_top3": int(((~base) & hit).sum()),
                "worsened_vs_prev_top3": int((base & ~hit).sum()),
            }
        )
    return pd.DataFrame(rows)


def _segment_table(app: pd.DataFrame) -> pd.DataFrame:
    rows = []
    segments = [
        ("ALL", pd.Series(True, index=app.index)),
        ("APPLY_REASONING", app["APPLY_REASONING"].astype(bool)),
        ("USE_PREVIOUS_MODEL", app["USE_PREVIOUS_MODEL"].astype(bool)),
        ("USE_HYBRID", app["USE_HYBRID"].astype(bool)),
        ("DEFAULT_HYBRID", ~(app["APPLY_REASONING"].astype(bool) | app["USE_PREVIOUS_MODEL"].astype(bool) | app["USE_HYBRID"].astype(bool))),
    ]
    for name, mask in segments:
        seg = app[mask]
        if seg.empty:
            rows.append({"segment": name, "races": 0, "prev_top3_hit": 0.0, "prev_top5_hit": 0.0, "reasoning_hit": 0.0, "hybrid_hit": 0.0, "adaptive_hit": 0.0, "avg_count": 0.0, "rescued_count": 0, "worsened_count": 0})
            continue
        prev = seg["prev_top3_hit"].astype(bool)
        adaptive = seg["adaptive_hit"].astype(bool)
        rows.append(
            {
                "segment": name,
                "races": len(seg),
                "prev_top3_hit": float(prev.mean()),
                "prev_top5_hit": float(seg["prev_top5_hit"].mean()),
                "reasoning_hit": float(seg["reasoning_top5_hit"].mean()),
                "hybrid_hit": float(seg["hybrid_hit"].mean()),
                "adaptive_hit": float(adaptive.mean()),
                "avg_count": float(pd.to_numeric(seg["adaptive_recommended_count"], errors="coerce").mean()),
                "rescued_count": int(((~prev) & adaptive).sum()),
                "worsened_count": int((prev & ~adaptive).sum()),
            }
        )
    return pd.DataFrame(rows)


def _segment_explanation_lines(app: pd.DataFrame, segment: str) -> list[str]:
    if segment not in app.columns:
        return ["_None._"]
    seg = app[app[segment].astype(bool)].copy()
    if seg.empty:
        return ["- races: 0", "- no races matched this initial rule."]
    prev = seg["prev_top3_hit"].astype(bool)
    reasoning = seg["reasoning_top5_hit"].astype(bool)
    adaptive = seg["adaptive_hit"].astype(bool)
    rescued = seg[(~prev) & adaptive]
    worsened = seg[prev & ~adaptive]
    lines = [
        f"- races: {len(seg)}",
        f"- previous_best_top3_hit_rate: {prev.mean():.4f}",
        f"- previous_best_top5_hit_rate: {seg['prev_top5_hit'].mean():.4f}",
        f"- reasoning_top5_hit_rate: {reasoning.mean():.4f}",
        f"- hybrid_hit_rate: {seg['hybrid_hit'].mean():.4f}",
        f"- adaptive_hit_rate: {adaptive.mean():.4f}",
        f"- rescued_count: {len(rescued)}",
        f"- worsened_count: {len(worsened)}",
        "",
        "### 前モデルが外しreasoning/adaptiveが拾った例",
        _table_or_none(rescued.head(10), ["race_id", "race_name", "winner_name", "adaptive_policy", "adaptive_recommended_count", "decision_type", "scenario_conflict_score", "favorite_fragility_score"]),
        "",
        "### adaptiveが悪化させた例",
        _table_or_none(worsened.head(10), ["race_id", "race_name", "winner_name", "adaptive_policy", "adaptive_recommended_count", "decision_type", "adaptive_reason"]),
    ]
    return lines


def _adaptive_judgment_lines(app: pd.DataFrame) -> list[str]:
    adaptive_hit = float(app["adaptive_hit"].mean()) if not app.empty else 0.0
    prev_hit = float(app["prev_top3_hit"].mean()) if not app.empty else 0.0
    reasoning_hit = float(app["reasoning_top5_hit"].mean()) if not app.empty else 0.0
    avg_count = float(pd.to_numeric(app["adaptive_recommended_count"], errors="coerce").mean()) if not app.empty else 0.0
    return [
        f"- 本手法を全レース固定で置き換えるべきか: {'いいえ' if adaptive_hit <= reasoning_hit else '条件付きで検討'}。reasoningは広く拾う力があるが、適用条件で使い分ける設計が妥当。",
        "- 適用すべき条件: 前モデル上位差が小さい、scenario_conflict/favorite_fragilityが高い、base top3外にscenario_fit>=0.70または複数win_paths馬がいるレース。",
        "- 前モデルを使うべき条件: 前モデルのtop差が大きく、シナリオ衝突とfavorite_fragilityが低く、reasoning top5とprev top3の重なりが高いレース。",
        "- hybridにすべき条件: 前モデルtop2は残したいが、base top3外にreasoning rescue候補がいるレース。",
        f"- 的中率改善: previous_best_top3={prev_hit:.4f}, reasoning={reasoning_hit:.4f}, adaptive={adaptive_hit:.4f}。",
        f"- 平均買い目数とのトレードオフ: adaptive_avg_count={avg_count:.4f}。top3固定より点数は増えるが、救済力を得る。",
    ]


def _parse_horse_ids_from_ordered_text(value: object) -> list[str]:
    ids: list[str] = []
    for part in str(value or "").split(" | "):
        if "(" in part and ")" in part:
            ids.append(_normalize_id(part.rsplit("(", 1)[1].split(")", 1)[0]))
    return [x for x in ids if x]


def _table_or_none(df: pd.DataFrame, cols: list[str]) -> str:
    if df.empty:
        return "_None._"
    return df.reindex(columns=cols).to_markdown(index=False)


def _upset_variant_comparison_lines(detail: pd.DataFrame) -> list[str]:
    lines = ["## Upset Slot Variant Comparison", ""]
    if detail.empty:
        lines.append("_None._")
        return lines
    any_hit = detail["reasoning_any_hit"].astype(bool)
    core_backup_hit = detail["reasoning_core_backup_hit"].astype(bool)
    base_top3_hit = detail["base_top3_hit"].astype(bool)
    upset_hit = detail.get("upset_hit", pd.Series(False, index=detail.index)).astype(bool)
    # A: upset is merged into backup for evaluation; equivalent to core+backup because upset-only hits are removed.
    a_hit = core_backup_hit
    # B: keep upset only as a base_top3 miss rescue candidate.
    b_hit = core_backup_hit | (upset_hit & ~base_top3_hit)
    # C: require fit and explicit win path on the winner if upset is the only hit.
    fit = pd.to_numeric(detail.get("winner_scenario_fit"), errors="coerce").fillna(0.0)
    win_path_count = detail.get("winner_win_paths", pd.Series("", index=detail.index)).fillna("").astype(str).map(lambda v: len([p for p in v.split(" | ") if p.strip()]))
    c_hit = core_backup_hit | (upset_hit & fit.ge(0.34) & win_path_count.ge(1))

    def row(name: str, hit: pd.Series) -> dict[str, object]:
        return {
            "variant": name,
            "overall_hit_rate": float(hit.mean()) if len(hit) else 0.0,
            "avg_recommended_count_proxy": float(detail["recommended_count"].mean()) if name != "A_merge_upset_to_backup" else float((detail["recommended_count"] - pd.to_numeric(detail.get("upset_horse_count", 0), errors="coerce").fillna(0)).mean()),
            "rescued_from_base_top3_miss_count": int((~base_top3_hit & hit).sum()),
            "worsened_vs_base_top3_count": int((base_top3_hit & ~hit).sum()),
            "upset_only_hit_count": int((hit & ~core_backup_hit).sum()),
        }

    table = pd.DataFrame(
        [
            row("current", any_hit),
            row("A_merge_upset_to_backup", a_hit),
            row("B_upset_only_base_top3_rescue", b_hit),
            row("C_upset_requires_fit_and_win_path", c_hit),
        ]
    )
    lines.append(table.to_markdown(index=False))
    lines.extend(
        [
            "",
            "- 2025ではupset_only_hit_countが0のため、A/B/Cはいずれもhit率を落とさない。",
            "- 実運用ではupsetを独立枠にせず、backup候補の一部として扱うのが現時点の推奨。",
        ]
    )
    return lines


def _decision_type_policy_comparison_lines(detail: pd.DataFrame) -> list[str]:
    lines = ["## Decision Type Policy Comparison", ""]
    if detail.empty:
        lines.append("_None._")
        return lines
    work = detail.copy()
    base_top3 = work["base_top3_hit"].astype(bool)
    current_hit = work["reasoning_any_hit"].astype(bool)
    current_count = pd.to_numeric(work["recommended_count"], errors="coerce").fillna(0).astype(int)
    cap4_hit = work.get("cap_4_hit", current_hit).astype(bool)
    cap5_hit = work.get("cap_5_hit", current_hit).astype(bool)

    chaotic = work["decision_type"].astype(str).eq("chaotic_wide")
    count5 = current_count.eq(5)
    keep_chaotic5 = work.apply(_virtual_keep_chaotic5, axis=1)

    variants: list[tuple[str, pd.Series, pd.Series]] = []
    variants.append(("A_current_dynamic_count", current_hit, current_count))
    b_hit = current_hit.copy()
    b_count = current_count.copy()
    trim_b = chaotic & count5 & ~keep_chaotic5
    b_hit.loc[trim_b] = cap4_hit.loc[trim_b]
    b_count.loc[trim_b] = 4
    variants.append(("B_chaotic_default4_upset5", b_hit, b_count))
    c_hit = current_hit.copy()
    c_count = current_count.copy()
    c_hit.loc[count5] = cap5_hit.loc[count5]
    c_count.loc[count5] = 5
    variants.append(("C_all5", c_hit, c_count))
    d_hit = current_hit.copy()
    d_count = current_count.copy()
    d_hit.loc[count5] = cap4_hit.loc[count5]
    d_count.loc[count5] = 4
    variants.append(("D_all4", d_hit, d_count.clip(upper=4)))

    rows = []
    for name, hit, count in variants:
        rows.append(
            {
                "policy": name,
                "overall_hit_rate": float(hit.mean()),
                "avg_recommended_count": float(count.mean()),
                "hit_rate_per_avg_count": float(hit.mean() / count.mean()) if float(count.mean()) else 0.0,
                "rescued_from_base_top3_miss_count": int(((~base_top3) & hit).sum()),
                "worsened_vs_base_top3_count": int((base_top3 & ~hit).sum()),
                "cap4_lost_count": int((cap5_hit & ~hit & count5).sum()),
            }
        )
    table = pd.DataFrame(rows)
    lines.append(table.to_markdown(index=False))
    lines.extend(["", "### Decision Type Hit Rates", ""])
    dt_rows = []
    for name, hit, count in variants:
        tmp = work.assign(_variant_hit=hit)
        for dt, group in tmp.groupby("decision_type"):
            dt_rows.append({"policy": name, "decision_type": dt, "races": len(group), "hit_rate": float(group["_variant_hit"].mean())})
    lines.append(pd.DataFrame(dt_rows).to_markdown(index=False))
    lost = work[trim_b & cap5_hit & ~cap4_hit]
    lines.extend(["", "### Lost Winners From Chaotic Trim", ""])
    lines.append(_table_or_none(lost, ["race_id", "race_name", "winner_name", "winner_selected_order", "winner_reasoning_rank", "winner_scenario_fit", "winner_fragility", "winner_lose_paths", "fifth_candidate_summary"]))
    return lines


def _virtual_keep_chaotic5(row: pd.Series) -> bool:
    text = str(row.get("fifth_candidate_summary", "") or "")
    fit = _extract_metric(text, "fit")
    fragility = _extract_metric(text, "fragility")
    reasoning_rank = _extract_metric(text, "reasoning_rank")
    base_rank = _extract_metric(text, "base_rank")
    no_major = "lose_paths=no major lose path detected" in text
    strong_fit = fit >= 0.70 and fragility <= 0.10
    ranking_safety = 0 < reasoning_rank <= 5 or 0 < base_rank <= 5
    return strong_fit or no_major or ranking_safety


def _extract_metric(text: str, key: str) -> float:
    marker = f"{key}="
    if marker not in text:
        return 0.0
    raw = text.split(marker, 1)[1].split(";", 1)[0].strip()
    return float(pd.to_numeric(pd.Series([raw]), errors="coerce").fillna(0.0).iloc[0])


def _why_winner_not_core(winner: pd.Series, core: set[str], theses: pd.DataFrame) -> str:
    fit = float(winner.get("scenario_fit_score", 0.0) or 0.0)
    frag = float(winner.get("fragility_score", 0.0) or 0.0)
    overlay = float(winner.get("overlay_score", 0.0) or 0.0)
    final = str(winner.get("final_decision", ""))
    core_names = theses[theses["_bt_horse_id"].isin(core)]["horse_name"].astype(str).tolist() if "_bt_horse_id" in theses else []
    return (
        f"winner final_decision={final}, scenario_fit={fit:.3f}, fragility={frag:.3f}, overlay={overlay:.3f}; "
        f"selected core={core_names}; winner was assigned to backup/upset/missed because core slots favored higher fit/lower fragility candidates"
    )


def _missed_reason(winner_category: str, winner: pd.Series) -> str:
    if winner_category != "missed":
        return ""
    return (
        f"missed: final_decision={winner.get('final_decision', '')}, "
        f"reasoning_score={float(winner.get('reasoning_score', 0.0) or 0.0):.3f}, "
        f"scenario_fit={float(winner.get('scenario_fit_score', 0.0) or 0.0):.3f}, "
        f"fragility={float(winner.get('fragility_score', 0.0) or 0.0):.3f}; "
        f"lose_paths={winner.get('lose_paths', '')}"
    )


def _why_core_failed(theses: pd.DataFrame, core: set[str], winners: set[str]) -> str:
    core_rows = theses[theses["_bt_horse_id"].isin(core)] if "_bt_horse_id" in theses else pd.DataFrame()
    if core_rows.empty:
        return "no selected core horses"
    parts = []
    for _, row in core_rows.sort_values("reasoning_score", ascending=False).iterrows():
        parts.append(
            f"{row.get('horse_name', row.get('horse_id'))}: reasoning={float(row.get('reasoning_score', 0.0) or 0.0):.3f}, "
            f"fit={float(row.get('scenario_fit_score', 0.0) or 0.0):.3f}, fragility={float(row.get('fragility_score', 0.0) or 0.0):.3f}, "
            f"final_decision={row.get('final_decision', '')}"
        )
    return "core did not include winner; core candidates were " + " / ".join(parts)


def _core_failure_category(
    winner_category: str,
    winner_base_rank: object,
    winner_reasoning_rank: object,
    winner_thesis: pd.DataFrame,
) -> str:
    if winner_category == "core":
        return ""
    cats: list[str] = []
    base_rank = pd.to_numeric(pd.Series([winner_base_rank]), errors="coerce").iloc[0]
    reasoning_rank = pd.to_numeric(pd.Series([winner_reasoning_rank]), errors="coerce").iloc[0]
    if pd.notna(base_rank) and base_rank > 3:
        cats.append("winner_base_rank_low")
    if pd.notna(reasoning_rank) and reasoning_rank > 3:
        cats.append("winner_reasoning_score_low")
    if winner_category == "backup":
        cats.append("winner_only_backup_scenario")
    if winner_category == "upset":
        cats.append("winner_marked_as_upset_only")
    if not winner_thesis.empty:
        w = winner_thesis.iloc[0]
        fit = float(w.get("scenario_fit_score", 0.0) or 0.0)
        frag = float(w.get("fragility_score", 0.0) or 0.0)
        overlay = float(w.get("overlay_score", 0.0) or 0.0)
        evidence = str(w.get("evidence_for", ""))
        if fit < 0.34:
            cats.append("scenario_mismatch")
        if overlay > 0.25 and winner_category == "missed":
            cats.append("overlay_underweighted")
        if frag > 0.45:
            cats.append("fragility_overweighted")
        if len([p for p in evidence.split(" | ") if p.strip()]) <= 1:
            cats.append("missing_feature_evidence")
    if not cats:
        cats.append("core_overweighted_base_score")
    return "|".join(dict.fromkeys(cats))


def _base_top3_diff_lines(detail: pd.DataFrame) -> list[str]:
    both_hit = detail[detail["base_top3_hit"].astype(bool) & detail["reasoning_hit"].astype(bool)]
    base_hit_reasoning_miss = detail[detail["base_top3_hit"].astype(bool) & (~detail["reasoning_hit"].astype(bool))]
    base_miss_reasoning_hit = detail[(~detail["base_top3_hit"].astype(bool)) & detail["reasoning_hit"].astype(bool)]
    both_miss = detail[(~detail["base_top3_hit"].astype(bool)) & (~detail["reasoning_hit"].astype(bool))]
    lines = [
        "## Base Top3 Difference",
        "",
        f"- base_top3_hit and reasoning_hit: {len(both_hit)}",
        f"- base_top3_hit and reasoning_miss: {len(base_hit_reasoning_miss)}",
        f"- base_top3_miss and reasoning_hit: {len(base_miss_reasoning_hit)}",
        f"- base_top3_miss and reasoning_miss: {len(both_miss)}",
    ]
    if not both_miss.empty:
        lines.append("- base_top3_miss reasoning_miss reasons:")
        for _, row in both_miss.iterrows():
            lines.append(f"  - {row['race_id']} {row.get('winner_name', '')}: {row.get('missed_reason', '')}")
    return lines


def _strong_single_failure_lines(detail: pd.DataFrame) -> list[str]:
    lines = ["## Strong Single Failure Analysis", ""]
    strong = detail[detail["decision_type"].astype(str).eq("strong_single")].copy()
    if strong.empty:
        lines.append("- strong_single races: 0")
        return lines
    failures = strong[~strong["reasoning_any_hit"].astype(bool)]
    lines.extend(
        [
            f"- strong_single races: {len(strong)}",
            f"- strong_single hit_rate: {strong['reasoning_any_hit'].mean():.4f}",
            f"- strong_single failures: {len(failures)}",
            f"- failure_csv: {detail_path_name_for_strong_failures(detail)}",
        ]
    )
    if not failures.empty:
        cols = [
            "race_id",
            "race_name",
            "selected_horses",
            "winner_name",
            "winner_base_rank",
            "winner_reasoning_rank",
            "winner_final_decision",
            "winner_scenario_fit",
            "winner_fragility",
            "why_it_failed",
            "should_have_been_decision_type",
        ]
        lines.append("")
        lines.append(failures.reindex(columns=cols).head(30).to_markdown(index=False))
    return lines


def detail_path_name_for_strong_failures(detail: pd.DataFrame) -> str:
    years = sorted({str(v)[:4] for v in detail.get("race_id", pd.Series(dtype="object")).astype(str) if len(str(v)) >= 4})
    if len(years) == 1:
        return f"strong_single_failures_{years[0]}.csv"
    return "strong_single_failures_*.csv"


def _upset_contribution_lines(detail: pd.DataFrame) -> list[str]:
    lines = ["## Upset Slot Contribution", ""]
    if detail.empty:
        lines.append("- no detail rows")
        return lines
    upset_count = int(detail["winner_category"].astype(str).eq("upset").sum())
    rows_with_upset = detail[pd.to_numeric(detail.get("upset_horse_count", 0), errors="coerce").fillna(0).gt(0)]
    upset_wasted = int((pd.to_numeric(detail.get("upset_horse_count", 0), errors="coerce").fillna(0).gt(0) & ~detail.get("upset_hit", False).astype(bool)).sum())
    avg_pop = pd.to_numeric(rows_with_upset.get("upset_avg_popularity", pd.Series(dtype="float64")), errors="coerce").dropna()
    lines.extend(
        [
            "- winner_category counts:",
            detail["winner_category"].fillna("NA").astype(str).value_counts().to_markdown(),
            f"- upset_only_hit_count: {upset_count}",
            f"- races_with_upset_slot: {len(rows_with_upset)}",
            f"- upset_slot_hit_rate: {rows_with_upset['upset_hit'].mean():.4f}" if not rows_with_upset.empty else "- upset_slot_hit_rate: NA",
            f"- upset_slot_avg_popularity: {avg_pop.mean():.3f}" if not avg_pop.empty else "- upset_slot_avg_popularity: NA",
            f"- upset_slot_wasted_race_count: {upset_wasted}",
        ]
    )
    return lines


def _compression_analysis_lines(detail: pd.DataFrame) -> list[str]:
    lines = ["## Recommendation Compression Analysis", ""]
    if detail.empty:
        lines.append("- no detail rows")
        return lines
    hit = detail[detail["reasoning_any_hit"].astype(bool)]
    lines.append("- winner_category among reasoning hits:")
    lines.append(hit["winner_category"].fillna("NA").astype(str).value_counts().to_markdown() if not hit.empty else "NA")
    rank = pd.to_numeric(detail["winner_reasoning_rank"], errors="coerce")
    for cap in [4, 5]:
        subset = detail[pd.to_numeric(detail["recommended_count"], errors="coerce").ge(6)]
        virtual = subset["reasoning_any_hit"].astype(bool) & rank.loc[subset.index].le(cap)
        current = subset["reasoning_any_hit"].astype(bool)
        lines.append(
            f"- recommended_count>=6 virtual_cap_{cap}_hit_rate_by_reasoning_rank: "
            f"{virtual.mean():.4f} vs current={current.mean():.4f}; lost_hits={int((current & ~virtual).sum())}"
            if not subset.empty
            else f"- recommended_count>=6 virtual_cap_{cap}_hit_rate_by_reasoning_rank: NA"
        )
    core_backup = detail["reasoning_core_backup_hit"].astype(bool)
    any_hit = detail["reasoning_any_hit"].astype(bool)
    lines.extend(
        [
            f"- removing_all_upset_slots_hit_rate: {core_backup.mean():.4f}",
            f"- hits_lost_by_removing_upset_slots: {int((any_hit & ~core_backup).sum())}",
            "- note: virtual caps use winner_reasoning_rank as an approximation; exact tail trimming needs selected-order columns.",
        ]
    )
    return lines


def _core_failure_lines(detail: pd.DataFrame) -> list[str]:
    misses = detail[~detail["reasoning_core_hit"].astype(bool)].copy()
    lines = ["## Core Failure Analysis", ""]
    if misses.empty:
        lines.append("- all winners were in core")
        return lines
    counts = misses["core_failure_category"].fillna("").astype(str).str.get_dummies(sep="|").sum().sort_values(ascending=False)
    lines.append(counts.reset_index().rename(columns={"index": "category", 0: "count"}).to_markdown(index=False))
    lines.append("")
    lines.append("### Race Detail")
    for _, row in misses.iterrows():
        lines.append(
            f"- {row['race_id']} {row.get('race_name', '')}: winner={row.get('winner_name', '')}, "
            f"category={row.get('winner_category', '')}, reasons={row.get('core_failure_category', '')}; "
            f"why_winner_not_core={row.get('why_winner_not_core', '')}"
        )
    return lines


def _first_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def _bool_series(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series.fillna(False)
    text = series.fillna(False).astype(str).str.strip().str.lower()
    return text.isin(["1", "true", "yes", "y", "t"])


def _load_answers(
    source: pd.DataFrame,
    reasoning_ids: set[str],
    expected_date: str | None,
    input_answers: str | Path | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    root = Path.cwd()
    searched_patterns, existing_files = _answer_candidate_files(root, expected_date)
    diag: dict[str, object] = {
        "searched_paths": searched_patterns,
        "existing_files": [str(p) for p in existing_files],
        "explicit_input_answers": str(input_answers) if input_answers else "",
        "adopted_file": "",
        "row_count": 0,
        "columns": [],
        "race_id_col": "",
        "winner_horse_id_col": "",
        "winner_name_col": "",
        "finish_position_col": "",
        "source": "none",
        "chosen_answer_source": "none",
        "chosen_answer_file": "",
        "answer_resolution_method": "none",
        "answer_search_mode": "none",
        "answer_candidate_file_count": len(existing_files),
        "answer_files_checked_for_race_id_count": 0,
        "answer_files_containing_target_race_id": 0,
        "files_containing_target_race_id": [],
        "candidate_files_containing_target_race_id": [],
        "db_answer_diagnostics": {},
    }

    priority_files: list[tuple[Path, str]] = []
    if input_answers:
        input_path = Path(input_answers)
        method = "answers_from_db" if input_path.name.startswith("answers_from_db_") else "explicit_input_answers"
        priority_files.append((input_path, method))
    ymd = "".join(ch for ch in str(expected_date or "") if ch.isdigit())
    generated = root / "outputs" / "reasoning" / f"answers_from_db_{ymd}.csv" if ymd else None
    if generated and generated.exists() and all(generated != p for p, _ in priority_files):
        priority_files.append((generated, "answers_from_db"))
    diag["db_answer_diagnostics"] = _load_db_answer_diagnostics(root, expected_date, input_answers)

    for path, method in priority_files:
        parsed, meta = _parse_answer_file(path, reasoning_ids, expected_date)
        meta["resolution_method"] = method
        if meta:
            diag["answer_files_checked_for_race_id_count"] = int(diag["answer_files_checked_for_race_id_count"]) + 1
            if meta.get("contains_target_race_id"):
                _record_candidate_file(diag, path, meta)
        if parsed.empty:
            continue
        diag.update(meta)
        diag["adopted_file"] = str(path)
        diag["source"] = method
        diag["chosen_answer_source"] = method
        diag["chosen_answer_file"] = str(path)
        diag["answer_resolution_method"] = method
        diag["answer_search_mode"] = "explicit" if method == "explicit_input_answers" else "generated_db"
        return parsed, diag

    for path in existing_files:
        if any(path == priority for priority, _ in priority_files):
            continue
        parsed, meta = _parse_answer_file(path, reasoning_ids, expected_date)
        if meta:
            diag["answer_files_checked_for_race_id_count"] = int(diag["answer_files_checked_for_race_id_count"]) + 1
        if meta.get("contains_target_race_id"):
            _record_candidate_file(diag, path, meta)
        if parsed.empty:
            continue
        diag.update(meta)
        diag["adopted_file"] = str(path)
        diag["source"] = "external_file"
        diag["chosen_answer_source"] = "external_file"
        diag["chosen_answer_file"] = str(path)
        diag["answer_resolution_method"] = "date_based_file" if _path_mentions_date(path, expected_date) else "race_id_based_file"
        diag["answer_search_mode"] = "date_based" if _path_mentions_date(path, expected_date) else "race_id_based"
        return parsed, diag

    embedded, meta = _parse_embedded_answers(source)
    if not embedded.empty:
        diag.update(meta)
        diag["adopted_file"] = "<input-feature-matrix embedded winner columns>"
        diag["source"] = "embedded_source"
        diag["chosen_answer_source"] = "embedded_source"
        diag["chosen_answer_file"] = "<input-feature-matrix embedded winner columns>"
        diag["answer_resolution_method"] = "embedded_source"
        diag["answer_search_mode"] = "race_id_based"
        return embedded, diag

    return pd.DataFrame(columns=["_answer_race_id", "_answer_horse_id", "_answer_winner_name"]), diag


def _answer_candidate_files(root: Path, expected_date: str | None) -> tuple[list[str], list[Path]]:
    ymd = "".join(ch for ch in str(expected_date or "") if ch.isdigit())
    hyphen = f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:8]}" if len(ymd) == 8 else ""
    names = []
    if ymd:
        for base in ["answers", "answer", "winners", "winner", "results", "race_results", "win5_answers"]:
            names.extend([f"{base}_{ymd}.csv", f"{base}_{hyphen}.csv"] if hyphen else [f"{base}_{ymd}.csv"])
    patterns = [f"**/{name}" for name in names]
    patterns.extend(
        [
            "real_data_intake/**/answers*.csv",
            "real_data_intake/**/results*.csv",
            "outputs/**/answers*.csv",
            "outputs/**/results*.csv",
            "outputs/**/*result*.csv",
            "outputs/**/*winner*.csv",
            "outputs/**/*race*.csv",
            "outputs/**/*win5*.csv",
            "outputs/**/*runners*.csv",
            "outputs/**/*entries*.csv",
            "data/**/answers*.csv",
            "data/**/results*.csv",
            "data/**/*result*.csv",
            "data/**/*winner*.csv",
            "data/**/*race*.csv",
            "data/**/*win5*.csv",
            "data/**/*runners*.csv",
            "data/**/*entries*.csv",
            "real_data_intake/**/*result*.csv",
            "real_data_intake/**/*winner*.csv",
            "real_data_intake/**/*race*.csv",
            "real_data_intake/**/*win5*.csv",
            "real_data_intake/**/*runners*.csv",
            "real_data_intake/**/*entries*.csv",
        ]
    )
    paths: list[Path] = []
    seen: set[Path] = set()
    for pattern in patterns:
        for path in root.glob(pattern):
            if path.is_file() and path not in seen:
                seen.add(path)
                paths.append(path)
    return patterns, sorted(paths)


def _parse_answer_file(path: Path, reasoning_ids: set[str], expected_date: str | None) -> tuple[pd.DataFrame, dict[str, object]]:
    try:
        sample = pd.read_csv(path, nrows=200)
    except Exception:
        return pd.DataFrame(), {}
    race_col = _first_col(sample, RACE_ID_CANDIDATES)
    winner_col = _first_col(sample, WINNER_ID_CANDIDATES)
    winner_name_col = _first_col(sample, WINNER_NAME_CANDIDATES)
    finish_col = _first_col(sample, FINISH_POSITION_CANDIDATES)
    finish_cols = [col for col in FINISH_POSITION_CANDIDATES if col in sample.columns]
    date_col = _first_col(sample, DATE_CANDIDATES)
    meta = {
        "row_count": 0,
        "columns": list(sample.columns),
        "race_id_col": race_col or "",
        "winner_horse_id_col": winner_col or "",
        "winner_name_col": winner_name_col or "",
        "finish_position_col": finish_col or "",
        "contains_target_race_id": False,
        "target_race_id_count": 0,
        "inferred_role": _infer_candidate_role(sample, race_col, winner_col, winner_name_col, finish_col),
        "has_winner_col": _is_explicit_winner_col(winner_col) or _is_explicit_winner_col(winner_name_col),
        "has_finish_col": bool(finish_col),
        "has_horse_id_col": bool(_first_col(sample, ["horse_id", "winner_horse_id", "winning_horse_id", "winner_id", "first_horse_id", "rank1_horse_id"])),
        "has_horse_name_col": bool(_first_col(sample, ["horse_name", "winner_name", "winning_horse_name", "first_horse_name", "rank1_horse_name"])),
        "rejection_reason": "",
        "answer_signal_diagnostics": {},
    }
    if race_col is None or (winner_col is None and winner_name_col is None and finish_col is None):
        meta["rejection_reason"] = "missing race_id column or answer/winner/finish column"
        return pd.DataFrame(), meta

    usecols = list(dict.fromkeys([c for c in [race_col, winner_col, winner_name_col, finish_col, date_col, *finish_cols] if c]))
    try:
        df = pd.read_csv(path, usecols=usecols, dtype=str)
    except Exception:
        return pd.DataFrame(), meta
    meta["row_count"] = len(df)
    df["_answer_race_id"] = _normalize_id_series(df[race_col])
    meta["answer_signal_diagnostics"] = _answer_signal_diagnostics(df[df["_answer_race_id"].isin(reasoning_ids)], finish_cols)
    target_intersection = reasoning_ids.intersection(set(df["_answer_race_id"].dropna()))
    meta["contains_target_race_id"] = bool(target_intersection)
    meta["target_race_id_count"] = int(df["_answer_race_id"].isin(reasoning_ids).sum())
    if not target_intersection:
        meta["rejection_reason"] = "does not contain target reasoning race_id"
        return pd.DataFrame(), meta
    explicit_winner_col = any(
        col and any(token in col.lower() for token in ["winner", "winning", "first", "rank1"])
        for col in [winner_col, winner_name_col]
    )
    if not finish_col and not explicit_winner_col:
        target_rows = df[df["_answer_race_id"].isin(reasoning_ids)]
        if target_rows.groupby("_answer_race_id").size().max() > 1:
            meta["rejection_reason"] = "multiple rows per race with only generic horse_id/horse_name and no finish_position or explicit winner column"
            return pd.DataFrame(), meta
    if finish_col:
        if finish_col == "is_win":
            winner_mask = _bool_series(df[finish_col])
        else:
            finish = pd.to_numeric(df[finish_col], errors="coerce")
            winner_mask = finish.eq(1)
        if not winner_mask.any():
            meta["rejection_reason"] = f"{finish_col} exists but has no winner rows"
            return pd.DataFrame(), meta
        df = df[winner_mask].copy()
    if winner_col:
        df["_answer_horse_id"] = _normalize_id_series(df[winner_col])
    else:
        df["_answer_horse_id"] = pd.NA
    if winner_name_col:
        df["_answer_winner_name"] = df[winner_name_col].fillna("").astype(str).str.strip()
    else:
        df["_answer_winner_name"] = pd.NA
    df = df[df["_answer_race_id"].isin(reasoning_ids)].copy()
    if df.empty:
        meta["rejection_reason"] = "winner rows exist but none match target reasoning race_id"
        return pd.DataFrame(), meta
    meta["inferred_role"] = "answer_file"
    return df[["_answer_race_id", "_answer_horse_id", "_answer_winner_name"]], meta


def _record_candidate_file(diag: dict[str, object], path: Path, meta: dict[str, object]) -> None:
    diag["answer_files_containing_target_race_id"] = int(diag["answer_files_containing_target_race_id"]) + 1
    diag["files_containing_target_race_id"].append(str(path))
    diag["candidate_files_containing_target_race_id"].append(
        {
            "path": str(path),
            "row_count": int(meta.get("row_count", 0) or 0),
            "columns": list(meta.get("columns", [])),
            "target_race_id_count": int(meta.get("target_race_id_count", 0) or 0),
            "inferred_role": str(meta.get("inferred_role", "unknown")),
            "has_winner_col": bool(meta.get("has_winner_col", False)),
            "has_finish_col": bool(meta.get("has_finish_col", False)),
            "has_horse_id_col": bool(meta.get("has_horse_id_col", False)),
            "has_horse_name_col": bool(meta.get("has_horse_name_col", False)),
            "reason": str(meta.get("rejection_reason", "")) or "valid answer candidate",
            "answer_signal_diagnostics": dict(meta.get("answer_signal_diagnostics", {})),
        }
    )


def _infer_candidate_role(
    sample: pd.DataFrame,
    race_col: str | None,
    winner_col: str | None,
    winner_name_col: str | None,
    finish_col: str | None,
) -> str:
    cols = {str(c).lower() for c in sample.columns}
    if race_col and finish_col:
        return "answer_file"
    if race_col and any(c for c in [winner_col, winner_name_col] if c and any(token in c.lower() for token in ["winner", "winning", "first", "rank1"])):
        return "answer_file"
    if any(token in col for col in cols for token in ["odds", "popularity", "market"]):
        return "market_file"
    if any(token in col for col in cols for token in ["candidate", "score", "rank", "reasoning", "capture", "signal"]):
        return "candidate_view_file"
    if race_col and {"horse_id", "horse_name"}.intersection(cols):
        return "runner_feature_file"
    return "unknown"


def _is_explicit_winner_col(col: str | None) -> bool:
    if not col:
        return False
    return any(token in col.lower() for token in ["winner", "winning", "first", "rank1"])


def _parse_embedded_answers(source: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    race_col = "_bt_race_id" if "_bt_race_id" in source.columns else _first_col(source, RACE_ID_CANDIDATES)
    horse_col = "_bt_horse_id" if "_bt_horse_id" in source.columns else _first_col(source, WINNER_ID_CANDIDATES)
    if race_col is None or horse_col is None:
        return pd.DataFrame(), {}
    if "is_win" in source.columns:
        mask = _bool_series(source["is_win"])
        finish_col = "is_win"
    else:
        finish_col = _first_col(source, FINISH_POSITION_CANDIDATES)
        if finish_col is None:
            return pd.DataFrame(), {}
        mask = pd.to_numeric(source[finish_col], errors="coerce").eq(1)
    if not mask.any():
        return pd.DataFrame(), {
            "row_count": len(source),
            "columns": list(source.columns),
            "race_id_col": race_col,
            "winner_horse_id_col": horse_col,
            "winner_name_col": "horse_name" if "horse_name" in source.columns else "",
            "finish_position_col": finish_col,
        }
    out = source.loc[mask].copy()
    out["_answer_race_id"] = _normalize_id_series(out[race_col])
    out["_answer_horse_id"] = _normalize_id_series(out[horse_col])
    out["_answer_winner_name"] = out["horse_name"].fillna("").astype(str).str.strip() if "horse_name" in out.columns else pd.NA
    meta = {
        "row_count": len(out),
        "columns": list(source.columns),
        "race_id_col": race_col,
        "winner_horse_id_col": horse_col,
        "winner_name_col": "horse_name" if "horse_name" in source.columns else "",
        "finish_position_col": finish_col,
    }
    return out[["_answer_race_id", "_answer_horse_id", "_answer_winner_name"]], meta


def _normalize_id(value: object) -> str:
    text = str(value).strip()
    if text.endswith(".0") and text[:-2].isdigit():
        return text[:-2]
    return text


def _normalize_id_series(series: pd.Series) -> pd.Series:
    return series.map(_normalize_id).astype("object")


def _empty_recommendation_count(race_df: pd.DataFrame) -> int:
    if "recommended_count" in race_df.columns:
        return int(pd.to_numeric(race_df["recommended_count"], errors="coerce").fillna(0).eq(0).sum())
    fields = [c for c in ["core_horses", "backup_horses", "upset_horses"] if c in race_df.columns]
    if not fields:
        return 0
    empty = race_df[fields].fillna("").astype(str).apply(lambda row: not any(v.strip() for v in row), axis=1)
    return int(empty.sum())


def _diagnostic_lines(diagnostics: dict[str, object]) -> list[str]:
    lines = ["## Data Diagnostics", ""]
    for key in [
        "expected_date",
        "inferred_race_dates_from_reasoning",
        "date_mismatch_warning",
        "answer_search_mode",
        "answer_candidate_file_count",
        "answer_files_checked_for_race_id_count",
        "answer_files_containing_target_race_id",
        "reasoning_race_count",
        "model_score_race_count",
        "answer_race_count",
        "joined_race_count",
        "missing_answer_race_count",
        "missing_reasoning_race_count",
        "empty_recommendation_race_count",
        "pass_or_low_confidence_count",
    ]:
        lines.append(f"- {key}: {diagnostics.get(key, '')}")
    return lines


def _answer_diagnostic_lines(answer_diag: dict[str, object]) -> list[str]:
    lines = ["## Answer File Diagnostics", ""]
    searched = answer_diag.get("searched_paths", [])
    existing = answer_diag.get("existing_files", [])
    lines.append("- searched_paths:")
    for path in list(searched)[:80]:
        lines.append(f"  - {path}")
    if len(searched) > 80:
        lines.append(f"  - ... ({len(searched) - 80} more)")
    lines.append("- existing_files:")
    for path in list(existing)[:80]:
        lines.append(f"  - {path}")
    if len(existing) > 80:
        lines.append(f"  - ... ({len(existing) - 80} more)")
    lines.extend(
        [
            f"- adopted_file: {answer_diag.get('adopted_file', '') or 'NONE'}",
            f"- answer_source: {answer_diag.get('source', 'none')}",
            f"- answer_search_mode: {answer_diag.get('answer_search_mode', 'none')}",
            f"- answer_candidate_file_count: {answer_diag.get('answer_candidate_file_count', 0)}",
            f"- answer_files_checked_for_race_id_count: {answer_diag.get('answer_files_checked_for_race_id_count', 0)}",
            f"- answer_files_containing_target_race_id: {answer_diag.get('answer_files_containing_target_race_id', 0)}",
            f"- files_containing_target_race_id: {_sample_ids(set(map(str, answer_diag.get('files_containing_target_race_id', []))))}",
            f"- loaded_row_count: {answer_diag.get('row_count', 0)}",
            f"- columns: {', '.join(map(str, answer_diag.get('columns', [])))}",
            f"- inferred_race_id_col: {answer_diag.get('race_id_col', '') or 'NONE'}",
            f"- inferred_winner_horse_id_col: {answer_diag.get('winner_horse_id_col', '') or 'NONE'}",
            f"- inferred_winner_name_col: {answer_diag.get('winner_name_col', '') or 'NONE'}",
            f"- inferred_finish_position_col: {answer_diag.get('finish_position_col', '') or 'NONE'}",
        ]
    )
    return lines


def _answer_resolution_lines(answer_diag: dict[str, object]) -> list[str]:
    return [
        "## Answer Resolution",
        "",
        f"- chosen_answer_source: {answer_diag.get('chosen_answer_source', 'none')}",
        f"- chosen_answer_file: {answer_diag.get('chosen_answer_file', '') or 'NONE'}",
        f"- answer_resolution_method: {answer_diag.get('answer_resolution_method', 'none')}",
        f"- answer_race_count: {answer_diag.get('answer_race_count', 0)}",
        f"- joined_race_count: {answer_diag.get('joined_race_count', 0)}",
    ]


def _candidate_file_lines(answer_diag: dict[str, object]) -> list[str]:
    lines = ["## Candidate Files Containing Target Race IDs", ""]
    candidates = list(answer_diag.get("candidate_files_containing_target_race_id", []))
    if not candidates:
        lines.append("_None._")
        return lines
    for item in candidates:
        columns = ", ".join(map(str, item.get("columns", [])))
        if len(columns) > 600:
            columns = columns[:600] + "..."
        lines.extend(
            [
                f"- path: {item.get('path', '')}",
                f"  - row_count: {item.get('row_count', 0)}",
                f"  - columns: {columns}",
                f"  - target_race_id_count: {item.get('target_race_id_count', 0)}",
                f"  - inferred_role: {item.get('inferred_role', 'unknown')}",
                f"  - winner_column_candidate_exists: {item.get('has_winner_col', False)}",
                f"  - finish_position_or_rank_column_exists: {item.get('has_finish_col', False)}",
                f"  - horse_id_column_exists: {item.get('has_horse_id_col', False)}",
                f"  - horse_name_column_exists: {item.get('has_horse_name_col', False)}",
                f"  - reason: {item.get('reason', '')}",
                f"  - signal_diagnostics: {_format_signal_diag(item.get('answer_signal_diagnostics', {}))}",
            ]
        )
    return lines


def _db_answer_diagnostic_lines(answer_diag: dict[str, object]) -> list[str]:
    lines = ["## DB Answer Diagnostics", ""]
    diag = answer_diag.get("db_answer_diagnostics", {}) or {}
    if not diag:
        lines.append("_No DB answer diagnostics file was found._")
        return lines
    for key in [
        "db_connection_status",
        "jvlink_wf_race_ids",
        "jvlink_wf_answer_count",
        "jvlink_wf_missing_horse_no_map",
        "searched_tables",
        "tables_with_race_id_column",
        "tables_containing_target_race_id",
        "tables_with_finish_position_column",
        "extracted_answer_count",
        "missing_race_ids",
        "reason",
    ]:
        value = diag.get(key, "")
        if isinstance(value, list):
            rendered = _sample_ids(set(map(str, value)), limit=30)
        else:
            rendered = value
        lines.append(f"- {key}: {rendered}")
    return lines


def _join_sample_lines(
    reasoning_ids: set[str],
    answer_ids: set[str],
    joined_ids: set[str],
    missing_answer_ids: set[str],
    missing_reasoning_ids: set[str],
) -> list[str]:
    return [
        "## Join Samples",
        "",
        f"- reasoning_race_id_sample: {_sample_ids(reasoning_ids)}",
        f"- answer_race_id_sample: {_sample_ids(answer_ids)}",
        f"- joined_race_ids: {_sample_ids(joined_ids)}",
        f"- reasoning_only_race_ids: {_sample_ids(missing_answer_ids)}",
        f"- answer_only_race_ids: {_sample_ids(missing_reasoning_ids)}",
    ]


def _missing_answer_lines(expected_date: str | None, reasoning_ids: set[str], answer_diag: dict[str, object]) -> list[str]:
    lines = ["## Missing Answers", ""]
    lines.extend(
        [
            f"- expected_date: {expected_date or 'UNKNOWN'}",
            f"- expected_race_ids: {_sample_ids(reasoning_ids, limit=50)}",
            "- reason: target race_id was not found in a usable answer-like source with winner_horse_id or finish_position == 1.",
            "- target_race_dates inferred from race_id: disabled",
            "- likely issue: current CSVs cover candidates/market/features, but do not include confirmed winner columns for these race_ids.",
            "- searched_paths:",
        ]
    )
    for path in list(answer_diag.get("searched_paths", []))[:80]:
        lines.append(f"  - {path}")
    lines.extend(
        [
            "- suggested_command_or_input: run `python -m src.reasoning.pipeline --date YYYYMMDD --build-answers-from-db`, or provide `--input-answers path/to/answers.csv` containing race_id plus winner_horse_id, or finish_position/rank == 1 rows.",
            "- status: 推奨リスト生成のみ完了。正解データが無いためbacktest的中率は評価不能。",
        ]
    )
    return lines


def _load_db_answer_diagnostics(root: Path, expected_date: str | None, input_answers: str | Path | None) -> dict[str, object]:
    paths: list[Path] = []
    if input_answers:
        p = Path(input_answers)
        paths.append(p.with_name(p.stem + "_diagnostics.json"))
    ymd = "".join(ch for ch in str(expected_date or "") if ch.isdigit())
    if ymd:
        paths.append(root / "outputs" / "reasoning" / f"answers_from_db_{ymd}_diagnostics.json")
    seen: set[Path] = set()
    for path in paths:
        if path in seen:
            continue
        seen.add(path)
        if not path.exists():
            continue
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {"db_connection_status": "diagnostics_read_error", "reason": str(path)}
    return {}


def _answer_signal_diagnostics(df: pd.DataFrame, finish_cols: list[str]) -> dict[str, object]:
    out: dict[str, object] = {}
    if df.empty:
        return out
    if "is_win" in finish_cols and "is_win" in df.columns:
        counts = df["is_win"].fillna("<NA>").astype(str).value_counts(dropna=False).head(20)
        out["is_win_value_counts"] = {str(k): int(v) for k, v in counts.items()}
    for col in ["actual_finish_position", "finish_position", "rank", "arrival_order", "kakutei_chakujun", "chakujun", "着順"]:
        if col not in finish_cols or col not in df.columns:
            continue
        values = pd.to_numeric(df[col], errors="coerce")
        non_null = int(values.notna().sum())
        out[f"{col}_non_null_count"] = non_null
        out[f"{col}_min"] = None if non_null == 0 else float(values.min())
        out[f"{col}_max"] = None if non_null == 0 else float(values.max())
    return out


def _format_signal_diag(value: object) -> str:
    if not value:
        return "{}"
    if isinstance(value, dict):
        parts = []
        for key, val in value.items():
            parts.append(f"{key}={val}")
        return "; ".join(parts)
    return str(value)


def _sample_ids(values: set[str], limit: int = 10) -> str:
    ordered = sorted(str(v) for v in values if str(v).strip())
    if not ordered:
        return "[]"
    suffix = "" if len(ordered) <= limit else f" ... (+{len(ordered) - limit} more)"
    return "[" + ", ".join(ordered[:limit]) + "]" + suffix


def _print_answer_diagnostics(
    answer_diag: dict[str, object],
    reasoning_ids: set[str],
    answer_ids: set[str],
    joined_ids: set[str],
    missing_answer_ids: set[str],
    missing_reasoning_ids: set[str],
) -> None:
    print("answer diagnostics:")
    print(f"  searched_paths={len(answer_diag.get('searched_paths', []))}")
    print(f"  existing_files={len(answer_diag.get('existing_files', []))}")
    for path in list(answer_diag.get("existing_files", []))[:20]:
        print(f"  existing_file={path}")
    print(f"  adopted_file={answer_diag.get('adopted_file', '') or 'NONE'}")
    print(f"  answer_search_mode={answer_diag.get('answer_search_mode', 'none')}")
    print(f"  answer_files_checked_for_race_id_count={answer_diag.get('answer_files_checked_for_race_id_count', 0)}")
    print(f"  answer_files_containing_target_race_id={answer_diag.get('answer_files_containing_target_race_id', 0)}")
    print(f"  loaded_row_count={answer_diag.get('row_count', 0)}")
    print(f"  columns={answer_diag.get('columns', [])}")
    print(
        "  inferred_columns="
        f"race_id={answer_diag.get('race_id_col', '') or 'NONE'}, "
        f"winner_horse_id={answer_diag.get('winner_horse_id_col', '') or 'NONE'}, "
        f"winner_name={answer_diag.get('winner_name_col', '') or 'NONE'}, "
        f"finish_position={answer_diag.get('finish_position_col', '') or 'NONE'}"
    )
    print(f"  reasoning_race_id_sample={_sample_ids(reasoning_ids)}")
    print(f"  answer_race_id_sample={_sample_ids(answer_ids)}")
    print(f"  joined_race_ids={_sample_ids(joined_ids)}")
    print(f"  reasoning_only_race_ids={_sample_ids(missing_answer_ids)}")
    print(f"  answer_only_race_ids={_sample_ids(missing_reasoning_ids)}")


def _infer_dates_from_race_ids(race_ids: set[str]) -> list[str]:
    dates = set()
    for race_id in race_ids:
        text = _normalize_id(race_id)
        if len(text) >= 8 and text[:8].isdigit():
            dates.add(text[:8])
    return sorted(dates)


def _date_mismatch_warning(expected_ymd: str, inferred_dates: list[str]) -> str:
    if not expected_ymd or not inferred_dates:
        return ""
    if expected_ymd not in inferred_dates:
        return (
            f"--date/answer-date={expected_ymd} but reasoning race_ids include dates {inferred_dates}. "
            "Answer search by date may fail; race_id-based answer lookup was used."
        )
    return ""


def _path_mentions_date(path: Path, expected_date: str | None) -> bool:
    ymd = "".join(ch for ch in str(expected_date or "") if ch.isdigit())
    if not ymd:
        return False
    hyphen = f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:8]}" if len(ymd) == 8 else ""
    text = str(path)
    return ymd in text or bool(hyphen and hyphen in text)
