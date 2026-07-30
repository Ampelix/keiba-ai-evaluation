from __future__ import annotations

import pandas as pd

from .scenario_layer import infer_race_scenarios
from .schemas import RaceDecisionType
from .config import load_reasoning_weights
from .utils import first_value, get_col, join_reasons, numeric_series

WEIGHTS = load_reasoning_weights()


def build_race_decisions(source_df: pd.DataFrame, thesis_df: pd.DataFrame) -> pd.DataFrame:
    race_col = get_col(source_df, ["race_id", "target_race_id"])
    if race_col is None:
        raise ValueError("input must contain race_id or target_race_id")
    rows: list[dict[str, object]] = []
    for race_id, race in source_df.groupby(race_col, sort=False):
        rid = str(race_id)
        theses = thesis_df[thesis_df["race_id"].astype(str).eq(rid)].copy()
        scenarios = infer_race_scenarios(race)
        rows.append(_race_decision(rid, race, theses, scenarios))
    return pd.DataFrame(rows)


def _race_decision(race_id: str, race: pd.DataFrame, theses: pd.DataFrame, scenarios: list) -> dict[str, object]:
    if theses.empty:
        return {
            "race_id": race_id,
            "race_name": first_value(race, ["race_name", "race"], ""),
            "decision_type": RaceDecisionType.PASS_OR_LOW_CONFIDENCE.value,
            "scenario_summary": "",
            "confidence": 0.0,
            "recommended_count": 0,
            "core_horses": "",
            "backup_horses": "",
            "upset_horses": "",
            "excluded_horses": "",
            "pass_reason": "No horse thesis rows generated",
        }

    ordered = theses.sort_values(["reasoning_score", "scenario_fit_score"], ascending=False)
    top = ordered.iloc[0]
    core = ordered[ordered["final_decision"].eq("core")]
    backup = ordered[ordered["final_decision"].eq("backup")]
    upset = ordered[ordered["final_decision"].eq("upset")]
    excluded = ordered[ordered["final_decision"].eq("exclude")]
    scores = ordered["reasoning_score"].astype(float)
    score_gap = float(scores.iloc[0] - scores.iloc[1]) if len(scores) > 1 else 1.0
    top3_gap = float(scores.iloc[0] - scores.iloc[2]) if len(scores) > 2 else score_gap
    base_scores = pd.to_numeric(ordered.get("base_score", pd.Series(dtype="float64")), errors="coerce")
    base_order = ordered.assign(_base_score_for_sort=base_scores).dropna(subset=["_base_score_for_sort"]).sort_values("_base_score_for_sort", ascending=False)
    base_score_gap = _base_score_gap(base_order)
    scenario_conflict = len([s for s in scenarios if s.confidence >= 0.45])
    scenario_conflict_score = _scenario_conflict_score(scenarios)
    favorite_fragile = any(s.scenario_id == "favorite_fragile" and s.confidence >= 0.45 for s in scenarios)
    favorite_fragility = max([s.confidence for s in scenarios if s.scenario_id == "favorite_fragile"], default=0.0)
    chaotic = any(s.scenario_id == "chaotic_race" and s.confidence >= 0.48 for s in scenarios)
    score_dispersion = float(scores.std(ddof=0)) if len(scores) > 1 else 0.0
    upset_candidate_count = int(len(upset))
    core_candidate_count = int(len(core))
    backup_high_fit_count = int(
        pd.to_numeric(backup.get("scenario_fit_score", pd.Series(dtype="float64")), errors="coerce").ge(0.70).sum()
    )
    top_lose_path_count = _path_count(str(top.get("lose_paths", "")))
    top_strong, strong_reject_reasons = _strong_single_gate(
        top,
        score_gap,
        top3_gap,
        base_score_gap,
        scenario_conflict_score,
        favorite_fragility,
        backup_high_fit_count,
        len(backup),
        scenarios,
    )

    if top_strong:
        dtype = RaceDecisionType.STRONG_SINGLE
        recommended_count = 2
    elif favorite_fragile and not upset.empty:
        dtype = RaceDecisionType.UPSET_TARGET
        recommended_count = min(max(4, len(core) + len(upset.head(2))), 5)
    elif chaotic or (score_gap < 0.05 and scenario_conflict >= 2):
        dtype = RaceDecisionType.CHAOTIC_WIDE
        recommended_count = min(max(5, len(core) + len(backup.head(3)) + len(upset.head(2))), max(len(theses), 1))
    elif score_gap < 0.08 or scenario_conflict >= 2:
        dtype = RaceDecisionType.BALANCED_MULTI
        recommended_count = min(max(3, len(core) + len(backup.head(2))), 5)
    else:
        dtype = RaceDecisionType.NARROW_CORE
        recommended_count = min(max(3, len(core) + 1), 3)

    post_dtype, post_reason = _post_filter_decision_type(
        dtype,
        top,
        score_gap,
        top3_gap,
        scenario_conflict_score,
        favorite_fragility,
        backup_high_fit_count,
        scenarios,
        strong_reject_reasons,
    )
    if post_dtype != dtype:
        dtype = post_dtype
        if dtype == RaceDecisionType.NARROW_CORE:
            recommended_count = 3
        elif dtype == RaceDecisionType.BALANCED_MULTI:
            recommended_count = 4
        elif dtype == RaceDecisionType.CHAOTIC_WIDE:
            recommended_count = 5

    if len(core) == 0 and len(backup) == 0 and len(upset) == 0:
        dtype = RaceDecisionType.PASS_OR_LOW_CONFIDENCE
        recommended_count = 0

    selected = _select_role_groups(ordered, scenarios, dtype, recommended_count)
    core_sel = selected["core"]
    backup_sel = selected["backup"]
    upset_sel = selected["upset"]
    ordered_sel = selected.get("ordered", pd.concat([core_sel, backup_sel, upset_sel], ignore_index=True))
    dynamic_count_policy = selected.get("dynamic_count_policy", "UNKNOWN")
    dynamic_count_reason = selected.get("dynamic_count_reason", "")
    recommended_count = len(core_sel) + len(backup_sel) + len(upset_sel)
    if dtype != RaceDecisionType.STRONG_SINGLE and 0 < recommended_count < 4:
        selected = _select_role_groups(ordered, scenarios, dtype, 4)
        core_sel = selected["core"]
        backup_sel = selected["backup"]
        upset_sel = selected["upset"]
        ordered_sel = selected.get("ordered", pd.concat([core_sel, backup_sel, upset_sel], ignore_index=True))
        dynamic_count_policy = selected.get("dynamic_count_policy", "UNKNOWN")
        dynamic_count_reason = selected.get("dynamic_count_reason", "")
        recommended_count = len(core_sel) + len(backup_sel) + len(upset_sel)
    core_names = _names(core_sel, len(core_sel))
    backup_names = _names(backup_sel, len(backup_sel))
    upset_names = _names(upset_sel, len(upset_sel))
    confidence = _confidence(dtype, top, score_gap, scenarios)
    scenario_summary = join_reasons([f"{s.scenario_id}:{s.confidence:.2f}" for s in scenarios[:4]])
    reason_for_decision_type = _race_decision_reason(
        dtype,
        score_gap,
        scenario_conflict_score,
        favorite_fragility,
        upset_candidate_count,
        core_candidate_count,
        score_dispersion,
    )

    return {
        "race_id": race_id,
        "race_name": first_value(race, ["race_name", "race"], ""),
        "decision_type": dtype.value,
        "scenario_summary": scenario_summary,
        "confidence": confidence,
        "recommended_count": recommended_count,
        "core_horses": join_reasons(core_names),
        "backup_horses": join_reasons(backup_names),
        "upset_horses": join_reasons(upset_names),
        "core_horse_ids": join_reasons(_ids(core_sel)),
        "backup_horse_ids": join_reasons(_ids(backup_sel)),
        "upset_horse_ids": join_reasons(_ids(upset_sel)),
        "selected_horse_ids_ordered": join_reasons(_ids(ordered_sel)),
        "selected_order_score_details": _order_score_details(ordered_sel),
        "excluded_horses": join_reasons(_names(excluded, len(excluded))),
        "pass_reason": "" if dtype != RaceDecisionType.PASS_OR_LOW_CONFIDENCE else "No robust core/backup/upset candidate from available evidence",
        "top_score_gap": score_gap,
        "top3_score_gap": top3_gap,
        "base_score_gap": base_score_gap,
        "score_dispersion": score_dispersion,
        "scenario_conflict_score": scenario_conflict_score,
        "favorite_fragility_score": favorite_fragility,
        "upset_candidate_count": upset_candidate_count,
        "core_candidate_count": core_candidate_count,
        "backup_high_fit_count": backup_high_fit_count,
        "top_lose_path_count": top_lose_path_count,
        "dynamic_count_policy": dynamic_count_policy,
        "dynamic_count_reason": dynamic_count_reason,
        "strong_single_gate_reasons": join_reasons(strong_reject_reasons) if strong_reject_reasons else "passed",
        "post_filter_reason": post_reason,
        "reason_for_decision_type": reason_for_decision_type,
        "decision_metrics": (
            f"top_score_gap={score_gap:.3f}; top3_score_gap={top3_gap:.3f}; base_score_gap={base_score_gap:.3f}; score_dispersion={score_dispersion:.3f}; "
            f"scenario_conflict_score={scenario_conflict_score:.3f}; favorite_fragility_score={favorite_fragility:.3f}; "
            f"upset_candidate_count={upset_candidate_count}; core_candidate_count={core_candidate_count}; backup_high_fit_count={backup_high_fit_count}; "
            f"dynamic_count_policy={dynamic_count_policy}; dynamic_count_reason={dynamic_count_reason}; "
            f"strong_single_gate={join_reasons(strong_reject_reasons) if strong_reject_reasons else 'passed'}; post_filter={post_reason}"
        ),
        "decision_reason": reason_for_decision_type,
        "race_diagnosis": _race_diagnosis(dtype, scenarios, favorite_fragility, upset_candidate_count, score_gap),
        "scenario_conflict": _scenario_conflict_text(scenarios),
        "scenario_details": _scenario_details(scenarios),
        "final_betting_logic": _final_betting_logic(dtype, recommended_count, len(core_sel), len(backup_sel), len(upset_sel), score_gap, scenario_conflict_score),
        "why_not_top_score_only": _why_not_top_only(race, ordered, scenarios),
    }


def _select_role_groups(ordered: pd.DataFrame, scenarios: list, dtype: RaceDecisionType, recommended_count: int) -> dict[str, pd.DataFrame]:
    work = ordered.copy().reset_index(drop=True)
    work["_reasoning_rank"] = work.index + 1
    work["_win_path_count"] = work.get("win_paths", pd.Series("", index=work.index)).fillna("").astype(str).map(_path_count)
    work["_evidence_strength"] = work.apply(_evidence_strength, axis=1)
    work["_primary_match"] = work.apply(lambda r: _scenario_match(r, scenarios, primary_only=True), axis=1)
    work["_active_match"] = work.apply(lambda r: _scenario_match(r, scenarios, primary_only=False), axis=1)
    work["_promote_core"] = work.apply(lambda r: _promote_core(r, dtype), axis=1)

    core_target = _core_target(dtype, len(work))
    total_cap = _total_cap(dtype, recommended_count, len(work))
    selected_ids: set[str] = set()

    core_pool = work[
        work["_promote_core"]
        | (
            work["final_decision"].eq("core")
            & pd.to_numeric(work["scenario_fit_score"], errors="coerce").ge(0.32)
            & pd.to_numeric(work["fragility_score"], errors="coerce").le(float(WEIGHTS["core_fragility_max"]))
        )
    ].copy()
    core_pool = core_pool.sort_values(["_primary_match", "scenario_fit_score", "reasoning_score"], ascending=False)
    core = _take(core_pool, core_target, selected_ids)

    if dtype == RaceDecisionType.CHAOTIC_WIDE:
        reps = _scenario_representatives(work, scenarios, selected_ids, core_target - len(core))
        if not reps.empty:
            core = pd.concat([core, reps], ignore_index=True)
            selected_ids.update(reps["horse_id"].astype(str))
    if dtype == RaceDecisionType.UPSET_TARGET and len(core) < core_target:
        upset_core = work[
            ~work["horse_id"].astype(str).isin(selected_ids)
            & work["final_decision"].isin(["upset", "backup"])
            & pd.to_numeric(work["_evidence_strength"], errors="coerce").ge(float(WEIGHTS["upset_core_evidence_min"]))
            & pd.to_numeric(work["fragility_score"], errors="coerce").le(0.50)
        ].sort_values(["_evidence_strength", "reasoning_score"], ascending=False)
        extra = _take(upset_core, core_target - len(core), selected_ids)
        if not extra.empty:
            core = pd.concat([core, extra], ignore_index=True)

    backup_limit = max(total_cap - len(core), 0)
    backup_pool = work[
        ~work["horse_id"].astype(str).isin(selected_ids)
        & work["final_decision"].isin(["backup", "core"])
        & pd.to_numeric(work["scenario_fit_score"], errors="coerce").ge(float(WEIGHTS["backup_promotion_threshold"]) - 0.08)
        & pd.to_numeric(work["fragility_score"], errors="coerce").le(float(WEIGHTS["backup_fragility_max"]))
        & pd.to_numeric(work["_win_path_count"], errors="coerce").ge(1)
    ].sort_values(["scenario_fit_score", "reasoning_score"], ascending=False)
    backup = _take(backup_pool, backup_limit, selected_ids)

    upset_limit = max(total_cap - len(core) - len(backup), 0)
    upset_pool = work[
        ~work["horse_id"].astype(str).isin(selected_ids)
        & work["final_decision"].eq("upset")
        & pd.to_numeric(work["_evidence_strength"], errors="coerce").ge(2)
        & pd.to_numeric(work["scenario_fit_score"], errors="coerce").ge(0.30)
    ].sort_values(["_evidence_strength", "overlay_score", "reasoning_score"], ascending=False)
    upset = _take(upset_pool, upset_limit, selected_ids)

    if dtype != RaceDecisionType.STRONG_SINGLE and len(core) + len(backup) + len(upset) < min(4, total_cap):
        fill_limit = min(4, total_cap) - len(core) - len(backup) - len(upset)
        fill_pool = work[
            ~work["horse_id"].astype(str).isin(selected_ids)
            & pd.to_numeric(work["_win_path_count"], errors="coerce").ge(1)
            & pd.to_numeric(work["fragility_score"], errors="coerce").le(0.55)
        ].sort_values(["scenario_fit_score", "reasoning_score"], ascending=False)
        fill = _take(fill_pool, fill_limit, selected_ids)
        if not fill.empty:
            backup = pd.concat([backup, fill], ignore_index=True)

    before_compression_count = len(core) + len(backup) + len(upset)
    core, backup, upset, dynamic_count_policy, dynamic_count_reason = _compress_weak_tail(core, backup, upset, dtype)
    if dynamic_count_policy == "UNKNOWN":
        final_count = len(core) + len(backup) + len(upset)
        if final_count >= 6:
            dynamic_count_policy = "HIGH_CHAOS_6"
            dynamic_count_reason = "kept six because selected scenario representatives/backup coverage exceeded five"
        elif final_count == 5:
            dynamic_count_policy = "NEED_BACKUP_5"
            dynamic_count_reason = "kept five because tail candidate passed fit/evidence/reasoning guard"
        elif final_count == 4 and before_compression_count == 4:
            dynamic_count_policy = "SAFE_TRIM_4"
            dynamic_count_reason = "selected four without weak fill/tail requirement"
        elif final_count == 4:
            dynamic_count_policy = "SAFE_TRIM_4"
            dynamic_count_reason = "trimmed from five after weak tail check"
        elif final_count == 0:
            dynamic_count_policy = "LOW_CONFIDENCE_PASS"
            dynamic_count_reason = "no selected candidates"
        else:
            dynamic_count_policy = "SAFE_TRIM_4" if final_count == 4 else f"COUNT_{final_count}"
            dynamic_count_reason = "dynamic count from selected candidate set"

    ordered_selected = _ordered_selected_candidates(core, backup, upset)

    return {
        "core": core,
        "backup": backup,
        "upset": upset,
        "ordered": ordered_selected,
        "dynamic_count_policy": dynamic_count_policy,
        "dynamic_count_reason": dynamic_count_reason,
    }


def _base_score_gap(base_order: pd.DataFrame) -> float:
    if len(base_order) < 2:
        return 1.0
    top = float(base_order["_base_score_for_sort"].iloc[0])
    second = float(base_order["_base_score_for_sort"].iloc[1])
    if abs(top) <= 1.0:
        return top - second
    return (top - second) / max(abs(top), 1.0)


def _strong_single_gate(
    top: pd.Series,
    score_gap: float,
    top3_gap: float,
    base_score_gap: float,
    scenario_conflict_score: float,
    favorite_fragility: float,
    backup_high_fit_count: int,
    backup_count: int,
    scenarios: list,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if str(top.get("final_decision", "")) != "core":
        reasons.append(f"top_final_decision_not_core={top.get('final_decision', '')}")
    if base_score_gap < 0.12:
        reasons.append(f"base_score_gap_too_small={base_score_gap:.3f}<0.120")
    if score_gap < 0.18:
        reasons.append(f"top_score_gap_too_small={score_gap:.3f}<0.180")
    if top3_gap < 0.24:
        reasons.append(f"top3_score_gap_too_small={top3_gap:.3f}<0.240")
    if float(top.get("scenario_fit_score", 0.0) or 0.0) < 0.58:
        reasons.append(f"top_scenario_fit_low={float(top.get('scenario_fit_score', 0.0) or 0.0):.3f}<0.580")
    if float(top.get("fragility_score", 0.0) or 0.0) >= 0.14:
        reasons.append(f"top_fragility_high={float(top.get('fragility_score', 0.0) or 0.0):.3f}>=0.140")
    lose_paths = str(top.get("lose_paths", "") or "")
    lose_count = _path_count(lose_paths)
    if lose_count > 0 and "no major lose path detected" not in lose_paths:
        reasons.append(f"top_lose_paths_present={lose_count}")
    if favorite_fragility >= 0.35:
        reasons.append(f"favorite_fragility_high={favorite_fragility:.3f}>=0.350")
    if scenario_conflict_score >= 0.35:
        reasons.append(f"scenario_conflict_high={scenario_conflict_score:.3f}>=0.350")
    if _pace_conflict_high(scenarios):
        reasons.append("pace_conflict_high=slow_front_bias_and_high_pace_closer")
    if backup_high_fit_count > 0:
        reasons.append(f"backup_high_fit_count={backup_high_fit_count}>0")
    if backup_count > 1:
        reasons.append(f"backup_candidate_count={backup_count}>1")
    return not reasons, reasons


def _post_filter_decision_type(
    dtype: RaceDecisionType,
    top: pd.Series,
    score_gap: float,
    top3_gap: float,
    scenario_conflict_score: float,
    favorite_fragility: float,
    backup_high_fit_count: int,
    scenarios: list,
    gate_reasons: list[str],
) -> tuple[RaceDecisionType, str]:
    if dtype != RaceDecisionType.STRONG_SINGLE:
        return dtype, "not_strong_single"
    reasons = list(gate_reasons)
    if float(top.get("fragility_score", 0.0) or 0.0) >= 0.14:
        reasons.append("post_top_fragility_ge_0.14")
    if scenario_conflict_score >= 0.35:
        reasons.append("post_scenario_conflict_ge_0.35")
    if _pace_conflict_high(scenarios):
        reasons.append("post_pace_conflict")
    if top3_gap < 0.24:
        reasons.append("post_top1_top3_gap_small")
    if backup_high_fit_count > 0:
        reasons.append("post_backup_fit_ge_0.70")
    if not reasons:
        return dtype, "strong_single_confirmed"
    if scenario_conflict_score >= 0.60 or _pace_conflict_high(scenarios):
        return RaceDecisionType.CHAOTIC_WIDE, "strong_single_demoted_to_chaotic_wide: " + join_reasons(reasons)
    if favorite_fragility >= 0.45 or top3_gap < 0.18 or backup_high_fit_count > 0:
        return RaceDecisionType.BALANCED_MULTI, "strong_single_demoted_to_balanced_multi: " + join_reasons(reasons)
    return RaceDecisionType.NARROW_CORE, "strong_single_demoted_to_narrow_core: " + join_reasons(reasons)


def _pace_conflict_high(scenarios: list) -> bool:
    slow = max([float(s.confidence) for s in scenarios if s.scenario_id == "slow_front_bias"], default=0.0)
    fast = max([float(s.confidence) for s in scenarios if s.scenario_id == "high_pace_closer"], default=0.0)
    return slow >= 0.45 and fast >= 0.45


def _promote_core(row: pd.Series, dtype: RaceDecisionType) -> bool:
    fit = float(row.get("scenario_fit_score", 0.0) or 0.0)
    frag = float(row.get("fragility_score", 0.0) or 0.0)
    rank = int(row.get("_reasoning_rank", 99) or 99)
    evidence = float(row.get("_evidence_strength", 0.0) or 0.0)
    if row.get("final_decision") == "backup" and fit >= float(WEIGHTS["core_promotion_threshold"]) and frag <= 0.38:
        return True
    if row.get("final_decision") == "upset" and evidence >= float(WEIGHTS["upset_core_evidence_min"]) and fit >= 0.34 and frag <= 0.46:
        return True
    if rank <= 2 and fit >= 0.32 and frag <= 0.50 and int(row.get("_win_path_count", 0) or 0) >= 1:
        return True
    if dtype == RaceDecisionType.UPSET_TARGET and row.get("final_decision") == "upset" and evidence >= 3 and frag <= 0.55:
        return True
    return False


def _scenario_representatives(work: pd.DataFrame, scenarios: list, selected_ids: set[str], slots: int) -> pd.DataFrame:
    if slots <= 0:
        return pd.DataFrame(columns=work.columns)
    reps = []
    for scenario in [s.scenario_id for s in scenarios[:3] if s.confidence >= 0.35]:
        pool = work[
            ~work["horse_id"].astype(str).isin(selected_ids)
            & work["favorable_scenarios"].fillna("").astype(str).str.contains(scenario, regex=False)
            & pd.to_numeric(work["fragility_score"], errors="coerce").le(0.55)
            & pd.to_numeric(work["_win_path_count"], errors="coerce").ge(1)
        ].sort_values(["scenario_fit_score", "reasoning_score"], ascending=False)
        if pool.empty:
            continue
        row = pool.head(1)
        reps.append(row)
        selected_ids.add(str(row["horse_id"].iloc[0]))
        if len(reps) >= slots:
            break
    return pd.concat(reps, ignore_index=True) if reps else pd.DataFrame(columns=work.columns)


def _take(pool: pd.DataFrame, n: int, selected_ids: set[str]) -> pd.DataFrame:
    if n <= 0 or pool.empty:
        return pd.DataFrame(columns=pool.columns)
    rows = []
    for _, row in pool.iterrows():
        hid = str(row.get("horse_id"))
        if hid in selected_ids:
            continue
        rows.append(row)
        selected_ids.add(hid)
        if len(rows) >= n:
            break
    return pd.DataFrame(rows, columns=pool.columns) if rows else pd.DataFrame(columns=pool.columns)


def _compress_weak_tail(
    core: pd.DataFrame,
    backup: pd.DataFrame,
    upset: pd.DataFrame,
    dtype: RaceDecisionType,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str, str]:
    if dtype == RaceDecisionType.STRONG_SINGLE:
        return core, backup, upset, "UNKNOWN", ""
    total = len(core) + len(backup) + len(upset)
    if total != 5:
        return core, backup, upset, "UNKNOWN", ""
    if not upset.empty:
        tail_group = "upset"
        tail = upset.tail(1).iloc[0]
    elif not backup.empty:
        tail_group = "backup"
        tail = backup.tail(1).iloc[0]
    else:
        return core, backup, upset, "UNKNOWN", ""
    if dtype == RaceDecisionType.CHAOTIC_WIDE and not _keep_chaotic_fifth_candidate(tail):
        if tail_group == "upset":
            upset = upset.iloc[:-1].copy()
        else:
            backup = backup.iloc[:-1].copy()
        return core, backup, upset, "SAFE_TRIM_4", _trim_tail_reason(tail) + "; chaotic_wide default cap4"
    if not _is_weak_tail_candidate(tail):
        return core, backup, upset, "NEED_BACKUP_5", _keep_tail_reason(tail)
    if tail_group == "upset":
        upset = upset.iloc[:-1].copy()
    else:
        backup = backup.iloc[:-1].copy()
    return core, backup, upset, "SAFE_TRIM_4", _trim_tail_reason(tail)


def _is_weak_tail_candidate(row: pd.Series) -> bool:
    fit = float(row.get("scenario_fit_score", 0.0) or 0.0)
    reasoning = float(row.get("reasoning_score", 0.0) or 0.0)
    evidence = int(row.get("_evidence_strength", 0) or 0)
    return fit < 0.35 or evidence <= 1 or reasoning < 0.12 or (reasoning < 0.20 and fit < 0.38)


def _keep_chaotic_fifth_candidate(row: pd.Series) -> bool:
    fit = float(row.get("scenario_fit_score", 0.0) or 0.0)
    fragility = float(row.get("fragility_score", 0.0) or 0.0)
    reasoning_rank = float(row.get("_reasoning_rank", 999.0) or 999.0)
    base_rank = float(row.get("base_rank", 999.0) or 999.0)
    lose_paths = str(row.get("lose_paths", "") or "")
    no_major_lose = "no major lose path detected" in lose_paths or not lose_paths.strip()
    strong_fit = fit >= 0.70 and fragility <= 0.10
    ranking_safety = reasoning_rank <= 5 or base_rank <= 5
    return strong_fit or no_major_lose or ranking_safety


def _ordered_selected_candidates(core: pd.DataFrame, backup: pd.DataFrame, upset: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for role, frame in [("core", core), ("backup", backup), ("upset", upset)]:
        if frame.empty:
            continue
        work = frame.copy()
        work["_selected_role"] = role
        frames.append(work)
    if not frames:
        return pd.DataFrame()
    selected = pd.concat(frames, ignore_index=True)
    selected["_selected_order_score"] = selected.apply(_selected_order_score, axis=1)
    selected["_selected_order_promote"] = selected.apply(_selected_order_promote, axis=1)
    return selected.sort_values(
        ["_selected_order_promote", "_selected_order_score", "reasoning_score", "scenario_fit_score"],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)


def _selected_order_score(row: pd.Series) -> float:
    reasoning = float(row.get("reasoning_score", 0.0) or 0.0)
    fit = float(row.get("scenario_fit_score", 0.0) or 0.0)
    fragility = float(row.get("fragility_score", 0.0) or 0.0)
    role = str(row.get("_selected_role", row.get("final_decision", "")))
    evidence = int(row.get("_evidence_strength", 0) or 0)
    win_paths = int(row.get("_win_path_count", 0) or 0)
    base_rank = pd.to_numeric(pd.Series([row.get("base_rank")]), errors="coerce").iloc[0]
    lose_paths = str(row.get("lose_paths", "") or "")
    score = reasoning + 0.22 * fit - 0.20 * fragility
    if role == "core":
        score += 0.10
    if evidence >= 4:
        score += 0.08
    elif evidence >= 2:
        score += 0.04
    if win_paths >= 3:
        score += 0.06
    elif win_paths >= 2:
        score += 0.03
    if "no major lose path detected" in lose_paths or not lose_paths.strip():
        score += 0.05
    if pd.notna(base_rank) and base_rank <= 5:
        score += 0.05
    return float(score)


def _selected_order_promote(row: pd.Series) -> bool:
    reasoning_rank = int(row.get("_reasoning_rank", 99) or 99)
    final = str(row.get("final_decision", ""))
    fit = float(row.get("scenario_fit_score", 0.0) or 0.0)
    fragility = float(row.get("fragility_score", 0.0) or 0.0)
    base_rank = pd.to_numeric(pd.Series([row.get("base_rank")]), errors="coerce").iloc[0]
    lose_paths = str(row.get("lose_paths", "") or "")
    no_major_lose = "no major lose path detected" in lose_paths or not lose_paths.strip()
    return (
        reasoning_rank <= 3
        or (final == "core" and fit >= 0.70 and fragility <= 0.08)
        or (no_major_lose and pd.notna(base_rank) and base_rank <= 5)
    )


def _trim_tail_reason(row: pd.Series) -> str:
    return (
        f"trimmed weak 5th candidate {row.get('horse_name', row.get('horse_id'))}: "
        f"scenario_fit={float(row.get('scenario_fit_score', 0.0) or 0.0):.3f}, "
        f"reasoning={float(row.get('reasoning_score', 0.0) or 0.0):.3f}, "
        f"evidence_strength={int(row.get('_evidence_strength', 0) or 0)}"
    )


def _keep_tail_reason(row: pd.Series) -> str:
    return (
        f"kept 5th backup/upset candidate {row.get('horse_name', row.get('horse_id'))}: "
        f"scenario_fit={float(row.get('scenario_fit_score', 0.0) or 0.0):.3f}, "
        f"fragility={float(row.get('fragility_score', 0.0) or 0.0):.3f}, "
        f"reasoning={float(row.get('reasoning_score', 0.0) or 0.0):.3f}, "
        f"evidence_strength={int(row.get('_evidence_strength', 0) or 0)}"
    )


def _order_score_details(df: pd.DataFrame) -> str:
    if df.empty:
        return ""
    parts = []
    for i, (_, row) in enumerate(df.iterrows(), 1):
        parts.append(
            f"{i}:{row.get('horse_name', row.get('horse_id'))}"
            f"(role={row.get('_selected_role', row.get('final_decision', ''))}, "
            f"selected_order_score={float(row.get('_selected_order_score', 0.0) or 0.0):.3f}, "
            f"reasoning_rank={int(row.get('_reasoning_rank', 99) or 99)}, "
            f"reasoning={float(row.get('reasoning_score', 0.0) or 0.0):.3f}, "
            f"fit={float(row.get('scenario_fit_score', 0.0) or 0.0):.3f}, "
            f"fragility={float(row.get('fragility_score', 0.0) or 0.0):.3f})"
        )
    return " | ".join(parts)


def _core_target(dtype: RaceDecisionType, field_size: int) -> int:
    targets = {
        RaceDecisionType.STRONG_SINGLE: 1,
        RaceDecisionType.NARROW_CORE: 2,
        RaceDecisionType.BALANCED_MULTI: 3,
        RaceDecisionType.CHAOTIC_WIDE: 4,
        RaceDecisionType.UPSET_TARGET: 3,
        RaceDecisionType.PASS_OR_LOW_CONFIDENCE: 0,
    }
    return min(targets.get(dtype, 2), field_size)


def _total_cap(dtype: RaceDecisionType, recommended_count: int, field_size: int) -> int:
    caps = {
        RaceDecisionType.STRONG_SINGLE: 2,
        RaceDecisionType.NARROW_CORE: 3,
        RaceDecisionType.BALANCED_MULTI: 5,
        RaceDecisionType.CHAOTIC_WIDE: int(WEIGHTS["chaotic_total_cap"]),
        RaceDecisionType.UPSET_TARGET: int(WEIGHTS["upset_target_total_cap"]),
        RaceDecisionType.PASS_OR_LOW_CONFIDENCE: 0,
    }
    return min(caps.get(dtype, recommended_count), field_size)


def _path_count(value: str) -> int:
    text = str(value or "").strip()
    if not text:
        return 0
    return len([p for p in text.split(" | ") if p.strip() and p.strip() != "no major lose path detected"])


def _evidence_strength(row: pd.Series) -> int:
    text = " | ".join(str(row.get(c, "")) for c in ["win_paths", "evidence_for"])
    markers = [
        "condition",
        "late",
        "closing",
        "clock",
        "core_signal",
        "positive_signal",
        "pace",
        "rating",
        "front",
        "rescue",
    ]
    return sum(1 for marker in markers if marker in text.lower())


def _scenario_match(row: pd.Series, scenarios: list, primary_only: bool) -> bool:
    active = [s.scenario_id for s in (scenarios[:1] if primary_only else scenarios[:3]) if s.confidence >= 0.35]
    fav = str(row.get("favorable_scenarios", ""))
    return any(sid in fav for sid in active)


def _names(df: pd.DataFrame, n: int) -> list[str]:
    if n <= 0 or df.empty:
        return []
    out = []
    for _, row in df.head(n).iterrows():
        label = str(row.get("horse_name") or row.get("horse_id"))
        out.append(f"{label}({row.get('horse_id')})")
    return out


def _ids(df: pd.DataFrame) -> list[str]:
    if df.empty:
        return []
    return [str(v) for v in df["horse_id"].astype(str).tolist()]


def _confidence(dtype: RaceDecisionType, top: pd.Series, gap: float, scenarios: list) -> float:
    scenario_conf = max([float(s.confidence) for s in scenarios], default=0.0)
    base = 0.35 + 0.20 * float(top["scenario_fit_score"]) + 0.20 * float(top["reasoning_score"]) + 0.15 * min(gap * 5.0, 1.0) + 0.10 * scenario_conf
    if dtype in {RaceDecisionType.CHAOTIC_WIDE, RaceDecisionType.PASS_OR_LOW_CONFIDENCE}:
        base -= 0.10
    return round(max(0.0, min(0.95, base)), 3)


def _why_not_top_only(race: pd.DataFrame, ordered: pd.DataFrame, scenarios: list) -> str:
    rank = numeric_series(
        race,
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
        99.0,
    )
    top_ids = set(race.loc[rank.le(3), get_col(race, ["horse_id"])].astype(str)) if get_col(race, ["horse_id"]) else set()
    selected_ids = set(ordered[ordered["final_decision"].isin(["core", "backup", "upset"])]["horse_id"].astype(str))
    added = selected_ids - top_ids
    dropped = top_ids - selected_ids
    scenario_text = join_reasons([s.scenario_id for s in scenarios[:2]])
    if added or dropped:
        added_text = _horse_reason_lines(ordered, added, "added")
        dropped_text = _horse_reason_lines(ordered, dropped, "de_emphasized")
        return (
            f"Reasoning layer adjusted top-score order for scenarios: {scenario_text}.\n"
            f"Top-score only では拾えない馬:\n{added_text or '-'}\n"
            f"Top-score では上位だが弱めた馬:\n{dropped_text or '-'}"
        )
    return f"Top-score order mostly retained, but candidates are labeled by role under scenarios: {scenario_text}"


def _horse_reason_lines(theses: pd.DataFrame, ids: set[str], mode: str) -> str:
    if not ids:
        return ""
    rows = []
    for hid in sorted(ids):
        row = theses[theses["horse_id"].astype(str).eq(hid)]
        if row.empty:
            rows.append(f"{hid}, no thesis row")
            continue
        rec = row.iloc[0]
        name = rec.get("horse_name") or hid
        if mode == "added":
            reason = rec.get("scenario_role_reason") or rec.get("decision_reason") or ""
        else:
            reason = rec.get("lose_paths") or rec.get("decision_reason") or ""
        rows.append(f"- {name}: {reason}")
    return "\n".join(rows)


def _race_decision_reason(
    dtype: RaceDecisionType,
    gap: float,
    scenario_conflict_score: float,
    favorite_fragility: float,
    upset_count: int,
    core_count: int,
    dispersion: float,
) -> str:
    return (
        f"{dtype.value}: top_score_gap={gap:.3f}, score_dispersion={dispersion:.3f}, "
        f"scenario_conflict_score={scenario_conflict_score:.3f}, favorite_fragility_score={favorite_fragility:.3f}, "
        f"upset_candidate_count={upset_count}, core_candidate_count={core_count}"
    )


def _scenario_conflict_score(scenarios: list) -> float:
    slow = max([float(s.confidence) for s in scenarios if s.scenario_id == "slow_front_bias"], default=0.0)
    fast = max([float(s.confidence) for s in scenarios if s.scenario_id == "high_pace_closer"], default=0.0)
    stable = max([float(s.confidence) for s in scenarios if s.scenario_id == "favorite_stable"], default=0.0)
    fragile = max([float(s.confidence) for s in scenarios if s.scenario_id == "favorite_fragile"], default=0.0)
    return round(max(min(slow, fast), min(stable, fragile)), 3)


def _race_diagnosis(dtype: RaceDecisionType, scenarios: list, favorite_fragility: float, upset_count: int, gap: float) -> str:
    top_ids = [s.scenario_id for s in scenarios[:2]]
    if dtype == RaceDecisionType.STRONG_SINGLE:
        return f"堅め。上位馬の主シナリオ適性が強く、top_score_gap={gap:.3f} がある。"
    if dtype == RaceDecisionType.UPSET_TARGET:
        return f"人気馬危険。favorite_fragility_score={favorite_fragility:.3f} で、妙味候補が {upset_count} 頭いる。"
    if dtype == RaceDecisionType.CHAOTIC_WIDE:
        return f"荒れ/展開依存。主要シナリオが割れているため広げる。main={top_ids}"
    if dtype == RaceDecisionType.BALANCED_MULTI:
        return f"展開依存。スコア差が小さく、複数シナリオを押さえる。main={top_ids}"
    if dtype == RaceDecisionType.PASS_OR_LOW_CONFIDENCE:
        return "低信頼。明確なcore/backup/upset候補が不足している。"
    return f"やや絞り。主軸はあるが副シナリオの逆転候補を残す。main={top_ids}"


def _scenario_conflict_text(scenarios: list) -> str:
    if not scenarios:
        return ""
    primary = scenarios[0]
    secondary = scenarios[1:3]
    slow = max([float(s.confidence) for s in scenarios if s.scenario_id == "slow_front_bias"], default=0.0)
    fast = max([float(s.confidence) for s in scenarios if s.scenario_id == "high_pace_closer"], default=0.0)
    stable = max([float(s.confidence) for s in scenarios if s.scenario_id == "favorite_stable"], default=0.0)
    fragile = max([float(s.confidence) for s in scenarios if s.scenario_id == "favorite_fragile"], default=0.0)
    notes = [f"primary={primary.scenario_id}:{primary.confidence:.2f}", "secondary=" + ",".join(f"{s.scenario_id}:{s.confidence:.2f}" for s in secondary)]
    if slow >= 0.45 and fast >= 0.45:
        notes.append(f"pace conflict: slow_front_bias={slow:.2f} vs high_pace_closer={fast:.2f}; primary is whichever ranks first by confidence")
    if stable >= 0.45 and fragile >= 0.45:
        notes.append(_favorite_conflict_label(stable, fragile, scenarios))
    return " | ".join(notes)


def _favorite_conflict_label(stable: float, fragile: float, scenarios: list) -> str:
    fragile_scenario = next((s for s in scenarios if s.scenario_id == "favorite_fragile"), None)
    evidence = " ".join(fragile_scenario.evidence if fragile_scenario else [])
    if "ability_stable_but_scenario_fragile" in evidence:
        label = "ability_stable_but_scenario_fragile"
    elif "market_stable_but_pace_fragile" in evidence:
        label = "market_stable_but_pace_fragile"
    else:
        label = "score_stable_but_overlay_weak"
    return f"favorite conflict: {label} (stable={stable:.2f}, fragile={fragile:.2f})"


def _scenario_details(scenarios: list) -> str:
    parts = []
    for s in scenarios[:4]:
        evidence = "; ".join(s.evidence)
        parts.append(f"{s.scenario_id}: confidence={s.confidence:.2f}, {s.description} evidence=[{evidence}]")
    return join_reasons(parts)


def _final_betting_logic(
    dtype: RaceDecisionType,
    recommended_count: int,
    core_count: int,
    backup_count: int,
    upset_count: int,
    gap: float,
    conflict: float,
) -> str:
    return (
        f"recommended_count={recommended_count} because decision_type={dtype.value}, "
        f"core={core_count}, backup={backup_count}, upset={upset_count}, "
        f"top_score_gap={gap:.3f}, scenario_conflict_score={conflict:.3f}"
    )
