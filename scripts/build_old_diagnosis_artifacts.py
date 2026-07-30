#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.render_weekend_race_dashboard import (  # noqa: E402
    DEFAULT_CANDIDATE_CSV,
    _distribution_text,
    _evaluate_weekend_race_from_existing_scores,
    build_weekend_plans,
    build_weekend_model_data,
    infer_race_class,
    infer_weekend_race_date,
    race_label,
)
from src.race_simulator.bets import build_bet_plan  # noqa: E402


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Build old diagnosis decision/bet-plan artifacts for weekend dashboards."
    )
    ap.add_argument("--start-date", required=True, help="Target start date in YYYY-MM-DD.")
    ap.add_argument("--end-date", required=True, help="Target end date in YYYY-MM-DD.")
    ap.add_argument(
        "--rank-csv",
        default=None,
        help="Weekend multidim rank CSV. Defaults to outputs/weekend/weekend_multidim_rank_v2_START_END.csv.",
    )
    ap.add_argument("--candidate-csv", default=DEFAULT_CANDIDATE_CSV)
    ap.add_argument("--classic-plans-json", default=None, help="Classic plans payload artifact JSON.")
    ap.add_argument("--classic-model-data-json", default=None, help="Classic modelData artifact JSON.")
    ap.add_argument("--classic-html", default=None, help="Debug fallback only: classic weekend dashboard static HTML.")
    ap.add_argument("--allow-html-fallback", action="store_true", help="Debug only: allow reading classic HTML if payload artifacts are missing.")
    ap.add_argument("--weekend-dir", default="outputs/weekend")
    ap.add_argument("--backtest-dir", default="outputs/backtest")
    return ap.parse_args()


def _stem(start_date: str, end_date: str) -> str:
    return f"{start_date}_{end_date}"


def _clean(value: object, default: str = "") -> str:
    if value is None:
        return default
    try:
        if pd.isna(value):
            return default
    except TypeError:
        pass
    text = str(value)
    return text if text else default


def _read_rank_csv(path: Path, start_date: str, end_date: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"rank CSV not found: {path}")
    df = pd.read_csv(path, encoding="utf-8-sig")
    if "race_id" not in df.columns and "target_race_id" in df.columns:
        df["race_id"] = df["target_race_id"].astype(str)
    if "target_race_id" not in df.columns and "race_id" in df.columns:
        df["target_race_id"] = df["race_id"].astype(str)
    if "race_name" not in df.columns and "race" in df.columns:
        df["race_name"] = df["race"]
    if "race_date" not in df.columns:
        df["race_date"] = pd.NaT
    df["race_date"] = pd.to_datetime(df["race_date"], errors="coerce")
    missing_date = df["race_date"].isna()
    if missing_date.any() and "target_race_id" in df.columns:
        df.loc[missing_date, "race_date"] = df.loc[missing_date, "target_race_id"].map(infer_weekend_race_date)
    # Future/weekend CSVs can contain JV/netkeiba-style race ids whose digits are
    # not calendar dates. If the caller explicitly supplied a date and no row
    # could infer a date from race_id, keep the requested run date instead of
    # dropping the whole rank matrix. This artifact builder is date-scoped by
    # filename as well as by rows.
    missing_date = df["race_date"].isna()
    if missing_date.any():
        explicit_start = pd.to_datetime(start_date, errors="coerce")
        if pd.notna(explicit_start):
            df.loc[missing_date, "race_date"] = explicit_start
    if "race_class" not in df.columns:
        df["race_class"] = ""
    df["race_class"] = df["race_class"].where(df["race_class"].astype(str).str.strip() != "", df.get("race_name", "").map(infer_race_class))
    df["race_label"] = df.apply(lambda row: race_label(row.get("target_race_id", row.get("race_id", "")), row.get("race_date"), row.get("race_name", row.get("race", ""))), axis=1)

    dates = pd.to_datetime(df["race_date"], errors="coerce")
    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date)
    df = df[dates.between(start, end)].copy()
    return df


def _ticket_has_digits(ticket_sets: list[dict[str, object]] | object) -> bool:
    if not isinstance(ticket_sets, list):
        return False
    for ticket_set in ticket_sets:
        if not isinstance(ticket_set, dict):
            continue
        values = list(ticket_set.get("tickets", []) or []) + list(ticket_set.get("horse_numbers", []) or [])
        if any(re.search(r"\d", str(value or "")) for value in values):
            return True
    return False


def _plan_has_valid_ticket_payload(plan: dict[str, object]) -> bool:
    return any(
        _ticket_has_digits(plan.get(key))
        for key in ["ticket_sets", "scenario_sets", "hedge_sets", "score_suppress_sets"]
    )


def _copy_ticket_payload(dst: dict[str, object], src: dict[str, object]) -> None:
    for key in ["ticket_sets", "scenario_sets", "hedge_sets", "score_suppress_sets"]:
        dst[key] = src.get(key, []) or []


def _build_classic_diagnosis_plan_cache(df: pd.DataFrame) -> dict[str, dict[str, object]]:
    cache: dict[str, dict[str, object]] = {}
    for race_id, race_sub in df.groupby("target_race_id", sort=False):
        race_sub = race_sub.copy()
        if "race_id" not in race_sub.columns:
            race_sub["race_id"] = race_sub["target_race_id"].astype(str)
        summary, detail = _evaluate_weekend_race_from_existing_scores(race_sub, n_simulations=3000, random_state=42)
        plan = build_bet_plan(pd.Series(summary), detail)
        cache[str(race_id)] = {"summary": pd.Series(summary), "detail": detail, "plan": plan, "race_sub": race_sub}
    return cache


def _extract_js_array(text: str, name: str) -> list[dict[str, object]]:
    marker = f"const {name} = "
    pos = text.find(marker)
    if pos < 0:
        return []
    start = text.find("[", pos + len(marker))
    if start < 0:
        return []
    depth = 0
    in_string = False
    escaped = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        else:
            if ch == '"':
                in_string = True
            elif ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    return json.loads(text[start : idx + 1])
    return []


def _classic_html_path(stem: str, explicit: str | None) -> Path | None:
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    candidates.extend(
        [
            Path(f"reports/weekend/weekend_race_dashboard_{stem}_static.html"),
            Path(f"outputs/golden/weekend/weekend_race_dashboard_{stem}_static.html"),
        ]
    )
    for path in candidates:
        if path.exists():
            return path
    return None


def _plans_from_classic_html(path: Path | None) -> list[dict[str, object]]:
    if path is None:
        return []
    text = path.read_text(encoding="utf-8")
    plans = _extract_js_array(text, "plans")
    out: list[dict[str, object]] = []
    for plan in plans:
        row = dict(plan)
        row["decision_source"] = f"classic_html_payload:{path}"
        row["raw_confidence"] = _extract_confidence_from_reason(_clean(row.get("buy_reason"), ""))
        out.append(row)
    return out


def _model_data_from_classic_html(path: Path | None) -> list[dict[str, object]]:
    if path is None:
        return []
    text = path.read_text(encoding="utf-8")
    return _extract_js_array(text, "modelData")


def _json_list(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"expected JSON list: {path}")
    return [dict(row) for row in data if isinstance(row, dict)]


def _plans_from_artifact(path: Path) -> list[dict[str, object]]:
    plans = _json_list(path)
    for row in plans:
        row["decision_source"] = row.get("decision_source") or "classic_payload_artifact"
        if not row.get("raw_confidence"):
            row["raw_confidence"] = _extract_confidence_from_reason(_clean(row.get("buy_reason"), ""))
    return plans


def _extract_confidence_from_reason(reason: str) -> str:
    match = re.search(r"race_confidence=([0-9.]+)", reason)
    return match.group(1) if match else ""


def _race_decision_rows(plans: list[dict[str, object]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for plan in plans:
        counts = _plan_ticket_counts(plan)
        ticket_count = int(counts["old_diagnosis_plan_count"])
        raw_buy_decision = _clean(plan.get("buy_decision"), "")
        skip_reason = _clean(plan.get("buy_reason"), "") if raw_buy_decision in {"見送り", "DB診断不可", "診断不可"} else ""
        old_buy_decision = _decision_from_plan_counts(raw_buy_decision, counts)
        inconsistency_flag = bool(ticket_count > 0 and old_buy_decision == "見送り")
        rows.append(
            {
                "race_id": plan.get("race_id", ""),
                "race_date": plan.get("race_date", ""),
                "race_label": plan.get("race_label", ""),
                "race_name": plan.get("race_label", ""),
                "old_diagnosis_type": plan.get("race_type", ""),
                "raw_race_type": plan.get("race_type", ""),
                "recommendation": plan.get("recommendation", ""),
                "raw_recommendation": plan.get("recommendation", ""),
                "old_buy_decision": old_buy_decision,
                "raw_old_buy_decision": raw_buy_decision,
                "raw_buy_decision": raw_buy_decision,
                "raw_confidence": plan.get("raw_confidence", ""),
                "buy_decision": old_buy_decision,
                "skip_reason": skip_reason,
                "raw_skip_reason": skip_reason,
                "buy_reason": plan.get("buy_reason", ""),
                "focus_horses": " / ".join(map(str, plan.get("focus_horses", []) or [])),
                "hole_horses": " / ".join(map(str, plan.get("hole_horses", []) or [])),
                "axis_count": plan.get("axis_count", ""),
                "partner_count": plan.get("partner_count", ""),
                "bonus_count": plan.get("bonus_count", ""),
                "warning_count": plan.get("warning_count", ""),
                "reject_count": plan.get("reject_count", ""),
                "mainline_candidate_count": int(counts.get("honssen_count", 0)),
                "ticket_set_count": len(plan.get("ticket_sets", []) or []),
                "support_set_count": sum(len(plan.get(key, []) or []) for key in ["scenario_sets", "hedge_sets", "score_suppress_sets"]),
                "ticket_count": ticket_count,
                **counts,
                "has_any_old_diagnosis_ticket": ticket_count > 0,
                "inconsistency_flag": inconsistency_flag,
                "decision_source": plan.get("decision_source", "existing_score_diagnosis + build_bet_plan"),
                "source": "existing_score_diagnosis + build_bet_plan",
            }
        )
    return rows


def _plan_ticket_counts(plan: dict[str, object]) -> dict[str, int]:
    mapping = {
        "ticket_sets": "honssen_count",
        "scenario_sets": "scenario_count",
        "hedge_sets": "wide_hedge_count",
        "score_suppress_sets": "score_suppress_count",
    }
    counts: dict[str, int] = {}
    total = 0
    for key, out_key in mapping.items():
        count = 0
        for ticket_set in plan.get(key, []) or []:
            count += int(ticket_set.get("ticket_count", 0) or len(ticket_set.get("tickets", []) or []))
        counts[out_key] = count
        total += count
    counts["old_diagnosis_plan_count"] = total
    return counts


def _decision_from_plan_counts(raw_buy_decision: str, counts: dict[str, int]) -> str:
    if raw_buy_decision == "買い":
        return "買い"
    if int(counts.get("old_diagnosis_plan_count", 0)) <= 0:
        return "見送り"
    if int(counts.get("honssen_count", 0)) > 0:
        return "参考買い目あり"
    return "押さえのみ"


def _decision_vs_plan_rows(plans: list[dict[str, object]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for plan in plans:
        counts = _plan_ticket_counts(plan)
        raw_buy_decision = _clean(plan.get("buy_decision"), "")
        old_buy_decision = _decision_from_plan_counts(raw_buy_decision, counts)
        ticket_count = int(counts["old_diagnosis_plan_count"])
        rows.append(
            {
                "race_id": plan.get("race_id", ""),
                "race_name": plan.get("race_label", ""),
                "old_buy_decision": old_buy_decision,
                "raw_buy_decision": raw_buy_decision,
                "raw_old_buy_decision": raw_buy_decision,
                "raw_recommendation": plan.get("recommendation", ""),
                "raw_race_type": plan.get("race_type", ""),
                "recommendation": plan.get("recommendation", ""),
                "skip_reason": _clean(plan.get("buy_reason"), "") if raw_buy_decision in {"見送り", "DB診断不可", "診断不可"} else "",
                "raw_confidence": plan.get("raw_confidence", ""),
                **counts,
                "has_any_old_diagnosis_ticket": ticket_count > 0,
                "inconsistency_flag": bool(ticket_count > 0 and old_buy_decision == "見送り"),
            }
        )
    return rows


def _diagnosis_decision_trace_rows(plans: list[dict[str, object]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for plan in plans:
        counts = _plan_ticket_counts(plan)
        raw_buy_decision = _clean(plan.get("buy_decision"), "")
        raw_recommendation = _clean(plan.get("recommendation"), "")
        raw_race_type = _clean(plan.get("race_type"), "")
        reason = ""
        if raw_buy_decision == "見送り":
            if raw_race_type == "判断不能型":
                reason = "raw_race_type=判断不能型"
            elif raw_recommendation in {"見送り", "原則見送り"}:
                reason = f"raw_recommendation={raw_recommendation}"
            else:
                reason = _clean(plan.get("buy_reason"), "")
        rows.append(
            {
                "race_id": plan.get("race_id", ""),
                "race_name": plan.get("race_label", ""),
                "raw_buy_decision": raw_buy_decision,
                "raw_recommendation": raw_recommendation,
                "raw_race_type": raw_race_type,
                "skip_reason": _clean(plan.get("buy_reason"), "") if raw_buy_decision in {"見送り", "DB診断不可", "診断不可"} else "",
                "input_has_race_type": bool(raw_race_type),
                "input_has_recommendation": bool(raw_recommendation),
                "input_has_candidate_groups": int(counts.get("old_diagnosis_plan_count", 0)) > 0,
                "axis_count": plan.get("axis_count", ""),
                "partner_count": plan.get("partner_count", ""),
                "bonus_count": plan.get("bonus_count", ""),
                "scenario_count": counts.get("scenario_count", 0),
                "hedge_count": counts.get("wide_hedge_count", 0),
                "score_suppress_count": counts.get("score_suppress_count", 0),
                "reason_raw_decision_is_skip": reason,
            }
        )
    return rows


def _ticket_set_rows(plans: list[dict[str, object]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    groups = [
        ("ticket_sets", "ticket", "本線"),
        ("scenario_sets", "scenario_layer", "シナリオ押さえ"),
        ("hedge_sets", "hedge_layer", "広めの抑え"),
        ("score_suppress_sets", "score_layer", "スコア抑え"),
    ]
    for plan in plans:
        counts = _plan_ticket_counts(plan)
        raw_buy_decision = _clean(plan.get("buy_decision"), "")
        old_buy_decision = _decision_from_plan_counts(raw_buy_decision, counts)
        skip_reason = _clean(plan.get("buy_reason"), "") if raw_buy_decision in {"見送り", "DB診断不可", "診断不可"} else ""
        for set_key, group, group_label in groups:
            for ticket_set in plan.get(set_key, []) or []:
                tickets = ticket_set.get("tickets", []) or []
                horse_numbers_list = ticket_set.get("horse_numbers", []) or []
                for idx, ticket in enumerate(tickets):
                    horse_numbers = horse_numbers_list[idx] if idx < len(horse_numbers_list) else ticket
                    rows.append(
                        {
                            "race_id": plan.get("race_id", ""),
                            "race_date": plan.get("race_date", ""),
                            "race_label": plan.get("race_label", ""),
                            "trial": "",
                            "trial_id": "",
                            "class": "",
                            "bet_type": ticket_set.get("bet_type", ""),
                            "ticket": ticket,
                            "horse_numbers": horse_numbers,
                            "stake": 0.0,
                            "original_stake": 0.0,
                            "group": group,
                            "group_label": group_label,
                            "title": ticket_set.get("title", group_label),
                            "confidence_score": ticket_set.get("confidence_score", np.nan),
                            "rationale": ticket_set.get("rationale", ""),
                            "is_reference": group != "ticket",
                            "source_model": "old_diagnosis_plan",
                            "recipe_name": "build_bet_plan",
                            "old_diagnosis_type": plan.get("race_type", ""),
                            "recommendation": plan.get("recommendation", ""),
                            "old_buy_decision": old_buy_decision,
                            "raw_old_buy_decision": raw_buy_decision,
                            "skip_reason": skip_reason,
                            "buy_reason": plan.get("buy_reason", ""),
                        }
                    )
    return rows


def _bet_plan_rows(
    model_data: list[dict[str, object]],
    race_date_by_id: dict[str, str],
    decision_by_id: dict[str, dict[str, str]],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for model in model_data:
        trial = model.get("trial_label", "")
        trial_id = model.get("trial_id", "")
        model_class = model.get("class", "")
        for race in model.get("races", []) or []:
            for bet in race.get("bets", []) or []:
                race_id = _clean(race.get("race_id"), "")
                decision = decision_by_id.get(race_id, {})
                rows.append(
                    {
                        "race_id": race_id,
                        "race_date": race_date_by_id.get(race_id, ""),
                        "race_label": race.get("race_label", ""),
                        "trial": trial,
                        "trial_id": trial_id,
                        "class": model_class,
                        "bet_type": bet.get("bet_type", ""),
                        "ticket": bet.get("ticket", ""),
                        "horse_numbers": bet.get("horse_numbers", ""),
                        "stake": bet.get("stake", 0.0),
                        "original_stake": bet.get("stake", 0.0),
                        "group": bet.get("group", ""),
                        "group_label": bet.get("group_label", ""),
                        "title": bet.get("title", ""),
                        "confidence_score": bet.get("confidence_score", np.nan),
                        "rationale": bet.get("rationale", ""),
                        "is_reference": bool(bet.get("is_reference", False)),
                        "source_model": "old_diagnosis_trial",
                        "recipe_name": model.get("recipe_name", ""),
                        "old_diagnosis_type": race.get("race_type", ""),
                        "recommendation": race.get("recommendation", ""),
                        "old_buy_decision": decision.get("old_buy_decision", race.get("buy_decision", "")),
                        "raw_old_buy_decision": decision.get("raw_old_buy_decision", race.get("buy_decision", "")),
                        "skip_reason": decision.get("skip_reason", ""),
                        "buy_reason": race.get("buy_reason", ""),
                    }
                )
    return rows


def _summary_rows(model_data: list[dict[str, object]], decision_by_id: dict[str, dict[str, str]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for model in model_data:
        races = []
        for race in list(model.get("races", []) or []):
            race_copy = dict(race)
            decision = decision_by_id.get(_clean(race_copy.get("race_id"), ""), {})
            if decision:
                race_copy["buy_decision"] = decision.get("old_buy_decision", race_copy.get("buy_decision", ""))
            races.append(race_copy)
        rows.append(
            {
                "trial": model.get("trial_label", ""),
                "trial_id": model.get("trial_id", ""),
                "class": model.get("class", ""),
                "race_count": len(races),
                "buy_count": int(sum(int(race.get("buy_count", 0) or 0) for race in races)),
                "stake": float(sum(float(race.get("stake", 0.0) or 0.0) for race in races)),
                "old_diagnosis_type_distribution": _distribution_text(races, "race_type"),
                "recommendation_distribution": _distribution_text(races, "recommendation"),
                "buy_decision_distribution": _distribution_text(races, "buy_decision"),
                "purchase_rate": model.get("purchase_rate", np.nan),
                "forward_roi_2026": model.get("forward_roi_2026", np.nan),
                "stake_dependency_label": model.get("stake_dependency_label", ""),
                "operational_class": model.get("operational_class", ""),
                "recipe_name": model.get("recipe_name", ""),
                "source": "weekend_rank_csv_plus_top_candidate_operation_compare",
            }
        )
    return rows


def _enrich_plans_with_trace(plans: list[dict[str, object]], plan_cache: dict[str, dict[str, object]]) -> None:
    for plan in plans:
        race_id = _clean(plan.get("race_id"), "")
        cached = plan_cache.get(race_id, {})
        summary = cached.get("summary")
        race_sub = cached.get("race_sub", pd.DataFrame())
        if isinstance(summary, pd.Series):
            plan["raw_confidence"] = summary.get("race_confidence_score", summary.get("confidence_score", ""))
            plan["decision_source"] = summary.get("diagnosis_source", "existing_score_diagnosis") + " + build_bet_plan"
        else:
            plan["decision_source"] = "existing_score_diagnosis + build_bet_plan"
        if isinstance(race_sub, pd.DataFrame) and not race_sub.empty:
            rec = race_sub.get("recommendation_type", pd.Series("", index=race_sub.index)).fillna("").astype(str)
            plan["axis_count"] = int(rec.eq("軸候補").sum())
            plan["partner_count"] = int(rec.eq("相手候補").sum())
            plan["bonus_count"] = int(rec.eq("指数以上に拾う候補").sum())
            plan["warning_count"] = int(rec.eq("高指数だが不安").sum())
            plan["reject_count"] = int(rec.eq("消し寄り").sum())


def _write_classic_current_comparison(debug_dir: Path, current_rows: list[dict[str, object]], classic_plans: list[dict[str, object]]) -> None:
    current = pd.DataFrame(current_rows)
    classic = pd.DataFrame(
        [
            {
                "race_id": _clean(plan.get("race_id"), ""),
                "race_type": plan.get("race_type", ""),
                "recommendation": plan.get("recommendation", ""),
                "buy_decision": plan.get("buy_decision", ""),
            }
            for plan in classic_plans
        ]
    )
    current_out = pd.DataFrame(
        {
            "race_id": current.get("race_id", pd.Series(dtype=object)).astype(str),
            "race_type": current.get("raw_race_type", current.get("race_type", pd.Series(dtype=object))).astype(str),
            "recommendation": current.get("raw_recommendation", current.get("recommendation", pd.Series(dtype=object))).astype(str),
            "buy_decision": current.get("raw_buy_decision", current.get("buy_decision", pd.Series(dtype=object))).astype(str),
        }
    )
    classic.to_csv(debug_dir / "classic_consensus_race.csv", index=False, encoding="utf-8-sig")
    current_out.to_csv(debug_dir / "current_consensus_race.csv", index=False, encoding="utf-8-sig")
    if not classic.empty and not current_out.empty:
        diff = classic.astype(str).merge(current_out.astype(str), on="race_id", how="outer", suffixes=("_classic", "_current"))
        for col in ["race_type", "recommendation", "buy_decision"]:
            diff[f"{col}_match"] = diff[f"{col}_classic"].eq(diff[f"{col}_current"])
        diff.to_csv(debug_dir / "classic_vs_current_consensus_diff.csv", index=False, encoding="utf-8-sig")


def _write_modeldata_comparison(debug_dir: Path, classic_model_data: list[dict[str, object]], current_model_data: list[dict[str, object]]) -> None:
    def rows(model_data: list[dict[str, object]], source: str) -> list[dict[str, object]]:
        out: list[dict[str, object]] = []
        for model in model_data:
            trial = _clean(model.get("trial_label"), _clean(model.get("trial_id"), ""))
            races = list(model.get("races", []) or [])
            out.append(
                {
                    "source": source,
                    "trial": trial,
                    "class": model.get("class", ""),
                    "race_count": len(races),
                    "bet_count": sum(len(race.get("bets", []) or []) for race in races),
                    "buy_race_count": sum(1 for race in races if race.get("buy_decision") == "買い"),
                }
            )
        return out

    comparison = pd.DataFrame(rows(classic_model_data, "classic") + rows(current_model_data, "current"))
    comparison.to_csv(debug_dir / "classic_vs_current_modeldata_summary.csv", index=False, encoding="utf-8-sig")


def _model_bet_count(model: dict[str, object]) -> int:
    return int(sum(len(race.get("bets", []) or []) for race in model.get("races", []) or []))


def _merge_model_data_with_generated_fallback(
    classic_model_data: list[dict[str, object]],
    generated_model_data: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Keep classic labels/metadata, but repair empty race bets from generated recipes.

    Current-day static payloads can contain the expected trial rows while their
    per-race bet lists are empty. The generated model data is built from the
    same rank CSV and candidate recipe table, so use it as a deterministic
    fallback instead of emitting model tabs with no tickets.
    """

    generated_by_trial: dict[str, dict[str, object]] = {}
    for model in generated_model_data:
        for key in [model.get("trial_label"), model.get("trial_id")]:
            text = _clean(key, "")
            if text:
                generated_by_trial[text] = model

    merged: list[dict[str, object]] = []
    for classic in classic_model_data:
        trial_keys = [_clean(classic.get("trial_label"), ""), _clean(classic.get("trial_id"), "")]
        generated = next((generated_by_trial[key] for key in trial_keys if key in generated_by_trial), None)
        if generated is None or _model_bet_count(classic) > 0:
            merged.append(classic)
            continue

        repaired = dict(classic)
        repaired_races: list[dict[str, object]] = []
        generated_race_by_id = {
            _clean(race.get("race_id"), ""): race
            for race in generated.get("races", []) or []
            if _clean(race.get("race_id"), "")
        }
        for race in classic.get("races", []) or []:
            race_id = _clean(race.get("race_id"), "")
            generated_race = generated_race_by_id.get(race_id, {})
            bets = list(generated_race.get("bets", []) or [])
            if not bets:
                repaired_races.append(race)
                continue
            repaired_race = dict(race)
            repaired_race["bets"] = bets
            repaired_race["buy_count"] = len(bets)
            repaired_race["stake"] = float(sum(float(bet.get("stake", 0.0) or 0.0) for bet in bets))
            repaired_race["empty_reason"] = ""
            repaired_races.append(repaired_race)
        repaired["races"] = repaired_races
        repaired["modeldata_repair_source"] = "generated_weekend_model_data"
        merged.append(repaired)
    return merged


def main() -> int:
    args = parse_args()
    stem = _stem(args.start_date, args.end_date)
    weekend_dir = Path(args.weekend_dir)
    backtest_dir = Path(args.backtest_dir)
    debug_dir = weekend_dir / "view_debug"
    weekend_dir.mkdir(parents=True, exist_ok=True)
    backtest_dir.mkdir(parents=True, exist_ok=True)
    debug_dir.mkdir(parents=True, exist_ok=True)

    rank_csv = Path(args.rank_csv) if args.rank_csv else weekend_dir / f"weekend_multidim_rank_v2_{stem}.csv"
    candidate_csv = Path(args.candidate_csv)
    df = _read_rank_csv(rank_csv, args.start_date, args.end_date)
    plan_cache = _build_classic_diagnosis_plan_cache(df)
    plans = build_weekend_plans(df, plan_cache)
    _enrich_plans_with_trace(plans, plan_cache)
    existing_score_plans = [dict(plan) for plan in plans]
    classic_plans_path = Path(args.classic_plans_json) if args.classic_plans_json else weekend_dir / f"classic_plans_payload_{stem}.json"
    classic_model_path = Path(args.classic_model_data_json) if args.classic_model_data_json else weekend_dir / f"classic_model_data_{stem}.json"
    classic_path = _classic_html_path(stem, args.classic_html) if args.allow_html_fallback else None
    classic_plans = _plans_from_artifact(classic_plans_path)
    classic_model_data = _json_list(classic_model_path)
    if (not classic_plans or not classic_model_data) and args.allow_html_fallback:
        classic_plans = classic_plans or _plans_from_classic_html(classic_path)
        classic_model_data = classic_model_data or _model_data_from_classic_html(classic_path)
        for plan in classic_plans:
            plan["decision_source"] = "classic_html_debug_fallback"
    if not classic_plans:
        raise FileNotFoundError(f"classic plans payload artifact not found or empty: {classic_plans_path}")
    if not classic_model_data:
        raise FileNotFoundError(f"classic modelData artifact not found or empty: {classic_model_path}")
    if classic_plans:
        trace_by_race = {str(plan.get("race_id", "")): plan for plan in existing_score_plans}
        for plan in classic_plans:
            trace = trace_by_race.get(str(plan.get("race_id", "")), {})
            for key in ["axis_count", "partner_count", "bonus_count", "warning_count", "reject_count"]:
                plan[key] = trace.get(key, "")
            if trace and not _plan_has_valid_ticket_payload(plan) and _plan_has_valid_ticket_payload(trace):
                _copy_ticket_payload(plan, trace)
                plan["decision_source"] = f"{plan.get('decision_source', 'classic_payload_artifact')} + regenerated_ticket_payload"
        plans = classic_plans
    generated_model_data = build_weekend_model_data(df, candidate_csv, plan_cache)
    model_data = _merge_model_data_with_generated_fallback(classic_model_data, generated_model_data)

    race_out = weekend_dir / f"old_diagnosis_race_decision_{stem}.csv"
    bet_out = weekend_dir / f"weekend_old_diagnosis_bet_plan_{stem}.csv"
    summary_out = backtest_dir / f"old_diagnosis_trial_class_summary_{stem}.csv"
    debug_out = debug_dir / "old_diagnosis_decision_vs_plan.csv"
    trace_out = debug_dir / "diagnosis_decision_trace.csv"

    race_decision_rows = _race_decision_rows(plans)
    pd.DataFrame(race_decision_rows).to_csv(race_out, index=False, encoding="utf-8-sig")
    race_date_by_id = {_clean(plan.get("race_id"), ""): _clean(plan.get("race_date"), "") for plan in plans}
    decision_by_id = {_clean(row.get("race_id"), ""): row for row in race_decision_rows}
    bet_rows = _ticket_set_rows(plans) + _bet_plan_rows(model_data, race_date_by_id, decision_by_id)
    pd.DataFrame(bet_rows).to_csv(bet_out, index=False, encoding="utf-8-sig")
    pd.DataFrame(_summary_rows(model_data, decision_by_id)).to_csv(summary_out, index=False, encoding="utf-8-sig")
    pd.DataFrame(_decision_vs_plan_rows(plans)).to_csv(debug_out, index=False, encoding="utf-8-sig")
    pd.DataFrame(_diagnosis_decision_trace_rows(plans)).to_csv(trace_out, index=False, encoding="utf-8-sig")
    _write_classic_current_comparison(debug_dir, race_decision_rows, classic_plans or existing_score_plans)
    _write_modeldata_comparison(debug_dir, classic_model_data, generated_model_data)

    print(f"rank_csv={rank_csv}")
    print(f"candidate_csv={candidate_csv} exists={candidate_csv.exists()}")
    print(f"race_decision={race_out} rows={len(plans)}")
    print(f"bet_plan={bet_out} rows={len(bet_rows)}")
    print(f"trial_class_summary={summary_out} rows={len(model_data)}")
    print(f"decision_vs_plan={debug_out} rows={len(plans)}")
    print(f"diagnosis_decision_trace={trace_out} rows={len(plans)}")
    print(f"classic_plans_payload={classic_plans_path} used={bool(classic_plans)}")
    print(f"classic_model_data={classic_model_path} used={bool(classic_model_data)}")
    if args.allow_html_fallback:
        print(f"classic_html_debug_fallback={classic_path or ''} used={bool(classic_path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
