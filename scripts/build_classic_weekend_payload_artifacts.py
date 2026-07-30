#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_old_diagnosis_artifacts import (  # noqa: E402
    _build_classic_diagnosis_plan_cache,
    _classic_html_path,
    _enrich_plans_with_trace,
    _extract_confidence_from_reason,
    _extract_js_array,
    _read_rank_csv,
    _stem,
)
from scripts.render_weekend_race_dashboard import (  # noqa: E402
    DEFAULT_CANDIDATE_CSV,
    DEFAULT_CSV,
    DEFAULT_PSQL_URL,
    DEFAULT_SHUTUBA_CSV,
    _build_current_consensus_tables,
    _target_dates,
    apply_weekend_diagnosis_pipeline,
    build_weekend_model_data,
    build_weekend_plan_cache,
    build_weekend_plans,
    load_weekend_data,
    merge_shutuba_data,
)
from scripts.build_estimated_market_from_win_odds import build_estimated_market  # noqa: E402
from src.race_simulator.bets import BetTicketSet, RaceBetPlan  # noqa: E402


def _plain_horse_no(value: object) -> str:
    text = str(value or "").strip()
    if not text or text.lower() in {"nan", "none", "<na>"}:
        return ""
    try:
        return str(int(float(text)))
    except ValueError:
        digits = "".join(ch for ch in text if ch.isdigit())
        return str(int(digits)) if digits else ""


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Materialize classic weekend dashboard plans/modelData before HTML rendering."
    )
    ap.add_argument("--start-date", required=True)
    ap.add_argument("--end-date", required=True)
    ap.add_argument("--rank-csv", default=None)
    ap.add_argument("--classic-csv", default=None)
    ap.add_argument("--classic-shutuba-csv", default=None)
    ap.add_argument("--candidate-csv", default=DEFAULT_CANDIDATE_CSV)
    ap.add_argument("--psql-url", default=None)
    ap.add_argument("--diagnosis-simulations", type=int, default=3000)
    ap.add_argument("--longshot-normalization", choices=["current_sum", "clipped_sum"], default="clipped_sum")
    ap.add_argument("--weekend-dir", default="outputs/weekend")
    ap.add_argument(
        "--bootstrap-from-html",
        action="store_true",
        help="Debug/bootstrap only: extract classic plans/modelData from an existing classic HTML when JSON artifacts do not exist.",
    )
    ap.add_argument(
        "--allow-bootstrap-from-html",
        action="store_true",
        help="Required together with --bootstrap-from-html. Never pass this from normal fast/full runs.",
    )
    ap.add_argument("--classic-html", default=None, help="Classic static HTML used only with --bootstrap-from-html.")
    ap.add_argument(
        "--allow-generated-from-rank",
        action="store_true",
        help="Debug only: allow the old rank-only generated_from_classic_functions fallback.",
    )
    ap.add_argument(
        "--force-prehtml",
        action="store_true",
        help="Rebuild the classic pre-HTML artifacts even when classic_plan_cache already exists.",
    )
    return ap.parse_args()


def _load_dotenv() -> None:
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        if "=" not in line or line.strip().startswith("#"):
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def _read_json_list(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"expected JSON list: {path}")
    return [dict(row) for row in data if isinstance(row, dict)]


def _write_json_list(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _to_jsonable(value: object) -> object:
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    try:
        if pd.isna(value):
            return ""
    except TypeError:
        pass
    return value


def _ticket_set_to_dict(ticket_set: BetTicketSet) -> dict[str, object]:
    return {
        "bet_type": ticket_set.bet_type,
        "title": ticket_set.title,
        "tickets": ticket_set.tickets,
        "ticket_count": ticket_set.ticket_count,
        "confidence_score": ticket_set.confidence_score,
        "rationale": ticket_set.rationale,
    }


def _ticket_set_from_dict(row: dict[str, object]) -> BetTicketSet:
    return BetTicketSet(
        bet_type=str(row.get("bet_type", "")),
        title=str(row.get("title", "")),
        tickets=[str(ticket) for ticket in row.get("tickets", []) or []],
        ticket_count=int(row.get("ticket_count", 0) or len(row.get("tickets", []) or [])),
        confidence_score=float(pd.to_numeric(pd.Series([row.get("confidence_score", 0.0)]), errors="coerce").fillna(0.0).iloc[0]),
        rationale=str(row.get("rationale", "")),
    )


def _plan_to_dict(plan: RaceBetPlan) -> dict[str, object]:
    return {
        "race_id": plan.race_id,
        "race_label": plan.race_label,
        "race_date": plan.race_date,
        "race_type": plan.race_type,
        "recommendation": plan.recommendation,
        "buy_decision": plan.buy_decision,
        "buy_reason": plan.buy_reason,
        "focus_horses": plan.focus_horses,
        "hole_horses": plan.hole_horses,
        "ticket_sets": [_ticket_set_to_dict(ticket_set) for ticket_set in plan.ticket_sets],
        "scenario_sets": [_ticket_set_to_dict(ticket_set) for ticket_set in plan.scenario_sets],
        "hedge_sets": [_ticket_set_to_dict(ticket_set) for ticket_set in plan.hedge_sets],
        "score_suppress_sets": [_ticket_set_to_dict(ticket_set) for ticket_set in plan.score_suppress_sets],
        "decision_source": "classic_prehtml_artifact",
    }


def _plan_from_dict(row: dict[str, object]) -> RaceBetPlan:
    return RaceBetPlan(
        race_id=str(row.get("race_id", "")),
        race_date=str(row.get("race_date", "")),
        race_label=str(row.get("race_label", "")),
        race_type=str(row.get("race_type", "")),
        recommendation=str(row.get("recommendation", "")),
        buy_decision=str(row.get("buy_decision", "")),
        buy_reason=str(row.get("buy_reason", "")),
        focus_horses=[str(item) for item in row.get("focus_horses", []) or []],
        hole_horses=[str(item) for item in row.get("hole_horses", []) or []],
        ticket_sets=[_ticket_set_from_dict(item) for item in row.get("ticket_sets", []) or []],
        scenario_sets=[_ticket_set_from_dict(item) for item in row.get("scenario_sets", []) or []],
        hedge_sets=[_ticket_set_from_dict(item) for item in row.get("hedge_sets", []) or []],
        score_suppress_sets=[_ticket_set_from_dict(item) for item in row.get("score_suppress_sets", []) or []],
    )


def _load_from_html(stem: str, explicit_html: str | None) -> tuple[list[dict[str, object]], list[dict[str, object]], Path]:
    html_path = _classic_html_path(stem, explicit_html)
    if html_path is None:
        raise FileNotFoundError(f"classic HTML not found for bootstrap: {stem}")
    text = html_path.read_text(encoding="utf-8")
    plans = _extract_js_array(text, "plans")
    model_data = _extract_js_array(text, "modelData")
    for plan in plans:
        plan["decision_source"] = "classic_payload_artifact"
        plan["raw_confidence"] = _extract_confidence_from_reason(str(plan.get("buy_reason", "")))
    return plans, model_data, html_path


def _count_ticket_sets(plan: dict[str, object], key: str) -> int:
    return int(
        sum(int(ticket_set.get("ticket_count", 0) or len(ticket_set.get("tickets", []) or [])) for ticket_set in plan.get(key, []) or [])
    )


def _role_counts(detail: pd.DataFrame) -> dict[str, int]:
    rec = detail.get("recommendation_type", pd.Series("", index=detail.index)).fillna("").astype(str)
    return {
        "axis_count": int(rec.eq("軸候補").sum()),
        "partner_count": int(rec.eq("相手候補").sum()),
        "bonus_count": int(rec.eq("指数以上に拾う候補").sum()),
        "warning_count": int(rec.eq("高指数だが不安").sum()),
        "reject_count": int(rec.eq("消し寄り").sum()),
    }


def _write_prehtml_artifacts(
    *,
    plan_cache: dict[str, dict[str, object]],
    plans: list[dict[str, object]],
    weekend_dir: Path,
    stem: str,
) -> tuple[Path, Path, Path]:
    plan_by_race = {str(plan.get("race_id", "")): plan for plan in plans}
    race_rows: list[dict[str, object]] = []
    detail_frames: list[pd.DataFrame] = []
    cache_json: dict[str, object] = {}
    for race_id, cached in plan_cache.items():
        summary = cached["summary"]
        detail = cached["detail"].copy()
        detail = detail.loc[:, ~detail.columns.duplicated()].copy()
        plan_obj = cached["plan"]
        plan = plan_by_race.get(str(race_id), _plan_to_dict(plan_obj))
        counts = _role_counts(detail)
        race_rows.append(
            {
                "race_id": race_id,
                "race_date": summary.get("race_date", ""),
                "race_name": summary.get("race_name", ""),
                "race_type": plan.get("race_type", summary.get("race_type", "")),
                "recommendation": plan.get("recommendation", summary.get("recommendation", "")),
                "buy_decision": plan.get("buy_decision", ""),
                "confidence": summary.get("race_confidence_score", summary.get("confidence_score", "")),
                "skip": summary.get("skip", ""),
                "chaos": summary.get("chaos", ""),
                "value": summary.get("value", ""),
                "certainty": summary.get("certainty", ""),
                "longshot_top3_sum": summary.get("longshot_top3_sum", ""),
                "longshot_intrusion_rate": summary.get("longshot_intrusion_rate", ""),
                "longshot_intrusion_norm_method": summary.get("longshot_intrusion_norm_method", ""),
                "skip_reason": plan.get("buy_reason", "") if plan.get("buy_decision") == "見送り" else "",
                **counts,
                "mainline_candidate_count": _count_ticket_sets(plan, "ticket_sets"),
                "scenario_count": _count_ticket_sets(plan, "scenario_sets"),
                "hedge_count": _count_ticket_sets(plan, "hedge_sets"),
                "score_suppress_count": _count_ticket_sets(plan, "score_suppress_sets"),
            }
        )
        detail = detail.rename(columns={"target_race_id": "race_id"})
        detail = detail.loc[:, ~detail.columns.duplicated()].copy()
        if "race_id" not in detail.columns:
            detail["race_id"] = race_id
        if "diagnosis_label" not in detail.columns:
            detail["diagnosis_label"] = detail.get("recommendation_type", "")
        if "role" not in detail.columns:
            detail["role"] = detail.get("recommendation_type", "")
        if "candidate_group" not in detail.columns:
            detail["candidate_group"] = detail.get("recommendation_type", "")
        keep = [
            "race_id",
            "horse_no",
            "horse_name",
            "multidim_rank",
            "multidim_score",
            "combined_score",
            "recommendation_type",
            "diagnosis_label",
            "role",
            "candidate_group",
            "model_rank",
            "confidence_score",
            "win_rate",
            "top3_rate",
            "top5_rate",
            "expected_rank",
            "rank_std",
            "strength_score",
            "absolute_time_field_score",
            "popularity",
            "odds",
            "diagnosis_popularity",
            "diagnosis_odds",
            "popularity_source",
            "odds_source",
            "longshot_top3_sum",
            "longshot_intrusion_rate",
            "longshot_intrusion_norm_method",
        ]
        detail_frames.append(detail[[col for col in keep if col in detail.columns]].copy())
        cache_json[str(race_id)] = {
            "summary": {str(k): _to_jsonable(v) for k, v in summary.to_dict().items()},
            "detail": detail.to_dict(orient="records"),
            "plan": plan,
        }
    race_path = weekend_dir / f"classic_diagnosis_race_summary_{stem}.csv"
    detail_path = weekend_dir / f"classic_diagnosis_horse_detail_{stem}.csv"
    cache_path = weekend_dir / f"classic_plan_cache_{stem}.json"
    profile_path = weekend_dir / "view_debug" / "classic_prehtml_artifact_profile.csv"
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(race_rows).to_csv(race_path, index=False, encoding="utf-8-sig")
    detail_out = pd.concat(detail_frames, ignore_index=True, sort=False) if detail_frames else pd.DataFrame()
    detail_out.to_csv(detail_path, index=False, encoding="utf-8-sig")
    cache_path.write_text(json.dumps(cache_json, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    profile_rows = [
        {"artifact": str(race_path), "rows": len(race_rows), "columns": len(pd.DataFrame(race_rows).columns)},
        {"artifact": str(detail_path), "rows": len(detail_out), "columns": len(detail_out.columns)},
        {"artifact": str(cache_path), "rows": len(cache_json), "columns": 3},
    ]
    pd.DataFrame(profile_rows).to_csv(profile_path, index=False, encoding="utf-8-sig")
    return race_path, detail_path, cache_path


def _prehtml_paths(weekend_dir: Path, stem: str) -> tuple[Path, Path, Path]:
    return (
        weekend_dir / f"classic_diagnosis_race_summary_{stem}.csv",
        weekend_dir / f"classic_diagnosis_horse_detail_{stem}.csv",
        weekend_dir / f"classic_plan_cache_{stem}.json",
    )


def _write_diagnosis_input_debug(df: pd.DataFrame) -> None:
    debug_dir = Path("outputs/weekend/view_debug")
    debug_dir.mkdir(parents=True, exist_ok=True)
    debug_cols = [
        "target_race_id",
        "race_date",
        "race_name",
        "horse_id",
        "horse_name",
        "horse_no",
        "frame_no",
        "multidim_rank",
        "multidim_score",
        "combined_score",
        "combined_rank_in_race",
        "general_rank_in_race",
        "time_field_rank_in_race",
        "recommendation_type",
        "multidim_reason",
        "model_win_prob",
        "model_top3_prob",
        "cluster_top3_rate",
        "market_gap_score",
        "popularity",
        "odds",
        "diagnosis_popularity",
        "diagnosis_odds",
        "popularity_source",
        "odds_source",
        "market_gap_source",
        "multidim_reason_source",
        "strength_score",
        "strength_deviation",
        "race_confidence_score",
        "race_absolute_time_field_deviation",
        "recent_field_adjusted_score",
        "avg_past_field_level_score",
        "avg_gap_to_winner_sec",
    ]
    view = df[[col for col in debug_cols if col in df.columns]].copy()
    view.to_csv(debug_dir / "diagnosis_input_before_pipeline.csv", index=False, encoding="utf-8-sig")
    rows = []
    for col in debug_cols:
        if col not in df.columns:
            rows.append({"column": col, "exists": False, "missing_count": "", "missing_rate": "", "non_empty_count": ""})
            continue
        values = df[col]
        missing = values.isna() | values.astype(str).str.strip().isin(["", "nan", "None"])
        rows.append(
            {
                "column": col,
                "exists": True,
                "missing_count": int(missing.sum()),
                "missing_rate": float(missing.mean()) if len(missing) else 0.0,
                "non_empty_count": int((~missing).sum()),
            }
        )
    pd.DataFrame(rows).to_csv(debug_dir / "diagnosis_input_missingness.csv", index=False, encoding="utf-8-sig")

    source_rows: list[dict[str, object]] = []
    for col in ["odds_source", "popularity_source"]:
        if col not in df.columns:
            source_rows.append({"metric": f"{col}_distribution", "value": "column_missing", "count": len(df)})
            continue
        counts = df[col].fillna("missing").astype(str).replace("", "missing").value_counts(dropna=False)
        source_rows.extend({"metric": f"{col}_distribution", "value": str(k), "count": int(v)} for k, v in counts.items())
    diagnosis_odds = pd.to_numeric(df.get("diagnosis_odds", df.get("odds", pd.Series(index=df.index))), errors="coerce")
    diagnosis_popularity = pd.to_numeric(
        df.get("diagnosis_popularity", df.get("popularity", pd.Series(index=df.index))),
        errors="coerce",
    )
    source_rows.extend(
        [
            {"metric": "diagnosis_odds_missing_count", "value": "", "count": int(diagnosis_odds.isna().sum())},
            {
                "metric": "diagnosis_popularity_missing_count",
                "value": "",
                "count": int(diagnosis_popularity.isna().sum()),
            },
            {"metric": "estimated_market_coverage", "value": "rows_with_diagnosis_odds", "count": int(diagnosis_odds.notna().sum())},
            {
                "metric": "estimated_market_coverage",
                "value": "rows_with_diagnosis_popularity",
                "count": int(diagnosis_popularity.notna().sum()),
            },
        ]
    )
    pd.DataFrame(source_rows).to_csv(debug_dir / "diagnosis_market_source_distribution.csv", index=False, encoding="utf-8-sig")

    race_col = "target_race_id" if "target_race_id" in df.columns else "race_id"
    coverage = pd.DataFrame(
        {
            "race_id": df[race_col].astype(str),
            "has_diagnosis_odds": diagnosis_odds.notna(),
            "has_diagnosis_popularity": diagnosis_popularity.notna(),
        }
    )
    coverage.groupby("race_id", as_index=False).agg(
        horse_count=("race_id", "size"),
        diagnosis_odds_count=("has_diagnosis_odds", "sum"),
        diagnosis_popularity_count=("has_diagnosis_popularity", "sum"),
    ).to_csv(debug_dir / "diagnosis_market_coverage_by_race.csv", index=False, encoding="utf-8-sig")


def _join_v2_diagnostic_supplement(df: pd.DataFrame, *, weekend_dir: Path, stem: str) -> pd.DataFrame:
    path = weekend_dir / f"weekend_multidim_rank_v2_{stem}.csv"
    if df.empty or not path.exists():
        return df
    supplement = pd.read_csv(path, encoding="utf-8-sig", dtype={"target_race_id": str, "horse_id": str})
    if supplement.empty:
        return df
    key_cols = ["target_race_id", "horse_id"]
    if not set(key_cols).issubset(supplement.columns) or not set(key_cols).issubset(df.columns):
        return df
    copy_cols = [
        "market_gap_score",
        "market_adjusted_score",
        "market_adjusted_rank_in_race",
        "multidim_reason",
        "hidden_strength_rank_in_race",
        "hidden_strength_type",
        "hidden_strength_reason",
    ]
    keep = key_cols + [col for col in copy_cols if col in supplement.columns]
    if len(keep) <= len(key_cols):
        return df
    out = df.copy()
    sup = supplement[keep].drop_duplicates(key_cols, keep="first")
    out = out.merge(sup, on=key_cols, how="left", suffixes=("", "_v2_supplement"))
    for col in copy_cols:
        alt = f"{col}_v2_supplement"
        if alt not in out.columns:
            continue
        base = out[col] if col in out.columns else pd.Series([pd.NA] * len(out), index=out.index)
        needs = base.isna() | base.astype(str).str.strip().isin(["", "nan", "None"])
        has_alt = out[alt].notna() & ~out[alt].astype(str).str.strip().isin(["", "nan", "None"])
        out[col] = base.where(~(needs & has_alt), out[alt])
        out = out.drop(columns=[alt], errors="ignore")
    if "market_gap_score" in out.columns:
        out["market_gap_source"] = "missing"
        out.loc[pd.to_numeric(out["market_gap_score"], errors="coerce").notna(), "market_gap_source"] = "weekend_multidim_rank_v2"
    if "multidim_reason" in out.columns:
        out["multidim_reason_source"] = "missing"
        out.loc[out["multidim_reason"].fillna("").astype(str).str.strip().ne(""), "multidim_reason_source"] = "classic_or_v2_rank_csv"
    return out


def _join_estimated_market_from_win_odds(
    df: pd.DataFrame,
    *,
    start_date: str,
    end_date: str,
    shutuba_csv: Path,
    weekend_dir: Path,
) -> pd.DataFrame:
    if df.empty:
        return df
    stem = _stem(start_date, end_date)
    market_path = weekend_dir / f"estimated_market_from_win_odds_{stem}.csv"
    if market_path.exists():
        market = pd.read_csv(market_path, encoding="utf-8-sig", dtype={"race_id": str, "horse_no": str})
    else:
        market = build_estimated_market(start_date, end_date, shutuba_csv)
        weekend_dir.mkdir(parents=True, exist_ok=True)
        market.to_csv(market_path, index=False, encoding="utf-8-sig")
    if market.empty:
        out = df.copy()
        out["diagnosis_odds"] = pd.to_numeric(out.get("odds"), errors="coerce")
        out["diagnosis_popularity"] = pd.to_numeric(out.get("popularity"), errors="coerce")
        out["odds_source"] = out.get("odds_source", "missing")
        out["popularity_source"] = out.get("popularity_source", "missing")
        return out

    out = df.copy()
    out["target_race_id"] = out["target_race_id"].astype(str)
    out["horse_no_join"] = out.get("horse_no", pd.Series("", index=out.index)).map(_plain_horse_no)
    market = market.copy()
    market["race_id"] = market["race_id"].astype(str)
    market["horse_no_join"] = market["horse_no"].map(_plain_horse_no)
    keep = [
        "race_id",
        "horse_no_join",
        "win_odds",
        "real_popularity",
        "estimated_popularity",
        "diagnosis_popularity",
        "estimated_market_source",
        "estimated_market_provenance",
        "odds_source",
        "popularity_source",
    ]
    market_keyed = market[[col for col in keep if col in market.columns]].rename(
        columns={
            "win_odds": "estimated_market_win_odds",
            "real_popularity": "estimated_market_real_popularity",
            "estimated_popularity": "estimated_market_estimated_popularity",
            "diagnosis_popularity": "estimated_market_diagnosis_popularity",
            "estimated_market_source": "estimated_market_source",
            "estimated_market_provenance": "estimated_market_provenance",
            "odds_source": "estimated_market_odds_source",
            "popularity_source": "estimated_market_popularity_source",
        }
    )
    merged = out.merge(
        market_keyed,
        left_on=["target_race_id", "horse_no_join"],
        right_on=["race_id", "horse_no_join"],
        how="left",
    )
    base_odds = pd.to_numeric(merged.get("odds"), errors="coerce")
    base_popularity = pd.to_numeric(merged.get("popularity"), errors="coerce")
    win_odds = pd.to_numeric(merged.get("estimated_market_win_odds"), errors="coerce")
    real_popularity = pd.to_numeric(merged.get("estimated_market_real_popularity"), errors="coerce")
    estimated_popularity = pd.to_numeric(merged.get("estimated_market_estimated_popularity"), errors="coerce")
    estimated_diagnosis_popularity = pd.to_numeric(merged.get("estimated_market_diagnosis_popularity"), errors="coerce")

    merged["diagnosis_odds"] = base_odds.where(base_odds.notna(), win_odds)
    merged["diagnosis_popularity"] = base_popularity.where(
        base_popularity.notna(),
        real_popularity.where(real_popularity.notna(), estimated_diagnosis_popularity.where(estimated_diagnosis_popularity.notna(), estimated_popularity)),
    )
    # Downstream classic diagnosis reads odds/popularity. Fill only from real O1 win odds/provenanced popularity.
    merged["odds"] = base_odds.where(base_odds.notna(), win_odds)
    merged["popularity"] = base_popularity.where(base_popularity.notna(), merged["diagnosis_popularity"])

    odds_source = merged.get("odds_source", pd.Series("missing", index=merged.index)).fillna("missing").astype(str)
    odds_source_est = merged.get("estimated_market_odds_source", pd.Series("missing", index=merged.index)).fillna("missing").astype(str)
    pop_source = merged.get("popularity_source", pd.Series("missing", index=merged.index)).fillna("missing").astype(str)
    pop_source_est = merged.get("estimated_market_popularity_source", pd.Series("missing", index=merged.index)).fillna("missing").astype(str)
    merged["odds_source"] = odds_source.where(base_odds.notna(), odds_source_est)
    merged["popularity_source"] = pop_source.where(base_popularity.notna(), pop_source_est)
    merged["estimated_market_provenance"] = merged.get("estimated_market_provenance", "")
    merged = merged.loc[:, ~merged.columns.duplicated()].copy()
    return merged.drop(columns=["race_id", "horse_no_join"], errors="ignore")


def _load_plan_cache_from_prehtml(cache_path: Path) -> dict[str, dict[str, object]]:
    raw = json.loads(cache_path.read_text(encoding="utf-8"))
    plan_cache: dict[str, dict[str, object]] = {}
    for race_id, cached in raw.items():
        summary = pd.Series(cached.get("summary", {}))
        detail = pd.DataFrame(cached.get("detail", []))
        plan = _plan_from_dict(cached.get("plan", {}))
        if not detail.empty:
            if "race_id" not in detail.columns:
                detail["race_id"] = race_id
            if "target_race_id" not in detail.columns:
                detail["target_race_id"] = detail["race_id"].astype(str)
        plan_cache[str(race_id)] = {"summary": summary, "detail": detail, "plan": plan, "race_sub": detail}
    return plan_cache


def _build_classic_prehtml_artifacts(
    *,
    psql_url: str,
    classic_csv: Path,
    shutuba_csv: Path,
    candidate_csv: Path,
    start_date: str,
    end_date: str,
    diagnosis_simulations: int,
    longshot_normalization: str,
    weekend_dir: Path,
    stem: str,
) -> tuple[pd.DataFrame, dict[str, dict[str, object]], list[dict[str, object]], list[dict[str, object]], str]:
    engine = create_engine(psql_url)
    df = load_weekend_data(engine, classic_csv, _target_dates(start_date, end_date))
    df = merge_shutuba_data(df, shutuba_csv)
    df = _join_estimated_market_from_win_odds(
        df,
        start_date=start_date,
        end_date=end_date,
        shutuba_csv=shutuba_csv,
        weekend_dir=weekend_dir,
    )
    df = _join_v2_diagnostic_supplement(df, weekend_dir=weekend_dir, stem=stem)
    _write_diagnosis_input_debug(df)
    df = apply_weekend_diagnosis_pipeline(
        engine,
        df,
        diagnosis_simulations,
        longshot_normalization=longshot_normalization,
    )
    plan_cache = build_weekend_plan_cache(df, longshot_normalization=longshot_normalization)
    plans = build_weekend_plans(df, plan_cache)
    for plan in plans:
        plan["decision_source"] = "classic_prehtml_artifact"
    model_data = build_weekend_model_data(
        df,
        candidate_csv,
        plan_cache,
        longshot_normalization=longshot_normalization,
    )
    _write_prehtml_artifacts(plan_cache=plan_cache, plans=plans, weekend_dir=weekend_dir, stem=stem)
    return df, plan_cache, plans, model_data, "classic_prehtml_artifact"


def _payloads_from_prehtml(
    *,
    cache_path: Path,
    candidate_csv: Path,
) -> tuple[pd.DataFrame, dict[str, dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    plan_cache = _load_plan_cache_from_prehtml(cache_path)
    detail_frames = [cached["detail"] for cached in plan_cache.values() if isinstance(cached.get("detail"), pd.DataFrame)]
    df = pd.concat(detail_frames, ignore_index=True, sort=False) if detail_frames else pd.DataFrame()
    if "target_race_id" not in df.columns and "race_id" in df.columns:
        df["target_race_id"] = df["race_id"].astype(str)
    plans = build_weekend_plans(df, plan_cache)
    for plan in plans:
        plan["decision_source"] = "classic_prehtml_artifact"
    model_data = build_weekend_model_data(df, candidate_csv, plan_cache)
    return df, plan_cache, plans, model_data


def _generated_payloads(df: pd.DataFrame, candidate_csv: Path) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    plan_cache = _build_classic_diagnosis_plan_cache(df)
    plans = build_weekend_plans(df, plan_cache)
    _enrich_plans_with_trace(plans, plan_cache)
    for plan in plans:
        plan["decision_source"] = "classic_diagnosis_artifact"
    model_data = build_weekend_model_data(df, candidate_csv, plan_cache)
    return plans, model_data


def _write_consensus_outputs(
    *,
    df: pd.DataFrame,
    model_data: list[dict[str, object]],
    weekend_dir: Path,
    stem: str,
) -> tuple[Path, Path, Path, int, int, int]:
    race_df, horse_df, ticket_df = _build_current_consensus_tables(df, model_data)
    race_path = weekend_dir / f"classic_consensus_race_{stem}.csv"
    horse_path = weekend_dir / f"classic_consensus_horse_support_{stem}.csv"
    ticket_path = weekend_dir / f"classic_consensus_ticket_overlap_{stem}.csv"
    race_df.to_csv(race_path, index=False, encoding="utf-8-sig")
    horse_df.to_csv(horse_path, index=False, encoding="utf-8-sig")
    ticket_df.to_csv(ticket_path, index=False, encoding="utf-8-sig")
    return race_path, horse_path, ticket_path, len(race_df), len(horse_df), len(ticket_df)


def main() -> int:
    args = parse_args()
    _load_dotenv()
    stem = _stem(args.start_date, args.end_date)
    weekend_dir = Path(args.weekend_dir)
    weekend_dir.mkdir(parents=True, exist_ok=True)
    rank_csv = Path(args.rank_csv) if args.rank_csv else weekend_dir / f"weekend_multidim_rank_v2_{stem}.csv"
    classic_csv = Path(args.classic_csv) if args.classic_csv else Path(f"reports/weekend/weekend_multidim_rank_{stem}.csv")
    if not classic_csv.exists() and not args.classic_csv:
        classic_csv = Path(DEFAULT_CSV)
    shutuba_csv = Path(args.classic_shutuba_csv) if args.classic_shutuba_csv else Path(f"reports/weekend/weekend_shutuba_{stem}.csv")
    if not shutuba_csv.exists() and not args.classic_shutuba_csv:
        shutuba_csv = Path(DEFAULT_SHUTUBA_CSV)
    candidate_csv = Path(args.candidate_csv)
    plans_path = weekend_dir / f"classic_plans_payload_{stem}.json"
    model_path = weekend_dir / f"classic_model_data_{stem}.json"
    meta_path = weekend_dir / f"classic_payload_metadata_{stem}.json"
    race_summary_path, horse_detail_path, plan_cache_path = _prehtml_paths(weekend_dir, stem)

    if args.bootstrap_from_html and not args.allow_bootstrap_from_html:
        raise RuntimeError("--bootstrap-from-html is debug-only and requires --allow-bootstrap-from-html")
    source = "classic_prehtml_artifact"
    bootstrap_from_html = False
    if plan_cache_path.exists() and not args.force_prehtml:
        df, _plan_cache, plans, model_data = _payloads_from_prehtml(cache_path=plan_cache_path, candidate_csv=candidate_csv)
    elif args.bootstrap_from_html:
        df = _read_rank_csv(rank_csv, args.start_date, args.end_date)
        plans, model_data, html_path = _load_from_html(stem, args.classic_html)
        source = f"debug_bootstrap_from_html:{html_path}"
        bootstrap_from_html = True
    elif args.allow_generated_from_rank:
        df = _read_rank_csv(rank_csv, args.start_date, args.end_date)
        plans, model_data = _generated_payloads(df, candidate_csv)
        source = "generated_from_classic_functions"
    else:
        df, _plan_cache, plans, model_data, source = _build_classic_prehtml_artifacts(
            psql_url=args.psql_url or os.getenv("PSQL_URL") or os.getenv("DATABASE_URL") or DEFAULT_PSQL_URL,
            classic_csv=classic_csv,
            shutuba_csv=shutuba_csv,
            candidate_csv=candidate_csv,
            start_date=args.start_date,
            end_date=args.end_date,
            diagnosis_simulations=args.diagnosis_simulations,
            longshot_normalization=args.longshot_normalization,
            weekend_dir=weekend_dir,
            stem=stem,
        )
    _write_json_list(plans_path, plans)
    _write_json_list(model_path, model_data)

    race_path, horse_path, ticket_path, race_rows, horse_rows, ticket_rows = _write_consensus_outputs(
        df=df,
        model_data=model_data,
        weekend_dir=weekend_dir,
        stem=stem,
    )
    meta = {
        "run_at": pd.Timestamp.now().isoformat(),
        "start_date": args.start_date,
        "end_date": args.end_date,
        "classic_payload_source": source,
        "bootstrap_from_html": bootstrap_from_html,
        "classic_plans_payload_path": str(plans_path),
        "classic_model_data_path": str(model_path),
        "classic_consensus_race_path": str(race_path),
        "classic_consensus_horse_support_path": str(horse_path),
        "classic_consensus_ticket_overlap_path": str(ticket_path),
        "classic_diagnosis_race_summary_path": str(race_summary_path),
        "classic_diagnosis_horse_detail_path": str(horse_detail_path),
        "classic_plan_cache_path": str(plan_cache_path),
        "classic_csv": str(classic_csv),
        "classic_shutuba_csv": str(shutuba_csv),
        "classic_plans_payload_rows": len(plans),
        "classic_model_data_rows": len(model_data),
        "classic_model_data_total_bets": int(
            sum(len(race.get("bets", []) or []) for model in model_data for race in model.get("races", []) or [])
        ),
        "classic_consensus_race_count": race_rows,
        "classic_consensus_horse_count": horse_rows,
        "classic_consensus_ticket_count": ticket_rows,
        "longshot_normalization": args.longshot_normalization,
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"rank_csv={rank_csv}")
    print(f"classic_csv={classic_csv}")
    print(f"classic_shutuba_csv={shutuba_csv}")
    print(f"classic_plans_payload={plans_path} rows={len(plans)} source={source}")
    print(f"classic_model_data={model_path} rows={len(model_data)} source={source}")
    print(f"classic_consensus_race={race_path} rows={race_rows}")
    print(f"classic_consensus_horse_support={horse_path} rows={horse_rows}")
    print(f"classic_consensus_ticket_overlap={ticket_path} rows={ticket_rows}")
    print(f"classic_diagnosis_race_summary={race_summary_path} exists={race_summary_path.exists()}")
    print(f"classic_diagnosis_horse_detail={horse_detail_path} exists={horse_detail_path.exists()}")
    print(f"classic_plan_cache={plan_cache_path} exists={plan_cache_path.exists()}")
    print(f"classic_payload_metadata={meta_path} bootstrap_from_html={bootstrap_from_html}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
