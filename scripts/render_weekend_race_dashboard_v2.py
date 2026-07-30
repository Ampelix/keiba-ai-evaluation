#!/usr/bin/env python3
from __future__ import annotations

import argparse
import html
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.weekend_dashboard.config import default_config
from src.weekend_dashboard.io.csv_io import read_csv
import pandas as pd
from sqlalchemy import create_engine

from scripts.render_weekend_race_dashboard import (
    DEFAULT_CANDIDATE_CSV,
    DEFAULT_PSQL_URL,
    apply_weekend_diagnosis_pipeline,
    apply_weekend_reference_algorithms,
    infer_race_class,
    race_label,
    render_html,
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Render weekend race dashboard V2.")
    ap.add_argument("--start-date", default="2026-05-30")
    ap.add_argument("--end-date", default="2026-05-31")
    ap.add_argument("--csv", type=Path, default=None)
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--static-output", type=Path, default=None)
    ap.add_argument("--static", action="store_true")
    ap.add_argument("--title", default="今週末レースビュー V2")
    ap.add_argument("--psql-url", default=DEFAULT_PSQL_URL)
    ap.add_argument("--candidate-csv", type=Path, default=Path(DEFAULT_CANDIDATE_CSV))
    ap.add_argument("--diagnosis-simulations", type=int, default=3000)
    ap.add_argument("--longshot-normalization", choices=["current_sum", "clipped_sum"], default="clipped_sum")
    ap.add_argument("--skip-diagnosis-pipeline", action="store_true")
    ap.add_argument("--skip-reference-algorithms", action="store_true")
    ap.add_argument(
        "--fast",
        action="store_true",
        help="Skip DB-backed diagnosis/reference enrichment and render from existing weekend CSVs only.",
    )
    ap.add_argument("--fast-manifest", type=Path, default=Path("outputs/weekend/fast_run_manifest.json"))
    ap.add_argument(
        "--fast-debug-output",
        type=Path,
        default=None,
        help="Optional debug/simple fast HTML output. Normal outputs keep the legacy render_html view.",
    )
    ap.add_argument(
        "--allow-old-diagnosis-fallback",
        action="store_true",
        help="Debug only: allow renderer-time old diagnosis bet/summary regeneration when CSV artifacts are missing.",
    )
    return ap.parse_args()


def normalize_v2_for_weekend_view(df):
    out = df.copy()
    if "target_race_id" not in out.columns and "race_id" in out.columns:
        out["target_race_id"] = out["race_id"]
    if "race_id" not in out.columns and "target_race_id" in out.columns:
        out["race_id"] = out["target_race_id"]
    if "race_name" not in out.columns:
        out["race_name"] = out.get("race", "")
    if "race_class" not in out.columns:
        out["race_class"] = out["race_name"].map(infer_race_class)
    if "race_label" not in out.columns:
        out["race_label"] = out.apply(
            lambda row: race_label(row.get("target_race_id", ""), row.get("race_date", ""), row.get("race_name", row.get("race", ""))),
            axis=1,
        )

    aliases = {
        "multidim_rank": ["pure_rank_in_race", "market_adjusted_rank_in_race"],
        "multidim_score": ["pure_rank_score", "market_adjusted_score"],
        "combined_score": ["combined_score", "pure_rank_score", "market_adjusted_score"],
        "strength_score": ["strength_deviation", "pure_rank_score"],
        "absolute_time_field_score": ["race_absolute_time_field_deviation"],
        "combined_rank_in_race": ["combined_rank_in_race", "pure_rank_in_race", "market_adjusted_rank_in_race"],
        "general_rank_in_race": ["pure_rank_in_race", "market_adjusted_rank_in_race"],
        "time_field_rank_in_race": ["pure_rank_in_race", "market_adjusted_rank_in_race"],
        "recommendation_type": ["recommendation_type", "first_pass_label"],
        "multidim_reason": ["v2_explanation", "risk_rule_trace"],
    }
    for target, sources in aliases.items():
        if target in out.columns:
            continue
        for source in sources:
            if source in out.columns:
                out[target] = out[source]
                break

    if "actual_finish_position" not in out.columns:
        out["actual_finish_position"] = ""
    if "race_no" not in out.columns and "target_race_id" in out.columns:
        out["race_no"] = out["target_race_id"].astype(str).str[-2:]
    return out


def _fill_race_dates_from_artifacts(df: pd.DataFrame, cfg, start_date: str, end_date: str) -> pd.DataFrame:
    out = df.copy()
    out["target_race_id"] = out["target_race_id"].astype(str)
    meta_frames: list[pd.DataFrame] = []
    for path in [
        Path(f"outputs/weekend/classic_diagnosis_race_summary_{cfg.stem}.csv"),
        Path(f"outputs/weekend/race_classification_v1_{cfg.stem}.csv"),
        cfg.legacy_shutuba_csv,
    ]:
        if not path.exists():
            continue
        meta = read_csv(path)
        race_col = "target_race_id" if "target_race_id" in meta.columns else "race_id" if "race_id" in meta.columns else ""
        if not race_col:
            continue
        cols = [race_col]
        for col in ["race_date", "race_name"]:
            if col in meta.columns:
                cols.append(col)
        if len(cols) == 1:
            continue
        meta = meta[cols].drop_duplicates(race_col).rename(columns={race_col: "target_race_id"})
        meta["target_race_id"] = meta["target_race_id"].astype(str)
        meta_frames.append(meta)

    for meta in meta_frames:
        out = out.merge(meta, on="target_race_id", how="left", suffixes=("", "_meta_fill"))
        for col in ["race_date", "race_name"]:
            alt = f"{col}_meta_fill"
            if alt not in out.columns:
                continue
            base = out[col].fillna("").astype(str).str.strip() if col in out.columns else pd.Series("", index=out.index)
            bad = base.eq("") | base.str.lower().isin(["nan", "nat", "none"])
            if col in out.columns:
                out[col] = out[col].where(~bad, out[alt])
            else:
                out[col] = out[alt]
            out = out.drop(columns=[alt], errors="ignore")

    parsed = pd.to_datetime(out.get("race_date"), errors="coerce")
    missing = parsed.isna()
    if missing.any():
        race_ids = out.loc[missing, "target_race_id"].astype(str)
        day_codes = sorted(race_ids.str.slice(8, 10).dropna().unique().tolist())
        target_dates = pd.date_range(start_date, end_date, freq="D").strftime("%Y-%m-%d").tolist()
        day_map = {code: target_dates[i] for i, code in enumerate(day_codes) if i < len(target_dates)}
        out.loc[missing, "race_date"] = race_ids.str.slice(8, 10).map(day_map)

    out["race_date"] = pd.to_datetime(out.get("race_date"), errors="coerce").dt.strftime("%Y-%m-%d").fillna("")
    out["race_label"] = out.apply(
        lambda row: race_label(row.get("target_race_id", ""), row.get("race_date", ""), row.get("race_name", row.get("race", ""))),
        axis=1,
    )
    return out


def write_weekend_view_html(df, output: Path, title: str, candidate_csv: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_html(normalize_v2_for_weekend_view(df), title, candidate_csv), encoding="utf-8")


def write_html_text(output: Path, html_text: str) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html_text, encoding="utf-8")


def _fast_clean(value: object, default: str = "") -> str:
    if value is None or pd.isna(value):
        return default
    text = str(value).strip()
    return text if text and text.lower() not in {"nan", "none"} else default


def _normalize_horse_no(value: object) -> str:
    text = _fast_clean(value, "")
    if not text:
        return ""
    try:
        return str(int(float(text)))
    except Exception:
        digits = re.sub(r"\D", "", text)
        return str(int(digits)) if digits else text


def _normalize_ticket_key(value: object) -> str:
    text = _fast_clean(value, "")
    if not text:
        return ""
    parts = [_normalize_horse_no(part) for part in re.split(r"[-,\s]+", text) if _fast_clean(part, "")]
    parts = [part for part in parts if part]
    return "-".join(parts) if parts else text


def _fast_table(df: pd.DataFrame, cols: list[str], *, limit: int | None = None) -> str:
    if df.empty:
        return "<p class='muted'>データがありません。</p>"
    view = df[[c for c in cols if c in df.columns]].copy()
    if limit is not None:
        view = view.head(limit)
    return view.fillna("").to_html(index=False, escape=True, classes="table dashboard-table", border=0)


def _fast_distribution_table(name: str, values: pd.Series) -> str:
    counts = values.fillna("").astype(str).replace("", "未設定").value_counts().reset_index()
    counts.columns = ["value", "count"]
    return f"<h3>{html.escape(name)}</h3>{_fast_table(counts, ['value', 'count'])}"


def _fast_norm_no(value: object) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    try:
        return str(int(float(text)))
    except ValueError:
        digits = re.sub(r"\D", "", text)
        return str(int(digits)) if digits else text


def _fast_weekend_stem(out: pd.DataFrame) -> str:
    start_date = str(out.attrs.get("start_date", "") or "").strip()
    end_date = str(out.attrs.get("end_date", "") or "").strip()
    if start_date and end_date:
        return f"{start_date}_{end_date}"
    dates = pd.to_datetime(out.get("race_date"), errors="coerce").dropna()
    if dates.empty:
        return "unknown_unknown"
    return f"{dates.min().strftime('%Y-%m-%d')}_{dates.max().strftime('%Y-%m-%d')}"


def _fast_read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, dtype=str, encoding="utf-8-sig")


def _fast_horse_support(bets: pd.DataFrame, prefix: str) -> pd.DataFrame:
    if bets.empty or "horse_numbers" not in bets.columns:
        return pd.DataFrame(columns=["race_id", "horse_no_norm"])
    rows: list[dict[str, object]] = []
    for _, row in bets.iterrows():
        race_id = str(row.get("race_id", ""))
        nums = [_fast_norm_no(v) for v in str(row.get("horse_numbers", "")).replace(",", "-").split("-")]
        nums = [n for n in nums if n]
        for num in nums:
            out = row.to_dict()
            out["race_id"] = race_id
            out["horse_no_norm"] = num
            rows.append(out)
    if not rows:
        return pd.DataFrame(columns=["race_id", "horse_no_norm"])
    exploded = pd.DataFrame(rows)
    if "reduce_reason" not in exploded.columns:
        exploded["reduce_reason"] = ""
    if "ticket" not in exploded.columns:
        exploded["ticket"] = ""
    original = pd.to_numeric(exploded.get("original_stake", pd.Series(0.0, index=exploded.index)), errors="coerce").fillna(0.0)
    if "adjusted_stake" in exploded.columns:
        adjusted_source = exploded["adjusted_stake"]
    elif "final_recommended_stake" in exploded.columns:
        adjusted_source = exploded["final_recommended_stake"]
    else:
        adjusted_source = original
    adjusted = pd.to_numeric(adjusted_source, errors="coerce").fillna(original)
    exploded["_original"] = original
    exploded["_adjusted"] = adjusted
    status = exploded.get("action_status", exploded.get("filter_status", pd.Series("", index=exploded.index))).fillna("").astype(str)
    exploded["_is_reduced"] = status.eq("減額") | (adjusted < original)
    skip_source = exploded["skip_if_v2_cut_stake"] if "skip_if_v2_cut_stake" in exploded.columns else pd.Series(1, index=exploded.index)
    exploded["_is_removed"] = status.isin(["除外", "除外候補"]) | pd.to_numeric(skip_source, errors="coerce").fillna(1).eq(0)
    grouped = (
        exploded.groupby(["race_id", "horse_no_norm"], dropna=False)
        .agg(
            ticket_count=("horse_no_norm", "size"),
            original_stake=("_original", "sum"),
            adjusted_stake=("_adjusted", "sum"),
            reduced_count=("_is_reduced", "sum"),
            removed_count=("_is_removed", "sum"),
            sample_tickets=("ticket", lambda s: " / ".join(s.dropna().astype(str).head(5))),
            reasons=("reduce_reason", lambda s: " / ".join(sorted({x for x in s.dropna().astype(str) if x and x != "nan"})[:5])),
        )
        .reset_index()
    )
    rename = {
        "ticket_count": f"{prefix}_ticket_count",
        "original_stake": f"{prefix}_original_stake",
        "adjusted_stake": f"{prefix}_adjusted_stake",
        "reduced_count": f"{prefix}_reduced_count",
        "removed_count": f"{prefix}_removed_count",
        "sample_tickets": f"{prefix}_sample_tickets",
        "reasons": f"{prefix}_reasons",
    }
    return grouped.rename(columns=rename)


def _fast_race_bet_summary(bets: pd.DataFrame) -> pd.DataFrame:
    if bets.empty:
        return pd.DataFrame()
    frame = bets.copy()
    if "race_action_type" not in frame.columns:
        frame["race_action_type"] = ""
    frame["original_stake_num"] = pd.to_numeric(frame.get("original_stake", pd.Series(0.0, index=frame.index)), errors="coerce").fillna(0.0)
    if "adjusted_stake" in frame.columns:
        adjusted_source = frame["adjusted_stake"]
    elif "final_recommended_stake" in frame.columns:
        adjusted_source = frame["final_recommended_stake"]
    else:
        adjusted_source = frame["original_stake_num"]
    frame["adjusted_stake_num"] = pd.to_numeric(adjusted_source, errors="coerce").fillna(frame["original_stake_num"])
    status = frame.get("action_status", frame.get("filter_status", pd.Series("", index=frame.index))).fillna("").astype(str)
    frame["_reduced"] = status.eq("減額") | (frame["adjusted_stake_num"] < frame["original_stake_num"])
    skip_source = frame["skip_if_v2_cut_stake"] if "skip_if_v2_cut_stake" in frame.columns else pd.Series(1, index=frame.index)
    frame["_removed"] = status.isin(["除外", "除外候補"]) | pd.to_numeric(skip_source, errors="coerce").fillna(1).eq(0)
    return (
        frame.groupby(["race_id", "race_label"], dropna=False)
        .agg(
            bet_count=("race_id", "size"),
            original_stake=("original_stake_num", "sum"),
            adjusted_stake=("adjusted_stake_num", "sum"),
            reduced_count=("_reduced", "sum"),
            removed_count=("_removed", "sum"),
            remain_count=("_removed", lambda s: int((~s).sum())),
            race_action_type=("race_action_type", "first"),
        )
        .reset_index()
    )


def _fast_manifest_html(manifest: dict[str, object]) -> str:
    if not manifest:
        return "<p class='muted'>fast_run_manifest.json は未読込です。</p>"
    rows = []
    for item in manifest.get("used_csvs", []):
        if not isinstance(item, dict):
            continue
        rows.append(
            {
                "path": item.get("path", ""),
                "exists": item.get("exists", ""),
                "modified_time": item.get("modified_time", ""),
                "row_count": item.get("row_count", ""),
                "race_id_range": f"{item.get('race_id_min', '')}..{item.get('race_id_max', '')}",
                "date_range": f"{item.get('date_min', '')}..{item.get('date_max', '')}",
                "warnings": " / ".join(item.get("warnings", [])) if isinstance(item.get("warnings", []), list) else item.get("warnings", ""),
            }
        )
    warnings = manifest.get("warnings", [])
    warnings_html = ""
    if warnings:
        warnings_html = "<div class='notice-panel'><strong>CSV警告</strong><br>" + "<br>".join(html.escape(str(w)) for w in warnings) + "</div>"
    meta = pd.DataFrame(
        [
            {"item": "run_at", "value": manifest.get("run_at", "")},
            {"item": "rebuild", "value": manifest.get("rebuild", "")},
            {"item": "target_race_count", "value": manifest.get("target_race_count", "")},
            {"item": "target_horse_count", "value": manifest.get("target_horse_count", "")},
            {"item": "sanity_check_result", "value": manifest.get("sanity_check_result", "")},
        ]
    )
    return (
        "<div class='manifest-block'>"
        "<h2>fast run manifest</h2>"
        "<p class='muted'>このHTMLが参照したCSVと更新時刻です。古いCSV混入防止用の追跡情報です。</p>"
        f"{_fast_table(meta, ['item', 'value'])}"
        f"{_fast_table(pd.DataFrame(rows), ['path', 'exists', 'modified_time', 'row_count', 'race_id_range', 'date_range', 'warnings'])}"
        f"{warnings_html}"
        "</div>"
    )


def render_fast_html(df: pd.DataFrame, title: str, fast_manifest: dict[str, object] | None = None) -> str:
    source_attrs = dict(df.attrs)
    out = df.copy()
    out["race_date"] = pd.to_datetime(out.get("race_date"), errors="coerce").dt.strftime("%Y-%m-%d").fillna("")
    old_model_v2 = source_attrs.get("old_model_v2", {})
    if fast_manifest is None:
        fast_manifest = source_attrs.get("fast_manifest", {})
    bet_details = list(old_model_v2.get("bet_details", []))
    bet_source = html.escape(str(old_model_v2.get("bet_detail_source", "")))
    stem = _fast_weekend_stem(out)
    weekend_base = Path("outputs/weekend")
    fluid_path = weekend_base / f"weekend_fluid_trio_bet_details_{stem}.csv"
    old_bet_path = weekend_base / f"weekend_old_model_v2_bet_level_{stem}.csv"
    fluid_bets = _fast_read_csv(fluid_path)
    old_bets_full = _fast_read_csv(old_bet_path)
    if not old_bets_full.empty:
        if "action_status" not in old_bets_full.columns and "filter_status" in old_bets_full.columns:
            old_bets_full["action_status"] = old_bets_full["filter_status"].replace({"除外候補": "除外"})
        if "adjusted_stake" not in old_bets_full.columns and "reduce_if_weak_v2_stake" in old_bets_full.columns:
            old_bets_full["adjusted_stake"] = old_bets_full["reduce_if_weak_v2_stake"]
        bet_details = old_bets_full.to_dict(orient="records")
        bet_source = html.escape(str(old_bet_path))

    summary_rows: list[dict[str, object]] = []
    for race_id, sub in out.groupby("target_race_id", sort=False):
        sub = sub.copy()
        top = sub.sort_values(["multidim_rank", "multidim_score"], ascending=[True, False]).iloc[0]
        action_type = _fast_clean(top.get("race_action_type"), "")
        old_type = _fast_clean(top.get("race_type"), "diagnosis_unavailable")
        display_type = action_type or (old_type if old_type not in {"判断不能型", "diagnosis_unavailable"} else old_type)
        buy_decision = _fast_clean(top.get("buy_decision"), "fast診断省略")
        baseline_count = pd.to_numeric(top.get("old_model_baseline_bet_count"), errors="coerce")
        reduce_stake = pd.to_numeric(top.get("reduce_if_weak_v2_stake"), errors="coerce")
        removed_count = pd.to_numeric(top.get("skip_if_v2_cut_removed_bet_count"), errors="coerce")
        if buy_decision == "買い":
            final_status = "本線"
        elif pd.notna(reduce_stake) and float(reduce_stake) > 0:
            final_status = "減額候補"
        elif pd.notna(removed_count) and float(removed_count) > 0:
            final_status = "除外候補"
        elif pd.notna(baseline_count) and float(baseline_count) > 0:
            final_status = "旧モデル+V2候補あり"
        elif action_type and action_type != "watch_only":
            final_status = "action候補あり"
        else:
            final_status = "完全見送り"
        summary_rows.append(
            {
                "race_date": _fast_clean(top.get("race_date")),
                "race_id": str(race_id),
                "race_name": _fast_clean(top.get("race_name")),
                "old_diagnosis_type": old_type,
                "action_race_type": action_type,
                "display_race_type": display_type,
                "final_display_status": final_status,
                "旧診断Decision": buy_decision,
                "最終表示Status": final_status,
                "old_model_baseline_bet_count": baseline_count,
                "reduce_if_weak_v2_stake": reduce_stake,
                "skip_if_v2_cut_removed_bet_count": removed_count,
                "core_candidate_count": int(sub.get("is_core_candidate", pd.Series(False, index=sub.index)).fillna(False).astype(str).str.lower().isin(["true", "1"]).sum()),
                "cut_candidate_count": int(sub.get("is_cut_candidate", pd.Series(False, index=sub.index)).fillna(False).astype(str).str.lower().isin(["true", "1"]).sum()),
            }
        )
    summary = pd.DataFrame(summary_rows)
    score_cols = [
        "race_date",
        "target_race_id",
        "race_name",
        "horse_no",
        "horse_name",
        "popularity",
        "odds",
        "multidim_rank",
        "multidim_score",
        "model_win_prob",
        "model_top3_prob",
        "pure_rank_in_race",
        "pure_rank_score",
        "market_adjusted_rank_in_race",
        "market_adjusted_score",
        "probability_block_score",
        "market_gap_score",
        "risk_score",
        "horse_action_label",
        "action_confidence",
        "action_value_level",
        "action_risk_level",
        "action_reason_1",
    ]
    score_view = out[[c for c in score_cols if c in out.columns]].copy()
    score_view["horse_no_norm"] = score_view.get("horse_no", "").map(_fast_norm_no) if "horse_no" in score_view.columns else ""
    comparison = score_view.copy()
    comparison = comparison.rename(columns={"target_race_id": "race_id"})
    for support in [
        _fast_horse_support(fluid_bets, "fluid"),
        _fast_horse_support(old_bets_full, "old_model_v2"),
    ]:
        if not support.empty:
            comparison["race_id"] = comparison["race_id"].astype(str)
            comparison["horse_no_norm"] = comparison["horse_no_norm"].astype(str)
            support["race_id"] = support["race_id"].astype(str)
            support["horse_no_norm"] = support["horse_no_norm"].astype(str)
            comparison = comparison.merge(support, on=["race_id", "horse_no_norm"], how="left")
    for col in [
        "fluid_ticket_count",
        "old_model_v2_ticket_count",
        "old_model_v2_reduced_count",
        "old_model_v2_removed_count",
    ]:
        if col not in comparison.columns:
            comparison[col] = 0
        comparison[col] = pd.to_numeric(comparison[col], errors="coerce").fillna(0).astype(int)
    comparison["v2_top5"] = pd.to_numeric(comparison.get("pure_rank_in_race"), errors="coerce").le(5)
    action_label = comparison.get("horse_action_label", pd.Series("", index=comparison.index)).fillna("").astype(str)
    comparison["support_model_count"] = (
        comparison["v2_top5"].astype(int)
        + action_label.isin(["core", "partner", "thin_pick"]).astype(int)
        + comparison["fluid_ticket_count"].gt(0).astype(int)
        + comparison["old_model_v2_ticket_count"].gt(0).astype(int)
    )
    comparison["model_disagreement"] = ""
    comparison.loc[comparison["old_model_v2_ticket_count"].gt(0) & action_label.eq("cut"), "model_disagreement"] = "旧モデル買い目あり / action cut"
    comparison.loc[comparison["old_model_v2_ticket_count"].gt(0) & comparison["v2_top5"].eq(False), "model_disagreement"] = comparison["model_disagreement"].where(
        comparison["model_disagreement"].eq(""),
        comparison["model_disagreement"] + " / ",
    ) + "旧モデル買い目あり / V2 top5外"
    composite = comparison[
        comparison["support_model_count"].ge(2)
        | comparison["old_model_v2_reduced_count"].gt(0)
        | comparison["old_model_v2_removed_count"].gt(0)
        | comparison["model_disagreement"].astype(str).ne("")
    ].copy()
    composite = composite.sort_values(["race_id", "support_model_count", "old_model_v2_ticket_count"], ascending=[True, False, False])
    old_race_summary = _fast_race_bet_summary(old_bets_full)
    fluid_race_summary = _fast_race_bet_summary(fluid_bets)
    detail_cols = [
        "race_date",
        "target_race_id",
        "race_name",
        "horse_no",
        "horse_name",
        "popularity",
        "odds",
        "multidim_rank",
        "multidim_score",
        "pure_rank_in_race",
        "horse_action_label",
        "action_confidence",
        "action_value_level",
        "action_risk_level",
        "action_reason_1",
        "action_rule_trace",
        "is_core_candidate",
        "is_partner_candidate",
        "is_cut_candidate",
    ]
    bet_df = pd.DataFrame(bet_details)
    bet_preview = _fast_table(
        bet_df,
        [
            "race_id",
            "race_label",
            "filter_name",
            "bet_type",
            "ticket",
            "horse_numbers",
            "original_stake",
            "adjusted_stake",
            "action_status",
            "reduce_reason",
            "horse_action_labels",
            "pure_rank_max",
            "race_action_type",
        ],
        limit=None,
    )
    dist_html = "\n".join(
        [
            _fast_distribution_table("old_diagnosis_type_distribution", summary["old_diagnosis_type"]),
            _fast_distribution_table("action_race_type_distribution", summary["action_race_type"]),
            _fast_distribution_table("display_race_type_distribution", summary["display_race_type"]),
            _fast_distribution_table("final_display_status_distribution", summary["final_display_status"]),
        ]
    )
    return f"""<!doctype html>
<html lang="ja">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(title)} fast</title>
  <style>
    body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","Noto Sans JP",sans-serif; background:#f6f7f9; color:#111827; }}
    header, main {{ max-width:1480px; margin:0 auto; padding:20px; }}
    header {{ background:#fff; border-bottom:1px solid #d9dee8; max-width:none; }}
    .panel {{ background:#fff; border:1px solid #d9dee8; border-radius:8px; padding:16px; margin:14px 0; }}
    .notice-panel {{ background:#fff7ed; border:1px solid #fed7aa; border-radius:8px; padding:12px; margin:12px 0; }}
    .tabs {{ display:flex; flex-wrap:wrap; gap:8px; margin:12px 0; }}
    .tab {{ border:1px solid #cbd5e1; background:#fff; border-radius:6px; padding:8px 12px; }}
    .table {{ width:100%; border-collapse:collapse; font-size:13px; }}
    .table th,.table td {{ border-bottom:1px solid #e5e7eb; padding:6px 8px; text-align:left; vertical-align:top; }}
    .table th {{ background:#eef2f7; }}
    .table-wrap {{ overflow:auto; }}
    .two-col {{ display:grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap:14px; }}
    .muted {{ color:#667085; }}
    @media (max-width: 980px) {{ .two-col {{ grid-template-columns: 1fr; }} }}
  </style>
</head>
<body>
<header>
  <h1>{html.escape(title)} fast</h1>
  <p class="muted">fast render: 既存の週末予想CSV / action layer / 旧fluid+V2買い目CSVだけを使います。DB-backed診断、What-if、距離補正、pattern-pace補正、過去検証の大量表示は省略し、複合判断は今週末CSVの横持ちJOINで表示します。</p>
  {_fast_manifest_html(fast_manifest)}
</header>
<main>
  <div class="tabs">
    <button class="tab">比較</button>
    <button class="tab">旧モデル+V2減額</button>
    <button class="tab">旧診断買い目</button>
    <button class="tab">モデル別</button>
    <button class="tab">複合判断</button>
    <button class="tab">WIN5</button>
    <button class="tab">改善適用</button>
  </div>
  <div class="notice-panel">旧診断Decisionが見送りでも、最終表示Statusが完全見送りとは限りません。fastでは旧診断Decisionと最終表示Statusを分け、主表示は action layer型 / display_race_type を優先します。</div>
  <section class="panel">
    <h2>比較</h2>
    <p class="muted">旧診断型 / action layer型 / action水準 / display_race_type / final_display_status を分離表示します。</p>
    {dist_html}
    <div class="table-wrap">{_fast_table(summary, ['race_date','race_id','race_name','old_diagnosis_type','action_race_type','display_race_type','final_display_status','旧診断Decision','最終表示Status','old_model_baseline_bet_count','reduce_if_weak_v2_stake','skip_if_v2_cut_removed_bet_count','core_candidate_count','cut_candidate_count'])}</div>
  </section>
  <section class="panel">
    <h2>モデル別スコア予想</h2>
    <p class="muted">V2 multidim rank / model_win_prob / model_top3_prob / pure rank / action layer を既存CSVから表示します。</p>
    <div class="table-wrap">{_fast_table(score_view, score_cols, limit=None)}</div>
  </section>
  <section class="panel">
    <h2>モデル別比較</h2>
    <p class="muted">race_id / horse_number / horse_name 単位で V2, fluid, old_model_v2, action_layer の評価と支持を横並び表示します。</p>
    <div class="table-wrap">{_fast_table(comparison, ['race_date','race_id','race_name','horse_no','horse_name','popularity','odds','multidim_rank','multidim_score','model_win_prob','model_top3_prob','pure_rank_in_race','horse_action_label','action_confidence','fluid_ticket_count','fluid_sample_tickets','old_model_v2_ticket_count','old_model_v2_adjusted_stake','old_model_v2_reduced_count','old_model_v2_removed_count','old_model_v2_reasons','support_model_count','model_disagreement'], limit=None)}</div>
  </section>
  <section class="panel">
    <h2>モデル別買い目予想</h2>
    <p class="muted">weekend_fluid_trio_bet_details と weekend_old_model_v2_bet_level を表示します。旧診断買い目CSVが未生成の場合は未生成として扱います。</p>
    <div class="two-col">
      <div>
        <h3>fluid trio bets</h3>
        <p class="muted">{html.escape(str(fluid_path))} / rows={len(fluid_bets)}</p>
        <div class="table-wrap">{_fast_table(fluid_bets, ['race_id','race_label','race_date','bet_type','ticket','horse_numbers','original_stake','recipe_name','trial','confidence_score','pure_rank_values','pure_rank_max'], limit=None)}</div>
      </div>
      <div>
        <h3>old_model_v2 bet level</h3>
        <p class="muted">{bet_source} / rows={len(old_bets_full)}</p>
        <div class="table-wrap">{_fast_table(old_bets_full, ['race_id','race_label','race_date','bet_type','ticket','horse_numbers','original_stake','adjusted_stake','reduce_if_weak_v2_stake','skip_if_v2_cut_stake','boost_if_v2_core_stake','final_recommended_stake','filter_status','action_status','reduce_reason','horse_action_labels','pure_rank_values','pure_rank_max','race_action_type'], limit=None)}</div>
      </div>
    </div>
  </section>
  <section class="panel">
    <h2>旧モデル+V2減額</h2>
    <p class="muted">除外 / 減額 / 残し をrace別に確認します。明細データソース: `{bet_source}`。</p>
    <h3>race別サマリ</h3>
    <div class="table-wrap">{_fast_table(old_race_summary, ['race_id','race_label','bet_count','original_stake','adjusted_stake','reduced_count','removed_count','remain_count','race_action_type'], limit=None)}</div>
    <h3>race別買い目明細</h3>
    <div class="table-wrap">{bet_preview}</div>
    <table class="table dashboard-table old-model-v2-bet-detail" style="display:none"><tbody id="oldModelBetDetailBody"></tbody></table>
  </section>
  <section class="panel">
    <h2>旧診断買い目</h2>
    <p class="muted">fastではDB-backed旧診断の再計算はしません。旧診断買い目CSVが存在する場合は今後ここへ接続します。現時点では既存CSV未生成です。</p>
  </section>
  <section class="panel" id="consensusView">
    <h2>複合判断</h2>
    <p class="muted">支持モデル数、core/partner/thin/cut、V2で弱い馬を旧モデル買い目から減額/除外した理由、モデル間で評価が割れている馬を表示します。</p>
    <div class="table-wrap">{_fast_table(composite, ['race_date','race_id','race_name','horse_no','horse_name','multidim_rank','pure_rank_in_race','horse_action_label','fluid_ticket_count','old_model_v2_ticket_count','old_model_v2_reduced_count','old_model_v2_removed_count','old_model_v2_reasons','support_model_count','model_disagreement'], limit=None)}</div>
  </section>
  <section class="panel">
    <h2>出走馬 action layer型</h2>
    <div class="table-wrap">{_fast_table(out, detail_cols, limit=None)}</div>
  </section>
</main>
<script>
  const oldModelV2BetDetails = {json.dumps(bet_details, ensure_ascii=False)};
  const fluidTrioBetDetails = {json.dumps(fluid_bets.to_dict(orient="records") if not fluid_bets.empty else [], ensure_ascii=False)};
  const fastRenderMode = true;
</script>
</body>
</html>
"""


def _read_optional_csv(path: Path, **kwargs) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, encoding="utf-8-sig", **kwargs)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def merge_action_layer_outputs(df: pd.DataFrame, cfg) -> pd.DataFrame:
    out = df.copy()
    stem = cfg.stem
    action_path = Path(f"outputs/weekend/action_layer_v1_{stem}.csv")
    strategy_path = Path(f"outputs/weekend/race_strategy_v1_{stem}.csv")

    action = _read_optional_csv(action_path, dtype={"race_id": str, "horse_id": str})
    if not action.empty:
        action["race_id"] = action["race_id"].astype(str)
        action["horse_id"] = action["horse_id"].astype(str)
        keep = [
            "race_id",
            "horse_id",
            "horse_action_label",
            "action_confidence",
            "action_value_level",
            "action_risk_level",
            "action_reason_1",
            "action_rule_trace",
            "is_core_candidate",
            "is_partner_candidate",
            "is_cut_candidate",
            "is_value_candidate",
            "is_risk_candidate",
            "action_reject_reason",
            "race_action_type",
        ]
        action_merge = action[[c for c in keep if c in action.columns]].rename(columns={"race_id": "target_race_id"})
        out = out.merge(
            action_merge,
            on=["target_race_id", "horse_id"],
            how="left",
            suffixes=("", "_action"),
        )
        if "race_id" not in out.columns:
            out["race_id"] = out["target_race_id"]

    strategy = _read_optional_csv(strategy_path, dtype={"race_id": str})
    if not strategy.empty:
        strategy["race_id"] = strategy["race_id"].astype(str)
        keep = [
            "race_id",
            "race_action_type",
            "race_confidence",
            "race_chaos_level",
            "race_value_level",
            "race_risk_level",
            "core_candidate_count",
            "partner_candidate_count",
            "value_candidate_count",
            "risk_candidate_count",
            "cut_candidate_count",
            "race_rule_trace",
            "race_strategy_reason_1",
            "race_strategy_reason_2",
            "race_strategy_reason_3",
        ]
        strategy_merge = strategy[[c for c in keep if c in strategy.columns]].rename(columns={"race_id": "target_race_id"})
        out = out.merge(
            strategy_merge,
            on="target_race_id",
            how="left",
            suffixes=("", "_strategy"),
        )
        if "race_action_type_strategy" in out.columns:
            out["race_action_type"] = out["race_action_type"].where(
                out["race_action_type"].astype(str).str.strip().ne(""),
                out["race_action_type_strategy"],
            )
            out = out.drop(columns=["race_action_type_strategy"], errors="ignore")

    return out


def merge_race_classification_outputs(df: pd.DataFrame, cfg) -> pd.DataFrame:
    out = df.copy()
    path = Path(f"outputs/weekend/race_classification_v1_{cfg.stem}.csv")
    classification = _read_optional_csv(path, dtype={"race_id": str})
    if classification.empty:
        out.attrs["race_classification_status"] = f"missing:{path}"
        return out
    classification["race_id"] = classification["race_id"].astype(str)
    keep = [
        "race_id",
        "old_diagnosis_type",
        "old_buy_decision",
        "action_race_type",
        "display_race_type",
        "final_display_status",
        "buy_recommendation",
        "classification_source",
        "classification_reason",
        "core_count",
        "partner_count",
        "thin_count",
        "cut_count",
    ]
    rename = {
        "race_id": "target_race_id",
        "action_race_type": "race_action_type",
        "old_buy_decision": "buy_decision",
        "buy_recommendation": "recommendation",
        "core_count": "core_candidate_count",
        "partner_count": "partner_candidate_count",
        "thin_count": "thin_pick_count",
        "cut_count": "cut_candidate_count",
    }
    merged = classification[[c for c in keep if c in classification.columns]].rename(columns=rename)
    if "target_race_id" in out.columns:
        out["target_race_id"] = out["target_race_id"].astype(str)
    drop_cols = [c for c in merged.columns if c != "target_race_id" and c in out.columns]
    out = out.drop(columns=drop_cols, errors="ignore")
    out = out.merge(merged, on="target_race_id", how="left")
    out.attrs.update(df.attrs)
    out.attrs["race_classification_status"] = f"applied:{path}"
    out.attrs["race_classification_path"] = str(path)
    return out


def warn_classification_mismatch(df: pd.DataFrame) -> None:
    cols = ["old_diagnosis_type", "buy_decision", "race_action_type", "display_race_type", "final_display_status"]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        print(f"warning: race classification columns missing before render: {', '.join(missing)}", file=sys.stderr)
        return
    bad_rows = []
    for race_id, sub in df.groupby("target_race_id", sort=False):
        top = sub.iloc[0]
        if not str(top.get("display_race_type", "")).strip() or not str(top.get("final_display_status", "")).strip():
            bad_rows.append(str(race_id))
    if bad_rows:
        print(
            "warning: race classification has blank display/final status for race_id: " + ", ".join(bad_rows[:10]),
            file=sys.stderr,
        )


def attach_old_model_v2_outputs(df: pd.DataFrame) -> pd.DataFrame:
    source_attrs = dict(df.attrs)
    out = df.copy()
    out.attrs.update(source_attrs)
    base = Path("outputs/backtest")
    weekend_base = Path("outputs/weekend")
    fast_render = bool(out.attrs.get("fast_render", False))
    attr_start = str(out.attrs.get("start_date", "") or "").strip()
    attr_end = str(out.attrs.get("end_date", "") or "").strip()
    dates = pd.to_datetime(out.get("race_date"), errors="coerce").dropna()
    if attr_start and attr_end:
        start = attr_start
        end = attr_end
    elif not dates.empty:
        start = dates.min().strftime("%Y-%m-%d")
        end = dates.max().strftime("%Y-%m-%d")
    else:
        start = "unknown"
        end = "unknown"
    weekend_stem = f"{start}_{end}"
    weekend_bet_path = weekend_base / f"weekend_old_model_v2_bet_level_{weekend_stem}.csv"
    weekend_race_path = weekend_base / f"weekend_old_model_v2_race_level_{weekend_stem}.csv"
    paths = {
        "weekend_bet_level": weekend_bet_path,
        "weekend_race_level": weekend_race_path,
    }
    if not fast_render:
        paths.update(
            {
                "filter_results": base / "old_model_v2_filter_results.csv",
                "proxy_results": base / "old_model_v2_proxy_payout_filter_results.csv",
                "split_stats": base / "old_model_v2_filter_split_stats.csv",
                "reduced_bets": base / "reduce_if_weak_v2_reduced_bets.csv",
                "removed_bets": base / "skip_if_v2_cut_removed_bets.csv",
                "hit_cases": base / "old_model_hit_cases_v2_view.csv",
                "bet_level": base / "old_model_v2_proxy_payout_bet_level.csv",
            }
        )
    out.attrs["old_model_v2_paths"] = {key: str(path) for key, path in paths.items() if path.exists()}

    frames: dict[str, pd.DataFrame] = {}
    for key, path in paths.items():
        frames[key] = _read_optional_csv(path, dtype={"race_id": str})

    race_summary = pd.DataFrame()
    current_race_ids = set(out["target_race_id"].astype(str).unique())
    race_meta = (
        out[["target_race_id", "race_date", "race_name", "race_label"]]
        .drop_duplicates("target_race_id")
        .set_index("target_race_id")
        .to_dict(orient="index")
    )
    weekend_bet = frames.get("weekend_bet_level", pd.DataFrame())
    weekend_race = frames.get("weekend_race_level", pd.DataFrame())
    if not weekend_bet.empty:
        weekend_bet["race_id"] = weekend_bet["race_id"].astype(str)
        weekend_bet = weekend_bet[weekend_bet["race_id"].isin(current_race_ids)].copy()
    if not weekend_race.empty:
        weekend_race["race_id"] = weekend_race["race_id"].astype(str)
        weekend_race = weekend_race[weekend_race["race_id"].isin(current_race_ids)].copy()
        rename_map = {
            "bet_count": "old_model_baseline_bet_count",
            "original_stake": "old_model_baseline_stake",
            "reduce_if_weak_v2_stake": "reduce_if_weak_v2_stake",
            "reduced_bet_count": "reduce_if_weak_v2_reduced_bet_count",
            "removed_bet_count": "skip_if_v2_cut_removed_bet_count",
        }
        race_summary = weekend_race.rename(columns=rename_map)[
            [c for c in ["race_id", *rename_map.values()] if c in weekend_race.rename(columns=rename_map).columns]
        ].copy()
    bet_level = frames.get("bet_level", pd.DataFrame())
    if not bet_level.empty:
        bet_level["race_id"] = bet_level["race_id"].astype(str)
        bet_level = bet_level[bet_level["race_id"].isin(current_race_ids)].copy()
    if not bet_level.empty:
        filter_rule = bet_level["filter_rule"].astype(str) if "filter_rule" in bet_level.columns else pd.Series("", index=bet_level.index)
        baseline = bet_level[filter_rule.eq("old_model_all")].copy()
        reduce_rows = bet_level[filter_rule.eq("old_model_reduce_if_weak_v2")].copy()
        if not baseline.empty:
            race_summary = baseline.groupby("race_id").agg(
                old_model_baseline_bet_count=("race_id", "size"),
                old_model_baseline_stake=("old_model_stake", "sum"),
                old_model_baseline_hit_count=("old_model_hit", "sum"),
            ).reset_index()
        if not reduce_rows.empty:
            reduced_stake = reduce_rows.groupby("race_id").agg(
                reduce_if_weak_v2_stake=("adjusted_stake", "sum"),
                reduce_if_weak_v2_hit_count=("old_model_hit", "sum"),
            ).reset_index()
            race_summary = reduced_stake if race_summary.empty else race_summary.merge(reduced_stake, on="race_id", how="outer")

    reduced = frames.get("reduced_bets", pd.DataFrame())
    if not reduced.empty:
        reduced["race_id"] = reduced["race_id"].astype(str)
        reduced = reduced[reduced["race_id"].isin(current_race_ids)].copy()
    if not reduced.empty:
        reduced_summary = reduced.groupby("race_id").agg(
            reduce_if_weak_v2_reduced_bet_count=("race_id", "size"),
            reduce_if_weak_v2_reduced_hit_count=("old_model_hit", "sum"),
            reduce_reason_v2_cut=("reduction_reason_v2_cut", "sum"),
            reduce_reason_pure_rank_9plus=("reduction_reason_pure_rank_9plus", "sum"),
            reduce_reason_risk_high=("reduction_reason_risk_high", "sum"),
            reduce_reason_other=("reduction_reason_other", "sum"),
        ).reset_index()
        race_summary = reduced_summary if race_summary.empty else race_summary.merge(reduced_summary, on="race_id", how="outer")

    removed = frames.get("removed_bets", pd.DataFrame())
    if not removed.empty:
        removed["race_id"] = removed["race_id"].astype(str)
        removed = removed[removed["race_id"].isin(current_race_ids)].copy()
    if not removed.empty:
        removed_summary = removed.groupby("race_id").agg(
            skip_if_v2_cut_removed_bet_count=("race_id", "size"),
            skip_if_v2_cut_removed_hit_count=("old_model_hit", "sum"),
        ).reset_index()
        race_summary = removed_summary if race_summary.empty else race_summary.merge(removed_summary, on="race_id", how="outer")

    if not race_summary.empty:
        out = out.merge(race_summary, left_on="target_race_id", right_on="race_id", how="left", suffixes=("", "_old_model"))
        out = out.drop(columns=["race_id_old_model"], errors="ignore")

    label_map = {
        "old_model_all": "baseline",
        "old_model_reduce_if_weak_v2": "reduce_if_weak_v2",
        "old_model_skip_if_v2_cut": "skip_if_v2_cut",
        "old_model_boost_if_v2_core": "boost_if_v2_core",
        "old_model_only_if_v2_core_or_partner": "only_if_core_or_partner",
        "old_model_skip_chaos": "skip_chaos",
        "old_model_pure_rank_top5": "pure_rank_top5",
    }

    def _bool_series(frame: pd.DataFrame, col: str) -> pd.Series:
        if col not in frame.columns:
            return pd.Series(False, index=frame.index)
        return frame[col].fillna(False).astype(str).str.lower().isin(["true", "1", "yes"])

    def _reason_text(frame: pd.DataFrame) -> pd.Series:
        parts = pd.Series("", index=frame.index, dtype=object)
        reason_cols = [
            ("reduction_reason_pure_rank_9plus", "pure_rank>=9"),
            ("reduction_reason_v2_cut", "V2 cut"),
            ("reduction_reason_risk_high", "risk高"),
            ("reduction_reason_other", "その他"),
        ]
        for col, label in reason_cols:
            if col in frame.columns:
                mask = _bool_series(frame, col)
                parts = parts.where(~mask, parts.where(parts.eq(""), parts + " / ") + label)
        return parts.where(parts.ne(""), "")

    def _make_detail_rows(frame: pd.DataFrame, default_status: str = "通常") -> pd.DataFrame:
        if frame.empty:
            return pd.DataFrame()
        detail = frame.copy()
        detail["race_id"] = detail["race_id"].astype(str)
        detail["filter_name"] = detail.get("filter_rule", "").astype(str).map(label_map).fillna(detail.get("filter_rule", "").astype(str))
        detail["ticket"] = detail.get("combination", detail.get("combination_key", "")).astype(str)
        detail["horse_numbers"] = detail.get("horse_numbers", detail["ticket"]).astype(str)
        detail["original_stake"] = pd.to_numeric(detail.get("old_model_stake", detail.get("stake", 0)), errors="coerce")
        detail["adjusted_stake"] = pd.to_numeric(detail.get("adjusted_stake", detail["original_stake"]), errors="coerce")
        detail["action_status"] = default_status
        if "reduced_by_rule" in detail.columns:
            reduced_mask = _bool_series(detail, "reduced_by_rule")
            detail.loc[reduced_mask, "action_status"] = "減額"
        detail.loc[detail["adjusted_stake"].fillna(detail["original_stake"]) < detail["original_stake"].fillna(0), "action_status"] = "減額"
        detail["reduce_reason"] = _reason_text(detail)
        detail["horse_action_labels"] = detail.get("v2_labels", detail.get("included_layers", "")).astype(str)
        detail["race_label"] = detail.get("race_date", "").astype(str) + " " + detail["race_id"]
        detail["pure_rank_max"] = detail.get("pure_rank_max", "")
        detail["race_action_type"] = detail.get("race_action_type", "")
        keep = [
            "race_id",
            "race_label",
            "race_date",
            "filter_name",
            "bet_type",
            "ticket",
            "horse_numbers",
            "original_stake",
            "adjusted_stake",
            "action_status",
            "reduce_reason",
            "horse_action_labels",
            "pure_rank_max",
            "race_action_type",
        ]
        return detail[[c for c in keep if c in detail.columns]].copy()

    detail_frames: list[pd.DataFrame] = []
    if not weekend_bet.empty:
        weekend_detail = weekend_bet.rename(
            columns={
                "filter_status": "action_status",
                "horse_action_labels": "horse_action_labels",
                "reduce_if_weak_v2_stake": "adjusted_stake",
            }
        ).copy()
        weekend_detail["race_id"] = weekend_detail["race_id"].astype(str)
        if "ticket" in weekend_detail.columns:
            weekend_detail["ticket"] = weekend_detail["ticket"].map(_normalize_ticket_key)
        if "horse_numbers" in weekend_detail.columns:
            weekend_detail["horse_numbers"] = weekend_detail["horse_numbers"].map(_normalize_ticket_key)
        if "filter_name" not in weekend_detail.columns:
            weekend_detail["filter_name"] = "reduce_if_weak_v2"
        weekend_detail["filter_name"] = weekend_detail["filter_name"].fillna("reduce_if_weak_v2").astype(str)
        if "action_status" in weekend_detail.columns:
            weekend_detail["action_status"] = weekend_detail["action_status"].replace({"除外候補": "除外"})
        else:
            weekend_detail["action_status"] = "通常"
        weekend_detail["action_status"] = weekend_detail["action_status"].fillna("通常").astype(str).replace({"": "通常"})
        meta_date = weekend_detail["race_id"].map(lambda race_id: _fast_clean(race_meta.get(str(race_id), {}).get("race_date"), ""))
        meta_name = weekend_detail["race_id"].map(lambda race_id: _fast_clean(race_meta.get(str(race_id), {}).get("race_name"), ""))
        meta_label = weekend_detail["race_id"].map(lambda race_id: _fast_clean(race_meta.get(str(race_id), {}).get("race_label"), str(race_id)))
        if "race_date" in weekend_detail.columns:
            base_date = weekend_detail["race_date"].fillna("").astype(str).str.strip()
            weekend_detail["race_date"] = weekend_detail["race_date"].where(~base_date.str.lower().isin(["", "nan", "nat", "none"]), meta_date)
        else:
            weekend_detail["race_date"] = meta_date
        if "race_label" in weekend_detail.columns:
            base_label = weekend_detail["race_label"].fillna("").astype(str).str.strip()
            bad_label = base_label.str.lower().isin(["", "nan", "nat", "none"]) | base_label.str.startswith("NaT ")
            weekend_detail["race_label"] = weekend_detail["race_label"].where(~bad_label, meta_label)
        else:
            weekend_detail["race_label"] = meta_label
        bad_label = weekend_detail["race_label"].fillna("").astype(str).str.strip().str.lower().isin(["", "nan", "nat", "none"])
        weekend_detail.loc[bad_label, "race_label"] = weekend_detail.loc[bad_label, "race_id"].map(
            lambda race_id: race_label(
                str(race_id),
                race_meta.get(str(race_id), {}).get("race_date", ""),
                race_meta.get(str(race_id), {}).get("race_name", ""),
            )
        )
        detail_frames.append(weekend_detail)
    elif not reduced.empty:
        reduced_detail = _make_detail_rows(reduced.copy(), default_status="減額")
        if not reduced_detail.empty:
            reduced_detail["filter_name"] = "reduce_if_weak_v2"
            reduced_detail["action_status"] = "減額"
            detail_frames.append(reduced_detail)
    if weekend_bet.empty and not bet_level.empty:
        filter_rule = bet_level["filter_rule"].astype(str) if "filter_rule" in bet_level.columns else pd.Series("", index=bet_level.index)
        detail_frames.append(_make_detail_rows(bet_level[filter_rule.isin(label_map.keys())].copy()))
    if weekend_bet.empty and not removed.empty:
        removed_detail = _make_detail_rows(removed.copy(), default_status="除外")
        if not removed_detail.empty:
            removed_detail["filter_name"] = "skip_if_v2_cut"
            removed_detail["adjusted_stake"] = 0
            removed_detail["action_status"] = "除外"
            removed_detail["reduce_reason"] = removed_detail["reduce_reason"].where(removed_detail["reduce_reason"].astype(str).str.strip().ne(""), "V2 cut")
            detail_frames.append(removed_detail)

    full_bet_details = pd.concat(detail_frames, ignore_index=True) if detail_frames else pd.DataFrame()
    if not full_bet_details.empty:
        full_bet_details = full_bet_details.drop_duplicates(
            subset=["race_id", "filter_name", "ticket", "action_status"],
            keep="first",
        )
        full_bet_details = full_bet_details[full_bet_details["race_id"].isin(current_race_ids)].copy()
        status_order = {"減額": 0, "除外": 1, "通常": 2}
        filter_order = {
            "reduce_if_weak_v2": 0,
            "skip_if_v2_cut": 1,
            "baseline": 2,
        }
        full_bet_details["_status_order"] = full_bet_details["action_status"].map(status_order).fillna(9)
        full_bet_details["_filter_order"] = full_bet_details["filter_name"].map(filter_order).fillna(9)
        full_bet_details = (
            full_bet_details.sort_values(["_filter_order", "_status_order", "race_id", "ticket"])
            .drop(columns=["_status_order", "_filter_order"], errors="ignore")
        )

    detail_cols = [
        "race_id",
        "race_label",
        "race_date",
        "filter_name",
        "bet_type",
        "ticket",
        "horse_numbers",
        "original_stake",
        "adjusted_stake",
        "action_status",
        "reduce_reason",
        "horse_action_labels",
        "pure_rank_max",
        "race_action_type",
    ]
    if full_bet_details.empty:
        full_bet_details = pd.DataFrame(columns=detail_cols)
    else:
        full_bet_details = full_bet_details[[c for c in detail_cols if c in full_bet_details.columns]].copy()
    weekend_filter_summary = pd.DataFrame()
    if not full_bet_details.empty:
        summary_source = full_bet_details.copy()
        summary_source["original_stake_num"] = pd.to_numeric(summary_source.get("original_stake", 0), errors="coerce").fillna(0.0)
        summary_source["adjusted_stake_num"] = pd.to_numeric(summary_source.get("adjusted_stake", summary_source["original_stake_num"]), errors="coerce").fillna(
            summary_source["original_stake_num"]
        )
        status = summary_source.get("action_status", pd.Series("", index=summary_source.index)).fillna("").astype(str)
        summary_source["_is_reduced"] = status.eq("減額") | summary_source["adjusted_stake_num"].lt(summary_source["original_stake_num"])
        summary_source["_is_removed"] = status.isin(["除外", "除外候補"]) | summary_source["adjusted_stake_num"].eq(0)
        weekend_filter_summary = (
            summary_source.groupby("filter_name", dropna=False)
            .agg(
                filter=("filter_name", "first"),
                bet_count=("filter_name", "size"),
                race_count=("race_id", "nunique"),
                original_stake=("original_stake_num", "sum"),
                adjusted_stake=("adjusted_stake_num", "sum"),
                reduced_count=("_is_reduced", "sum"),
                removed_count=("_is_removed", "sum"),
                remain_count=("_is_removed", lambda s: int((~s).sum())),
            )
            .reset_index(drop=True)
        )
    if full_bet_details.empty:
        bet_details = pd.DataFrame(columns=detail_cols)
    else:
        bet_details = full_bet_details.reset_index(drop=True)
    weekend_base.mkdir(parents=True, exist_ok=True)
    if weekend_bet.empty:
        full_bet_details.to_csv(weekend_bet_path, index=False)

    if not weekend_race.empty:
        weekend_race_summary = weekend_race.copy()
    elif full_bet_details.empty:
        weekend_race_summary = pd.DataFrame(
            columns=[
                "race_id",
                "race_label",
                "bet_count",
                "original_stake",
                "adjusted_stake",
                "reduced_bet_count",
                "removed_bet_count",
                "race_action_type",
            ]
        )
    else:
        weekend_race_summary = (
            full_bet_details.groupby(["race_id", "race_label"], dropna=False)
            .agg(
                bet_count=("race_id", "size"),
                original_stake=("original_stake", "sum"),
                adjusted_stake=("adjusted_stake", "sum"),
                reduced_bet_count=("action_status", lambda s: int((s == "減額").sum())),
                removed_bet_count=("action_status", lambda s: int((s == "除外").sum())),
                race_action_type=("race_action_type", "first"),
            )
            .reset_index()
        )
    if weekend_race.empty:
        weekend_race_summary.to_csv(weekend_race_path, index=False)

    out.attrs.update(source_attrs)
    out.attrs["old_model_v2_paths"] = {key: str(path) for key, path in paths.items() if path.exists()}
    out.attrs["old_model_v2"] = {
        "filter_results": frames.get("filter_results", pd.DataFrame()).to_dict(orient="records"),
        "split_stats": frames.get("split_stats", pd.DataFrame()).to_dict(orient="records"),
        "hit_cases": frames.get("hit_cases", pd.DataFrame()).to_dict(orient="records"),
        "race_summary": race_summary.to_dict(orient="records") if not race_summary.empty else [],
        "weekend_filter_summary": weekend_filter_summary.to_dict(orient="records") if not weekend_filter_summary.empty else [],
        "weekend_race_summary": weekend_race_summary.to_dict(orient="records") if not weekend_race_summary.empty else [],
        "bet_details": bet_details.to_dict(orient="records") if not bet_details.empty else [],
        "bet_detail_source": str(weekend_bet_path),
        "race_detail_source": str(weekend_race_path),
        "available": any(not frame.empty for frame in frames.values()),
    }
    return out


def main() -> int:
    args = parse_args()
    fast_t0 = time.perf_counter()

    def fast_mark(label: str) -> None:
        if args.fast:
            print(f"[fast-render-v2] {label}: {time.perf_counter() - fast_t0:.2f}s", flush=True)

    cfg = default_config(args.start_date, args.end_date)
    csv_path = args.csv or cfg.v2_rank_csv
    html_output = args.output or cfg.html_output
    static_output = args.static_output or cfg.static_html_output
    df = read_csv(csv_path)
    fast_mark("read rank csv")
    df = normalize_v2_for_weekend_view(df)
    df = _fill_race_dates_from_artifacts(df, cfg, args.start_date, args.end_date)
    if "race_date" not in df.columns or pd.to_datetime(df.get("race_date"), errors="coerce").dropna().empty:
        shutuba_meta = read_csv(cfg.legacy_shutuba_csv) if cfg.legacy_shutuba_csv.exists() else pd.DataFrame()
        if not shutuba_meta.empty:
            race_col = "target_race_id" if "target_race_id" in shutuba_meta.columns else "race_id" if "race_id" in shutuba_meta.columns else ""
            if race_col and "race_date" in shutuba_meta.columns:
                meta_cols = [race_col, "race_date"]
                if "race_name" in shutuba_meta.columns:
                    meta_cols.append("race_name")
                meta = shutuba_meta[meta_cols].drop_duplicates(race_col).rename(columns={race_col: "target_race_id"})
                meta["target_race_id"] = meta["target_race_id"].astype(str)
                df["target_race_id"] = df["target_race_id"].astype(str)
                df = df.merge(meta, on="target_race_id", how="left", suffixes=("", "_shutuba_meta"))
                for col in ["race_date", "race_name"]:
                    alt = f"{col}_shutuba_meta"
                    if alt in df.columns:
                        base = df[col].fillna("").astype(str).str.strip() if col in df.columns else pd.Series("", index=df.index)
                        df[col] = df[col].where(base.ne(""), df[alt]) if col in df.columns else df[alt]
                        df = df.drop(columns=[alt], errors="ignore")
    fast_mark("normalize")
    df = merge_action_layer_outputs(df, cfg)
    fast_mark("merge action layer")
    skip_diagnosis = args.skip_diagnosis_pipeline or args.fast
    skip_reference = args.skip_reference_algorithms or args.fast
    df.attrs["db_diagnosis_status"] = "fast_skipped" if args.fast else "not_requested" if skip_diagnosis else "pending"
    df.attrs["db_reference_status"] = "fast_skipped" if args.fast else "not_requested" if skip_reference else "pending"
    df.attrs["start_date"] = args.start_date
    df.attrs["end_date"] = args.end_date
    fast_manifest_data: dict[str, object] = {}
    if args.fast:
        df.attrs["fast_render"] = True
        if args.fast_manifest and args.fast_manifest.exists():
            try:
                fast_manifest_data = json.loads(args.fast_manifest.read_text(encoding="utf-8"))
            except Exception as exc:
                fast_manifest_data = {"warnings": [f"manifest_read_failed:{exc.__class__.__name__}"]}
        else:
            fast_manifest_data = {"warnings": [f"manifest_missing:{args.fast_manifest}"]}
        df.attrs["fast_manifest"] = fast_manifest_data
        df.attrs["algorithm_recipes"] = [
            {
                "algorithm": "fast_render",
                "status": "applied",
                "recipe": "existing weekend CSVs + action layer + old fluid V2 bet details",
                "reason": "DB-backed診断 / What-if / 距離補正 / pattern-pace補正 / 過去検証大量表示を省略し、モデル出力表示は既存CSVから復元",
            }
        ]
    df.attrs["allow_old_diagnosis_fallback"] = bool(args.allow_old_diagnosis_fallback)
    if not skip_diagnosis or not skip_reference:
        engine = create_engine(args.psql_url)
        if not skip_diagnosis:
            try:
                df = apply_weekend_diagnosis_pipeline(
                    engine,
                    df,
                    args.diagnosis_simulations,
                    longshot_normalization=args.longshot_normalization,
                )
                df.attrs["db_diagnosis_status"] = "applied"
                df.attrs["db_diagnosis_error"] = ""
            except Exception as exc:
                df.attrs["db_diagnosis_status"] = f"error:{exc.__class__.__name__}"
                df.attrs["db_diagnosis_error"] = f"{exc.__class__.__name__}: {exc}"
                print(f"warning: skipped DB-backed race diagnosis: {exc.__class__.__name__}: {exc}", file=sys.stderr)
        if not skip_reference:
            try:
                df = apply_weekend_reference_algorithms(engine, df)
                df.attrs["db_reference_status"] = "applied"
                df.attrs["db_reference_error"] = ""
            except Exception as exc:
                df.attrs["db_reference_status"] = f"error:{exc.__class__.__name__}"
                df.attrs["db_reference_error"] = f"{exc.__class__.__name__}: {exc}"
                print(f"warning: skipped DB-backed reference data: {exc.__class__.__name__}: {exc}", file=sys.stderr)
    df = attach_old_model_v2_outputs(df)
    fast_mark("attach old model v2")
    df = merge_race_classification_outputs(df, cfg)
    fast_mark("merge race classification")
    warn_classification_mismatch(df)
    html_text = render_html(df, args.title, args.candidate_csv)
    fast_mark("render html text")
    write_html_text(html_output, html_text)
    fast_mark("write html")
    print(f"wrote {html_output}")
    if args.static:
        write_html_text(static_output, html_text)
        fast_mark("write static html")
        print(f"wrote {static_output}")
    if args.fast and args.fast_debug_output:
        debug_html = render_fast_html(df, args.title, fast_manifest_data)
        write_html_text(args.fast_debug_output, debug_html)
        fast_mark("write fast debug html")
        print(f"wrote {args.fast_debug_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
