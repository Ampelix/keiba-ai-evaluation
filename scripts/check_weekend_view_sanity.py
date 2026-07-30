#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.weekend_dashboard.config import default_config


def _read_csv_or_empty(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    except (pd.errors.EmptyDataError, FileNotFoundError):
        return pd.DataFrame()


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Check generated weekend dashboard HTML for required display safeguards.")
    ap.add_argument("--start-date", default="2026-05-30")
    ap.add_argument("--end-date", default="2026-05-31")
    ap.add_argument("--html", type=Path, default=None)
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    cfg = default_config(args.start_date, args.end_date)
    html_path = args.html or cfg.html_output
    classification_path = Path(f"outputs/weekend/race_classification_v1_{cfg.stem}.csv")
    old_diag_bet_path = Path(f"outputs/weekend/weekend_old_diagnosis_bet_plan_{cfg.stem}.csv")
    old_diag_race_path = Path(f"outputs/weekend/old_diagnosis_race_decision_{cfg.stem}.csv")
    classic_plans_path = Path(f"outputs/weekend/classic_plans_payload_{cfg.stem}.json")
    classic_model_path = Path(f"outputs/weekend/classic_model_data_{cfg.stem}.json")
    classic_consensus_path = Path(f"outputs/weekend/classic_consensus_race_{cfg.stem}.csv")
    classic_meta_path = Path(f"outputs/weekend/classic_payload_metadata_{cfg.stem}.json")
    classic_race_summary_path = Path(f"outputs/weekend/classic_diagnosis_race_summary_{cfg.stem}.csv")
    classic_horse_detail_path = Path(f"outputs/weekend/classic_diagnosis_horse_detail_{cfg.stem}.csv")
    classic_plan_cache_path = Path(f"outputs/weekend/classic_plan_cache_{cfg.stem}.json")
    manifest_path = Path("outputs/weekend/fast_run_manifest.json")
    old_model_v2_bet_path = Path(f"outputs/weekend/weekend_old_model_v2_bet_level_{cfg.stem}.csv")
    debug_dir = Path("outputs/weekend/view_debug")
    classic_diff_path = debug_dir / "classic_vs_current_consensus_diff.csv"
    payload_old_diag_path = debug_dir / "payload_old_diagnosis_tickets.csv"
    payload_summary_path = debug_dir / "payload_summary_rows.csv"
    payload_old_model_path = debug_dir / "payload_old_model_v2_bet_details.csv"
    decision_vs_plan_path = debug_dir / "old_diagnosis_decision_vs_plan.csv"
    diagnosis_score_components_path = debug_dir / "diagnosis_score_components_by_race.csv"
    text = html_path.read_text(encoding="utf-8") if html_path.exists() else ""
    warnings: list[str] = []
    checks = [
        ("html exists", html_path.exists()),
        ("旧モデル+V2減額 tab", "旧モデル+V2減額" in text),
        ("action layer型 visible", "action layer型" in text),
        ("display_race_type_distribution visible", "display_race_type_distribution" in text),
        ("final_display_status_distribution visible", "final_display_status_distribution" in text),
        ("reduce_if_weak_v2 visible", "reduce_if_weak_v2" in text),
        ("old model V2 race bet detail visible", "race別買い目明細" in text and "oldModelBetDetailBody" in text),
        ("reduce_if_weak_v2 detail visible", "reduce_if_weak_v2" in text and "action_status" in text and "減額" in text),
        ("reduce_if_weak_v2 stake column visible", "reduce_if_weak_v2_stake" in text or "adjusted_stake" in text),
        ("current bets tab renamed", "旧診断買い目" in text and "現行買い目" not in text),
        ("old diagnosis decision and final status visible", "旧診断Decision" in text and "最終表示Status" in text),
        ("buy_decision skip not treated as complete skip only", "旧診断Decisionが見送りでも、最終表示Statusが完全見送りとは限りません" in text),
        ("old/action/display columns embedded", all(s in text for s in ["old_diagnosis_type", "action_race_type", "display_race_type", "final_display_status"])),
        ("race_classification_v1 exists", classification_path.exists()),
        ("classic plans payload artifact exists", classic_plans_path.exists()),
        ("classic modelData artifact exists", classic_model_path.exists()),
        ("classic consensus race artifact exists", classic_consensus_path.exists()),
        ("classic payload metadata exists", classic_meta_path.exists()),
        ("classic diagnosis race summary exists", classic_race_summary_path.exists()),
        ("classic diagnosis horse detail exists", classic_horse_detail_path.exists()),
        ("classic plan cache exists", classic_plan_cache_path.exists()),
    ]
    classic_meta: dict[str, object] = {}
    if classic_meta_path.exists():
        try:
            classic_meta = json.loads(classic_meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            classic_meta = {}
        checks.append(("classic payload metadata readable", bool(classic_meta)))
        checks.append(("bootstrap_from_html is false for normal operation", not bool(classic_meta.get("bootstrap_from_html", False))))
        classic_source = str(classic_meta.get("classic_payload_source", "")).lower()
        checks.append(("classic payload source is not HTML", classic_source not in {"classic_html_payload", "html_payload"}))
        checks.append(("classic modelData total is not zero", int(classic_meta.get("classic_model_data_total_bets", 0) or 0) > 0))
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            manifest = {}
        checks.append(("manifest bootstrap_from_html is false", not bool(manifest.get("bootstrap_from_html", False))))
        decision_dist = manifest.get("decision_source_distribution", {})
        checks.append(("manifest decision_source is not classic_html_payload", "classic_html_payload" not in json.dumps(decision_dist, ensure_ascii=False)))
        if manifest.get("start_date") == args.start_date and manifest.get("end_date") == args.end_date:
            quality_level = str(manifest.get("quality_level", "") or "")
            if quality_level and quality_level != "full":
                warnings.append(f"quality_level={quality_level}; full品質ではありません")
            if quality_level == "reconstructed":
                checks.append(("reconstructed quality warning visible", "Quality warning: reconstructed" in text and "[reconstructed]" in text))
                for required in [
                    "source:",
                    "odds coverage:",
                    "popularity coverage:",
                    "estimated market:",
                    "combined_score missing:",
                    "strength_score missing:",
                    "参考扱い",
                ]:
                    checks.append((f"reconstructed warning includes {required}", required in text))
    if classification_path.exists():
        classification = pd.read_csv(classification_path, dtype=str, encoding="utf-8-sig")
        required_cols = [
            "old_diagnosis_type",
            "old_buy_decision",
            "action_race_type",
            "display_race_type",
            "final_display_status",
            "core_count",
            "cut_count",
        ]
        checks.append(("race_classification required columns", all(c in classification.columns for c in required_cols)))
        for col in ["action_race_type", "display_race_type", "final_display_status"]:
            values = classification[col].fillna("").astype(str).str.strip() if col in classification.columns else pd.Series(dtype=str)
            checks.append((f"race_classification {col} not blank", bool(len(values) and values.ne("").any())))
        if "display_race_type" in classification.columns:
            display_values = classification["display_race_type"].fillna("").astype(str).str.strip()
            checks.append(
                (
                    "race_classification display not all diagnosis_unavailable",
                    not bool(len(display_values) and display_values.isin(["", "diagnosis_unavailable", "判断不能型"]).all()),
                )
            )
        if old_diag_race_path.exists() and "old_buy_decision" in classification.columns:
            old_diag_race = pd.read_csv(old_diag_race_path, dtype=str, encoding="utf-8-sig")
            has_old_diag = bool(len(old_diag_race))
            old_buy_values = classification["old_buy_decision"].fillna("").astype(str).str.strip()
            checks.append(
                (
                    "old_diagnosis_race_decision reflected in race_classification",
                    not (has_old_diag and len(old_buy_values) and old_buy_values.eq("DB診断不可").all()),
                )
            )
    display_block = re.search(r"display_race_type_distribution.*?</table>", text, flags=re.S)
    display_text = display_block.group(0) if display_block else ""
    checks.append(("display distribution not only 判断不能型", not ("判断不能型" in display_text and display_text.count("<tr>") <= 2)))

    details: list[dict[str, object]] = []
    detail_match = re.search(r"const oldModelV2BetDetails = (\[.*?\]);", text, flags=re.S)
    if detail_match:
        try:
            details = json.loads(detail_match.group(1))
        except json.JSONDecodeError:
            details = []
    start_date = date.fromisoformat(args.start_date)
    end_date = date.fromisoformat(args.end_date)
    race_ids = [str(row.get("race_id", "")) for row in details]
    detail_dates: list[date] = []
    for row in details:
        row_date = str(row.get("race_date", "")).strip()
        if re.fullmatch(r"20\d{2}-\d{2}-\d{2}", row_date):
            detail_dates.append(date.fromisoformat(row_date))
            continue
        label = str(row.get("race_label", ""))
        match = re.search(r"(20\d{2}-\d{2}-\d{2})", label)
        if match:
            detail_dates.append(date.fromisoformat(match.group(1)))
    checks.extend(
        [
            (
                "old_model_v2 bet-level rows are within start/end date",
                all(start_date <= d <= end_date for d in detail_dates),
            ),
            (
                "old_model_v2 detail has no out-of-period race_id",
                not any(d < start_date or d > end_date for d in detail_dates),
            ),
            (
                "historical race_id not mixed into weekend old_model_v2 detail",
                not any(race_id.startswith(("2022", "2023", "2024", "2025")) for race_id in race_ids),
            ),
        ]
    )

    if old_diag_bet_path.exists() and payload_old_diag_path.exists():
        old_diag_bets = pd.read_csv(old_diag_bet_path, dtype=str, encoding="utf-8-sig")
        payload_old_diag = pd.read_csv(payload_old_diag_path, dtype=str, encoding="utf-8-sig")
        for label in ["シナリオ押さえ", "広めの抑え", "スコア抑え"]:
            csv_has = bool((old_diag_bets.get("group_label", pd.Series(dtype=str)).fillna("").astype(str) == label).any())
            payload_has = bool((payload_old_diag.get("group_label", pd.Series(dtype=str)).fillna("").astype(str) == label).any())
            checks.append((f"old diagnosis {label} CSV-to-payload", (not csv_has) or payload_has))
    elif old_diag_bet_path.exists():
        checks.append(("payload_old_diagnosis_tickets exists when old diagnosis bet CSV exists", False))

    if decision_vs_plan_path.exists():
        decision_vs_plan = pd.read_csv(decision_vs_plan_path, dtype=str, encoding="utf-8-sig")
        plan_count = pd.to_numeric(decision_vs_plan.get("old_diagnosis_plan_count", pd.Series(dtype=str)), errors="coerce").fillna(0)
        old_buy = decision_vs_plan.get("old_buy_decision", pd.Series(dtype=str)).fillna("").astype(str).str.strip()
        raw_buy = decision_vs_plan.get("raw_old_buy_decision", pd.Series(dtype=str)).fillna("").astype(str).str.strip()
        checks.append(("old diagnosis plan count > 0 is not plain 見送り", not bool(((plan_count > 0) & old_buy.eq("見送り")).any())))
        checks.append(("old diagnosis display decision separates raw skip", not bool(len(old_buy) and old_buy.eq("見送り").all() and (plan_count > 0).any())))
        checks.append(("DB診断不可 not conflated with raw 見送り", not bool(old_buy.eq("DB診断不可").any() and raw_buy.eq("見送り").any())))
    else:
        checks.append(("old_diagnosis_decision_vs_plan debug exists", False))

    if old_diag_race_path.exists() and payload_summary_path.exists():
        old_diag_race = pd.read_csv(old_diag_race_path, dtype=str, encoding="utf-8-sig")
        decision_sources = old_diag_race.get("decision_source", pd.Series(dtype=str)).fillna("").astype(str)
        checks.append(
            (
                "old diagnosis decision_source is artifact, not HTML",
                bool(len(decision_sources)) and decision_sources.isin(["classic_payload_artifact", "classic_prehtml_artifact"]).all(),
            )
        )
        checks.append(("classic HTML payload not used as formal source", not decision_sources.str.contains("classic_html_payload", na=False).any()))
        payload_summary = pd.read_csv(payload_summary_path, dtype=str, encoding="utf-8-sig")
        old_buy_values = payload_summary.get("old_buy_decision", payload_summary.get("buy_decision", pd.Series(dtype=str))).fillna("").astype(str).str.strip()
        checks.append(
            (
                "old_diagnosis_race_decision reflected in summaryRows",
                not (len(old_buy_values) and old_buy_values.eq("DB診断不可").all()),
            )
        )
    elif old_diag_race_path.exists():
        checks.append(("payload_summary_rows exists when old diagnosis race CSV exists", False))

    if old_model_v2_bet_path.exists() and payload_old_model_path.exists():
        old_model_rows = _read_csv_or_empty(old_model_v2_bet_path)
        payload_old_model = _read_csv_or_empty(payload_old_model_path)
        checks.append(("old_model_v2 CSV-to-payload bet details", len(old_model_rows) == 0 or len(payload_old_model) > 0))
    elif old_model_v2_bet_path.exists():
        checks.append(("payload_old_model_v2_bet_details exists when old_model_v2 CSV exists", False))

    if classic_model_path.exists():
        try:
            classic_model_data = json.loads(classic_model_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            classic_model_data = []
        classic_total = 0
        for model in classic_model_data if isinstance(classic_model_data, list) else []:
            if not isinstance(model, dict):
                continue
            classic_total += sum(len(race.get("bets", []) or []) for race in model.get("races", []) or [])
        checks.append(("classic modelData total > 0", classic_total > 0))
    if classic_consensus_path.exists():
        classic_consensus = pd.read_csv(classic_consensus_path, dtype=str, encoding="utf-8-sig")
        decision_col = "判断" if "判断" in classic_consensus.columns else "status" if "status" in classic_consensus.columns else ""
        mainline_count = int(classic_consensus[decision_col].fillna("").astype(str).eq("本線候補").sum()) if decision_col else 0
        checks.append(("classic consensus 本線候補 is not zero", mainline_count > 0))
    if classic_diff_path.exists():
        diff = pd.read_csv(classic_diff_path, dtype=str, encoding="utf-8-sig")
        for col in ["race_type_match", "recommendation_match", "buy_decision_match"]:
            values = diff.get(col, pd.Series(dtype=str)).fillna("").astype(str).str.lower()
            checks.append((f"classic/current {col} 100pct", bool(len(values)) and values.isin(["true", "1"]).all()))
    else:
        checks.append(("classic/current consensus diff exists", False))

    longshot_checked = False
    for path in [classic_race_summary_path, diagnosis_score_components_path]:
        if not path.exists():
            continue
        frame = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
        if "longshot_intrusion_rate" not in frame.columns:
            continue
        longshot_checked = True
        values = pd.to_numeric(frame["longshot_intrusion_rate"], errors="coerce")
        method_values = frame.get("longshot_intrusion_norm_method", pd.Series(dtype=str)).fillna("").astype(str)
        mode = str(classic_meta.get("longshot_normalization", "") or "").strip()
        if not mode and len(method_values):
            nonblank = method_values[method_values.ne("")]
            mode = str(nonblank.iloc[0]) if len(nonblank) else ""
        has_gt1 = bool(values.gt(1.0).any())
        checks.append((f"{path.name} longshot_intrusion_rate <= 1", not has_gt1))
        if "longshot_top3_sum" in frame.columns:
            raw_sum = pd.to_numeric(frame["longshot_top3_sum"], errors="coerce")
            checks.append((f"{path.name} longshot_top3_sum may exceed 1", bool(len(raw_sum))))
    checks.append(("longshot_intrusion_rate sanity source exists when available", longshot_checked or not diagnosis_score_components_path.exists()))

    for label, ok in checks:
        print(f"{'OK' if ok else 'NG'} {label}")
    for warning in warnings:
        print(f"WARN {warning}")
    return 0 if all(ok for _, ok in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
