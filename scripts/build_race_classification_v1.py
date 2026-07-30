#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.weekend_dashboard.config import default_config


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build canonical weekend race classification V1 from generated CSVs.")
    ap.add_argument("--start-date", default="2026-05-30")
    ap.add_argument("--end-date", default="2026-05-31")
    ap.add_argument("--rank-csv", type=Path, default=None)
    ap.add_argument("--race-strategy-csv", type=Path, default=None)
    ap.add_argument("--old-diagnosis-race-csv", type=Path, default=None)
    ap.add_argument("--old-model-race-csv", type=Path, default=None)
    ap.add_argument("--output", type=Path, default=None)
    return ap.parse_args()


def _clean(value: object, default: str = "") -> str:
    if value is None or pd.isna(value):
        return default
    text = str(value).strip()
    return text if text and text.lower() not in {"nan", "none"} else default


def _bool_count(series: pd.Series) -> int:
    return int(series.fillna(False).astype(str).str.lower().isin(["true", "1", "yes"]).sum())


def _int_value(value: object, default: int = 0) -> int:
    num = pd.to_numeric(value, errors="coerce")
    if pd.isna(num):
        return default
    return int(num)


def _read_csv_or_empty(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _display_race_type(old_type: str, action_type: str) -> str:
    if old_type and old_type not in {"判断不能型", "diagnosis_unavailable"}:
        return old_type
    if action_type:
        return action_type
    return old_type or "display_type_unavailable"


def _final_status(*, old_buy: str, action_type: str, old_model_row: pd.Series | None) -> tuple[str, str]:
    if old_buy == "買い":
        return "本線", "old_buy_decision=買い"
    if old_model_row is not None:
        reduce_stake = pd.to_numeric(old_model_row.get("reduce_if_weak_v2_stake"), errors="coerce")
        removed = pd.to_numeric(old_model_row.get("removed_bet_count"), errors="coerce")
        reduced = pd.to_numeric(old_model_row.get("reduced_bet_count"), errors="coerce")
        bet_count = pd.to_numeric(old_model_row.get("bet_count"), errors="coerce")
        if pd.notna(reduce_stake) and float(reduce_stake) > 0:
            return "減額候補", "old_model_v2 reduce_if_weak_v2 stake exists"
        if pd.notna(removed) and float(removed) > 0:
            return "除外候補", "old_model_v2 removed bet exists"
        if pd.notna(reduced) and float(reduced) > 0:
            return "減額候補", "old_model_v2 reduced bet exists"
        if pd.notna(bet_count) and float(bet_count) > 0:
            return "旧モデル+V2候補あり", "old_model_v2 bet exists"
    if action_type and action_type != "watch_only":
        return "action候補あり", "action_race_type is actionable"
    if old_buy in {"DB診断不可", "診断不可"}:
        return "DB診断不可", "old diagnosis unavailable and no other candidate"
    return "完全見送り", "no old/action/old_model_v2 candidate"


def build_classification(
    rank: pd.DataFrame,
    strategy: pd.DataFrame,
    old_model_race: pd.DataFrame,
    old_diagnosis_race: pd.DataFrame,
) -> pd.DataFrame:
    rank = rank.copy()
    strategy = strategy.copy()
    old_model_race = old_model_race.copy()
    old_diagnosis_race = old_diagnosis_race.copy()
    if "target_race_id" not in rank.columns and "race_id" in rank.columns:
        rank["target_race_id"] = rank["race_id"].astype(str)
    rank["target_race_id"] = rank["target_race_id"].astype(str)
    if not strategy.empty:
        strategy["race_id"] = strategy["race_id"].astype(str)
    if not old_model_race.empty:
        old_model_race["race_id"] = old_model_race["race_id"].astype(str)
    if not old_diagnosis_race.empty:
        old_diagnosis_race["race_id"] = old_diagnosis_race["race_id"].astype(str)

    strategy_by_race = {str(row["race_id"]): row for _, row in strategy.iterrows()} if not strategy.empty else {}
    old_model_by_race = {str(row["race_id"]): row for _, row in old_model_race.iterrows()} if not old_model_race.empty else {}
    old_diagnosis_by_race = {str(row["race_id"]): row for _, row in old_diagnosis_race.iterrows()} if not old_diagnosis_race.empty else {}
    rows: list[dict[str, object]] = []
    for race_id, sub in rank.groupby("target_race_id", sort=False):
        sub = sub.copy()
        top = sub.sort_values(["multidim_rank", "multidim_score"], ascending=[True, False]).iloc[0]
        strategy_row = strategy_by_race.get(str(race_id))
        old_model_row = old_model_by_race.get(str(race_id))
        old_diagnosis_row = old_diagnosis_by_race.get(str(race_id))
        old_type = _clean(
            old_diagnosis_row.get("old_diagnosis_type") if old_diagnosis_row is not None else None,
            _clean(top.get("old_diagnosis_type"), _clean(top.get("race_type"), "diagnosis_unavailable")),
        )
        old_buy = _clean(
            old_diagnosis_row.get("old_buy_decision") if old_diagnosis_row is not None else None,
            _clean(top.get("old_buy_decision"), _clean(top.get("buy_decision"), "DB診断不可")),
        )
        old_recommendation = _clean(
            old_diagnosis_row.get("recommendation") if old_diagnosis_row is not None else None,
            _clean(top.get("recommendation"), ""),
        )
        action_type = _clean(strategy_row.get("race_action_type") if strategy_row is not None else top.get("race_action_type"), "")
        display_type = _display_race_type(old_type, action_type)
        final_status, final_reason = _final_status(old_buy=old_buy, action_type=action_type, old_model_row=old_model_row)
        if strategy_row is not None:
            core_count = _int_value(strategy_row.get("core_candidate_count"))
            partner_count = _int_value(strategy_row.get("partner_candidate_count"))
            thin_count = _int_value(strategy_row.get("thin_pick_count"))
            cut_count = _int_value(strategy_row.get("cut_candidate_count"))
        else:
            labels = sub.get("horse_action_label", pd.Series("", index=sub.index)).fillna("").astype(str)
            core_count = int(labels.eq("core").sum()) or _bool_count(sub.get("is_core_candidate", pd.Series(False, index=sub.index)))
            partner_count = int(labels.eq("partner").sum()) or _bool_count(sub.get("is_partner_candidate", pd.Series(False, index=sub.index)))
            thin_count = int(labels.eq("thin_pick").sum())
            cut_count = int(labels.eq("cut").sum()) or _bool_count(sub.get("is_cut_candidate", pd.Series(False, index=sub.index)))
        rows.append(
            {
                "race_id": str(race_id),
                "race_date": pd.to_datetime(top.get("race_date"), errors="coerce").strftime("%Y-%m-%d")
                if pd.notna(pd.to_datetime(top.get("race_date"), errors="coerce"))
                else "",
                "race_name": _clean(top.get("race_name"), _clean(top.get("race"), "")),
                "old_diagnosis_type": old_type,
                "old_buy_decision": old_buy,
                "action_race_type": action_type,
                "display_race_type": display_type,
                "final_display_status": final_status,
                "buy_recommendation": old_recommendation,
                "classification_source": "old_diagnosis_race_decision + race_strategy_v1 + old_model_v2_weekend + rank_csv",
                "classification_reason": final_reason,
                "core_count": core_count,
                "partner_count": partner_count,
                "thin_count": thin_count,
                "cut_count": cut_count,
            }
        )
    return pd.DataFrame(rows)


def main() -> int:
    args = parse_args()
    cfg = default_config(args.start_date, args.end_date)
    rank_csv = args.rank_csv or cfg.v2_rank_csv
    strategy_csv = args.race_strategy_csv or Path(f"outputs/weekend/race_strategy_v1_{cfg.stem}.csv")
    old_diagnosis_race_csv = args.old_diagnosis_race_csv or Path(f"outputs/weekend/old_diagnosis_race_decision_{cfg.stem}.csv")
    old_model_race_csv = args.old_model_race_csv or Path(f"outputs/weekend/weekend_old_model_v2_race_level_{cfg.stem}.csv")
    output = args.output or Path(f"outputs/weekend/race_classification_v1_{cfg.stem}.csv")
    rank = pd.read_csv(rank_csv, dtype=str, encoding="utf-8-sig")
    strategy = _read_csv_or_empty(strategy_csv)
    old_diagnosis_race = _read_csv_or_empty(old_diagnosis_race_csv)
    old_model_race = _read_csv_or_empty(old_model_race_csv)
    out = build_classification(rank, strategy, old_model_race, old_diagnosis_race)
    output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output, index=False)
    print(f"wrote {output} rows={len(out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
