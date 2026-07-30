#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


STAKE_PER_BET = 100.0


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Generate weekend old-fluid trio bets and join V2/action-layer filters.")
    ap.add_argument("--start-date", required=True)
    ap.add_argument("--end-date", required=True)
    ap.add_argument("--rank-csv", type=Path, default=None)
    ap.add_argument("--action-csv", type=Path, default=None)
    return ap.parse_args()


def norm_no(value: object) -> str:
    text = str(value or "").strip()
    if not text or text.lower() in {"nan", "none", "<na>"}:
        return ""
    try:
        return str(int(float(text)))
    except ValueError:
        digits = "".join(ch for ch in text if ch.isdigit())
        return str(int(digits)) if digits else ""


def combo(nums: list[str] | tuple[str, ...]) -> str:
    return "-".join(sorted({norm_no(n) for n in nums if norm_no(n)}, key=lambda x: int(x)))


def all_trios(nums: list[str]) -> set[str]:
    nums = sorted({norm_no(n) for n in nums if norm_no(n)}, key=lambda x: int(x))
    return {combo(list(c)) for c in itertools.combinations(nums, 3)}


def two_core_with_partners(core: list[str], partners: list[str]) -> set[str]:
    out: set[str] = set()
    core = sorted({norm_no(n) for n in core if norm_no(n)}, key=lambda x: int(x))
    partners = sorted({norm_no(n) for n in partners if norm_no(n)}, key=lambda x: int(x))
    for pair in itertools.combinations(core, 2):
        for third in partners:
            if third not in pair:
                out.add(combo([*pair, third]))
    return out


def limit_bets_by_value(bets: set[str], lookup: dict[str, dict[str, object]], limit: int) -> set[str]:
    rows = []
    for bet in bets:
        nums = bet.split("-")
        score = sum(float(lookup.get(n, {}).get("score", 0.0) or 0.0) for n in nums)
        ranks = [float(lookup.get(n, {}).get("pure_rank", np.nan)) for n in nums]
        rows.append({"bet": bet, "score": score, "max_rank": np.nanmax(ranks) if ranks else np.nan})
    if not rows:
        return set()
    df = pd.DataFrame(rows).sort_values(["score", "max_rank", "bet"], ascending=[False, True, True])
    return set(df.head(limit)["bet"].astype(str))


def _ranked_horses(race: pd.DataFrame) -> list[str]:
    pop = pd.to_numeric(race.get("popularity"), errors="coerce")
    if pop.notna().any():
        ranked = race.assign(_pop=pop).sort_values(["_pop", "multidim_rank"], ascending=[True, True])
    else:
        ranked = race.sort_values(["pure_rank_in_race", "multidim_rank"], ascending=[True, True])
    return ranked["horse_no_norm"].tolist()


def generate_fluid_bets(rank: pd.DataFrame, action: pd.DataFrame) -> pd.DataFrame:
    rank = rank.copy()
    action = action.copy()
    rank["race_id"] = rank["target_race_id"].astype(str)
    rank["horse_no_norm"] = rank["horse_no"].map(norm_no)
    action["race_id"] = action["race_id"].astype(str)
    action["horse_no_norm"] = action["horse_no"].map(norm_no)
    action_cols = [
        "race_id",
        "horse_no_norm",
        "horse_action_label",
        "is_core_candidate",
        "is_partner_candidate",
        "is_cut_candidate",
        "pure_rank_in_race",
        "race_action_type",
        "action_rule_trace",
    ]
    merged = rank.merge(action[[c for c in action_cols if c in action.columns]], on=["race_id", "horse_no_norm"], how="left", suffixes=("", "_action"))
    rows: list[dict[str, object]] = []
    for race_id, race in merged.groupby("race_id", sort=False):
        race = race.copy()
        race_date = str(pd.to_datetime(race.get("race_date", pd.Series([""])).iloc[0], errors="coerce").date())
        race_name = str(race.get("race_name", race.get("race", pd.Series([race_id]))).iloc[0])
        raw_label = str(race.get("race_label", pd.Series([""])).iloc[0]) if "race_label" in race.columns else ""
        race_label = raw_label if raw_label and raw_label != race_id else f"{race_date} {race_id} {race_name}"
        ranked = _ranked_horses(race)
        label = race.get("horse_action_label", pd.Series("", index=race.index)).fillna("").astype(str)
        core = race[label.eq("core")]["horse_no_norm"].tolist()
        partner = race[label.isin(["partner", "thin_pick"])]["horse_no_norm"].tolist()
        thin = race[label.eq("thin_pick")]["horse_no_norm"].tolist()
        if len(core) < 3:
            core = ranked[:6]
        if len(partner) < 2:
            partner = [n for n in ranked[:10] if n not in core[:3]]
        fluid_all = list(dict.fromkeys(core[:6] + partner[:4] + thin[:2] + ranked[:8]))
        lookup = {}
        for _, row in race.iterrows():
            n = str(row["horse_no_norm"])
            lookup[n] = {
                "score": row.get("multidim_score", row.get("pure_rank_score", 0.0)),
                "pure_rank": row.get("pure_rank_in_race", row.get("multidim_rank", np.nan)),
            }
        strategies = {
            "sanrenpuku_popularity_top6_box": all_trios(ranked[:6]),
            "sanrenpuku_core_box": all_trios(core[:6]),
            "sanrenpuku_core_satellite_2core": two_core_with_partners(core[:6], core[:6] + partner[:4]),
            "sanrenpuku_core_rescue_2core": two_core_with_partners(core[:6], core[:6] + thin[:2]),
            "sanrenpuku_core_rescue_2core_under25": limit_bets_by_value(two_core_with_partners(core[:6], core[:6] + thin[:2]), lookup, 25),
            "sanrenpuku_core4_sat2_rescue1_box": all_trios(core[:4] + partner[:2] + thin[:1]),
            "sanrenpuku_core5_sat2_rescue1_box": all_trios(core[:5] + partner[:2] + thin[:1]),
            "sanrenpuku_fluid_candidate_box": all_trios(fluid_all[:9]),
        }
        for strategy, bets in strategies.items():
            for ticket in sorted(bets, key=lambda x: [int(p) for p in x.split("-")]):
                nums = ticket.split("-")
                ranks = [float(lookup.get(n, {}).get("pure_rank", np.nan)) for n in nums]
                score = sum(float(lookup.get(n, {}).get("score", 0.0) or 0.0) for n in nums)
                rows.append(
                    {
                        "race_id": race_id,
                        "race_label": race_label,
                        "race_date": race_date,
                        "bet_type": "sanrenpuku",
                        "ticket": ticket,
                        "horse_numbers": ticket,
                        "original_stake": STAKE_PER_BET,
                        "source_model": "old_fluid_weekend_predict",
                        "recipe_name": strategy,
                        "trial": "old_fluid_fixed_candidate_config",
                        "confidence_score": score,
                        "reason": f"weekend prediction using old fluid trio strategy {strategy}; no result labels used",
                        "pure_rank_values": "/".join("" if math.isnan(v) else str(int(v)) for v in ranks),
                        "pure_rank_max": np.nanmax(ranks) if ranks else np.nan,
                    }
                )
    return pd.DataFrame(rows)


def join_v2(fluid: pd.DataFrame, action: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if fluid.empty:
        cols = [
            "race_id", "race_label", "bet_type", "ticket", "horse_numbers", "original_stake",
            "reduce_if_weak_v2_stake", "skip_if_v2_cut_stake", "boost_if_v2_core_stake",
            "final_recommended_stake", "filter_status", "reduce_reason", "horse_action_labels",
            "pure_rank_values", "pure_rank_max", "race_action_type", "action_rule_trace",
        ]
        return pd.DataFrame(columns=cols), pd.DataFrame()
    action = action.copy()
    action["race_id"] = action["race_id"].astype(str)
    action["horse_no_norm"] = action["horse_no"].map(norm_no)
    lookup = action.set_index(["race_id", "horse_no_norm"]).to_dict(orient="index")
    rows = []
    for _, row in fluid.iterrows():
        nums = str(row["horse_numbers"]).split("-")
        metas = [lookup.get((str(row["race_id"]), norm_no(n)), {}) for n in nums]
        labels = [str(m.get("horse_action_label", "")) for m in metas if str(m.get("horse_action_label", ""))]
        any_cut = any(str(m.get("horse_action_label", "")) == "cut" or bool(m.get("is_cut_candidate", False)) for m in metas)
        any_core = any(str(m.get("horse_action_label", "")) == "core" or bool(m.get("is_core_candidate", False)) for m in metas)
        pure_ranks = [pd.to_numeric(m.get("pure_rank_in_race"), errors="coerce") for m in metas]
        pure_rank_values = ["" if pd.isna(v) else str(int(v)) for v in pure_ranks]
        pure_rank_max = max([v for v in pure_ranks if pd.notna(v)], default=np.nan)
        original = float(row["original_stake"])
        reduce_reasons = []
        if any_cut:
            reduce_reasons.append("V2 cut")
        if pd.notna(pure_rank_max) and pure_rank_max >= 9:
            reduce_reasons.append("pure_rank>=9")
        reduce_stake = original * 0.5 if reduce_reasons else original
        skip_stake = 0.0 if any_cut else original
        boost_stake = original * 1.5 if any_core and not any_cut else (0.0 if any_cut else original)
        status = "減額" if reduce_stake < original else "通常"
        if skip_stake == 0:
            status = "除外候補"
        out = row.to_dict()
        out.update(
            {
                "reduce_if_weak_v2_stake": reduce_stake,
                "skip_if_v2_cut_stake": skip_stake,
                "boost_if_v2_core_stake": boost_stake,
                "final_recommended_stake": reduce_stake,
                "filter_status": status,
                "reduce_reason": " / ".join(reduce_reasons),
                "horse_action_labels": "|".join(labels),
                "pure_rank_values": "/".join(pure_rank_values),
                "pure_rank_max": pure_rank_max,
                "race_action_type": metas[0].get("race_action_type", "") if metas else "",
                "action_rule_trace": " / ".join(str(m.get("action_rule_trace", "")) for m in metas if str(m.get("action_rule_trace", ""))),
            }
        )
        rows.append(out)
    bet = pd.DataFrame(rows)
    race = (
        bet.groupby(["race_id", "race_label"], dropna=False)
        .agg(
            bet_count=("ticket", "count"),
            original_stake=("original_stake", "sum"),
            reduce_if_weak_v2_stake=("reduce_if_weak_v2_stake", "sum"),
            skip_if_v2_cut_stake=("skip_if_v2_cut_stake", "sum"),
            boost_if_v2_core_stake=("boost_if_v2_core_stake", "sum"),
            reduced_bet_count=("filter_status", lambda s: int((s == "減額").sum())),
            removed_bet_count=("filter_status", lambda s: int((s == "除外候補").sum())),
            race_action_type=("race_action_type", "first"),
        )
        .reset_index()
    )
    return bet, race


def write_report(path: Path, fluid: pd.DataFrame, bet: pd.DataFrame, rank: pd.DataFrame, source_note: str) -> None:
    input_races = int(rank["target_race_id"].astype(str).nunique()) if "target_race_id" in rank.columns else 0
    lines = [
        "# Weekend Old Fluid V2 Generation Report",
        "",
        f"- old_fluid_entrypoint: `scripts/evaluate_fluid_bet_candidates.py` was historical evaluation only; `scripts/predict_weekend_fluid_trio_bets.py` is the weekend prediction entrypoint.",
        f"- source_note: {source_note}",
        f"- input_race_count: {input_races}",
        f"- generated_race_count: {int(fluid['race_id'].nunique()) if not fluid.empty else 0}",
        f"- generated_bet_count: {len(fluid)}",
        f"- v2_join_success_count: {int(bet['horse_action_labels'].astype(str).str.len().gt(0).sum()) if not bet.empty else 0}",
        f"- previous_zero_reason: weekend view read historical backtest files, then strict race_id filtering found no weekend old-fluid bet rows.",
        f"- current_old_model_v2_bet_count: {len(bet)}",
        "",
        "## Notes",
        "- Old fluid evaluation logic was not changed.",
        "- V2/action layer formulas, thresholds, and reduce_if_weak_v2 rule were not changed.",
        "- No historical race_id rows are written to the weekend bet-level CSV.",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    stem = f"{args.start_date}_{args.end_date}"
    rank_csv = args.rank_csv or Path(f"outputs/weekend/weekend_multidim_rank_v2_{stem}.csv")
    action_csv = args.action_csv or Path(f"outputs/weekend/action_layer_v1_{stem}.csv")
    out_dir = Path("outputs/weekend")
    report_dir = Path("outputs/reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    rank = pd.read_csv(rank_csv, dtype={"target_race_id": str, "horse_no": str})
    action = pd.read_csv(action_csv, dtype={"race_id": str, "horse_no": str})
    fluid = generate_fluid_bets(rank, action)
    bet, race = join_v2(fluid, action)
    fluid_path = out_dir / f"weekend_fluid_trio_bet_details_{stem}.csv"
    bet_path = out_dir / f"weekend_old_model_v2_bet_level_{stem}.csv"
    race_path = out_dir / f"weekend_old_model_v2_race_level_{stem}.csv"
    fluid.to_csv(fluid_path, index=False)
    bet.to_csv(bet_path, index=False)
    race.to_csv(race_path, index=False)
    write_report(report_dir / f"weekend_old_model_v2_generation_report_{stem}.md", fluid, bet, rank, f"rank={rank_csv}; action={action_csv}")
    print(f"wrote {fluid_path} rows={len(fluid)}")
    print(f"wrote {bet_path} rows={len(bet)}")
    print(f"wrote {race_path} rows={len(race)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
