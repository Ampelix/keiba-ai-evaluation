from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import pandas as pd

from scripts import apply_win5_cluster_candidate_view as cv

from .decision_layer import build_race_decisions
from .horse_thesis_layer import build_horse_thesis


WIN5_IDS_20260614 = [
    "202605030410",
    "202609030410",
    "202602010211",
    "202605030411",
    "202609030411",
]


def num(s: pd.Series | Any, index: pd.Index | None = None) -> pd.Series:
    if isinstance(s, pd.Series):
        return pd.to_numeric(s, errors="coerce")
    return pd.to_numeric(pd.Series(s, index=index), errors="coerce")


def boolish(s: pd.Series) -> pd.Series:
    if s.dtype == object:
        return s.astype(str).str.lower().isin(["true", "1", "yes", "y"])
    return s.fillna(False).astype(bool)


def clean_id(s: pd.Series) -> pd.Series:
    return s.astype(str).str.replace(r"\.0$", "", regex=True).str.strip().replace({"nan": "", "None": "", "<NA>": ""})


def path_count(text: Any) -> int:
    value = str(text or "").strip()
    if not value:
        return 0
    return len([p for p in value.split(" | ") if p.strip()])


def load_current_frame(rank_csv: Path, shutuba_csv: Path, race_ids: list[str]) -> tuple[pd.DataFrame, list[str]]:
    warnings: list[str] = []
    rank_raw = pd.read_csv(rank_csv, dtype=str, encoding="utf-8-sig").fillna("")
    shut_raw = pd.read_csv(shutuba_csv, dtype=str, encoding="utf-8-sig").fillna("")
    rank = cv.normalize_multidim(rank_raw)
    shut = cv.normalize_shutuba(shut_raw)
    rank["race_id"] = clean_id(rank["race_id"])
    shut["race_id"] = clean_id(shut["race_id"])
    rank["horse_id"] = clean_id(rank["horse_id"])
    shut["horse_id"] = clean_id(shut["horse_id"])
    rank = rank[rank["race_id"].isin(race_ids)].copy()
    shut = shut[shut["race_id"].isin(race_ids)].copy()

    base = rank.merge(shut, on=["race_id", "horse_id"], how="left", suffixes=("", "_shutuba"))
    for col in [
        "race_date",
        "race_name",
        "race_no",
        "surface",
        "distance",
        "distance_group",
        "class_group",
        "horse_name",
        "horse_no",
        "frame_no",
        "jockey",
        "current_popularity",
        "current_win_odds",
    ]:
        alt = f"{col}_shutuba"
        if alt not in base.columns:
            continue
        raw_left = base[col] if col in base.columns else pd.Series("", index=base.index)
        left = raw_left.astype(str).str.strip()
        right = base[alt].astype(str).str.strip()
        missing = raw_left.isna() | left.isin(["", "nan", "None", "<NA>"])
        base[col] = base[col].where(~missing, base[alt])
        base = base.drop(columns=[alt], errors="ignore")

    # Carry fields that normalize_shutuba does not expose.
    extra_cols = [
        "entry_order",
        "sex_age",
        "predicted_win_odds",
        "predicted_popularity",
        "predicted_odds_status",
        "predicted_odds_official_datetime",
        "start_time",
        "course",
        "race_no",
        "field_size",
    ]
    extras = shut_raw.copy()
    extras["race_id"] = clean_id(extras.get("target_race_id", extras.get("race_id", pd.Series("", index=extras.index))))
    extras["horse_id"] = clean_id(extras["horse_id"])
    extra_keep = ["race_id", "horse_id"] + [c for c in extra_cols if c in extras.columns]
    base = base.merge(extras[extra_keep].drop_duplicates(["race_id", "horse_id"]), on=["race_id", "horse_id"], how="left", suffixes=("", "_extra"))
    for col in extra_cols:
        alt = f"{col}_extra"
        if alt in base.columns:
            if col not in base.columns:
                base[col] = base[alt]
            else:
                raw_left = base[col]
                left = raw_left.astype(str).str.strip()
                base[col] = base[col].where(~(raw_left.isna() | left.isin(["", "nan", "None", "<NA>"])), base[alt])
            base = base.drop(columns=[alt], errors="ignore")

    # Preserve the current multidim axis while forcing DB-past-run enrichment for the
    # feature columns that reasoning expects.
    base["old_multidim_rank"] = base["model_rank"]
    base["old_multidim_score"] = base["model_score"]
    for col in [
        "performance_profile_rank_v2_in_race",
        "surface_distance_rating_rank_in_race",
        "recent_rating_rank_in_race",
        "pace_fit_overall_score_rank",
        "dominant_front_score_rank",
    ]:
        base = base.drop(columns=[col], errors="ignore")
    warnings.append("current_bridge:forced_db_past_run_feature_enrich")
    return base, warnings


def build_reasoning_current(rank_csv: Path, shutuba_csv: Path, output_dir: Path, date_key: str, race_ids: list[str]) -> dict[str, Path]:
    source, warnings = load_current_frame(rank_csv, shutuba_csv, race_ids)
    enriched, warnings = cv.enrich_weekend_features_from_db(source, warnings)
    candidate = cv.classify_rows(enriched, warnings)
    candidate = cv.merge_popularity_adjusted_filter(candidate, warnings)
    candidate = cv.add_readable_columns(candidate)
    thesis = build_horse_thesis(candidate)
    thesis["win_path_count"] = thesis["win_paths"].map(path_count)
    decisions = build_race_decisions(candidate, thesis)

    runner = candidate.merge(
        thesis[
            [
                "race_id",
                "horse_id",
                "base_score",
                "base_rank",
                "win_probability",
                "reasoning_score",
                "scenario_fit_score",
                "overlay_score",
                "fragility_score",
                "final_decision",
                "win_path_count",
                "win_paths",
                "lose_paths",
                "evidence_for",
                "evidence_against",
                "decision_reason",
                "style_profile",
            ]
        ],
        on=["race_id", "horse_id"],
        how="left",
    )
    runner = runner.merge(
        decisions[
            [
                "race_id",
                "decision_type",
                "scenario_summary",
                "scenario_conflict_score",
                "favorite_fragility_score",
                "upset_candidate_count",
                "core_candidate_count",
                "reason_for_decision_type",
            ]
        ],
        on="race_id",
        how="left",
    )
    runner = add_current_proxy_failure_features(runner)
    runner["do_not_drop"] = (
        runner["final_decision"].astype(str).isin(["core", "backup"])
        & (num(runner["scenario_fit_score"]).fillna(0).ge(0.55) | num(runner["win_path_count"]).fillna(0).ge(2))
        & num(runner["fragility_score"]).fillna(1).le(0.35)
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    runner_path = output_dir / f"current_win5_reasoning_features_{date_key}.csv"
    thesis_path = output_dir / f"horse_thesis_{date_key}.csv"
    race_path = output_dir / f"race_reasoning_{date_key}.csv"
    diag_path = output_dir / f"current_win5_reasoning_feature_diagnostics_{date_key}.csv"
    runner.to_csv(runner_path, index=False, encoding="utf-8-sig")
    thesis.to_csv(thesis_path, index=False, encoding="utf-8-sig")
    decisions.to_csv(race_path, index=False, encoding="utf-8-sig")
    diagnostics(runner, warnings).to_csv(diag_path, index=False, encoding="utf-8-sig")
    return {"runner": runner_path, "thesis": thesis_path, "race": race_path, "diagnostics": diag_path}


def add_current_proxy_failure_features(runner: pd.DataFrame) -> pd.DataFrame:
    out = runner.copy()
    out["proxy_rank"] = num(out.get("old_multidim_rank", out.get("model_rank", pd.Series(index=out.index)))).fillna(
        num(out.get("model_rank", pd.Series(index=out.index)))
    )
    out["proxy_score"] = num(out.get("old_multidim_score", out.get("model_score", pd.Series(index=out.index)))).fillna(
        num(out.get("model_score", pd.Series(index=out.index)))
    )
    rows: list[dict[str, object]] = []
    for rid, g in out.groupby("race_id", sort=False):
        gg = g.sort_values("proxy_rank").copy()
        scores = num(gg["proxy_score"]).fillna(0)
        by_rank = gg.assign(_score=scores).set_index("proxy_rank")
        s1 = _score_at(by_rank, 1)
        s3 = _score_at(by_rank, 3)
        s5 = _score_at(by_rank, 5)
        s6 = _score_at(by_rank, 6)
        s8 = _score_at(by_rank, 8)
        rank48 = gg[num(gg["proxy_rank"]).between(4, 8, inclusive="both")]
        rank68 = gg[num(gg["proxy_rank"]).between(6, 8, inclusive="both")]
        rank8 = gg[num(gg["proxy_rank"]).eq(8)]
        tail_score = _rank_pct(rank48.get("reasoning_score", pd.Series(dtype=float))).max()
        tail_fit = num(rank48.get("scenario_fit_score", pd.Series(dtype=float))).max()
        tail_paths = num(rank48.get("win_path_count", pd.Series(dtype=float))).max()
        rank68_fit = num(rank68.get("scenario_fit_score", pd.Series(dtype=float))).max()
        rank68_paths = num(rank68.get("win_path_count", pd.Series(dtype=float))).max()
        rank8_value = (
            float(num(rank8.get("scenario_fit_score", pd.Series(dtype=float))).max() or 0)
            + 0.18 * float(num(rank8.get("win_path_count", pd.Series(dtype=float))).max() or 0)
            + 0.10 * float(num(rank8.get("reasoning_score", pd.Series(dtype=float))).max() or 0)
            - 0.50 * float(num(rank8.get("fragility_score", pd.Series(dtype=float))).max() or 0)
        )
        conflict = float(num(gg.get("scenario_conflict_score", pd.Series([0]))).max() or 0)
        fav_frag = float(num(gg.get("favorite_fragility_score", pd.Series([0]))).max() or 0)
        decision = str(gg.get("decision_type", pd.Series([""])).iloc[0])
        do_not_drop_count = int(
            (
                gg["final_decision"].astype(str).isin(["core", "backup"])
                & num(gg["proxy_rank"]).between(4, 8, inclusive="both")
                & (num(gg.get("scenario_fit_score", 0)).fillna(0).ge(0.55) | num(gg.get("win_path_count", 0)).fillna(0).ge(2))
                & num(gg.get("fragility_score", 1)).fillna(1).le(0.35)
            ).sum()
        )
        stability = _clip(
            0.35 * _positive_gap(s1, s3)
            + 0.30 * _positive_gap(s3, s6)
            + 0.20 * _positive_gap(s5, s8)
            + 0.15 * (1.0 - min(fav_frag, 1.0))
        )
        race_risk = _clip(
            0.20 * conflict
            + 0.20 * fav_frag
            + 0.20 * min(float(tail_fit or 0), 1.0)
            + 0.15 * min(float(tail_paths or 0) / 4.0, 1.0)
            + 0.15 * min(do_not_drop_count / 2.0, 1.0)
            + 0.10 * (1.0 - stability)
        )
        rank6_8_rescue_prob = _clip(0.30 * min(float(rank68_fit or 0), 1.0) + 0.25 * min(float(rank68_paths or 0) / 4.0, 1.0) + 0.25 * race_risk + 0.20 * (1.0 - stability))
        rank8_needed_prob = _clip(0.35 * max(rank8_value, 0.0) + 0.30 * race_risk + 0.20 * (decision in {"chaotic_wide", "upset_target"}) + 0.15 * (1.0 - stability))
        failure = _clip(
            0.22 * (1.0 - stability)
            + 0.18 * rank6_8_rescue_prob
            + 0.14 * rank8_needed_prob
            + 0.14 * min(float(tail_fit or 0), 1.0)
            + 0.10 * min(float(tail_paths or 0) / 4.0, 1.0)
            + 0.10 * min(do_not_drop_count / 2.0, 1.0)
            + 0.07 * conflict
            + 0.05 * fav_frag
        )
        rows.append(
            {
                "race_id": rid,
                "proxy_stability_score": stability,
                "race_risk_score": race_risk,
                "tail_race_score": _clip(0.45 * race_risk + 0.30 * rank6_8_rescue_prob + 0.25 * rank8_needed_prob),
                "rank6_8_rescue_prob": rank6_8_rescue_prob,
                "rank8_needed_prob": rank8_needed_prob,
                "proxy_failure_risk_rule_current": failure,
                "max_reasoning_score_rank4_8": float(tail_score) if pd.notna(tail_score) else 0.0,
                "max_scenario_fit_rank4_8": float(tail_fit) if pd.notna(tail_fit) else 0.0,
                "max_win_path_count_rank4_8": float(tail_paths) if pd.notna(tail_paths) else 0.0,
                "do_not_drop_count_rank4_8": do_not_drop_count,
            }
        )
    race = pd.DataFrame(rows)
    return out.merge(race, on="race_id", how="left")


def _score_at(by_rank: pd.DataFrame, rank: int) -> float:
    try:
        row = by_rank.loc[float(rank)]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        return float(row["_score"])
    except Exception:
        return 0.0


def _positive_gap(a: float, b: float) -> float:
    return _clip((float(a or 0.0) - float(b or 0.0)) * 4.0)


def _rank_pct(s: pd.Series) -> pd.Series:
    vals = num(s)
    if vals.empty:
        return vals
    return vals.rank(pct=True)


def _clip(v: float) -> float:
    try:
        if math.isnan(v):
            return 0.0
    except Exception:
        pass
    return float(max(0.0, min(1.0, v)))


def diagnostics(runner: pd.DataFrame, warnings: list[str]) -> pd.DataFrame:
    rows = [{"field": "warning", "present": True, "non_null": len(warnings), "coverage": 1.0, "note": " | ".join(warnings[:20])}]
    fields = [
        "db_past_run_count",
        "performance_profile_rank_v2_in_race",
        "surface_distance_rating_rank_in_race",
        "pace_fit_overall_score_rank",
        "dominant_front_score_rank",
        "positive_signal_count",
        "core_signal_count",
        "rescue_signal_count",
        "condition_fit",
        "has_high_late_run",
        "has_front_sustain_run",
        "reasoning_score",
        "scenario_fit_score",
        "win_path_count",
        "fragility_score",
        "decision_type",
        "do_not_drop",
        "proxy_failure_risk_rule_current",
        "rank6_8_rescue_prob",
        "rank8_needed_prob",
        "predicted_win_odds",
        "predicted_popularity",
        "horse_no",
        "frame_no",
    ]
    total = max(len(runner), 1)
    for field in fields:
        present = field in runner.columns
        if present:
            s = runner[field]
            non_null = int(s.astype(str).str.strip().replace({"nan": "", "None": "", "<NA>": ""}).ne("").sum())
        else:
            non_null = 0
        rows.append({"field": field, "present": present, "non_null": non_null, "coverage": non_null / total, "note": ""})
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description="Build current WIN5 reasoning bridge features from weekend rank/shutuba CSVs.")
    ap.add_argument("--date-key", default="20260614")
    ap.add_argument("--rank-csv", type=Path, default=Path("reports/weekend/weekend_multidim_rank_2026-06-14.csv"))
    ap.add_argument("--shutuba-csv", type=Path, default=Path("reports/weekend/weekend_shutuba_2026-06-14.csv"))
    ap.add_argument("--output-dir", type=Path, default=Path("outputs/reasoning"))
    ap.add_argument(
        "--race-id",
        action="append",
        default=[],
        help="WIN5 race_id to include. Repeat for all 5 races. Defaults to the 20260614 WIN5 set.",
    )
    args = ap.parse_args()
    race_ids = args.race_id or WIN5_IDS_20260614
    paths = build_reasoning_current(args.rank_csv, args.shutuba_csv, args.output_dir, args.date_key, race_ids)
    for p in paths.values():
        print(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
