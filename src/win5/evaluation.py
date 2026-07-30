from __future__ import annotations

from dataclasses import dataclass
from math import prod
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class EvaluationResult:
    day_results: pd.DataFrame
    overall_metrics: pd.DataFrame
    yearly_metrics: pd.DataFrame
    robust_metrics: pd.DataFrame
    dominance_metrics: pd.DataFrame
    dynamic_metrics: pd.DataFrame


def _first_existing(columns: set[str], candidates: list[str]) -> str | None:
    for col in candidates:
        if col in columns:
            return col
    return None


def _as_date(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series).dt.date.astype(str)


def _split_selected(value: Any) -> list[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(v) for v in value if pd.notna(v)]
    text = str(value).strip()
    if not text:
        return []
    for sep in ["|", ",", " "]:
        if sep in text:
            return [part.strip() for part in text.split(sep) if part.strip()]
    return [text]


def normalize_selections(
    selections: pd.DataFrame,
    *,
    date_col: str | None = None,
    day_col: str | None = None,
    race_col: str = "race_id",
    horse_col: str | None = None,
    selected_col: str = "selected_horses",
    policy_name: str | None = None,
) -> pd.DataFrame:
    """Convert one-row-per-race or one-row-per-horse selections to a long table."""
    df = selections.copy()
    cols = set(df.columns)
    date_col = date_col or _first_existing(cols, ["date", "race_date", "day_id", "set_date"])
    day_col = day_col or date_col
    horse_col = horse_col or _first_existing(cols, ["horse_id", "selected_horse_id"])
    if day_col is None:
        raise ValueError("selections must include date/day_id/race_date/set_date")
    if race_col not in cols:
        raise ValueError(f"selections must include {race_col}")

    base_cols = [day_col, race_col]
    passthrough = [
        col
        for col in [
            "policy",
            "model",
            "expert",
            "expert_name",
            "scenario",
            "scenario_name",
            "candidate_source",
            "perturbation_id",
            "context_perturbation_id",
        ]
        if col in cols
    ]
    if horse_col and horse_col in cols:
        out = df[base_cols + passthrough + [horse_col]].rename(
            columns={day_col: "day_id", race_col: "race_id", horse_col: "horse_id"}
        )
    elif selected_col in cols:
        rows: list[dict[str, Any]] = []
        for row in df[base_cols + passthrough + [selected_col]].itertuples(index=False):
            payload = row._asdict()
            horses = _split_selected(payload.pop(selected_col))
            for horse_id in horses:
                rec = dict(payload)
                rec["horse_id"] = horse_id
                rows.append(rec)
        out = pd.DataFrame(rows)
        if out.empty:
            out = pd.DataFrame(columns=["day_id", "race_id", "horse_id", *passthrough])
        else:
            out = out.rename(columns={day_col: "day_id", race_col: "race_id"})
    else:
        raise ValueError("selections must include horse_id or selected_horses")

    out["day_id"] = _as_date(out["day_id"])
    out["race_id"] = out["race_id"].astype(str)
    out["horse_id"] = out["horse_id"].astype(str)
    out = out.dropna(subset=["day_id", "race_id", "horse_id"]).drop_duplicates()
    if "policy" not in out.columns:
        out["policy"] = policy_name or "policy"
    return out


def normalize_winners(winners: pd.DataFrame) -> pd.DataFrame:
    df = winners.copy()
    cols = set(df.columns)
    race_col = _first_existing(cols, ["race_id"])
    horse_col = _first_existing(cols, ["winner_horse_id", "horse_id"])
    date_col = _first_existing(cols, ["date", "race_date", "day_id", "set_date"])
    if race_col is None or horse_col is None:
        raise ValueError("winners must include race_id and winner_horse_id/horse_id")
    if "is_winner" in df.columns and horse_col == "horse_id":
        df = df[df["is_winner"].astype(bool)]
    use_cols = [race_col, horse_col] + ([date_col] if date_col else [])
    out = df[use_cols].drop_duplicates().rename(columns={race_col: "race_id", horse_col: "winner_horse_id"})
    if date_col:
        out = out.rename(columns={date_col: "day_id"})
        out["day_id"] = _as_date(out["day_id"])
    out["race_id"] = out["race_id"].astype(str)
    out["winner_horse_id"] = out["winner_horse_id"].astype(str)
    return out


def normalize_payouts(payouts: pd.DataFrame) -> pd.DataFrame:
    df = payouts.copy()
    cols = set(df.columns)
    day_col = _first_existing(cols, ["day_id", "date", "race_date", "set_date"])
    payout_col = _first_existing(cols, ["win5_payout", "win5_payout_yen", "payout_yen", "return_yen"])
    if day_col is None or payout_col is None:
        raise ValueError("payouts must include day/date and win5_payout/win5_payout_yen/payout_yen")
    out = df[[day_col, payout_col]].drop_duplicates().rename(columns={day_col: "day_id", payout_col: "win5_payout"})
    out["day_id"] = _as_date(out["day_id"])
    out["win5_payout"] = pd.to_numeric(out["win5_payout"], errors="coerce").fillna(0.0)
    return out


def _roi(payout: float, cost: float) -> float:
    return float(payout / cost) if cost else np.nan


def evaluate_policy(
    selections: pd.DataFrame,
    winners: pd.DataFrame,
    payouts: pd.DataFrame,
    *,
    horse_metadata: pd.DataFrame | None = None,
    budget_yen: int | float | None = None,
    unit_cost_yen: int = 100,
    policy_name: str | None = None,
) -> EvaluationResult:
    """Evaluate any WIN5 policy that returns selected horses per race."""
    selected = normalize_selections(selections, policy_name=policy_name)
    winner = normalize_winners(winners)
    payout = normalize_payouts(payouts)

    if horse_metadata is not None and not horse_metadata.empty:
        meta = horse_metadata.copy()
        meta["race_id"] = meta["race_id"].astype(str)
        meta["horse_id"] = meta["horse_id"].astype(str)
        selected = selected.merge(meta.drop_duplicates(["race_id", "horse_id"]), on=["race_id", "horse_id"], how="left")

    race_sets = (
        selected.groupby(["policy", "day_id", "race_id"], dropna=False)
        .agg(
            selected_horses=("horse_id", lambda s: "|".join(sorted(set(map(str, s))))),
            n_selected=("horse_id", "nunique"),
        )
        .reset_index()
    )
    race_sets = race_sets.merge(winner[["race_id", "winner_horse_id"]].drop_duplicates(), on="race_id", how="left")
    race_sets["race_hit"] = race_sets.apply(
        lambda r: str(r["winner_horse_id"]) in set(str(r["selected_horses"]).split("|")),
        axis=1,
    )

    rows: list[dict[str, Any]] = []
    for (policy, day_id), g in race_sets.groupby(["policy", "day_id"], sort=True):
        counts = g["n_selected"].astype(int).tolist()
        points = int(prod(counts)) if counts else 0
        cost = points * unit_cost_yen
        purchased = bool(points > 0 and (budget_yen is None or cost <= budget_yen))
        hit = bool(purchased and g["race_hit"].all() and g["race_id"].nunique() == 5)
        rows.append(
            {
                "policy": policy,
                "day_id": day_id,
                "date": day_id,
                "year": int(str(day_id)[:4]),
                "race_ids": "|".join(g["race_id"].astype(str).tolist()),
                "selected_horses_by_race": " / ".join(
                    f"{r.race_id}:{r.selected_horses}" for r in g.itertuples(index=False)
                ),
                "n_races": int(g["race_id"].nunique()),
                "points": points,
                "cost": float(cost if purchased else 0.0),
                "over_budget": bool(budget_yen is not None and cost > budget_yen),
                "purchased": purchased,
                "hit": hit,
            }
        )

    day = pd.DataFrame(rows).merge(payout, on="day_id", how="left")
    day["win5_payout"] = day["win5_payout"].fillna(0.0)
    day["payout"] = np.where(day["hit"], day["win5_payout"], 0.0)
    day["profit"] = day["payout"] - day["cost"]
    day["roi"] = day.apply(lambda r: _roi(r["payout"], r["cost"]), axis=1)

    overall = _overall_metrics(day)
    yearly = _yearly_metrics(day)
    robust = _robust_metrics(day, yearly)
    dominance = _dominance_metrics(selected, winner, horse_metadata=horse_metadata)
    dynamic = _dynamic_metrics(selected)
    return EvaluationResult(day, overall, yearly, robust, dominance, dynamic)


def _overall_metrics(day: pd.DataFrame) -> pd.DataFrame:
    cost = float(day["cost"].sum())
    payout = float(day["payout"].sum())
    return pd.DataFrame(
        [
            {
                "n_days": int(len(day)),
                "hit_days": int(day["hit"].sum()),
                "hit_rate": float(day["hit"].mean()) if len(day) else np.nan,
                "total_points": int(day["points"].sum()),
                "avg_points": float(day["points"].mean()) if len(day) else np.nan,
                "total_cost": cost,
                "total_payout": payout,
                "profit": payout - cost,
                "ROI": _roi(payout, cost),
            }
        ]
    )


def _yearly_metrics(day: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for year, g in day.groupby("year", sort=True):
        cost = float(g["cost"].sum())
        payout = float(g["payout"].sum())
        rows.append(
            {
                "year": int(year),
                "hit_days": int(g["hit"].sum()),
                "avg_points": float(g["points"].mean()) if len(g) else np.nan,
                "total_cost": cost,
                "total_payout": payout,
                "profit": payout - cost,
                "ROI": _roi(payout, cost),
            }
        )
    return pd.DataFrame(rows)


def _max_drawdown(profit_series: pd.Series) -> float:
    cumulative = profit_series.cumsum()
    running_peak = cumulative.cummax().clip(lower=0)
    drawdown = running_peak - cumulative
    return float(drawdown.max()) if len(drawdown) else 0.0


def _roi_excluding_largest(day: pd.DataFrame, k: int) -> float:
    if day.empty:
        return np.nan
    drop_idx = day.sort_values("payout", ascending=False).head(k).index
    g = day.drop(index=drop_idx)
    return _roi(float(g["payout"].sum()), float(g["cost"].sum()))


def _roi_with_cap(day: pd.DataFrame, cap: int) -> float:
    capped = day["payout"].clip(upper=cap)
    return _roi(float(capped.sum()), float(day["cost"].sum()))


def _robust_metrics(day: pd.DataFrame, yearly: pd.DataFrame) -> pd.DataFrame:
    ordered = day.sort_values("day_id")
    return pd.DataFrame(
        [
            {
                "worst_year_profit": float(yearly["profit"].min()) if not yearly.empty else np.nan,
                "worst_year_ROI": float(yearly["ROI"].min()) if not yearly.empty else np.nan,
                "max_drawdown": _max_drawdown(ordered["profit"]) if "profit" in ordered else np.nan,
                "ROI_excluding_largest_payout_1": _roi_excluding_largest(day, 1),
                "ROI_excluding_largest_payout_2": _roi_excluding_largest(day, 2),
                "ROI_excluding_largest_payout_3": _roi_excluding_largest(day, 3),
                "ROI_with_payout_cap_500k": _roi_with_cap(day, 500_000),
                "ROI_with_payout_cap_1M": _roi_with_cap(day, 1_000_000),
                "ROI_with_payout_cap_2M": _roi_with_cap(day, 2_000_000),
                "ROI_with_payout_cap_5M": _roi_with_cap(day, 5_000_000),
            }
        ]
    )


def _dominance_metrics(
    selected: pd.DataFrame,
    winners: pd.DataFrame,
    *,
    horse_metadata: pd.DataFrame | None = None,
) -> pd.DataFrame:
    if "horse_power_rank" not in selected.columns:
        keys = [
            "selected_avg_horse_power_rank",
            "selected_median_horse_power_rank",
            "selected_rank1_2_share",
            "selected_rank1_3_share",
            "selected_rank1_5_share",
            "selected_rank6_10_share",
            "non_contiguous_pick_rate",
            "mid_rank_pick_rate",
            "mid_rank_winner_capture",
            "top_rank_preservation",
            "rank_dominance_ratio",
        ]
        return pd.DataFrame([{key: np.nan for key in keys}])

    s = selected.copy()
    s["horse_power_rank"] = pd.to_numeric(s["horse_power_rank"], errors="coerce")
    ranks = s["horse_power_rank"].dropna()
    race_rank_sets = s.dropna(subset=["horse_power_rank"]).groupby(["day_id", "race_id"])["horse_power_rank"].apply(
        lambda x: sorted(set(int(v) for v in x if pd.notna(v)))
    )
    non_contig = race_rank_sets.apply(lambda vals: vals != list(range(1, len(vals) + 1))) if len(race_rank_sets) else pd.Series(dtype=bool)
    mid_winner_capture = np.nan
    if horse_metadata is not None and "horse_power_rank" in horse_metadata.columns:
        meta = horse_metadata.copy()
        meta["race_id"] = meta["race_id"].astype(str)
        meta["horse_id"] = meta["horse_id"].astype(str)
        meta["horse_power_rank"] = pd.to_numeric(meta["horse_power_rank"], errors="coerce")
        winner_rank = winners[["race_id", "winner_horse_id"]].drop_duplicates().merge(
            meta[["race_id", "horse_id", "horse_power_rank"]].drop_duplicates(["race_id", "horse_id"]),
            left_on=["race_id", "winner_horse_id"],
            right_on=["race_id", "horse_id"],
            how="left",
        )
        mid_winners = winner_rank[winner_rank["horse_power_rank"].between(6, 10, inclusive="both")]
        if not mid_winners.empty:
            selected_keys = set(zip(s["race_id"].astype(str), s["horse_id"].astype(str)))
            captured = [
                (str(row.race_id), str(row.winner_horse_id)) in selected_keys
                for row in mid_winners.itertuples(index=False)
            ]
            mid_winner_capture = float(np.mean(captured)) if captured else np.nan
    rank1 = s[s["horse_power_rank"] == 1].groupby(["day_id", "race_id"]).size()
    top_preservation = float((rank1 > 0).mean()) if len(race_rank_sets) else np.nan
    share_1_5 = float((ranks <= 5).mean()) if len(ranks) else np.nan
    share_6_10 = float(ranks.between(6, 10, inclusive="both").mean()) if len(ranks) else np.nan
    return pd.DataFrame(
        [
            {
                "selected_avg_horse_power_rank": float(ranks.mean()) if len(ranks) else np.nan,
                "selected_median_horse_power_rank": float(ranks.median()) if len(ranks) else np.nan,
                "selected_rank1_2_share": float((ranks <= 2).mean()) if len(ranks) else np.nan,
                "selected_rank1_3_share": float((ranks <= 3).mean()) if len(ranks) else np.nan,
                "selected_rank1_5_share": share_1_5,
                "selected_rank6_10_share": share_6_10,
                "non_contiguous_pick_rate": float(non_contig.mean()) if len(non_contig) else np.nan,
                "mid_rank_pick_rate": share_6_10,
                "mid_rank_winner_capture": mid_winner_capture,
                "top_rank_preservation": top_preservation,
                "rank_dominance_ratio": float(share_1_5 / share_6_10) if share_6_10 and share_6_10 > 0 else np.inf,
            }
        ]
    )


def _entropy(values: pd.Series) -> float:
    counts = values.dropna().astype(str).value_counts()
    if counts.empty:
        return np.nan
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())


def _mean_perturbed_jaccard_change(selected: pd.DataFrame) -> float:
    perturb_col = _first_existing(set(selected.columns), ["perturbation_id", "context_perturbation_id"])
    if perturb_col is None:
        return np.nan
    changes = []
    for (_, race_id), g in selected.groupby(["day_id", "race_id"], sort=False):
        variants = {
            str(k): set(v["horse_id"].astype(str))
            for k, v in g.groupby(perturb_col)
            if pd.notna(k)
        }
        if len(variants) < 2:
            continue
        base_key = "base" if "base" in variants else sorted(variants)[0]
        base = variants[base_key]
        for key, slate in variants.items():
            if key == base_key:
                continue
            union = base | slate
            if union:
                changes.append(1.0 - (len(base & slate) / len(union)))
    return float(np.mean(changes)) if changes else np.nan


def _dynamic_metrics(selected: pd.DataFrame) -> pd.DataFrame:
    expert_col = _first_existing(set(selected.columns), ["expert", "expert_name", "candidate_source"])
    scenario_col = _first_existing(set(selected.columns), ["scenario", "scenario_name"])
    scenario_crossing_rate = np.nan
    if scenario_col:
        by_race = selected.groupby(["day_id", "race_id"])[scenario_col].nunique(dropna=True)
        scenario_crossing_rate = float((by_race > 1).mean()) if len(by_race) else np.nan
    jaccard_change = _mean_perturbed_jaccard_change(selected)
    return pd.DataFrame(
        [
            {
                "expert_entropy": _entropy(selected[expert_col]) if expert_col else np.nan,
                "scenario_entropy": _entropy(selected[scenario_col]) if scenario_col else np.nan,
                "scenario_crossing_rate": scenario_crossing_rate,
                "counterfactual_sensitivity": jaccard_change,
                "slate_jaccard_change_under_context_perturbation": jaccard_change,
            }
        ]
    )


def flatten_metric_frames(result: EvaluationResult) -> pd.DataFrame:
    frames = []
    for name in ["overall_metrics", "robust_metrics", "dominance_metrics", "dynamic_metrics"]:
        frame = getattr(result, name).copy()
        frame.insert(0, "metric_group", name.replace("_metrics", ""))
        frames.append(frame)
    return pd.concat(frames, ignore_index=True, sort=False)
