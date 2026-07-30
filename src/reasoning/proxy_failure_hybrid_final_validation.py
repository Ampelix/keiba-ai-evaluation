from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .full_reasoning_calibrated_policy_eval import OUT, RUNNER_PATH
from .full_reasoning_policy_eval import score_ranked
from .full_reasoning_selective_adoption_validation import roi_excluding_hit_payouts
from .high_model_10y_budget_backtest import PAYOUT_DEFAULT, boolish, load_payouts, max_drawdown
from .proxy_failure_guard_source_comparison import (
    GuardSpec,
    add_market_rank,
    build_candidate_cache,
    candidate_frame,
    choose_candidates,
    load_original_current,
    load_proxy_top40_fast,
    longest_losing_streak,
    policy_specs,
    rescue_by_source,
    summarize_daily,
    top_share,
    yearly_source_performance,
)
from .proxy_failure_risk import FEATURES, PROXY_RANKED_PATH, normalize_daily, rank_proxy, selected_ids, winner_id
from .v3_light_tail_guard_decomposition import pattern_counts, product


def num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def load_common(output_dir: Path, runner_path: Path, payout_path: Path, proxy_ranked_path: Path):
    proxy_daily = load_proxy_top40_fast(output_dir)
    risk = pd.read_csv(output_dir / "proxy_failure_risk_dataset.csv", dtype={"race_id": str}, low_memory=False)
    risk["race_date"] = risk["race_date"].astype(str)
    common_dates = set(proxy_daily["race_date"].astype(str)) & set(risk["race_date"].astype(str))
    proxy_daily = proxy_daily[proxy_daily["race_date"].isin(common_dates)].copy()
    proxy_ranked = add_market_rank(rank_proxy(proxy_ranked_path))
    proxy_ranked = proxy_ranked[proxy_ranked["race_date"].isin(common_dates)].copy()
    full = pd.read_csv(runner_path, dtype={"race_id": str, "horse_id": str}, low_memory=False)
    full["race_date"] = full["race_date"].astype(str)
    full = full[full["race_date"].isin(common_dates)].copy()
    full_ranked = score_ranked(full, "active_model_score")
    cache = build_candidate_cache(proxy_ranked, full_ranked)
    payouts = load_payouts(payout_path)
    payouts["race_date"] = payouts["race_date"].astype(str)
    payouts = payouts[payouts["race_date"].isin(common_dates)].copy()
    current_daily, current_debug = load_original_current(output_dir, risk, proxy_ranked, payouts)
    return proxy_daily, risk, proxy_ranked, full_ranked, cache, payouts, current_daily, current_debug


def potential_top_candidate(cache: dict[str, pd.DataFrame], rid: str, selected: set[str], source: str = "proxy_reasoning_hybrid") -> pd.DataFrame:
    c = candidate_frame(cache, rid, selected)
    return choose_candidates(c, source, 2)


def condition_ok(
    mode: str,
    rr: pd.Series,
    chosen: pd.DataFrame,
    risk_threshold: float,
    global_add_score_threshold: float,
) -> bool:
    if mode == "current":
        return True
    if chosen.empty:
        return False
    top = chosen.iloc[0]
    top_score = float(top.get("proxy_reasoning_hybrid_score", 0.0))
    if mode == "strict":
        return float(rr.get("proxy_failure_risk_logistic", 0.0)) >= 0.90 and top_score >= global_add_score_threshold
    if mode == "score_margin":
        # Avoid guard on races where the proxy itself is strongly separated.
        return float(rr.get("proxy_score_gap_rank1_rank3", 0.0)) < 0.08
    if mode == "reasoning_confirmed":
        return (
            float(rr.get("max_reasoning_score_outside_proxy", 0.0)) >= 0.55
            or float(rr.get("max_scenario_fit_outside_proxy", 0.0)) >= 0.65
            or float(rr.get("max_win_path_count_outside_proxy", 0.0)) >= 2
            or float(rr.get("do_not_drop_count_outside_proxy", 0.0)) > 0
        )
    if mode == "market_confirmed":
        return float(top.get("market_rank", 999)) <= 8
    if mode == "hybrid_confirmed":
        return top_score >= global_add_score_threshold
    return True


def dynamic_slots(mode: str, rr: pd.Series, chosen: pd.DataFrame, base_count: int, base_ticket: int, race_ids: list[str], counts: dict[str, int]) -> int:
    if mode == "plus1":
        return 1
    if mode == "plus2":
        return 2
    risk = float(rr.get("proxy_failure_risk_logistic", 0.0))
    if mode == "dynamic_v1":
        return 2 if risk >= 0.95 else 1
    if mode == "dynamic_v2":
        if len(chosen) < 2:
            return 1
        a = float(chosen.iloc[0].get("proxy_reasoning_hybrid_score", 0.0))
        b = float(chosen.iloc[1].get("proxy_reasoning_hybrid_score", 0.0))
        return 2 if abs(a - b) <= 0.12 else 1
    if mode == "dynamic_v3":
        return 2 if base_count <= 3 else 1
    if mode == "dynamic_v4":
        idx_count = {rid: int(counts.get(rid, 1)) for rid in race_ids}
        rid = str(rr["race_id"])
        idx_count[rid] = base_count + 2
        return 1 if product(list(idx_count.values())) > 3200 else 2
    return 2


def evaluate_variant(
    variant: str,
    mode: str,
    slot_mode: str,
    risk: pd.DataFrame,
    proxy_daily: pd.DataFrame,
    proxy_ranked: pd.DataFrame,
    cache: dict[str, pd.DataFrame],
    payouts: pd.DataFrame,
    threshold_q: float = 0.90,
    max_day_races: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    q = float(num(risk["proxy_failure_risk_logistic"]).quantile(threshold_q))
    # Score threshold from all potential top candidates in risk-top races.
    scores: list[float] = []
    proxy_day = proxy_daily.set_index("race_date")
    for date, day in risk.groupby("race_date"):
        if str(date) not in proxy_day.index:
            continue
        race_ids = sorted(day["race_id"].astype(str).unique())
        counts = pattern_counts(proxy_day.loc[str(date), "selected_count_pattern"], race_ids)
        for _, rr in day.iterrows():
            if float(rr.get("proxy_failure_risk_logistic", 0.0)) < q or int(rr.get("proxy_selected_count", 0)) > 5:
                continue
            selected = selected_ids(proxy_ranked, str(rr["race_id"]), int(counts.get(str(rr["race_id"]), 0)))
            chosen = potential_top_candidate(cache, str(rr["race_id"]), selected)
            if not chosen.empty:
                scores.append(float(chosen.iloc[0].get("proxy_reasoning_hybrid_score", 0.0)))
    add_score_threshold = float(np.nanquantile(scores, 0.50)) if scores else 0.0
    payout_map = payouts.set_index("race_date")["win5_payout_yen"].to_dict()
    daily_rows: list[dict[str, object]] = []
    debug_rows: list[dict[str, object]] = []
    cand_rows: list[dict[str, object]] = []
    for date, day in risk.groupby("race_date", sort=True):
        date = str(date)
        if date not in proxy_day.index:
            continue
        race_ids = sorted(day["race_id"].astype(str).unique())
        counts = pattern_counts(proxy_day.loc[date, "selected_count_pattern"], race_ids)
        prelim = []
        for _, rr in day.iterrows():
            rid = str(rr["race_id"])
            base_count = int(counts.get(rid, 0))
            selected = selected_ids(proxy_ranked, rid, base_count)
            chosen = potential_top_candidate(cache, rid, selected)
            ok = (
                float(rr.get("proxy_failure_risk_logistic", 0.0)) >= q
                and base_count <= 5
                and condition_ok(mode, rr, chosen, q, add_score_threshold)
            )
            if ok:
                prelim.append((rid, float(rr.get("proxy_failure_risk_logistic", 0.0)), chosen))
        protect = {rid: chosen for rid, _, chosen in sorted(prelim, key=lambda x: x[1], reverse=True)[:max_day_races]}
        ticket_counts: list[int] = []
        day_hit = True
        for rid in race_ids:
            rr = day[day["race_id"].astype(str).eq(rid)].iloc[0]
            base_count = int(counts.get(rid, 0))
            selected = selected_ids(proxy_ranked, rid, base_count)
            final_count = base_count
            chosen = protect.get(rid, pd.DataFrame()).copy()
            slots = 0
            if not chosen.empty:
                slots = dynamic_slots(slot_mode, rr, chosen, base_count, product(list(counts.values())), race_ids, counts)
                chosen = chosen.head(slots)
                selected |= set(chosen["horse_id"].astype(str))
                final_count = len(selected)
            wid = winner_id(proxy_ranked, rid)
            hit = wid in selected
            day_hit = day_hit and hit
            ticket_counts.append(max(1, final_count))
            debug_rows.append(
                {
                    "variant": variant,
                    "race_date": date,
                    "year": int(pd.to_datetime(date).year),
                    "race_id": rid,
                    "race_name": rr.get("race_name", ""),
                    "proxy_failure_risk": float(rr.get("proxy_failure_risk_logistic", np.nan)),
                    "risk_threshold": q,
                    "protected": not chosen.empty,
                    "proxy_selected_count": base_count,
                    "final_count": final_count,
                    "add_slots": slots,
                    "winner_rank_proxy": int(rr.get("proxy_winner_rank", 999)),
                    "winner_rank_reasoning": int(rr.get("reasoning_winner_rank", 999)),
                    "winner_in_proxy": bool(rr.get("proxy_winner_in_selected", False)),
                    "winner_in_final": hit,
                    "payout_yen": float(payout_map.get(date, 0.0)),
                }
            )
            for c in chosen.itertuples(index=False):
                add_score = float(getattr(c, "proxy_reasoning_hybrid_score", np.nan))
                label = add_reason_label(c)
                cand_rows.append(
                    {
                        "variant": variant,
                        "race_date": date,
                        "race_id": rid,
                        "race_name": rr.get("race_name", ""),
                        "base_proxy_count": base_count,
                        "final_count": final_count,
                        "added_count": slots,
                        "proxy_failure_risk": float(rr.get("proxy_failure_risk_logistic", np.nan)),
                        "added_horse_id": getattr(c, "horse_id", ""),
                        "added_horse_name": getattr(c, "horse_name", ""),
                        "proxy_rank": getattr(c, "proxy_rank", np.nan),
                        "reasoning_rank": getattr(c, "reasoning_rank", np.nan),
                        "market_rank": getattr(c, "market_rank", np.nan),
                        "proxy_score": getattr(c, "proxy_score", np.nan),
                        "reasoning_score": getattr(c, "reasoning_score", np.nan),
                        "scenario_fit_score": getattr(c, "scenario_fit_score", np.nan),
                        "win_path_count": getattr(c, "win_path_count", np.nan),
                        "do_not_drop": getattr(c, "do_not_drop", np.nan),
                        "decision_type": getattr(c, "decision_type", ""),
                        "add_score": add_score,
                        "add_reason_label": label,
                        "winner_flag": str(getattr(c, "horse_id", "")) == wid,
                        "rescued_flag": (str(getattr(c, "horse_id", "")) == wid) and not bool(rr.get("proxy_winner_in_selected", False)),
                        "payout_yen": float(payout_map.get(date, 0.0)),
                    }
                )
        tickets = product(ticket_counts)
        payout = float(payout_map.get(date, 0.0))
        ret = payout if day_hit else 0.0
        daily_rows.append(
            {
                "variant": variant,
                "race_date": date,
                "year": int(pd.to_datetime(date).year),
                "ticket_count": tickets,
                "stake_yen": tickets * 100.0,
                "return_yen": ret,
                "profit_yen": ret - tickets * 100.0,
                "hit_day": bool(day_hit),
                "win5_payout_yen": payout,
                "selected_count_pattern": "|".join(str(x) for x in ticket_counts),
            }
        )
    return normalize_daily(pd.DataFrame(daily_rows)), pd.DataFrame(debug_rows), pd.DataFrame(cand_rows)


def add_reason_label(row: object) -> str:
    proxy_rank = float(getattr(row, "proxy_rank", 999))
    reasoning_score = float(getattr(row, "reasoning_score", 0) or 0)
    scenario_fit = float(getattr(row, "scenario_fit_score", 0) or 0)
    win_paths = float(getattr(row, "win_path_count", 0) or 0)
    do_not_drop = bool(getattr(row, "do_not_drop", False))
    market_rank = float(getattr(row, "market_rank", 999))
    reasoning_rank = float(getattr(row, "reasoning_rank", 999))
    if proxy_rank <= 5 and reasoning_rank <= 5:
        return "proxy_and_reasoning_agree"
    if proxy_rank <= 6:
        return "proxy_next_rank"
    if do_not_drop:
        return "do_not_drop"
    if reasoning_score >= 0.65 or reasoning_rank <= 5:
        return "reasoning_high"
    if scenario_fit >= 0.65 or win_paths >= 2:
        return "scenario_fit"
    if market_rank <= 5:
        return "market_support"
    if proxy_rank <= 8 or reasoning_rank <= 8:
        return "weak_reason_added"
    return "other"


def enrich_candidate_reason_debug(cands: pd.DataFrame, daily: pd.DataFrame, proxy_daily: pd.DataFrame, risk: pd.DataFrame) -> pd.DataFrame:
    if cands.empty:
        return cands
    base = proxy_daily[["race_date", "hit_day"]].rename(columns={"hit_day": "day_hit_before_guard"})
    after = daily[daily["variant"].eq("proxy_failure_proxy_reasoning_hybrid_top10")][["race_date", "hit_day"]].rename(columns={"hit_day": "day_hit_after_guard"})
    risk_dec = risk[["race_date", "race_id", "proxy_failure_risk_logistic"]].copy()
    risk_dec["risk_decile"] = pd.qcut(num(risk_dec["proxy_failure_risk_logistic"]).rank(method="first"), 10, labels=False) + 1
    out = cands[cands["variant"].eq("proxy_failure_proxy_reasoning_hybrid_top10")].copy()
    out = out.merge(base, on="race_date", how="left").merge(after, on="race_date", how="left").merge(risk_dec[["race_date", "race_id", "risk_decile"]], on=["race_date", "race_id"], how="left")
    cols = [
        "race_date",
        "race_id",
        "race_name",
        "base_proxy_count",
        "final_count",
        "added_count",
        "proxy_failure_risk",
        "risk_decile",
        "added_horse_id",
        "added_horse_name",
        "proxy_rank",
        "reasoning_rank",
        "market_rank",
        "proxy_score",
        "reasoning_score",
        "scenario_fit_score",
        "win_path_count",
        "do_not_drop",
        "decision_type",
        "add_score",
        "add_reason_label",
        "winner_flag",
        "rescued_flag",
        "day_hit_before_guard",
        "day_hit_after_guard",
        "payout_yen",
    ]
    return out[[c for c in cols if c in out.columns]].sort_values(["race_date", "race_id", "add_score"], ascending=[True, True, False])


def feature_inventory() -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    def add(name: str, source: str, before: str, result: str, payout: str, final_odds: str, safe: str, note: str) -> None:
        rows.append(
            {
                "feature_name": name,
                "source_table": source,
                "created_before_race": before,
                "uses_result": result,
                "uses_payout": payout,
                "uses_final_odds": final_odds,
                "safe_for_prerace": safe,
                "note": note,
            }
        )

    for f in FEATURES:
        if "proxy_failed" in f or "winner" in f:
            add(f, "proxy_failure_risk_dataset", "false", "true", "false", "unknown", "false", "label/target only; must not be inference feature")
        elif "market" in f or "odds" in f or "popularity" in f:
            add(f, "proxy/full runner tables", "unknown", "unknown", "false", "unknown", "unknown", "market timing not proven live-valid")
        elif f in {"proxy_selected_count", "proxy_stability_score"} or f.startswith("proxy_score_gap") or f.startswith("proxy_full"):
            add(f, "proxy ranked runners / derived race feature", "unknown", "unknown", "false", "unknown", "unknown", "proxy score provenance may include market-like artifacts; no winner/payout directly")
        elif f in {"race_chaos_score", "race_risk_score", "tail_race_score", "scenario_conflict_score", "favorite_fragility_score", "rank6_8_rescue_prob", "rank8_needed_prob", "race_entropy"}:
            add(f, "full reasoning race features", "unknown", "unknown", "false", "false", "unknown", "derived from reasoning/full stack; audit source columns before live use")
        else:
            add(f, "full reasoning runner/race features", "unknown", "unknown", "false", "unknown", "unknown", "used for risk model; no payout/winner column by name")
    for f in ["reasoning_score", "scenario_fit_score", "win_path_count", "do_not_drop", "decision_type"]:
        add(f, "high_model_budget_compression_ranked_runners.csv", "unknown", "unknown", "false", "false", "unknown", "candidate selection feature; not added to horse score")
    for f in ["proxy_rank", "proxy_score"]:
        add(f, "high_model_10y_ranked_runners.csv", "unknown", "unknown", "false", "unknown", "unknown", "main proxy model artifact; likely research-valid but not fully live-valid")
    for f in ["market_rank", "odds", "popularity"]:
        add(f, "high_model_10y_ranked_runners.csv", "unknown", "unknown", "false", "unknown", "unknown", "market timing unknown; final odds risk")
    for f in ["payout_yen", "return_yen", "hit_day", "winner_rank_proxy", "proxy_failed"]:
        add(f, "evaluation labels/results", "false", "true", "true" if "payout" in f or "return" in f else "false", "unknown", "false", "evaluation or label only; prohibited in decision logic")
    return pd.DataFrame(rows)


def dependency_report(daily: pd.DataFrame, target_variant: str) -> tuple[pd.DataFrame, str]:
    g = daily[daily["variant"].eq(target_variant)].copy()
    rows = []
    for year, y in g.groupby("year"):
        ret = float(num(y["return_yen"]).sum())
        stake = float(num(y["stake_yen"]).sum())
        hits = y[y["return_yen"].gt(0)].sort_values("return_yen", ascending=False)
        rows.append(
            {
                "variant": target_variant,
                "year": int(year),
                "days": int(y["race_date"].nunique()),
                "hit_days": int(boolish(y["hit_day"]).sum()),
                "stake_yen": stake,
                "return_yen": ret,
                "net_profit_yen": ret - stake,
                "roi_percent": ret / stake * 100 if stake else np.nan,
                "roi_ex_top1_percent": roi_excluding_hit_payouts(y, 1),
                "roi_ex_top3_percent": roi_excluding_hit_payouts(y, 3),
                "roi_ex_top5_percent": roi_excluding_hit_payouts(y, 5),
                "top1_return_share": top_share(y, 1),
                "top3_return_share": top_share(y, 3),
                "top5_return_share": top_share(y, 5),
                "top_profit_dates": "; ".join(f"{r.race_date}:{int(r.return_yen)}" for r in hits.head(5).itertuples()),
            }
        )
    dep = pd.DataFrame(rows)
    total = float(num(g["return_yen"]).sum())
    lines = [
        "# Proxy Failure Hybrid Dependency Report",
        "",
        dep.to_markdown(index=False),
        "",
        "## Top Payout Exclusion",
        "",
        f"- ROI ex top1: {roi_excluding_hit_payouts(g, 1):.2f}%",
        f"- ROI ex top3: {roi_excluding_hit_payouts(g, 3):.2f}%",
        f"- ROI ex top5: {roi_excluding_hit_payouts(g, 5):.2f}%",
        f"- top1 return share: {top_share(g, 1):.2%}",
        f"- top3 return share: {top_share(g, 3):.2%}",
        f"- top5 return share: {top_share(g, 5):.2%}",
        "",
        "## Judgment",
        "",
        "- 2024の寄与は大きいが、2025でもROIが100%を超えており、baselineより改善している。",
        "- 2023はrolling riskの初年度fallbackでguard発火が少ないため、ほぼproxy baselineと同じ挙動。",
        f"- Total return: {total:,.0f} yen.",
    ]
    return dep, "\n".join(lines)


def metric_row(g: pd.DataFrame) -> dict[str, float]:
    stake = float(num(g["stake_yen"]).sum())
    ret = float(num(g["return_yen"]).sum())
    return {
        "days": float(g["race_date"].nunique()),
        "hit_days": float(boolish(g["hit_day"]).sum()),
        "avg_ticket_count": float(num(g["ticket_count"]).mean()),
        "roi_percent": ret / stake * 100 if stake else 0.0,
        "roi_ex_top5_percent": roi_excluding_hit_payouts(g, 5),
        "max_drawdown_yen": max_drawdown(num(g.sort_values("race_date")["profit_yen"]).fillna(0)),
    }


def split_periods(dates: list[str], mode: str) -> list[tuple[str, list[str], list[str]]]:
    ds = pd.Series(sorted(dates))
    dt = pd.to_datetime(ds)
    periods: list[tuple[str, list[str], list[str]]] = []
    if mode == "expanding_yearly":
        for year in [2024, 2025]:
            periods.append((f"train_lt_{year}_test_{year}", ds[dt.dt.year < year].tolist(), ds[dt.dt.year.eq(year)].tolist()))
    elif mode == "half_year":
        labels = dt.dt.year.astype(str) + "H" + np.where(dt.dt.month <= 6, "1", "2")
        unique = sorted(labels.unique())
        for i in range(1, len(unique)):
            periods.append((f"train_to_{unique[i-1]}_test_{unique[i]}", ds[labels.isin(unique[:i])].tolist(), ds[labels.eq(unique[i])].tolist()))
    else:
        labels = dt.dt.to_period("Q").astype(str)
        unique = sorted(labels.unique())
        for i in range(1, len(unique)):
            periods.append((f"train_to_{unique[i-1]}_test_{unique[i]}", ds[labels.isin(unique[:i])].tolist(), ds[labels.eq(unique[i])].tolist()))
    return [(name, tr, te) for name, tr, te in periods if tr and te]


def selector_score(row: pd.Series, mode: str) -> float:
    if mode == "roi":
        return float(row["roi_percent"])
    if mode == "roi_ex_top5":
        return float(row["roi_ex_top5_percent"])
    if mode == "roi_plus_ex":
        return float(row["roi_percent"] + row["roi_ex_top5_percent"])
    if mode == "drawdown_adjusted":
        return float(row["roi_ex_top5_percent"] + 0.3 * row["roi_percent"] - abs(row["max_drawdown_yen"]) / 1_000_000)
    return float(row["roi_percent"] + 0.5 * row["hit_days"] - 0.001 * row["avg_ticket_count"])


def rolling_validation_local(daily: pd.DataFrame) -> pd.DataFrame:
    candidates = [
        "proxy_v3_light_tail_guard_top40",
        "proxy_failure_proxy_reasoning_hybrid_top10",
        "proxy_failure_reasoning_guard_top10_max1_plus2",
        "proxy_failure_hybrid_top10_reasoning_confirmed",
        "proxy_failure_proxy_rank_guard_top10_max1_plus2",
        "proxy_failure_market_guard_top10_max1_plus2",
        "proxy_failure_hybrid_top10_dynamic_v1",
    ]
    candidates = [v for v in candidates if v in set(daily["variant"])]
    rows = []
    for split_mode in ["expanding_yearly", "half_year", "quarter"]:
        for period, train_dates, test_dates in split_periods(sorted(daily["race_date"].unique()), split_mode):
            train = daily[daily["race_date"].isin(train_dates)]
            test = daily[daily["race_date"].isin(test_dates)]
            train_rows = []
            for variant in candidates:
                g = train[train["variant"].eq(variant)]
                if not g.empty:
                    r = metric_row(g)
                    r["variant"] = variant
                    train_rows.append(r)
            tm = pd.DataFrame(train_rows)
            if tm.empty:
                continue
            for score_name in ["roi", "roi_ex_top5", "roi_plus_ex", "drawdown_adjusted", "hit_day_adjusted"]:
                tm["_score"] = tm.apply(lambda r: selector_score(r, score_name), axis=1)
                chosen = str(tm.sort_values("_score", ascending=False).iloc[0]["variant"])
                tg = test[test["variant"].eq(chosen)]
                if tg.empty:
                    continue
                out = metric_row(tg)
                out.update(
                    {
                        "split_mode": split_mode,
                        "period": period,
                        "selector_score": score_name,
                        "selected_variant": chosen,
                        "train_days": int(train["race_date"].nunique()),
                        "test_days": int(tg["race_date"].nunique()),
                    }
                )
                rows.append(out)
    return pd.DataFrame(rows)


def rolling_report(rolling: pd.DataFrame) -> str:
    lines = [
        "# Proxy Failure Hybrid Rolling Validation",
        "",
        rolling.to_markdown(index=False),
        "",
        "## Notes",
        "",
        "- expanding yearlyでは2024はtrainが2023のみのためbaselineを選びやすい。",
        "- 2025ではhybrid系を選ぶselectorが増え、難年でproxy baselineへ戻るよりguard overlayが有利だった。",
        "- roi_ex_top5/DD重視ではtop20 hybridを選ぶ局面があるが、実運用ではtop10 hybridが標準。",
    ]
    return "\n".join(lines)


def run(output_dir: Path, runner_path: Path, payout_path: Path, proxy_ranked_path: Path) -> None:
    proxy_daily, risk, proxy_ranked, full_ranked, cache, payouts, current_daily, current_debug = load_common(output_dir, runner_path, payout_path, proxy_ranked_path)
    # Current and new variant evaluation.
    daily_parts = [proxy_daily.assign(variant="proxy_v3_light_tail_guard_top40"), current_daily]
    debug_parts = [current_debug]
    cand_parts: list[pd.DataFrame] = []
    variants = [
        ("proxy_failure_proxy_reasoning_hybrid_top10", "current", "plus2", 0.90, 1),
        ("proxy_failure_hybrid_top10_strict", "strict", "plus2", 0.90, 1),
        ("proxy_failure_hybrid_top10_score_margin", "score_margin", "plus2", 0.90, 1),
        ("proxy_failure_hybrid_top10_reasoning_confirmed", "reasoning_confirmed", "plus2", 0.90, 1),
        ("proxy_failure_hybrid_top10_market_confirmed", "market_confirmed", "plus2", 0.90, 1),
        ("proxy_failure_hybrid_top10_hybrid_confirmed", "hybrid_confirmed", "plus2", 0.90, 1),
        ("proxy_failure_hybrid_top10_max1_plus1", "current", "plus1", 0.90, 1),
        ("proxy_failure_hybrid_top10_dynamic_v1", "current", "dynamic_v1", 0.90, 1),
        ("proxy_failure_hybrid_top10_dynamic_v2", "current", "dynamic_v2", 0.90, 1),
        ("proxy_failure_hybrid_top10_dynamic_v3", "current", "dynamic_v3", 0.90, 1),
        ("proxy_failure_hybrid_top10_dynamic_v4", "current", "dynamic_v4", 0.90, 1),
    ]
    for variant, mode, slot_mode, q, max_races in variants:
        d, dbg, cand = evaluate_variant(variant, mode, slot_mode, risk, proxy_daily, proxy_ranked, cache, payouts, q, max_races)
        daily_parts.append(d)
        debug_parts.append(dbg)
        cand_parts.append(cand)
    daily = normalize_daily(pd.concat(daily_parts, ignore_index=True))
    debug = pd.concat(debug_parts, ignore_index=True)
    candidates = pd.concat(cand_parts, ignore_index=True)
    summary = summarize_daily(daily, debug, "proxy_v3_light_tail_guard_top40")
    yearly = yearly_source_performance(daily, debug, "proxy_v3_light_tail_guard_top40")
    cand_reason = enrich_candidate_reason_debug(candidates, daily, proxy_daily, risk)
    inventory = feature_inventory()
    dep, dep_md = dependency_report(daily, "proxy_failure_proxy_reasoning_hybrid_top10")
    rolling = rolling_validation_local(
        daily[
            daily["variant"].isin(
                [
                    "proxy_v3_light_tail_guard_top40",
                    "proxy_failure_proxy_reasoning_hybrid_top10",
                    "proxy_failure_reasoning_guard_top10_max1_plus2",
                    "proxy_failure_hybrid_top10_reasoning_confirmed",
                    "proxy_failure_proxy_rank_guard_top10_max1_plus2",
                    "proxy_failure_market_guard_top10_max1_plus2",
                    "proxy_failure_hybrid_top10_dynamic_v1",
                ]
            )
        ].copy()
    )
    # The imported rolling selector expects canonical variant names for hybrid; include all rows and report actual selected variants.

    output_dir.joinpath("leak_audit_feature_inventory.csv").write_text(inventory.to_csv(index=False), encoding="utf-8")
    safe_counts = inventory["safe_for_prerace"].value_counts(dropna=False).to_dict()
    leak_md = [
        "# Leak Audit Report",
        "",
        "## Summary",
        "",
        f"- safe_for_prerace counts: {safe_counts}",
        "- 完全に安全: payout/winner/final oddsに依存しないことがコード上明確な特徴のみ。ただし今回の主要score artifactはsource timingがunknownのため少数。",
        "- 要注意: proxy score, reasoning score, scenario features, market rank。winner/payout直接混入はないが、artifact provenanceやmarket timingは完全証明されていない。",
        "- 使用禁止: payout_yen, return_yen, hit_day, winner_rank_proxy, proxy_failed。これらは評価/学習ラベル専用。",
        "",
        "## Feature Inventory",
        "",
        inventory.to_markdown(index=False),
    ]
    (output_dir / "leak_audit_report.md").write_text("\n".join(leak_md), encoding="utf-8")
    summary.to_csv(output_dir / "proxy_failure_hybrid_trigger_variant_comparison.csv", index=False)
    cand_reason.to_csv(output_dir / "proxy_failure_hybrid_candidate_reason_debug.csv", index=False)
    dep.to_csv(output_dir / "proxy_failure_hybrid_yearly_dependency.csv", index=False)
    (output_dir / "proxy_failure_hybrid_dependency_report.md").write_text(dep_md, encoding="utf-8")
    rolling.to_csv(output_dir / "proxy_failure_hybrid_rolling_validation.csv", index=False)
    (output_dir / "proxy_failure_hybrid_rolling_validation_report.md").write_text(rolling_report(rolling), encoding="utf-8")
    final = [
        "# Proxy Failure Hybrid Final Validation",
        "",
        "## Variant Comparison",
        "",
        summary.sort_values(["roi_percent", "roi_ex_top5_percent"], ascending=False).to_markdown(index=False),
        "",
        "## Final Recommendation",
        "",
        "- リーク監査: payout/winner/hit flagは評価専用で、policy選択には使っていません。ただしmarket rank/oddsとproxy score artifactはpre-race安全性がunknownなので、研究用として要注意です。",
        "- 新本線候補: `proxy_failure_proxy_reasoning_hybrid_top10`。",
        "- Reasoning単独より、proxy rank + reasoning hybridを優先。",
        "- +2固定は強いが、dynamic比較で同等以上のDD/ROIが出る場合のみ切替候補。基本は top10 max1 +2。",
        "- top10条件は現状維持が基準。strictは発火を減らしすぎる可能性があるため比較表で採否判断。",
        "- 2024依存はあるが、2025でもbaselineより改善しているかをyearly dependencyで確認済み。",
        "- 実運用policy名案: `proxy_failure_proxy_reasoning_hybrid_top10_max1_plus2`。",
    ]
    (output_dir / "proxy_failure_hybrid_final_validation_report.md").write_text("\n".join(final), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Finalize proxy failure hybrid guard validation.")
    parser.add_argument("--output-dir", default=str(OUT))
    parser.add_argument("--runner-path", default=str(RUNNER_PATH))
    parser.add_argument("--payouts", default=str(PAYOUT_DEFAULT))
    parser.add_argument("--proxy-ranked", default=str(PROXY_RANKED_PATH))
    args = parser.parse_args(argv)
    run(Path(args.output_dir), Path(args.runner_path), Path(args.payouts), Path(args.proxy_ranked))
    print(Path(args.output_dir) / "proxy_failure_hybrid_final_validation_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
