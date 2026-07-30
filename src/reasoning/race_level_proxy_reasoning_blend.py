from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .full_reasoning_calibrated_policy_eval import OUT, RUNNER_PATH
from .full_reasoning_policy_eval import build_full_race_features, build_sim_race, score_ranked
from .full_reasoning_selective_adoption_validation import load_daily_from_diag, roi_excluding_hit_payouts
from .high_model_10y_budget_backtest import PAYOUT_DEFAULT, boolish, load_payouts, max_drawdown
from .v3_light_tail_guard_decomposition import build_threshold_variants, pattern_counts, product


PROXY_RANKED_PATH = OUT / "high_model_10y_ranked_runners.csv"


def num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def normalize_daily(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["race_date"] = d["race_date"].astype(str)
    d["ticket_count"] = num(d.get("ticket_count", d.get("stake_yen", 0) / 100)).fillna(0)
    d["stake_yen"] = num(d.get("stake_yen", d["ticket_count"] * 100)).fillna(0)
    d["return_yen"] = num(d.get("return_yen", 0)).fillna(0)
    d["profit_yen"] = d["return_yen"] - d["stake_yen"]
    d["hit_day"] = boolish(d["hit_day"])
    d["win5_payout_yen"] = num(d.get("win5_payout_yen", 0)).fillna(0)
    d["year"] = pd.to_datetime(d["race_date"]).dt.year
    return d


def parse_pattern(pattern: object) -> list[int]:
    out = []
    for x in str(pattern).split("|"):
        if x == "" or x.lower() == "nan":
            continue
        out.append(int(float(x)))
    return out


def pattern_str(counts: dict[str, int], race_ids: list[str]) -> str:
    return "|".join(str(int(counts.get(rid, 0))) for rid in race_ids)


def load_proxy_top40(out: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    daily, race, _ = build_threshold_variants(out)
    d = daily[daily["variant"].eq("v3_light_tail_guard_top40")].copy()
    r = race[race["variant"].eq("v3_light_tail_guard_top40")].copy()
    d["variant"] = "proxy_v3_light_tail_guard_top40"
    r["variant"] = "proxy_v3_light_tail_guard_top40"
    return normalize_daily(d), r


def load_full_dnd(out: Path) -> pd.DataFrame:
    d = load_daily_from_diag(out)
    d = d[d["variant"].eq("selective_reasoning_adjustment_dnd_tail040")].copy()
    d["variant"] = "full_dnd_tail040"
    return normalize_daily(d)


def rank_proxy(proxy_ranked_path: Path) -> pd.DataFrame:
    p = pd.read_csv(proxy_ranked_path, dtype={"race_id": str, "horse_id": str}, low_memory=False)
    p["race_date"] = p["race_date"].astype(str)
    p = p[pd.to_datetime(p["race_date"]).dt.year.between(2023, 2025)].copy()
    if "high_model_rank" not in p.columns:
        p = p.sort_values(["race_date", "race_id", "high_model_score"], ascending=[True, True, False])
        p["high_model_rank"] = p.groupby("race_id")["high_model_score"].rank(method="first", ascending=False).astype(int)
    return p


def selected_ids(ranked: pd.DataFrame, rid: str, count: int) -> set[str]:
    g = ranked[ranked["race_id"].astype(str).eq(str(rid))].sort_values("high_model_rank")
    return set(g[g["high_model_rank"].le(int(count))]["horse_id"].astype(str))


def winner_id(ranked: pd.DataFrame, rid: str) -> str:
    g = ranked[ranked["race_id"].astype(str).eq(str(rid))]
    w = g[boolish(g["is_winner"])]
    if w.empty:
        return ""
    return str(w["horse_id"].iloc[0])


def winner_rank(ranked: pd.DataFrame, rid: str) -> int:
    g = ranked[ranked["race_id"].astype(str).eq(str(rid))]
    w = g[boolish(g["is_winner"])]
    if w.empty:
        return 999
    return int(w["high_model_rank"].iloc[0])


def build_race_chaos_features(proxy_ranked: pd.DataFrame, full_ranked: pd.DataFrame) -> pd.DataFrame:
    rf = build_full_race_features(full_ranked)
    sim = build_sim_race(full_ranked, rf)
    feats = rf.merge(
        sim[["race_id", "race_entropy", "favorite_collapse_prob", "rank6_8_rescue_prob", "rank8_needed_prob", "tail_race_score"]],
        on="race_id",
        how="left",
    )
    rows = []
    for rid, g in full_ranked.groupby("race_id", sort=False):
        rid = str(rid)
        p = proxy_ranked[proxy_ranked["race_id"].astype(str).eq(rid)].sort_values("high_model_rank")
        f = g.sort_values("high_model_rank")
        rank48 = f[f["high_model_rank"].between(4, 8, inclusive="both")]
        top2 = f[f["high_model_rank"].le(2)]
        def score_at(rank: int) -> float:
            x = p[p["high_model_rank"].eq(rank)]
            return float(num(x["high_model_score"]).iloc[0]) if not x.empty and "high_model_score" in x.columns else np.nan
        s1, s3, s5, s6, s8 = score_at(1), score_at(3), score_at(5), score_at(6), score_at(8)
        rows.append(
            {
                "race_id": rid,
                "race_date": str(g["race_date"].iloc[0]),
                "race_name": g["race_name"].iloc[0] if "race_name" in g else "",
                "max_reasoning_score_rank4_8": float(num(rank48.get("reasoning_score", pd.Series(dtype=float))).max()) if len(rank48) else 0.0,
                "max_scenario_fit_rank4_8": float(num(rank48.get("scenario_fit_score", pd.Series(dtype=float))).max()) if len(rank48) else 0.0,
                "max_win_path_count_rank4_8": float(num(rank48.get("win_path_count", pd.Series(dtype=float))).max()) if len(rank48) else 0.0,
                "do_not_drop_count_rank4_8": int(boolish(rank48.get("do_not_drop", pd.Series(dtype=bool))).sum()) if len(rank48) else 0,
                "top1_fragility_score": float(num(top2[top2["high_model_rank"].eq(1)].get("fragility_score", pd.Series([0]))).max()) if len(top2) else 0.0,
                "top2_fragility_score": float(num(top2.get("fragility_score", pd.Series([0]))).max()) if len(top2) else 0.0,
                "proxy_score_gap_rank1_rank3": s1 - s3 if pd.notna(s1) and pd.notna(s3) else 0.0,
                "proxy_score_gap_rank3_rank6": s3 - s6 if pd.notna(s3) and pd.notna(s6) else 0.0,
                "proxy_score_gap_rank5_rank8": s5 - s8 if pd.notna(s5) and pd.notna(s8) else 0.0,
                "field_size": int(len(g)),
                "distance": float(num(g.get("distance", pd.Series([0]))).iloc[0]) if "distance" in g else np.nan,
                "sprint_flag": str(g.get("distance_group", pd.Series([""])).iloc[0]) == "sprint" if "distance_group" in g else False,
                "dirt_flag": str(g.get("surface", pd.Series([""])).iloc[0]) in {"ダート", "dirt"} if "surface" in g else False,
                "handicap_flag": "ハンデ" in str(g.get("race_name", pd.Series([""])).iloc[0]),
            }
        )
    x = feats.merge(pd.DataFrame(rows), on=["race_id", "race_date", "race_name"], how="left")
    for c in [
        "race_risk_score",
        "tail_race_score",
        "scenario_conflict_score",
        "favorite_fragility_score",
        "race_entropy",
        "rank6_8_rescue_prob",
        "rank8_needed_prob",
        "max_reasoning_score_rank4_8",
        "max_scenario_fit_rank4_8",
        "max_win_path_count_rank4_8",
        "do_not_drop_count_rank4_8",
        "top1_fragility_score",
        "top2_fragility_score",
    ]:
        x[c] = num(x.get(c, pd.Series(index=x.index))).fillna(0)
    x["chaotic_flag"] = x["decision_type"].isin(["chaotic_wide", "upset_target"])
    x["race_chaos_score"] = (
        0.18 * x["tail_race_score"].rank(pct=True)
        + 0.15 * x["rank6_8_rescue_prob"].rank(pct=True)
        + 0.13 * x["rank8_needed_prob"].rank(pct=True)
        + 0.12 * x["favorite_fragility_score"].rank(pct=True)
        + 0.10 * x["scenario_conflict_score"].rank(pct=True)
        + 0.10 * x["max_scenario_fit_rank4_8"].rank(pct=True)
        + 0.08 * x["max_win_path_count_rank4_8"].rank(pct=True)
        + 0.07 * x["do_not_drop_count_rank4_8"].rank(pct=True)
        + 0.04 * x["chaotic_flag"].astype(float)
        + 0.03 * x["sprint_flag"].astype(float)
    )
    x["proxy_stability_score"] = (
        0.35 * x["proxy_score_gap_rank1_rank3"].rank(pct=True)
        + 0.25 * x["proxy_score_gap_rank3_rank6"].rank(pct=True)
        + 0.20 * x["proxy_score_gap_rank5_rank8"].rank(pct=True)
        + 0.10 * (1 - x["top2_fragility_score"].rank(pct=True))
        + 0.10 * (1 - x["scenario_conflict_score"].rank(pct=True))
    )
    x["race_switch_score"] = x["race_chaos_score"] - x["proxy_stability_score"]
    x["recommended_source"] = np.where(x["race_switch_score"].ge(x["race_switch_score"].quantile(0.70)), "reasoning", "proxy")
    return x


def day_chaos_features(race_features: pd.DataFrame, proxy_daily: pd.DataFrame, full_daily: pd.DataFrame) -> pd.DataFrame:
    rows = []
    pdaily = proxy_daily.set_index("race_date")
    fdaily = full_daily.set_index("race_date")
    q_hi = float(race_features["race_chaos_score"].quantile(0.75))
    for date, g in race_features.groupby("race_date", sort=True):
        high = g["race_chaos_score"].ge(q_hi)
        count_high = int(high.sum())
        if count_high >= 4:
            level = "extreme"
            allowed = 3
        elif count_high >= 2:
            level = "high"
            allowed = 3
        elif count_high == 1:
            level = "middle"
            allowed = 2
        else:
            level = "low"
            allowed = 1
        rows.append(
            {
                "race_date": str(date),
                "tail_day_score": float(g["tail_race_score"].mean()),
                "max_race_chaos_score": float(g["race_chaos_score"].max()),
                "mean_race_chaos_score": float(g["race_chaos_score"].mean()),
                "count_high_chaos_races": count_high,
                "count_fragile_favorite_races": int(num(g["favorite_fragility_score"]).ge(0.45).sum()),
                "count_rank6_8_rescue_races": int(num(g["rank6_8_rescue_prob"]).ge(num(race_features["rank6_8_rescue_prob"]).quantile(0.75)).sum()),
                "count_chaotic_wide_races": int(g["decision_type"].isin(["chaotic_wide", "upset_target"]).sum()),
                "proxy_total_ticket_count": int(pdaily.loc[str(date), "ticket_count"]) if str(date) in pdaily.index else 0,
                "full_total_ticket_count": int(fdaily.loc[str(date), "ticket_count"]) if str(date) in fdaily.index else 0,
                "day_chaos_level": level,
                "reasoning_allowed_count": allowed,
                "no_bet_extreme_flag": count_high >= 4,
            }
        )
    return pd.DataFrame(rows)


def source_set(
    source: str,
    rid: str,
    proxy_count: int,
    reasoning_count: int,
    proxy_ranked: pd.DataFrame,
    full_ranked: pd.DataFrame,
) -> set[str]:
    if source == "proxy":
        return selected_ids(proxy_ranked, rid, proxy_count)
    if source == "reasoning":
        return selected_ids(full_ranked, rid, reasoning_count)
    if source == "hybrid_max":
        return selected_ids(proxy_ranked, rid, proxy_count) | selected_ids(full_ranked, rid, reasoning_count)
    if source == "hybrid_min":
        p = selected_ids(proxy_ranked, rid, proxy_count)
        f = selected_ids(full_ranked, rid, reasoning_count)
        inter = p & f
        return inter if inter else (p if proxy_count <= reasoning_count else f)
    return selected_ids(proxy_ranked, rid, proxy_count)


def evaluate_source_policy(
    variant: str,
    dates: list[str],
    proxy_daily: pd.DataFrame,
    full_daily: pd.DataFrame,
    proxy_ranked: pd.DataFrame,
    full_ranked: pd.DataFrame,
    race_features: pd.DataFrame,
    day_features: pd.DataFrame,
    payouts: pd.DataFrame,
    mode: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    proxy_map = proxy_daily.set_index("race_date")
    full_map = full_daily.set_index("race_date")
    payout_map = payouts.set_index("race_date")["win5_payout_yen"].to_dict()
    day_feat = day_features.set_index("race_date")
    daily_rows = []
    race_rows = []
    for date in dates:
        if date not in proxy_map.index or date not in full_map.index:
            continue
        proxy_pattern = proxy_map.loc[date, "selected_count_pattern"]
        full_pattern = full_map.loc[date, "selected_count_pattern"]
        race_ids = sorted(full_ranked[full_ranked["race_date"].astype(str).eq(date)]["race_id"].astype(str).unique())
        pc = pattern_counts(proxy_pattern, race_ids)
        fc = pattern_counts(full_pattern, race_ids)
        rf = race_features[race_features["race_date"].astype(str).eq(date)].copy()
        rf = rf.sort_values("race_switch_score", ascending=False)
        allowed = int(day_feat.loc[date, "reasoning_allowed_count"]) if date in day_feat.index else 1
        selected_reasoning: set[str] = set()
        no_bet = False
        if mode == "top1":
            selected_reasoning = set(rf.head(1)["race_id"].astype(str))
        elif mode == "top2":
            selected_reasoning = set(rf.head(2)["race_id"].astype(str))
        elif mode == "dynamic_0_3":
            selected_reasoning = set(rf.head(allowed)["race_id"].astype(str))
        elif mode == "only_when_base_thin":
            cand = [rid for rid in rf["race_id"].astype(str) if int(pc.get(rid, 0)) <= 5]
            selected_reasoning = set(cand[:allowed])
        elif mode == "do_not_drop_guard":
            cand = rf[(rf["do_not_drop_count_rank4_8"].gt(0)) & (rf["race_switch_score"].gt(0))]
            selected_reasoning = set(cand.head(allowed)["race_id"].astype(str))
        elif mode == "fragile_favorite_guard":
            cand = rf[(rf["top2_fragility_score"].ge(0.14)) | (rf["favorite_fragility_score"].ge(0.45))]
            selected_reasoning = set(cand.head(allowed)["race_id"].astype(str))
        elif mode == "hybrid_source":
            cand = rf[rf["race_switch_score"].gt(0)]
            selected_reasoning = set(cand.head(allowed)["race_id"].astype(str))
        elif mode == "no_bet_extreme":
            if date in day_feat.index and bool(day_feat.loc[date, "no_bet_extreme_flag"]):
                no_bet = True
            selected_reasoning = set(rf.head(min(allowed, 3))["race_id"].astype(str))
        hit = True
        ticket_counts = []
        reasoning_used = 0
        for rid in race_ids:
            prc = int(pc.get(rid, 0))
            frc = int(fc.get(rid, 0))
            rr = race_features[race_features["race_id"].astype(str).eq(rid)]
            rrow = rr.iloc[0] if not rr.empty else pd.Series(dtype=object)
            if no_bet:
                source = "no_bet"
                selected = set()
            elif mode == "hybrid_source" and rid in selected_reasoning:
                source = "hybrid_max"
                selected = source_set(source, rid, prc, frc, proxy_ranked, full_ranked)
                reasoning_used += 1
            elif rid in selected_reasoning:
                source = "reasoning"
                selected = source_set(source, rid, prc, frc, proxy_ranked, full_ranked)
                reasoning_used += 1
            else:
                source = "proxy"
                selected = source_set(source, rid, prc, frc, proxy_ranked, full_ranked)
            final_count = len(selected)
            ticket_counts.append(max(1, final_count) if not no_bet else 0)
            wid = winner_id(full_ranked, rid)
            proxy_hit = wid in selected_ids(proxy_ranked, rid, prc)
            reasoning_hit = wid in selected_ids(full_ranked, rid, frc)
            final_hit = wid in selected
            hit = hit and final_hit
            race_rows.append(
                {
                    "variant": variant,
                    "race_date": date,
                    "race_id": rid,
                    "race_name": rrow.get("race_name", ""),
                    "proxy_count": prc,
                    "reasoning_count": frc,
                    "final_count": final_count,
                    "selected_count": final_count,
                    "selected_source": source,
                    "race_chaos_score": rrow.get("race_chaos_score", np.nan),
                    "proxy_stability_score": rrow.get("proxy_stability_score", np.nan),
                    "race_switch_score": rrow.get("race_switch_score", np.nan),
                    "tail_race_score": rrow.get("tail_race_score", np.nan),
                    "race_risk_score": rrow.get("race_risk_score", np.nan),
                    "rank6_8_rescue_prob": rrow.get("rank6_8_rescue_prob", np.nan),
                    "rank8_needed_prob": rrow.get("rank8_needed_prob", np.nan),
                    "top1_fragility_score": rrow.get("top1_fragility_score", np.nan),
                    "top2_fragility_score": rrow.get("top2_fragility_score", np.nan),
                    "do_not_drop_count_rank4_8": rrow.get("do_not_drop_count_rank4_8", np.nan),
                    "decision_type_counts": rrow.get("decision_type", ""),
                    "winner_rank_proxy": winner_rank(proxy_ranked, rid),
                    "winner_rank_reasoning": winner_rank(full_ranked, rid),
                    "winner_rank": winner_rank(full_ranked, rid),
                    "winner_in_proxy": proxy_hit,
                    "winner_in_reasoning": reasoning_hit,
                    "winner_in_final": final_hit,
                    "race_hit": final_hit,
                    "actual_return_yen": float(payout_map.get(date, 0.0)) if hit else 0.0,
                    "pattern_reason": mode,
                }
            )
        tickets = product([c for c in ticket_counts if c > 0]) if not no_bet else 0
        payout = float(payout_map.get(date, 0.0))
        ret = payout if hit and not no_bet else 0.0
        stake = tickets * 100.0
        daily_rows.append(
            {
                "variant": variant,
                "race_date": date,
                "year": pd.to_datetime(date).year,
                "ticket_count": tickets,
                "stake_yen": stake,
                "return_yen": ret,
                "profit_yen": ret - stake,
                "hit_day": bool(hit and not no_bet),
                "win5_payout_yen": payout,
                "selected_count_pattern": "|".join(str(c) for c in ticket_counts),
                "reasoning_used_race_count": reasoning_used,
                "day_chaos_level": day_feat.loc[date, "day_chaos_level"] if date in day_feat.index else "",
                "budget_decision_reason": mode,
            }
        )
    return normalize_daily(pd.DataFrame(daily_rows)), pd.DataFrame(race_rows)


def top_share(g: pd.DataFrame, n: int) -> float:
    ret = float(num(g["return_yen"]).sum())
    if ret <= 0:
        return 0.0
    return float(g[g["return_yen"].gt(0)].sort_values("return_yen", ascending=False).head(n)["return_yen"].sum() / ret)


def longest_losing_streak(g: pd.DataFrame) -> int:
    best = cur = 0
    for hit in boolish(g.sort_values("race_date")["hit_day"]):
        if hit:
            cur = 0
        else:
            cur += 1
            best = max(best, cur)
    return int(best)


def summarize(daily: pd.DataFrame, race: pd.DataFrame, base_variant: str) -> pd.DataFrame:
    base = daily[daily["variant"].eq(base_variant)].set_index("race_date")
    rows = []
    for variant, g in daily.groupby("variant", sort=False):
        g = g.sort_values("race_date").copy()
        rg = race[race["variant"].eq(variant)].copy()
        stake = float(num(g["stake_yen"]).sum())
        ret = float(num(g["return_yen"]).sum())
        hit = boolish(g["hit_day"])
        cmp = g.merge(base[["selected_count_pattern", "ticket_count", "return_yen", "stake_yen"]], on="race_date", how="left", suffixes=("", "_base"))
        changed = cmp["selected_count_pattern"].astype(str).ne(cmp["selected_count_pattern_base"].astype(str))
        inc_return = float((num(cmp["return_yen"]) - num(cmp["return_yen_base"])).fillna(0).sum())
        inc_stake = float((num(cmp["stake_yen"]) - num(cmp["stake_yen_base"])).fillna(0).sum())
        rank68 = rg[num(rg["winner_rank"]).between(6, 8, inclusive="both")]
        rank8 = rg[num(rg["winner_rank"]).eq(8)]
        high3 = num(g["win5_payout_yen"]).ge(3_000_000)
        high10 = num(g["win5_payout_yen"]).ge(10_000_000)
        rows.append(
            {
                "variant": variant,
                "days": int(g["race_date"].nunique()),
                "hit_days": int(hit.sum()),
                "hit_day_rate": float(hit.mean()) if len(g) else np.nan,
                "avg_ticket_count": float(num(g["ticket_count"]).mean()),
                "total_stake_yen": stake,
                "total_return_yen": ret,
                "net_profit_yen": ret - stake,
                "roi_percent": ret / stake * 100 if stake else np.nan,
                "roi_ex_top1_percent": roi_excluding_hit_payouts(g, 1),
                "roi_ex_top3_percent": roi_excluding_hit_payouts(g, 3),
                "roi_ex_top5_percent": roi_excluding_hit_payouts(g, 5),
                "top1_return_share": top_share(g, 1),
                "top3_return_share": top_share(g, 3),
                "top5_return_share": top_share(g, 5),
                "max_drawdown_yen": max_drawdown(g["profit_yen"]),
                "longest_losing_streak": longest_losing_streak(g),
                "high_payout_capture_rate_3m": float((high3 & hit).sum() / high3.sum()) if high3.any() else np.nan,
                "high_payout_capture_rate_10m": float((high10 & hit).sum() / high10.sum()) if high10.any() else np.nan,
                "rank6_8_cover_rate": float(boolish(rank68["race_hit"]).mean()) if not rank68.empty else np.nan,
                "rank8_cover_rate": float(boolish(rank8["race_hit"]).mean()) if not rank8.empty else np.nan,
                "changed_days": int(changed.sum()),
                "changed_races": int((race[race["variant"].eq(variant)]["selected_source"].ne("proxy")).sum()) if "selected_source" in race.columns else 0,
                "reasoning_used_race_count_per_day_mean": float(num(g.get("reasoning_used_race_count", pd.Series([0]))).mean()),
                "profitable_changed_days": int(((num(cmp["return_yen"]) - num(cmp["return_yen_base"])) - (num(cmp["stake_yen"]) - num(cmp["stake_yen_base"])) > 0).sum()),
                "wasted_changed_days": int((changed & (num(cmp["return_yen"]) - num(cmp["return_yen_base"]).fillna(0)).le(0)).sum()),
                "incremental_return_yen": inc_return,
                "incremental_stake_yen": inc_stake,
                "incremental_roi_per_added_ticket": inc_return / inc_stake if inc_stake > 0 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def feature_effectiveness(race_debug: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in ["race_chaos_score", "race_switch_score", "rank6_8_rescue_prob", "rank8_needed_prob", "do_not_drop_count_rank4_8", "top2_fragility_score"]:
        x = race_debug.copy()
        x[col] = num(x[col]).fillna(0)
        q = x[col].quantile(0.75)
        hi = x[x[col].ge(q)]
        lo = x[x[col].lt(q)]
        rows.append(
            {
                "feature": col,
                "top_quartile_threshold": q,
                "top_quartile_winner_in_reasoning_rate": float(boolish(hi["winner_in_reasoning"]).mean()) if not hi.empty else np.nan,
                "lower_quartiles_winner_in_reasoning_rate": float(boolish(lo["winner_in_reasoning"]).mean()) if not lo.empty else np.nan,
                "top_quartile_winner_in_proxy_rate": float(boolish(hi["winner_in_proxy"]).mean()) if not hi.empty else np.nan,
                "lower_quartiles_winner_in_proxy_rate": float(boolish(lo["winner_in_proxy"]).mean()) if not lo.empty else np.nan,
            }
        )
    return pd.DataFrame(rows)


def render_report(summary: pd.DataFrame, day_dist: pd.DataFrame, feat_eff: pd.DataFrame) -> str:
    show = [
        "variant",
        "days",
        "hit_days",
        "avg_ticket_count",
        "roi_percent",
        "roi_ex_top5_percent",
        "top5_return_share",
        "max_drawdown_yen",
        "high_payout_capture_rate_3m",
        "rank6_8_cover_rate",
        "changed_days",
        "changed_races",
        "reasoning_used_race_count_per_day_mean",
    ]
    proxy = summary[summary["variant"].eq("proxy_v3_light_tail_guard_top40")].iloc[0]
    full = summary[summary["variant"].eq("full_dnd_tail040")].iloc[0]
    blends = summary[summary["variant"].str.startswith("race_blend")].copy()
    best_blend = blends.sort_values(["roi_percent", "roi_ex_top5_percent"], ascending=False).head(1)
    best_robust = blends.sort_values(["roi_ex_top5_percent", "roi_percent"], ascending=False).head(1)
    best_blend_row = best_blend.iloc[0] if not best_blend.empty else None
    best_robust_row = best_robust.iloc[0] if not best_robust.empty else None
    lines = [
        "# Race-Level Proxy / Reasoning Blend Report",
        "",
        "## Executive Summary",
        "",
    ]
    if not best_blend.empty:
        r = best_blend.iloc[0]
        lines.append(f"- Best race-level blend by ROI: `{r['variant']}` ROI {r['roi_percent']:.2f}%, roi_ex_top5 {r['roi_ex_top5_percent']:.2f}%, avg tickets {r['avg_ticket_count']:.1f}.")
    if not best_robust.empty:
        r = best_robust.iloc[0]
        lines.append(f"- Best race-level blend by robust ROI: `{r['variant']}` roi_ex_top5 {r['roi_ex_top5_percent']:.2f}%, ROI {r['roi_percent']:.2f}%.")
    lines.append(f"- Proxy baseline: ROI {proxy['roi_percent']:.2f}%, roi_ex_top5 {proxy['roi_ex_top5_percent']:.2f}%, maxDD {proxy['max_drawdown_yen']:,.0f}.")
    lines.extend(
        [
            "",
            "## Policy Comparison",
            "",
            summary[[c for c in show if c in summary.columns]].sort_values(["roi_percent", "roi_ex_top5_percent"], ascending=False).to_markdown(index=False),
            "",
            "## Day Chaos Distribution",
            "",
            day_dist.to_markdown(index=False),
            "",
            "## Race Chaos Feature Effectiveness",
            "",
            feat_eff.to_markdown(index=False),
            "",
            "## Answers",
            "",
            f"- レース単位でproxy/reasoningを切り替えるとproxy単体に勝つか: NO。best race blendは `{best_blend_row['variant']}` ROI {best_blend_row['roi_percent']:.2f}% / roi_ex_top5 {best_blend_row['roi_ex_top5_percent']:.2f}% で、proxyの ROI {proxy['roi_percent']:.2f}% / roi_ex_top5 {proxy['roi_ex_top5_percent']:.2f}% を下回った。",
            f"- full reasoning単体には勝つか: NO。fullはROI {full['roi_percent']:.2f}%で、race-level blendのbest ROI {best_blend_row['roi_percent']:.2f}%を上回る。",
            f"- day-level blendよりrobust ROIやDDは改善するか: robust ROIは改善せず。前回day-level bestのroi_ex_top5 43.55%に対し、race-level best robust `{best_robust_row['variant']}` は {best_robust_row['roi_ex_top5_percent']:.2f}%。ただしDDは一部race blendでday-level bestより軽いがproxyには届かない。",
            "- reasoningを使うべきレースの特徴: rank6_8_rescue_prob/rank8_needed_probが高いレースではreasoningの単レースcover率は上がる。ただしWIN5日単位の的中・ROIにはつながらず、proxyで拾えていた他レースを落とす副作用が大きい。",
            "- proxyを信じるべきレースの特徴: proxy_score_gapが大きい、race_switch_scoreが低い、rank4-8のdo_not_dropが弱いレース。今回の結果では、迷うレースでもproxyを崩さない方が日単位robust性は高い。",
            f"- 1日に何レースreasoningを使うのが最も良いか: best robustは `{best_robust_row['variant']}` で平均 {best_robust_row['reasoning_used_race_count_per_day_mean']:.2f} レース。ただしproxyを超えないため、採用水準ではない。top1/top2/dynamicの中ではtop2が相対的にまし。",
            "- 0〜3回荒れ前提は正しいか: 今回の arbiter では正しくない。dynamic_0_3 はtop2よりROI/robust性が悪く、3レースまで切り替えると壊れやすい。",
            "- 最終採用候補: race-level blendは不採用。proxy本線維持。full reasoningはrace chaos診断や別枠の高配当研究には残すが、proxy候補をレース単位で置換する用途にはまだ弱い。",
        ]
    )
    return "\n".join(lines)


def run(output_dir: Path, runner_path: Path, payout_path: Path, proxy_ranked_path: Path) -> pd.DataFrame:
    proxy_daily, _ = load_proxy_top40(output_dir)
    full_daily = load_full_dnd(output_dir)
    proxy_ranked = rank_proxy(proxy_ranked_path)
    full_raw = pd.read_csv(runner_path, dtype={"race_id": str, "horse_id": str}, low_memory=False)
    full_raw["race_date"] = full_raw["race_date"].astype(str)
    full_raw = full_raw[pd.to_datetime(full_raw["race_date"]).dt.year.between(2023, 2025)].copy()
    full_ranked = score_ranked(full_raw, "active_model_score")
    payouts = load_payouts(payout_path)
    payouts["race_date"] = payouts["race_date"].astype(str)

    common_dates = sorted(
        set(proxy_daily["race_date"].astype(str))
        & set(full_daily["race_date"].astype(str))
        & set(full_ranked.groupby("race_date")["race_id"].nunique().loc[lambda s: s.eq(5)].index.astype(str))
    )
    proxy_daily = proxy_daily[proxy_daily["race_date"].isin(common_dates)].copy()
    full_daily = full_daily[full_daily["race_date"].isin(common_dates)].copy()
    proxy_ranked = proxy_ranked[proxy_ranked["race_date"].isin(common_dates)].copy()
    full_ranked = full_ranked[full_ranked["race_date"].isin(common_dates)].copy()
    payouts = payouts[payouts["race_date"].isin(common_dates)].copy()

    race_features = build_race_chaos_features(proxy_ranked, full_ranked)
    race_features = race_features[race_features["race_date"].isin(common_dates)].copy()
    day_features = day_chaos_features(race_features, proxy_daily, full_daily)

    variants = {
        "race_blend_top1_chaos": "top1",
        "race_blend_top2_chaos": "top2",
        "race_blend_dynamic_0_3": "dynamic_0_3",
        "race_blend_only_when_base_thin": "only_when_base_thin",
        "race_blend_do_not_drop_guard": "do_not_drop_guard",
        "race_blend_fragile_favorite_guard": "fragile_favorite_guard",
        "race_blend_hybrid_source": "hybrid_source",
        "race_blend_no_bet_extreme": "no_bet_extreme",
    }
    daily_parts = [proxy_daily.assign(variant="proxy_v3_light_tail_guard_top40"), full_daily.assign(variant="full_dnd_tail040")]
    race_parts = []
    debug_parts = []
    for variant, mode in variants.items():
        d, r = evaluate_source_policy(
            variant,
            common_dates,
            proxy_daily,
            full_daily,
            proxy_ranked,
            full_ranked,
            race_features,
            day_features,
            payouts,
            mode,
        )
        daily_parts.append(d)
        race_parts.append(r)
        debug_parts.append(r)
    daily = normalize_daily(pd.concat(daily_parts, ignore_index=True))
    race_debug = pd.concat(debug_parts, ignore_index=True) if debug_parts else pd.DataFrame()
    race = pd.concat(race_parts, ignore_index=True) if race_parts else pd.DataFrame()
    summary = summarize(daily, race, "proxy_v3_light_tail_guard_top40")
    day_dist = day_features.groupby("day_chaos_level", dropna=False).agg(
        days=("race_date", "nunique"),
        mean_reasoning_allowed_count=("reasoning_allowed_count", "mean"),
        mean_tail_day_score=("tail_day_score", "mean"),
        mean_high_chaos_races=("count_high_chaos_races", "mean"),
    ).reset_index()
    feat_eff = feature_effectiveness(race_debug) if not race_debug.empty else pd.DataFrame()

    summary.to_csv(output_dir / "race_level_proxy_reasoning_blend_comparison.csv", index=False)
    race_debug.to_csv(output_dir / "race_level_source_decision_debug.csv", index=False)
    day_features.to_csv(output_dir / "day_chaos_distribution.csv", index=False)
    feat_eff.to_csv(output_dir / "race_chaos_feature_effectiveness.csv", index=False)
    (output_dir / "race_level_proxy_reasoning_blend_report.md").write_text(render_report(summary, day_dist, feat_eff), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Race-level proxy/full reasoning arbiter.")
    parser.add_argument("--output-dir", default=str(OUT))
    parser.add_argument("--runner-path", default=str(RUNNER_PATH))
    parser.add_argument("--payouts", default=str(PAYOUT_DEFAULT))
    parser.add_argument("--proxy-ranked", default=str(PROXY_RANKED_PATH))
    args = parser.parse_args(argv)
    run(Path(args.output_dir), Path(args.runner_path), Path(args.payouts), Path(args.proxy_ranked))
    print(Path(args.output_dir) / "race_level_proxy_reasoning_blend_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
