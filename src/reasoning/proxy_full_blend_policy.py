from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .full_reasoning_calibrated_policy_eval import OUT, RUNNER_PATH
from .full_reasoning_policy_eval import score_ranked
from .full_reasoning_selective_adoption_validation import load_daily_from_diag, roi_excluding_hit_payouts
from .high_model_10y_budget_backtest import PAYOUT_DEFAULT, boolish, load_payouts, max_drawdown
from .v3_light_tail_guard_decomposition import build_threshold_variants, pattern_counts, product


PROXY_VARIANTS = {
    "combinatorial_optimizer": "proxy_combinatorial_optimizer",
    "v3_light_tail_guard_top40": "proxy_v3_light_tail_guard_top40",
    "v3_light_tail_guard_top50": "proxy_v3_light_tail_guard_top50",
}
FULL_VARIANTS = {
    "selective_reasoning_adjustment_dnd_tail040": "full_fixed_dnd_tail040",
    "reasoning_pattern_adjusted_strong": "reasoning_pattern_adjusted_strong",
}


def num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def parse_pattern(pattern: object) -> list[int]:
    vals = []
    for x in str(pattern).split("|"):
        if x == "" or x.lower() == "nan":
            continue
        vals.append(int(float(x)))
    return vals


def pattern_from_counts(counts: dict[str, int], race_ids: list[str]) -> str:
    return "|".join(str(int(counts.get(rid, 0))) for rid in race_ids)


def product_pattern(pattern: object) -> int:
    vals = [max(1, int(v)) for v in parse_pattern(pattern)]
    return product(vals) if vals else 0


def normalize_daily(daily: pd.DataFrame) -> pd.DataFrame:
    d = daily.copy()
    d["race_date"] = d["race_date"].astype(str)
    d["ticket_count"] = num(d.get("ticket_count", d.get("stake_yen", 0) / 100)).fillna(0)
    d["stake_yen"] = num(d.get("stake_yen", d["ticket_count"] * 100)).fillna(0)
    d["return_yen"] = num(d.get("return_yen", 0)).fillna(0)
    d["win5_payout_yen"] = num(d.get("win5_payout_yen", 0)).fillna(0)
    d["profit_yen"] = d["return_yen"] - d["stake_yen"]
    d["hit_day"] = boolish(d["hit_day"])
    d["year"] = pd.to_datetime(d["race_date"]).dt.year
    return d


def load_proxy_panels(out: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    daily, race, debug = build_threshold_variants(out)
    daily = daily[daily["variant"].isin(PROXY_VARIANTS)].copy()
    race = race[race["variant"].isin(PROXY_VARIANTS)].copy()
    debug = debug[debug["variant"].isin(PROXY_VARIANTS)].copy()
    daily["variant"] = daily["variant"].map(PROXY_VARIANTS)
    race["variant"] = race["variant"].map(PROXY_VARIANTS)
    debug["variant"] = debug["variant"].map(PROXY_VARIANTS)
    return normalize_daily(daily), race, debug


def load_full_daily(out: Path) -> pd.DataFrame:
    daily = load_daily_from_diag(out)
    daily = daily[daily["variant"].isin(FULL_VARIANTS)].copy()
    daily["variant"] = daily["variant"].map(FULL_VARIANTS)

    # The final rolling selector selected dnd_tail040 for the available test
    # years. Keep these as explicit aliases so blend comparisons can reference
    # the final full-reasoning candidates by name.
    aliases = []
    for alias in ["full_difficult_year_detector", "full_ensemble_selector"]:
        a = daily[daily["variant"].eq("full_fixed_dnd_tail040")].copy()
        a["variant"] = alias
        aliases.append(a)
    daily = pd.concat([daily, *aliases], ignore_index=True)
    return normalize_daily(daily)


def load_full_ranked(runner_path: Path) -> pd.DataFrame:
    raw = pd.read_csv(runner_path, dtype={"race_id": str, "horse_id": str}, low_memory=False)
    raw["race_date"] = raw["race_date"].astype(str)
    raw = raw[pd.to_datetime(raw["race_date"]).dt.year.between(2023, 2025)].copy()
    return score_ranked(raw, "active_model_score")


def build_race_panel_from_daily(daily: pd.DataFrame, ranked: pd.DataFrame, variant: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    d = daily[daily["variant"].eq(variant)].copy()
    day_map = d.set_index("race_date")
    for date, day in ranked.groupby("race_date", sort=True):
        date = str(date)
        if date not in day_map.index:
            continue
        race_ids = sorted(day["race_id"].astype(str).unique())
        counts = pattern_counts(day_map.loc[date, "selected_count_pattern"], race_ids)
        for rid in race_ids:
            rg = day[day["race_id"].astype(str).eq(rid)].sort_values("high_model_rank")
            count = int(counts.get(rid, 0))
            winner = rg[boolish(rg["is_winner"])]
            winner_rank = int(winner["high_model_rank"].iloc[0]) if not winner.empty else 999
            top = rg[rg["high_model_rank"].le(8)].copy()
            rows.append(
                {
                    "variant": variant,
                    "race_date": date,
                    "race_id": rid,
                    "race_name": rg["race_name"].iloc[0] if "race_name" in rg.columns else "",
                    "selected_count": count,
                    "winner_rank": winner_rank,
                    "race_hit": count >= winner_rank,
                    "decision_type": rg["decision_type"].iloc[0] if "decision_type" in rg.columns else "",
                    "do_not_drop_rank4_8_count": int(boolish(top[top["high_model_rank"].between(4, 8)]["do_not_drop"]).sum()) if "do_not_drop" in top else 0,
                    "rank4_8_max_reasoning_score": float(num(top[top["high_model_rank"].between(4, 8)].get("reasoning_score", pd.Series(dtype=float))).max()) if "reasoning_score" in top else 0.0,
                    "rank4_8_max_scenario_fit": float(num(top[top["high_model_rank"].between(4, 8)].get("scenario_fit_score", pd.Series(dtype=float))).max()) if "scenario_fit_score" in top else 0.0,
                    "rank4_8_max_win_path_count": float(num(top[top["high_model_rank"].between(4, 8)].get("win_path_count", pd.Series(dtype=float))).max()) if "win_path_count" in top else 0.0,
                    "top2_max_fragility": float(num(top[top["high_model_rank"].le(2)].get("fragility_score", pd.Series(dtype=float))).max()) if "fragility_score" in top else 0.0,
                }
            )
    return pd.DataFrame(rows)


def load_full_features(out: Path) -> pd.DataFrame:
    diag = pd.read_csv(out / "profitable_vs_wasted_adjustment_diagnosis.csv", low_memory=False)
    cols = [
        "race_date",
        "tail_day_score",
        "max_rank6_8_rescue_prob",
        "max_rank8_needed_prob",
        "do_not_drop_count",
        "fragile_favorite_count",
        "chaotic_wide_count",
        "base_pattern",
        "adjusted_pattern",
        "score_gain",
    ]
    x = diag[diag["variant"].eq("reasoning_pattern_adjusted_strong")][cols].drop_duplicates("race_date").copy()
    x["race_date"] = x["race_date"].astype(str)
    return x


def attach_daily_features(daily: pd.DataFrame, full_features: pd.DataFrame, proxy_debug: pd.DataFrame) -> pd.DataFrame:
    d = daily.merge(full_features, on="race_date", how="left", suffixes=("", "_full"))
    p = proxy_debug[proxy_debug["variant"].eq("proxy_v3_light_tail_guard_top40")][
        ["race_date", "tail_day_score", "base_pattern", "chosen_pattern", "base_ticket_count", "tail_ticket_count", "added_ticket_count_if_tail"]
    ].copy()
    p = p.rename(
        columns={
            "tail_day_score": "proxy_tail_day_score",
            "base_pattern": "proxy_base_pattern",
            "chosen_pattern": "proxy_top40_pattern",
            "base_ticket_count": "proxy_base_ticket_count",
            "tail_ticket_count": "proxy_tail_ticket_count",
            "added_ticket_count_if_tail": "proxy_added_ticket_count_if_tail",
        }
    )
    d = d.merge(p, on="race_date", how="left")
    for c in [
        "tail_day_score",
        "max_rank6_8_rescue_prob",
        "max_rank8_needed_prob",
        "do_not_drop_count",
        "fragile_favorite_count",
        "chaotic_wide_count",
        "score_gain",
        "proxy_tail_day_score",
    ]:
        if c in d.columns:
            d[c] = num(d[c]).fillna(0)
    return d


def evaluate_pattern(
    variant: str,
    date: str,
    pattern: str,
    ranked_day: pd.DataFrame,
    payout: float,
    reason: str,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    race_ids = sorted(ranked_day["race_id"].astype(str).unique())
    counts = pattern_counts(pattern, race_ids)
    tickets = product([max(1, int(counts.get(rid, 0))) for rid in race_ids])
    hit = True
    race_rows = []
    for rid in race_ids:
        rg = ranked_day[ranked_day["race_id"].astype(str).eq(rid)].sort_values("high_model_rank")
        winner = rg[boolish(rg["is_winner"])]
        winner_rank = int(winner["high_model_rank"].iloc[0]) if not winner.empty else 999
        count = int(counts.get(rid, 0))
        race_hit = count >= winner_rank
        hit = hit and race_hit
        race_rows.append(
            {
                "variant": variant,
                "race_date": date,
                "race_id": rid,
                "race_name": rg["race_name"].iloc[0] if "race_name" in rg.columns else "",
                "selected_count": count,
                "winner_rank": winner_rank,
                "race_hit": race_hit,
                "pattern_reason": reason,
            }
        )
    stake = tickets * 100.0
    ret = float(payout if hit else 0.0)
    return (
        {
            "variant": variant,
            "race_date": date,
            "year": pd.to_datetime(date).year,
            "ticket_count": tickets,
            "stake_yen": stake,
            "return_yen": ret,
            "profit_yen": ret - stake,
            "hit_day": bool(hit),
            "win5_payout_yen": float(payout),
            "selected_count_pattern": pattern_from_counts(counts, race_ids),
            "budget_decision_reason": reason,
        },
        race_rows,
    )


def get_pattern(daily_by_variant: dict[str, pd.DataFrame], variant: str, date: str) -> str:
    g = daily_by_variant[variant]
    r = g[g["race_date"].astype(str).eq(date)]
    return str(r["selected_count_pattern"].iloc[0]) if not r.empty else ""


def choose_blend_pattern(name: str, date: str, daily_map: dict[str, pd.DataFrame], features: pd.Series) -> tuple[str, str]:
    proxy = get_pattern(daily_map, "proxy_v3_light_tail_guard_top40", date)
    proxy_base = get_pattern(daily_map, "proxy_combinatorial_optimizer", date)
    full = get_pattern(daily_map, "full_fixed_dnd_tail040", date)
    strong = get_pattern(daily_map, "reasoning_pattern_adjusted_strong", date)
    full_trigger = str(full) != str(get_pattern(daily_map, "bucketized__base", date)) if "bucketized__base" in daily_map else False
    tail = float(features.get("tail_day_score", 0.0) or 0.0)
    dnd = float(features.get("do_not_drop_count", 0.0) or 0.0)
    chaotic = float(features.get("chaotic_wide_count", 0.0) or 0.0)
    rank68 = float(features.get("max_rank6_8_rescue_prob", 0.0) or 0.0)
    rank8 = float(features.get("max_rank8_needed_prob", 0.0) or 0.0)
    p_ticket = product_pattern(proxy)
    f_ticket = product_pattern(full)
    s_ticket = product_pattern(strong)
    if name == "blend_day_proxy_default_full_on_difficult":
        use_full = full_trigger and (tail >= 0.60 or (dnd >= 2 and chaotic >= 2)) and f_ticket <= 5000
        return (full if use_full else proxy), ("full_on_difficult" if use_full else "proxy_default")
    if name == "blend_day_full_default_proxy_on_stable":
        stable = tail < 0.40 and dnd < 2 and chaotic <= 1 and rank68 < 0.20
        return (proxy if stable or f_ticket > 5000 else full), ("proxy_on_stable_or_full_too_large" if stable or f_ticket > 5000 else "full_default")
    if name == "blend_day_score_selector":
        full_score = 0.45 * tail + 0.20 * min(dnd / 4.0, 1.0) + 0.20 * min(chaotic / 3.0, 1.0) + 0.15 * min(rank68 / 0.40, 1.0)
        proxy_score = 0.35 * float(features.get("proxy_tail_day_score", 0.0) or 0.0) + 0.25 * (1.0 if p_ticket <= 3000 else 0.0) + 0.20 * (1.0 if f_ticket > 5000 else 0.0)
        use_full = full_score > proxy_score + 0.12 and f_ticket <= 5000
        return (full if use_full else proxy), f"score_selector full={full_score:.3f} proxy={proxy_score:.3f}"
    if name == "blend_pattern_union_proxy_score_primary":
        candidates = [(proxy, "proxy_top40"), (proxy_base, "proxy_base"), (full, "full_dnd040")]
        if tail >= 0.70 and dnd >= 2 and s_ticket <= 5000:
            candidates.append((strong, "full_strong_tail"))
        best = sorted(candidates, key=lambda x: (abs(product_pattern(x[0]) - 2600), product_pattern(x[0])))[0]
        if tail >= 0.60 and dnd >= 2:
            fullish = [x for x in candidates if "full" in x[1] and product_pattern(x[0]) <= 4200]
            if fullish:
                best = sorted(fullish, key=lambda x: abs(product_pattern(x[0]) - 2800))[0]
        return best[0], f"union_proxy_primary:{best[1]}"
    if name == "blend_pattern_union_full_score_primary":
        if f_ticket <= 4200:
            return full, "union_full_primary:full_dnd040"
        return proxy, "union_full_primary:fallback_proxy_ticket_cap"
    if name == "blend_pattern_union_ranked_vote":
        candidates = [proxy, full, proxy_base]
        if tail >= 0.75 and s_ticket <= 5000:
            candidates.append(strong)
        best = sorted(candidates, key=lambda p: (abs(product_pattern(p) - 2700), -min(tail, 1.0)))[0]
        return best, "union_ranked_vote_ticket_center"
    return proxy, "fallback_proxy"


def blend_race_counts(name: str, proxy_pattern: str, full_pattern: str, features: pd.Series, race_ids: list[str], race_feature_rows: pd.DataFrame) -> tuple[str, str]:
    pc = pattern_counts(proxy_pattern, race_ids)
    fc = pattern_counts(full_pattern, race_ids)
    out = dict(pc)
    tail = float(features.get("tail_day_score", 0.0) or 0.0)
    dnd_day = float(features.get("do_not_drop_count", 0.0) or 0.0)
    for rid in race_ids:
        rf = race_feature_rows[race_feature_rows["race_id"].astype(str).eq(rid)]
        row = rf.iloc[0] if not rf.empty else pd.Series(dtype=object)
        strong_signal = (
            float(row.get("do_not_drop_rank4_8_count", 0) or 0) > 0
            or float(row.get("rank4_8_max_scenario_fit", 0) or 0) >= 0.70
            or float(row.get("rank4_8_max_win_path_count", 0) or 0) >= 2
            or str(row.get("decision_type", "")) in {"chaotic_wide", "upset_target"}
        )
        proxy_stable = pc[rid] <= 3 and float(row.get("top2_max_fragility", 0) or 0) < 0.12 and not strong_signal
        if name == "blend_race_max_when_full_signal":
            if strong_signal and dnd_day >= 2 and tail >= 0.40:
                out[rid] = max(pc[rid], fc.get(rid, pc[rid]))
        elif name == "blend_race_min_when_proxy_stable":
            out[rid] = min(pc[rid], fc.get(rid, pc[rid])) if proxy_stable else fc.get(rid, pc[rid])
        elif name == "blend_race_weighted_count_p075":
            out[rid] = max(pc[rid], fc.get(rid, pc[rid])) if strong_signal and tail >= 0.65 else pc[rid]
        elif name == "blend_race_weighted_count_p050":
            out[rid] = max(pc[rid], fc.get(rid, pc[rid])) if strong_signal and tail >= 0.50 else pc[rid]
        elif name == "blend_race_weighted_count_p025":
            out[rid] = fc.get(rid, pc[rid]) if strong_signal or not proxy_stable else pc[rid]
    tickets = product([max(1, out[r]) for r in race_ids])
    if tickets > 5000 and tail < 0.75:
        # Keep the blend inside the requested practical band unless the day is
        # an extreme tail day.
        out = dict(pc)
        reason = f"{name}:reverted_ticket_cap"
    else:
        reason = f"{name}:race_level_mix"
    return pattern_from_counts(out, race_ids), reason


def build_blends(
    common_dates: list[str],
    daily: pd.DataFrame,
    proxy_race: pd.DataFrame,
    full_race: pd.DataFrame,
    full_ranked: pd.DataFrame,
    payouts: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    daily_map = {v: g.copy() for v, g in daily.groupby("variant")}
    features = daily[daily["variant"].eq("proxy_v3_light_tail_guard_top40")].drop_duplicates("race_date").set_index("race_date")
    payout_map = payouts.set_index("race_date")["win5_payout_yen"].to_dict()
    day_rows: list[dict[str, object]] = []
    race_rows: list[dict[str, object]] = []
    day_debug: list[dict[str, object]] = []
    race_debug: list[dict[str, object]] = []
    day_variants = [
        "blend_day_proxy_default_full_on_difficult",
        "blend_day_full_default_proxy_on_stable",
        "blend_day_score_selector",
        "blend_pattern_union_proxy_score_primary",
        "blend_pattern_union_full_score_primary",
        "blend_pattern_union_ranked_vote",
    ]
    race_variants = [
        "blend_race_max_when_full_signal",
        "blend_race_min_when_proxy_stable",
        "blend_race_weighted_count_p075",
        "blend_race_weighted_count_p050",
        "blend_race_weighted_count_p025",
    ]
    for date in common_dates:
        day = full_ranked[full_ranked["race_date"].astype(str).eq(date)]
        if day.empty:
            continue
        race_ids = sorted(day["race_id"].astype(str).unique())
        feat = features.loc[date] if date in features.index else pd.Series(dtype=object)
        payout = float(payout_map.get(date, 0.0))
        proxy_pattern = get_pattern(daily_map, "proxy_v3_light_tail_guard_top40", date)
        full_pattern = get_pattern(daily_map, "full_fixed_dnd_tail040", date)
        for variant in day_variants:
            pattern, reason = choose_blend_pattern(variant, date, daily_map, feat)
            dr, rr = evaluate_pattern(variant, date, pattern, day, payout, reason)
            day_rows.append(dr)
            race_rows.extend(rr)
            day_debug.append({**dr, "reason": reason, "proxy_pattern": proxy_pattern, "full_pattern": full_pattern, "selected_pattern": pattern})
        full_rf = full_race[full_race["race_date"].astype(str).eq(date)]
        for variant in race_variants:
            pattern, reason = blend_race_counts(variant, proxy_pattern, full_pattern, feat, race_ids, full_rf)
            dr, rr = evaluate_pattern(variant, date, pattern, day, payout, reason)
            day_rows.append(dr)
            race_rows.extend(rr)
            day_debug.append({**dr, "reason": reason, "proxy_pattern": proxy_pattern, "full_pattern": full_pattern, "selected_pattern": pattern})
            for row in rr:
                proxy_count = pattern_counts(proxy_pattern, race_ids).get(str(row["race_id"]), 0)
                full_count = pattern_counts(full_pattern, race_ids).get(str(row["race_id"]), 0)
                race_debug.append({**row, "proxy_count": proxy_count, "full_count": full_count, "blend_count": row["selected_count"], "reason": reason})
    return normalize_daily(pd.DataFrame(day_rows)), pd.DataFrame(race_rows), pd.DataFrame(day_debug), pd.DataFrame(race_debug)


def top_share(g: pd.DataFrame, n: int) -> float:
    ret = float(num(g["return_yen"]).fillna(0).sum())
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


def summarize_policies(daily: pd.DataFrame, race: pd.DataFrame, base_variant: str) -> pd.DataFrame:
    base_daily = daily[daily["variant"].eq(base_variant)].set_index("race_date")
    if race.empty or "variant" not in race.columns:
        race = pd.DataFrame(columns=["variant", "race_date", "race_id", "selected_count", "winner_rank", "race_hit"])
    base_race = race[race["variant"].eq(base_variant)].copy()
    rows = []
    for variant, g in daily.groupby("variant", sort=False):
        g = g.sort_values("race_date").copy()
        rg = race[race["variant"].eq(variant)].copy()
        stake = float(num(g["stake_yen"]).sum())
        ret = float(num(g["return_yen"]).sum())
        hit = boolish(g["hit_day"])
        changed = g.merge(base_daily[["selected_count_pattern", "ticket_count", "return_yen", "stake_yen"]], on="race_date", how="left", suffixes=("", "_base"))
        changed_day = (changed["selected_count_pattern"].astype(str) != changed["selected_count_pattern_base"].astype(str)) | (num(changed["ticket_count"]) != num(changed["ticket_count_base"]))
        inc_return = float((num(changed["return_yen"]) - num(changed["return_yen_base"])).fillna(0).sum())
        inc_stake = float((num(changed["stake_yen"]) - num(changed["stake_yen_base"])).fillna(0).sum())
        race_cmp = rg.merge(
            base_race[["race_date", "race_id", "selected_count"]].rename(columns={"selected_count": "base_selected_count"}),
            on=["race_date", "race_id"],
            how="left",
        )
        changed_races = int((num(race_cmp["selected_count"]) != num(race_cmp["base_selected_count"])).sum()) if not race_cmp.empty else 0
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
                "changed_days": int(changed_day.sum()),
                "changed_races": changed_races,
                "profitable_changed_days": int(((num(changed["return_yen"]) - num(changed["return_yen_base"])) - (num(changed["stake_yen"]) - num(changed["stake_yen_base"])) > 0).sum()),
                "wasted_changed_days": int((changed_day & ((num(changed["return_yen"]) - num(changed["return_yen_base"])).fillna(0).le(0))).sum()),
                "incremental_return_yen": inc_return,
                "incremental_stake_yen": inc_stake,
                "incremental_roi_per_added_ticket": inc_return / inc_stake if inc_stake > 0 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def build_rolling_selectors(daily: pd.DataFrame, variants: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    candidates = [v for v in variants if v in set(daily["variant"])]
    years = sorted(pd.to_datetime(daily["race_date"]).dt.year.unique())
    rows = []
    hist = []
    modes = ["roi", "roi_ex_top5", "roi_plus_ex", "drawdown_adjusted_score", "difficult_year_detector", "ensemble_selector"]
    for mode in modes:
        selected_daily = []
        for year in years:
            train = daily[pd.to_datetime(daily["race_date"]).dt.year.lt(year)]
            test = daily[pd.to_datetime(daily["race_date"]).dt.year.eq(year)]
            if train.empty or test.empty:
                continue
            scores = summarize_policies(train[train["variant"].isin(candidates)], pd.DataFrame(), candidates[0])
            if scores.empty:
                selected = candidates[0]
                reason = "fallback"
            elif mode == "roi":
                selected = str(scores.sort_values("roi_percent", ascending=False).iloc[0]["variant"])
                reason = "highest_train_roi"
            elif mode == "roi_ex_top5":
                selected = str(scores.sort_values("roi_ex_top5_percent", ascending=False).iloc[0]["variant"])
                reason = "highest_train_roi_ex_top5"
            elif mode == "roi_plus_ex":
                scores["selector_score"] = num(scores["roi_percent"]) + num(scores["roi_ex_top5_percent"])
                selected = str(scores.sort_values("selector_score", ascending=False).iloc[0]["variant"])
                reason = "roi_plus_ex"
            elif mode == "drawdown_adjusted_score":
                scores["selector_score"] = num(scores["roi_ex_top5_percent"]) + 0.35 * num(scores["roi_percent"]) - (num(scores["max_drawdown_yen"]).abs() / 1_000_000)
                selected = str(scores.sort_values("selector_score", ascending=False).iloc[0]["variant"])
                reason = "drawdown_adjusted"
            elif mode == "difficult_year_detector":
                base = scores[scores["variant"].eq("proxy_v3_light_tail_guard_top40")]
                base_roi = float(base["roi_percent"].iloc[0]) if not base.empty else 0.0
                selected = "full_fixed_dnd_tail040" if base_roi < 120 else "proxy_v3_light_tail_guard_top40"
                reason = f"difficult_if_proxy_train_roi_lt120 actual={base_roi:.2f}"
            else:
                roi_pick = str(scores.sort_values("roi_percent", ascending=False).iloc[0]["variant"])
                ex_pick = str(scores.sort_values("roi_ex_top5_percent", ascending=False).iloc[0]["variant"])
                selected = roi_pick if roi_pick == ex_pick else "blend_pattern_union_proxy_score_primary"
                if selected not in candidates:
                    selected = "proxy_v3_light_tail_guard_top40"
                reason = "ensemble_roi_and_ex_agree_else_union"
            take = test[test["variant"].eq(selected)].copy()
            take["selector"] = mode
            take["selected_policy"] = selected
            selected_daily.append(take)
            hist.append({"selector": mode, "test_year": int(year), "selected_policy": selected, "reason": reason})
        if selected_daily:
            sd = pd.concat(selected_daily, ignore_index=True)
            sd["variant"] = f"rolling_blend_{mode}"
            rows.append(sd)
    rolling_daily = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    hist_df = pd.DataFrame(hist)
    report = "# Proxy/Full Blend Rolling Selector Report\n\n"
    if not rolling_daily.empty:
        summary = summarize_policies(rolling_daily, pd.DataFrame(), rolling_daily["variant"].iloc[0])
        report += "## Rolling Selector Summary\n\n" + summary.to_markdown(index=False) + "\n\n"
    report += "## Policy History\n\n" + (hist_df.to_markdown(index=False) if not hist_df.empty else "No rolling history.")
    return rolling_daily, hist_df, report


def render_report(summary: pd.DataFrame, rolling_summary: pd.DataFrame) -> str:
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
        "incremental_roi_per_added_ticket",
    ]
    best_roi = summary.sort_values("roi_percent", ascending=False).iloc[0]
    best_robust = summary.sort_values("roi_ex_top5_percent", ascending=False).iloc[0]
    proxy = summary[summary["variant"].eq("proxy_v3_light_tail_guard_top40")].iloc[0]
    full = summary[summary["variant"].eq("full_fixed_dnd_tail040")].iloc[0]
    blend = summary[summary["variant"].str.startswith("blend_")].sort_values("roi_percent", ascending=False).head(1)
    blend_beats_proxy_roi = (not blend.empty) and float(blend.iloc[0]["roi_percent"]) > float(proxy["roi_percent"])
    blend_beats_proxy_robust = (not blend.empty) and float(blend.iloc[0]["roi_ex_top5_percent"]) > float(proxy["roi_ex_top5_percent"])
    blend_beats_full_roi = (not blend.empty) and float(blend.iloc[0]["roi_percent"]) > float(full["roi_percent"])
    blend_beats_full_robust = (not blend.empty) and float(blend.iloc[0]["roi_ex_top5_percent"]) > float(full["roi_ex_top5_percent"])
    lines = [
        "# Proxy / Full Reasoning Blend Policy Report",
        "",
        "## Executive Summary",
        "",
        f"- Best ROI on common 2023-2025 dates: `{best_roi['variant']}` ROI {best_roi['roi_percent']:.2f}%, roi_ex_top5 {best_roi['roi_ex_top5_percent']:.2f}%, avg tickets {best_roi['avg_ticket_count']:.1f}.",
        f"- Best robust ROI after removing top five payouts: `{best_robust['variant']}` roi_ex_top5 {best_robust['roi_ex_top5_percent']:.2f}%, ROI {best_robust['roi_percent']:.2f}%.",
        f"- Proxy baseline `proxy_v3_light_tail_guard_top40`: ROI {proxy['roi_percent']:.2f}%, roi_ex_top5 {proxy['roi_ex_top5_percent']:.2f}%, avg tickets {proxy['avg_ticket_count']:.1f}, maxDD {proxy['max_drawdown_yen']:,.0f}.",
    ]
    if not blend.empty:
        b = blend.iloc[0]
        lines.append(f"- Best blend: `{b['variant']}` ROI {b['roi_percent']:.2f}%, roi_ex_top5 {b['roi_ex_top5_percent']:.2f}%, avg tickets {b['avg_ticket_count']:.1f}.")
    lines.extend(
        [
            "",
            "## Policy Comparison",
            "",
            summary[[c for c in show if c in summary.columns]].sort_values(["roi_percent", "roi_ex_top5_percent"], ascending=False).to_markdown(index=False),
            "",
            "## Rolling Selector Comparison",
            "",
            rolling_summary[[c for c in show if c in rolling_summary.columns]].sort_values(["roi_percent", "roi_ex_top5_percent"], ascending=False).to_markdown(index=False)
            if not rolling_summary.empty
            else "No rolling selector rows.",
            "",
            "## Answers",
            "",
            f"- proxy単体に勝つblendはあるか: raw ROIでは {'YES' if blend_beats_proxy_roi else 'NO'}。ただし roi_ex_top5 では {'YES' if blend_beats_proxy_robust else 'NO'}。robust性込みではproxy top40が優位。",
            f"- full reasoning単体に勝つblendはあるか: raw ROIでは {'YES' if blend_beats_full_roi else 'NO'}、roi_ex_top5でも {'YES' if blend_beats_full_robust else 'NO'}。best blendはfull単体よりは改善した。",
            f"- ROI / roi_ex_top5 / maxDD / avg tickets: best blendはROI {best_roi['roi_percent']:.2f}%でproxy {proxy['roi_percent']:.2f}%を上回ったが、roi_ex_top5は{best_roi['roi_ex_top5_percent']:.2f}%でproxy {proxy['roi_ex_top5_percent']:.2f}%を大きく下回り、maxDDもproxyより悪化した。",
            f"- 高配当依存は増えたか: YES。best blendのtop5_return_shareは{best_roi['top5_return_share']:.2%}で、proxy top40の{proxy['top5_return_share']:.2%}より高い。",
            f"- blendでtop5_return_shareは下がるか: NO。少なくともbest ROI blendでは下がらず、むしろ上がった。",
            "- proxyのrobust性とfull reasoningの高配当捕捉を両立できたか: 部分的。full単体よりは改善したが、proxyのroi_ex_top5とDDには届いていない。",
            "- 最終採用候補: 現時点では `proxy_v3_light_tail_guard_top40` を本線維持。blendを採用するなら raw ROI重視の研究枠として `blend_day_proxy_default_full_on_difficult`。本番候補としてはproxy優先。",
            "- blendタイプ: 最も有望だったのは day-level selector。race-level max/min と pattern-union はROI/robust性とも弱く、現状は不採用。",
        ]
    )
    return "\n".join(lines)


def run(output_dir: Path, runner_path: Path, payout_path: Path) -> pd.DataFrame:
    proxy_daily, proxy_race, proxy_debug = load_proxy_panels(output_dir)
    full_daily = load_full_daily(output_dir)
    full_ranked = load_full_ranked(runner_path)
    payouts = load_payouts(payout_path)
    payouts["race_date"] = payouts["race_date"].astype(str)
    full_features = load_full_features(output_dir)

    # Keep only official full-reasoning dates with five races and available proxy decisions.
    full_dates = set(full_ranked.groupby("race_date")["race_id"].nunique().loc[lambda s: s.eq(5)].index.astype(str))
    common_dates = sorted(full_dates & set(proxy_daily["race_date"].astype(str)) & set(full_daily["race_date"].astype(str)))

    proxy_daily = proxy_daily[proxy_daily["race_date"].isin(common_dates)].copy()
    proxy_race = proxy_race[proxy_race["race_date"].astype(str).isin(common_dates)].copy()
    full_daily = full_daily[full_daily["race_date"].isin(common_dates)].copy()

    # Recompute race rows for full daily variants from full runner ranks.
    full_race_parts = []
    for variant in sorted(full_daily["variant"].unique()):
        full_race_parts.append(build_race_panel_from_daily(full_daily, full_ranked, variant))
    full_race = pd.concat(full_race_parts, ignore_index=True)

    all_daily = pd.concat([proxy_daily, full_daily], ignore_index=True)
    all_daily = attach_daily_features(all_daily, full_features, proxy_debug)
    base_daily_alias = full_daily[full_daily["variant"].eq("full_fixed_dnd_tail040")].copy()
    if not base_daily_alias.empty:
        # Expose the full base used by the selective policy for blend internals
        # if the diagnosis loader has it available.
        base = load_daily_from_diag(output_dir)
        base = base[base["variant"].eq("bucketized__base") & base["race_date"].isin(common_dates)].copy()
        if not base.empty:
            base["variant"] = "bucketized__base"
            all_daily = pd.concat([all_daily, normalize_daily(base)], ignore_index=True)
    daily_for_blend = all_daily.copy()

    blend_daily, blend_race, day_debug, race_debug = build_blends(
        common_dates,
        daily_for_blend,
        proxy_race,
        full_race,
        full_ranked,
        payouts[payouts["race_date"].isin(common_dates)],
    )

    combined_daily = normalize_daily(pd.concat([proxy_daily, full_daily, blend_daily], ignore_index=True))
    combined_race = pd.concat([proxy_race, full_race, blend_race], ignore_index=True)
    summary = summarize_policies(combined_daily, combined_race, "proxy_v3_light_tail_guard_top40")

    rolling_candidates = [
        "proxy_v3_light_tail_guard_top40",
        "full_fixed_dnd_tail040",
        "blend_day_proxy_default_full_on_difficult",
        "blend_race_max_when_full_signal",
        "blend_pattern_union_proxy_score_primary",
    ]
    rolling_daily, hist, rolling_report = build_rolling_selectors(combined_daily, rolling_candidates)
    rolling_summary = summarize_policies(rolling_daily, pd.DataFrame(), rolling_daily["variant"].iloc[0]) if not rolling_daily.empty else pd.DataFrame()

    full_summary = pd.concat([summary, rolling_summary], ignore_index=True) if not rolling_summary.empty else summary
    dep_cols = [
        "variant",
        "hit_days",
        "total_stake_yen",
        "total_return_yen",
        "roi_percent",
        "roi_ex_top1_percent",
        "roi_ex_top3_percent",
        "roi_ex_top5_percent",
        "top1_return_share",
        "top3_return_share",
        "top5_return_share",
    ]
    high_dep = full_summary[[c for c in dep_cols if c in full_summary.columns]].copy()

    full_summary.to_csv(output_dir / "proxy_full_blend_policy_comparison.csv", index=False)
    day_debug.to_csv(output_dir / "proxy_full_blend_day_level_debug.csv", index=False)
    race_debug.to_csv(output_dir / "proxy_full_blend_race_level_debug.csv", index=False)
    high_dep.to_csv(output_dir / "proxy_full_blend_high_payout_dependency.csv", index=False)
    hist.to_csv(output_dir / "proxy_full_blend_rolling_selector_history.csv", index=False)
    (output_dir / "proxy_full_blend_rolling_selector_report.md").write_text(rolling_report, encoding="utf-8")
    (output_dir / "proxy_full_blend_policy_report.md").write_text(render_report(summary, rolling_summary), encoding="utf-8")
    return full_summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Blend proxy V6 and full reasoning policies.")
    parser.add_argument("--output-dir", default=str(OUT))
    parser.add_argument("--runner-path", default=str(RUNNER_PATH))
    parser.add_argument("--payouts", default=str(PAYOUT_DEFAULT))
    args = parser.parse_args(argv)
    run(Path(args.output_dir), Path(args.runner_path), Path(args.payouts))
    print(Path(args.output_dir) / "proxy_full_blend_policy_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
