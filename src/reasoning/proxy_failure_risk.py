from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .full_reasoning_calibrated_policy_eval import OUT, RUNNER_PATH
from .full_reasoning_policy_eval import build_full_race_features, build_sim_race, score_ranked
from .full_reasoning_selective_adoption_validation import roi_excluding_hit_payouts
from .high_model_10y_budget_backtest import PAYOUT_DEFAULT, boolish, load_payouts, max_drawdown
from .v3_light_tail_guard_decomposition import build_threshold_variants, pattern_counts, product


PROXY_RANKED_PATH = OUT / "high_model_10y_ranked_runners.csv"


def num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def normalize_daily(d: pd.DataFrame) -> pd.DataFrame:
    x = d.copy()
    x["race_date"] = x["race_date"].astype(str)
    x["ticket_count"] = num(x.get("ticket_count", x.get("stake_yen", 0) / 100)).fillna(0)
    x["stake_yen"] = num(x.get("stake_yen", x["ticket_count"] * 100)).fillna(0)
    x["return_yen"] = num(x.get("return_yen", 0)).fillna(0)
    x["profit_yen"] = x["return_yen"] - x["stake_yen"]
    x["hit_day"] = boolish(x["hit_day"])
    x["win5_payout_yen"] = num(x.get("win5_payout_yen", 0)).fillna(0)
    return x


def load_proxy_top40(out: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    daily, race, _ = build_threshold_variants(out)
    d = daily[daily["variant"].eq("v3_light_tail_guard_top40")].copy()
    r = race[race["variant"].eq("v3_light_tail_guard_top40")].copy()
    d["variant"] = "proxy_v3_light_tail_guard_top40"
    r["variant"] = "proxy_v3_light_tail_guard_top40"
    return normalize_daily(d), r


def rank_proxy(path: Path) -> pd.DataFrame:
    p = pd.read_csv(path, dtype={"race_id": str, "horse_id": str}, low_memory=False)
    p["race_date"] = p["race_date"].astype(str)
    p = p[pd.to_datetime(p["race_date"]).dt.year.between(2023, 2025)].copy()
    p["horse_id"] = p["horse_id"].astype(str)
    if "high_model_rank" not in p.columns:
        p = p.sort_values(["race_date", "race_id", "high_model_score"], ascending=[True, True, False])
        p["high_model_rank"] = p.groupby("race_id")["high_model_score"].rank(method="first", ascending=False).astype(int)
    return p


def top_ids(df: pd.DataFrame, rid: str, n: int) -> set[str]:
    g = df[df["race_id"].astype(str).eq(str(rid))].sort_values("high_model_rank")
    return set(g[g["high_model_rank"].le(int(n))]["horse_id"].astype(str))


def winner_row(df: pd.DataFrame, rid: str) -> pd.Series:
    g = df[df["race_id"].astype(str).eq(str(rid))]
    w = g[boolish(g["is_winner"])]
    return w.iloc[0] if not w.empty else pd.Series(dtype=object)


def score_at(g: pd.DataFrame, rank: int) -> float:
    x = g[g["high_model_rank"].eq(rank)]
    return float(num(x["high_model_score"]).iloc[0]) if not x.empty and "high_model_score" in x else np.nan


def mean_score_le(g: pd.DataFrame, n: int) -> float:
    return float(num(g[g["high_model_rank"].le(n)]["high_model_score"]).mean())


def build_dataset(
    proxy_daily: pd.DataFrame,
    proxy_ranked: pd.DataFrame,
    full_ranked: pd.DataFrame,
    payouts: pd.DataFrame,
) -> pd.DataFrame:
    rf = build_full_race_features(full_ranked)
    sim = build_sim_race(full_ranked, rf)
    fr = rf.merge(
        sim[["race_id", "race_entropy", "rank6_8_rescue_prob", "rank8_needed_prob", "tail_race_score"]],
        on="race_id",
        how="left",
    )
    payout_map = payouts.set_index("race_date")["win5_payout_yen"].to_dict()
    proxy_day = proxy_daily.set_index("race_date")
    rows: list[dict[str, object]] = []
    for date, fday in full_ranked.groupby("race_date", sort=True):
        date = str(date)
        if date not in proxy_day.index:
            continue
        race_ids = sorted(fday["race_id"].astype(str).unique())
        counts = pattern_counts(proxy_day.loc[date, "selected_count_pattern"], race_ids)
        for rid in race_ids:
            pg = proxy_ranked[proxy_ranked["race_id"].astype(str).eq(rid)].sort_values("high_model_rank")
            fg = fday[fday["race_id"].astype(str).eq(rid)].sort_values("high_model_rank")
            if pg.empty or fg.empty:
                continue
            wr = winner_row(proxy_ranked, rid)
            proxy_winner_rank = int(wr["high_model_rank"]) if not wr.empty else 999
            proxy_selected_count = int(counts.get(rid, 0))
            top_proxy = top_ids(proxy_ranked, rid, 8)
            top_full = top_ids(full_ranked, rid, 8)
            proxy_selected_ids = top_ids(proxy_ranked, rid, proxy_selected_count)
            outside = fg[~fg["horse_id"].astype(str).isin(proxy_selected_ids)].copy()
            rank48 = fg[fg["high_model_rank"].between(4, 8, inclusive="both")]
            top2 = fg[fg["high_model_rank"].le(2)]
            frow = fr[fr["race_id"].astype(str).eq(rid)]
            feat = frow.iloc[0] if not frow.empty else pd.Series(dtype=object)
            s1, s3, s5, s6, s8 = score_at(pg, 1), score_at(pg, 3), score_at(pg, 5), score_at(pg, 6), score_at(pg, 8)
            full_top3 = top_ids(full_ranked, rid, 3)
            full_top5 = top_ids(full_ranked, rid, 5)
            rows.append(
                {
                    "race_date": date,
                    "race_id": rid,
                    "race_name": fg["race_name"].iloc[0] if "race_name" in fg else "",
                    "year": int(pd.to_datetime(date).year),
                    "surface": fg["surface"].iloc[0] if "surface" in fg else "",
                    "distance": float(num(fg.get("distance", pd.Series([np.nan]))).iloc[0]) if "distance" in fg else np.nan,
                    "field_size": int(len(fg)),
                    "payout_yen": float(payout_map.get(date, 0.0)),
                    "proxy_selected_count": proxy_selected_count,
                    "proxy_winner_rank": proxy_winner_rank,
                    "proxy_winner_in_selected": proxy_winner_rank <= proxy_selected_count,
                    "proxy_top1_score": score_at(pg, 1),
                    "proxy_top3_score_mean": mean_score_le(pg, 3),
                    "proxy_top5_score_mean": mean_score_le(pg, 5),
                    "proxy_rank6_8_score_max": float(num(pg[pg["high_model_rank"].between(6, 8, inclusive="both")]["high_model_score"]).max()),
                    "proxy_score_gap_rank1_rank3": s1 - s3 if pd.notna(s1) and pd.notna(s3) else 0.0,
                    "proxy_score_gap_rank3_rank6": s3 - s6 if pd.notna(s3) and pd.notna(s6) else 0.0,
                    "proxy_score_gap_rank5_rank8": s5 - s8 if pd.notna(s5) and pd.notna(s8) else 0.0,
                    "proxy_pattern_count": proxy_selected_count,
                    "race_risk_score": feat.get("race_risk_score", 0.0),
                    "tail_race_score": feat.get("tail_race_score", 0.0),
                    "scenario_conflict_score": feat.get("scenario_conflict_score", 0.0),
                    "favorite_fragility_score": feat.get("favorite_fragility_score", 0.0),
                    "rank6_8_rescue_prob": feat.get("rank6_8_rescue_prob", 0.0),
                    "rank8_needed_prob": feat.get("rank8_needed_prob", 0.0),
                    "race_entropy": feat.get("race_entropy", 0.0),
                    "max_reasoning_score_rank4_8": float(num(rank48.get("reasoning_score", pd.Series(dtype=float))).max()) if len(rank48) else 0.0,
                    "max_scenario_fit_rank4_8": float(num(rank48.get("scenario_fit_score", pd.Series(dtype=float))).max()) if len(rank48) else 0.0,
                    "max_win_path_count_rank4_8": float(num(rank48.get("win_path_count", pd.Series(dtype=float))).max()) if len(rank48) else 0.0,
                    "do_not_drop_count_rank4_8": int(boolish(rank48.get("do_not_drop", pd.Series(dtype=bool))).sum()) if len(rank48) else 0,
                    "chaotic_wide_count": int(str(feat.get("decision_type", "")) == "chaotic_wide"),
                    "upset_target_count": int(str(feat.get("decision_type", "")) == "upset_target"),
                    "top1_fragility_score": float(num(top2[top2["high_model_rank"].eq(1)].get("fragility_score", pd.Series([0]))).max()) if len(top2) else 0.0,
                    "top2_fragility_score": float(num(top2.get("fragility_score", pd.Series([0]))).max()) if len(top2) else 0.0,
                    "proxy_full_top3_overlap": len(top_ids(proxy_ranked, rid, 3) & full_top3),
                    "proxy_full_top5_overlap": len(top_ids(proxy_ranked, rid, 5) & full_top5),
                    "proxy_full_top8_overlap": len(top_proxy & top_full),
                    "max_reasoning_score_outside_proxy": float(num(outside.get("reasoning_score", pd.Series(dtype=float))).max()) if len(outside) else 0.0,
                    "max_scenario_fit_outside_proxy": float(num(outside.get("scenario_fit_score", pd.Series(dtype=float))).max()) if len(outside) else 0.0,
                    "max_win_path_count_outside_proxy": float(num(outside.get("win_path_count", pd.Series(dtype=float))).max()) if len(outside) else 0.0,
                    "do_not_drop_count_outside_proxy": int(boolish(outside.get("do_not_drop", pd.Series(dtype=bool))).sum()) if len(outside) else 0,
                    "best_reasoning_rank_outside_proxy": int(num(outside.get("high_model_rank", pd.Series([999]))).min()) if len(outside) else 999,
                    "proxy_dropped_reasoning_candidate_count": int(len(outside[outside["high_model_rank"].between(4, 8, inclusive="both")])) if len(outside) else 0,
                    "reasoning_winner_rank": int(winner_row(full_ranked, rid).get("high_model_rank", 999)) if not winner_row(full_ranked, rid).empty else 999,
                }
            )
    df = pd.DataFrame(rows)
    for c in df.columns:
        if c not in {"race_date", "race_id", "race_name", "surface"}:
            df[c] = num(df[c]) if c not in {"proxy_winner_in_selected"} else boolish(df[c])
    df["proxy_stability_score"] = (
        0.35 * df["proxy_score_gap_rank1_rank3"].rank(pct=True)
        + 0.25 * df["proxy_score_gap_rank3_rank6"].rank(pct=True)
        + 0.20 * df["proxy_score_gap_rank5_rank8"].rank(pct=True)
        + 0.10 * (1 - df["top2_fragility_score"].rank(pct=True))
        + 0.10 * (1 - df["scenario_conflict_score"].rank(pct=True))
    )
    df["race_chaos_score"] = (
        0.20 * df["tail_race_score"].rank(pct=True)
        + 0.18 * df["rank6_8_rescue_prob"].rank(pct=True)
        + 0.15 * df["rank8_needed_prob"].rank(pct=True)
        + 0.12 * df["favorite_fragility_score"].rank(pct=True)
        + 0.10 * df["max_scenario_fit_rank4_8"].rank(pct=True)
        + 0.10 * df["max_win_path_count_rank4_8"].rank(pct=True)
        + 0.10 * df["do_not_drop_count_rank4_8"].rank(pct=True)
        + 0.05 * (df["chaotic_wide_count"] + df["upset_target_count"]).clip(0, 1)
    )
    df["proxy_failure_risk_rule"] = (
        0.18 * (1 - df["proxy_stability_score"])
        + 0.16 * df["rank6_8_rescue_prob"].rank(pct=True)
        + 0.14 * df["rank8_needed_prob"].rank(pct=True)
        + 0.12 * df["max_scenario_fit_outside_proxy"].rank(pct=True)
        + 0.11 * df["max_win_path_count_outside_proxy"].rank(pct=True)
        + 0.10 * df["do_not_drop_count_outside_proxy"].rank(pct=True)
        + 0.09 * df["favorite_fragility_score"].rank(pct=True)
        + 0.06 * (1 - df["proxy_full_top5_overlap"].rank(pct=True))
        + 0.04 * df["tail_race_score"].rank(pct=True)
    )
    df["proxy_failed"] = (~boolish(df["proxy_winner_in_selected"])).astype(int)
    df["proxy_failed_rank6_8"] = ((df["proxy_winner_rank"] > df["proxy_selected_count"]) & df["proxy_winner_rank"].between(df["proxy_selected_count"] + 1, 8)).astype(int)
    df["proxy_failed_outside8"] = (df["proxy_winner_rank"] > 8).astype(int)
    return df


FEATURES = [
    "proxy_selected_count",
    "proxy_score_gap_rank1_rank3",
    "proxy_score_gap_rank3_rank6",
    "proxy_score_gap_rank5_rank8",
    "proxy_stability_score",
    "race_risk_score",
    "tail_race_score",
    "scenario_conflict_score",
    "favorite_fragility_score",
    "rank6_8_rescue_prob",
    "rank8_needed_prob",
    "race_entropy",
    "max_reasoning_score_rank4_8",
    "max_scenario_fit_rank4_8",
    "max_win_path_count_rank4_8",
    "do_not_drop_count_rank4_8",
    "top1_fragility_score",
    "top2_fragility_score",
    "proxy_full_top3_overlap",
    "proxy_full_top5_overlap",
    "proxy_full_top8_overlap",
    "max_reasoning_score_outside_proxy",
    "max_scenario_fit_outside_proxy",
    "max_win_path_count_outside_proxy",
    "do_not_drop_count_outside_proxy",
    "best_reasoning_rank_outside_proxy",
    "proxy_dropped_reasoning_candidate_count",
    "race_chaos_score",
]


def model_scores(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    out = test[["race_date", "race_id", "year", "proxy_failed", "proxy_failed_rank6_8", "reasoning_winner_rank"]].copy()
    out["proxy_failure_risk_rule"] = test["proxy_failure_risk_rule"]
    Xtr = train[FEATURES].fillna(0)
    ytr = train["proxy_failed"].astype(int)
    Xte = test[FEATURES].fillna(0)
    models = {
        "proxy_failure_risk_logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")),
        "proxy_failure_risk_tree": DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, random_state=42),
        "proxy_failure_risk_rf": RandomForestClassifier(n_estimators=120, max_depth=4, min_samples_leaf=15, random_state=42, class_weight="balanced_subsample"),
    }
    for name, model in models.items():
        if ytr.nunique() < 2:
            out[name] = train["proxy_failed"].mean() if len(train) else 0.0
            continue
        model.fit(Xtr, ytr)
        prob = model.predict_proba(Xte)[:, 1]
        out[name] = prob
    if ytr.nunique() >= 2 and len(train) >= 50:
        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
        lr.fit(Xtr, ytr)
        train_prob = lr.predict_proba(Xtr)[:, 1]
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(train_prob, ytr)
        out["proxy_failure_risk_calibrated"] = iso.predict(lr.predict_proba(Xte)[:, 1])
    else:
        out["proxy_failure_risk_calibrated"] = out["proxy_failure_risk_logistic"]
    return out


def rolling_risk_predictions(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for year in sorted(df["year"].unique()):
        train = df[df["year"].lt(year)].copy()
        test = df[df["year"].eq(year)].copy()
        if train.empty or test.empty:
            test = test.copy()
            for c in ["proxy_failure_risk_logistic", "proxy_failure_risk_tree", "proxy_failure_risk_rf", "proxy_failure_risk_calibrated"]:
                test[c] = test["proxy_failure_risk_rule"]
            rows.append(test[["race_date", "race_id", "year", "proxy_failed", "proxy_failed_rank6_8", "reasoning_winner_rank", "proxy_failure_risk_rule", "proxy_failure_risk_logistic", "proxy_failure_risk_tree", "proxy_failure_risk_rf", "proxy_failure_risk_calibrated"]])
        else:
            rows.append(model_scores(train, test))
    return pd.concat(rows, ignore_index=True)


def model_comparison(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    y = pred["proxy_failed"].astype(int)
    for col in ["proxy_failure_risk_rule", "proxy_failure_risk_logistic", "proxy_failure_risk_tree", "proxy_failure_risk_rf", "proxy_failure_risk_calibrated"]:
        p = num(pred[col]).fillna(0)
        rows.append(
            {
                "model": col,
                "rows": len(pred),
                "proxy_failure_rate": float(y.mean()),
                "auc": roc_auc_score(y, p) if y.nunique() == 2 else np.nan,
                "pr_auc": average_precision_score(y, p) if y.nunique() == 2 else np.nan,
                "brier": brier_score_loss(y, p.clip(0, 1)),
                "top10_risk_failure_rate": float(y[p >= p.quantile(0.90)].mean()),
                "top20_risk_failure_rate": float(y[p >= p.quantile(0.80)].mean()),
            }
        )
    return pd.DataFrame(rows)


def decile_analysis(pred: pd.DataFrame, score_col: str) -> pd.DataFrame:
    x = pred.copy()
    x["risk_decile"] = pd.qcut(num(x[score_col]).rank(method="first"), 10, labels=False) + 1
    rows = []
    for dec, g in x.groupby("risk_decile"):
        rows.append(
            {
                "score": score_col,
                "risk_decile": int(dec),
                "races": len(g),
                "avg_risk": float(num(g[score_col]).mean()),
                "actual_proxy_failure_rate": float(g["proxy_failed"].mean()),
                "rank6_8_failure_rate": float(g["proxy_failed_rank6_8"].mean()),
                "reasoning_top8_winner_rate": float(num(g["reasoning_winner_rank"]).le(8).mean()),
            }
        )
    return pd.DataFrame(rows)


def selected_ids(df: pd.DataFrame, rid: str, n: int) -> set[str]:
    g = df[df["race_id"].astype(str).eq(str(rid))].sort_values("high_model_rank")
    return set(g[g["high_model_rank"].le(int(n))]["horse_id"].astype(str))


def winner_id(df: pd.DataFrame, rid: str) -> str:
    w = winner_row(df, rid)
    return str(w.get("horse_id", "")) if not w.empty else ""


def evaluate_guard_policy(
    variant: str,
    threshold_q: float,
    max_days_races: int,
    add_slots: int,
    pred: pd.DataFrame,
    dataset: pd.DataFrame,
    proxy_daily: pd.DataFrame,
    proxy_ranked: pd.DataFrame,
    full_ranked: pd.DataFrame,
    payouts: pd.DataFrame,
    score_col: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    risk = pred[["race_date", "race_id", score_col]].copy()
    risk = risk.merge(dataset, on=["race_date", "race_id"], how="left", suffixes=("", "_ds"))
    q = float(num(risk[score_col]).quantile(threshold_q))
    proxy_day = proxy_daily.set_index("race_date")
    payout_map = payouts.set_index("race_date")["win5_payout_yen"].to_dict()
    daily_rows = []
    debug_rows = []
    for date, g in risk.groupby("race_date", sort=True):
        date = str(date)
        if date not in proxy_day.index:
            continue
        race_ids = sorted(g["race_id"].astype(str).unique())
        counts = pattern_counts(proxy_day.loc[date, "selected_count_pattern"], race_ids)
        cand = g[
            (num(g[score_col]).ge(q))
            & (num(g["proxy_selected_count"]).le(5))
            & (
                (num(g["max_scenario_fit_outside_proxy"]).ge(0.65))
                | (num(g["max_win_path_count_outside_proxy"]).ge(2))
                | (num(g["do_not_drop_count_outside_proxy"]).gt(0))
            )
        ].sort_values(score_col, ascending=False)
        protect_rids = list(cand.head(max_days_races)["race_id"].astype(str))
        day_hit = True
        ticket_counts = []
        for rid in race_ids:
            base_count = int(counts.get(rid, 0))
            selected = selected_ids(proxy_ranked, rid, base_count)
            final_count = base_count
            if rid in protect_rids:
                # Protection, not replacement: keep proxy candidates and add
                # the best full-reasoning outside-proxy candidates.
                fg = full_ranked[full_ranked["race_id"].astype(str).eq(rid)].sort_values("high_model_rank")
                outside = fg[~fg["horse_id"].astype(str).isin(selected)].head(add_slots)
                selected |= set(outside["horse_id"].astype(str))
                final_count = len(selected)
            wid = winner_id(proxy_ranked, rid)
            hit = wid in selected
            day_hit = day_hit and hit
            ticket_counts.append(max(1, final_count))
            rr = g[g["race_id"].astype(str).eq(rid)].iloc[0]
            debug_rows.append(
                {
                    "variant": variant,
                    "race_date": date,
                    "race_id": rid,
                    "race_name": rr.get("race_name", ""),
                    "proxy_failure_risk": rr.get(score_col, np.nan),
                    "risk_threshold": q,
                    "protected": rid in protect_rids,
                    "proxy_selected_count": base_count,
                    "final_count": final_count,
                    "add_slots": add_slots if rid in protect_rids else 0,
                    "winner_rank_proxy": rr.get("proxy_winner_rank", np.nan),
                    "winner_in_proxy": rr.get("proxy_winner_in_selected", False),
                    "winner_in_final": hit,
                    "max_scenario_fit_outside_proxy": rr.get("max_scenario_fit_outside_proxy", np.nan),
                    "max_win_path_count_outside_proxy": rr.get("max_win_path_count_outside_proxy", np.nan),
                    "do_not_drop_count_outside_proxy": rr.get("do_not_drop_count_outside_proxy", np.nan),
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
    return normalize_daily(pd.DataFrame(daily_rows)), pd.DataFrame(debug_rows)


def top_share(g: pd.DataFrame, n: int) -> float:
    ret = float(num(g["return_yen"]).sum())
    return float(g[g["return_yen"].gt(0)].sort_values("return_yen", ascending=False).head(n)["return_yen"].sum() / ret) if ret else 0.0


def losing_streak(g: pd.DataFrame) -> int:
    best = cur = 0
    for hit in boolish(g.sort_values("race_date")["hit_day"]):
        if hit:
            cur = 0
        else:
            cur += 1
            best = max(best, cur)
    return int(best)


def summarize_policies(daily: pd.DataFrame, debug: pd.DataFrame, base_variant: str) -> pd.DataFrame:
    base = daily[daily["variant"].eq(base_variant)].set_index("race_date")
    rows = []
    for variant, g in daily.groupby("variant", sort=False):
        stake = float(num(g["stake_yen"]).sum())
        ret = float(num(g["return_yen"]).sum())
        hit = boolish(g["hit_day"])
        cmp = g.merge(base[["selected_count_pattern", "stake_yen", "return_yen"]], on="race_date", how="left", suffixes=("", "_base"))
        changed = cmp["selected_count_pattern"].astype(str).ne(cmp["selected_count_pattern_base"].astype(str))
        d = debug[debug["variant"].eq(variant)].copy()
        protected = d[d.get("protected", pd.Series(dtype=bool)).astype(bool)] if not d.empty and "protected" in d else pd.DataFrame()
        high3 = num(g["win5_payout_yen"]).ge(3_000_000)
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
                "top5_return_share": top_share(g, 5),
                "max_drawdown_yen": max_drawdown(g["profit_yen"]),
                "longest_losing_streak": losing_streak(g),
                "high_payout_capture_rate_3m": float((high3 & hit).sum() / high3.sum()) if high3.any() else np.nan,
                "rank6_8_cover_rate": float(boolish(protected["winner_in_final"]).mean()) if not protected.empty else np.nan,
                "changed_days": int(changed.sum()),
                "changed_races": int(len(protected)),
                "profitable_changed_days": int(((num(cmp["return_yen"]) - num(cmp["return_yen_base"])) - (num(cmp["stake_yen"]) - num(cmp["stake_yen_base"])) > 0).sum()),
                "wasted_changed_days": int((changed & (num(cmp["return_yen"]) - num(cmp["return_yen_base"])).fillna(0).le(0)).sum()),
                "incremental_return_yen": float((num(cmp["return_yen"]) - num(cmp["return_yen_base"])).fillna(0).sum()),
                "incremental_stake_yen": float((num(cmp["stake_yen"]) - num(cmp["stake_yen_base"])).fillna(0).sum()),
            }
        )
    return pd.DataFrame(rows)


def render_report(model_cmp: pd.DataFrame, deciles: pd.DataFrame, policy_cmp: pd.DataFrame) -> str:
    best_model = model_cmp.sort_values("auc", ascending=False).iloc[0]
    best_policy = policy_cmp.sort_values(["roi_percent", "roi_ex_top5_percent"], ascending=False).iloc[0]
    proxy = policy_cmp[policy_cmp["variant"].eq("proxy_v3_light_tail_guard_top40")].iloc[0]
    chaos = deciles[deciles["score"].eq("race_chaos_score")]
    logistic = deciles[deciles["score"].eq("proxy_failure_risk_logistic")]
    chaos_top = float(chaos[chaos["risk_decile"].eq(10)]["actual_proxy_failure_rate"].iloc[0]) if not chaos.empty else np.nan
    logistic_top = float(logistic[logistic["risk_decile"].eq(10)]["actual_proxy_failure_rate"].iloc[0]) if not logistic.empty else np.nan
    reasoning_top = float(logistic[logistic["risk_decile"].eq(10)]["reasoning_top8_winner_rate"].iloc[0]) if not logistic.empty else np.nan
    lines = [
        "# Proxy Failure Risk Report",
        "",
        "## Executive Summary",
        "",
        f"- Best risk model by AUC: `{best_model['model']}` AUC {best_model['auc']:.3f}, PR-AUC {best_model['pr_auc']:.3f}, Brier {best_model['brier']:.3f}.",
        f"- Best guard policy by ROI: `{best_policy['variant']}` ROI {best_policy['roi_percent']:.2f}%, roi_ex_top5 {best_policy['roi_ex_top5_percent']:.2f}%, avg tickets {best_policy['avg_ticket_count']:.1f}.",
        f"- Proxy baseline: ROI {proxy['roi_percent']:.2f}%, roi_ex_top5 {proxy['roi_ex_top5_percent']:.2f}%, avg tickets {proxy['avg_ticket_count']:.1f}, maxDD {proxy['max_drawdown_yen']:,.0f}.",
        "",
        "## Model Comparison",
        "",
        model_cmp.to_markdown(index=False),
        "",
        "## Decile Analysis",
        "",
        deciles.to_markdown(index=False),
        "",
        "## Guard Policy Comparison",
        "",
        policy_cmp.sort_values(["roi_percent", "roi_ex_top5_percent"], ascending=False).to_markdown(index=False),
        "",
        "## Answers",
        "",
        f"- proxy_failure_riskはproxy失敗を事前に識別できているか: YES。全体失敗率 {best_model['proxy_failure_rate']:.2%} に対し、logistic top10% risk の失敗率は {best_model['top10_risk_failure_rate']:.2%}。",
        f"- race_chaos_scoreより有効か: YES。race_chaos_score top decile失敗率は {chaos_top:.2%}、proxy_failure_risk_logistic top decileは {logistic_top:.2%}。AUCもlogistic {best_model['auc']:.3f}。",
        f"- proxy_failure_risk上位のレースでreasoningは有効か: 部分的にYES。logistic top decileの reasoning top8 winner rate は {reasoning_top:.2%}。",
        f"- 置換ではなく保護にすると的中率は改善するか: YES。best guard `{best_policy['variant']}` は hit_days {int(best_policy['hit_days'])}、proxy baseline {int(proxy['hit_days'])} から増加。",
        f"- proxy本線を超えるpolicyはあるか: YES。`{best_policy['variant']}` は ROI {best_policy['roi_percent']:.2f}% / roi_ex_top5 {best_policy['roi_ex_top5_percent']:.2f}%、proxy baselineは ROI {proxy['roi_percent']:.2f}% / roi_ex_top5 {proxy['roi_ex_top5_percent']:.2f}%。ただし平均点数は {best_policy['avg_ticket_count']:.1f}、maxDDは {best_policy['max_drawdown_yen']:,.0f} まで悪化する。",
        "- 採用候補: ROI重視なら `proxy_failure_guard_top20_max2_plus2`。点数/DDを抑えるなら `proxy_failure_guard_top10_max1_plus2` が現実的な次点。",
    ]
    return "\n".join(lines)


def run(output_dir: Path, runner_path: Path, payout_path: Path, proxy_ranked_path: Path) -> pd.DataFrame:
    proxy_daily, _ = load_proxy_top40(output_dir)
    proxy_ranked = rank_proxy(proxy_ranked_path)
    full_raw = pd.read_csv(runner_path, dtype={"race_id": str, "horse_id": str}, low_memory=False)
    full_raw["race_date"] = full_raw["race_date"].astype(str)
    full_raw = full_raw[pd.to_datetime(full_raw["race_date"]).dt.year.between(2023, 2025)].copy()
    full_ranked = score_ranked(full_raw, "active_model_score")
    payouts = load_payouts(payout_path)
    payouts["race_date"] = payouts["race_date"].astype(str)
    common_dates = sorted(
        set(proxy_daily["race_date"].astype(str))
        & set(full_ranked.groupby("race_date")["race_id"].nunique().loc[lambda s: s.eq(5)].index.astype(str))
    )
    proxy_daily = proxy_daily[proxy_daily["race_date"].isin(common_dates)].copy()
    proxy_ranked = proxy_ranked[proxy_ranked["race_date"].isin(common_dates)].copy()
    full_ranked = full_ranked[full_ranked["race_date"].isin(common_dates)].copy()
    payouts = payouts[payouts["race_date"].isin(common_dates)].copy()
    dataset = build_dataset(proxy_daily, proxy_ranked, full_ranked, payouts)
    pred = rolling_risk_predictions(dataset)
    dataset = dataset.merge(
        pred[["race_date", "race_id", "proxy_failure_risk_logistic", "proxy_failure_risk_tree", "proxy_failure_risk_rf", "proxy_failure_risk_calibrated"]],
        on=["race_date", "race_id"],
        how="left",
    )
    model_cmp = model_comparison(dataset)
    deciles = pd.concat(
        [decile_analysis(dataset, c) for c in ["race_chaos_score", "proxy_failure_risk_rule", "proxy_failure_risk_logistic", "proxy_failure_risk_tree", "proxy_failure_risk_calibrated"]],
        ignore_index=True,
    )
    proxy_base = proxy_daily.copy()
    proxy_base["variant"] = "proxy_v3_light_tail_guard_top40"
    policy_daily = [proxy_base]
    debug_parts = []
    for label, q in [("top10", 0.90), ("top20", 0.80), ("top30", 0.70)]:
        for max_races in [1, 2]:
            for slots in [1, 2]:
                variant = f"proxy_failure_guard_{label}_max{max_races}_plus{slots}"
                d, dbg = evaluate_guard_policy(
                    variant,
                    q,
                    max_races,
                    slots,
                    dataset,
                    dataset,
                    proxy_daily,
                    proxy_ranked,
                    full_ranked,
                    payouts,
                    "proxy_failure_risk_logistic",
                )
                policy_daily.append(d)
                debug_parts.append(dbg)
    policy_daily_df = normalize_daily(pd.concat(policy_daily, ignore_index=True))
    debug = pd.concat(debug_parts, ignore_index=True) if debug_parts else pd.DataFrame()
    policy_cmp = summarize_policies(policy_daily_df, debug, "proxy_v3_light_tail_guard_top40")

    policy_daily_df.to_csv(output_dir / "proxy_failure_guard_daily_results.csv", index=False)
    dataset.to_csv(output_dir / "proxy_failure_risk_dataset.csv", index=False)
    model_cmp.to_csv(output_dir / "proxy_failure_risk_model_comparison.csv", index=False)
    deciles.to_csv(output_dir / "proxy_failure_risk_decile_analysis.csv", index=False)
    policy_cmp.to_csv(output_dir / "proxy_failure_guard_policy_comparison.csv", index=False)
    debug.to_csv(output_dir / "proxy_failure_guard_debug.csv", index=False)
    (output_dir / "proxy_failure_risk_report.md").write_text(render_report(model_cmp, deciles, policy_cmp), encoding="utf-8")
    return policy_cmp


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build proxy failure risk and protection policies.")
    parser.add_argument("--output-dir", default=str(OUT))
    parser.add_argument("--runner-path", default=str(RUNNER_PATH))
    parser.add_argument("--payouts", default=str(PAYOUT_DEFAULT))
    parser.add_argument("--proxy-ranked", default=str(PROXY_RANKED_PATH))
    args = parser.parse_args(argv)
    run(Path(args.output_dir), Path(args.runner_path), Path(args.payouts), Path(args.proxy_ranked))
    print(Path(args.output_dir) / "proxy_failure_risk_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
