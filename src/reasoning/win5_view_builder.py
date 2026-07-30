from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .full_reasoning_calibrated_policy_eval import OUT, RUNNER_PATH
from .full_reasoning_policy_eval import score_ranked
from .high_model_10y_budget_backtest import boolish
from .proxy_failure_guard_source_comparison import add_market_rank
from .proxy_failure_hybrid_final_validation import add_reason_label
from .proxy_failure_risk import PROXY_RANKED_PATH, rank_proxy
from .v3_light_tail_guard_decomposition import product


POLICY_DEFAULT = "proxy_failure_proxy_reasoning_hybrid_top10"


def num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def clean_date(value: str) -> str:
    v = str(value).strip()
    if len(v) == 8 and v.isdigit():
        return f"{v[:4]}-{v[4:6]}-{v[6:8]}"
    return v


def file_date(value: str) -> str:
    return clean_date(value).replace("-", "")


def safe_float(value: Any) -> float | None:
    try:
        if pd.isna(value):
            return None
        return float(value)
    except Exception:
        return None


def safe_int(value: Any) -> int | None:
    try:
        if pd.isna(value):
            return None
        return int(float(value))
    except Exception:
        return None


def load_proxy_daily(output_dir: Path) -> pd.DataFrame:
    path = output_dir / "proxy_failure_guard_daily_results.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing proxy daily results: {path}")
    d = pd.read_csv(path, low_memory=False)
    d["race_date"] = d["race_date"].astype(str)
    d = d[d["variant"].astype(str).eq("proxy_v3_light_tail_guard_top40")].copy()
    if d.empty:
        raise ValueError("proxy_v3_light_tail_guard_top40 rows are missing in proxy_failure_guard_daily_results.csv")
    return d


def latest_date(output_dir: Path) -> str:
    risk = pd.read_csv(output_dir / "proxy_failure_risk_dataset.csv", usecols=["race_date"])
    return str(sorted(risk["race_date"].astype(str).unique())[-1])


def market_ranked_proxy(path: Path, target_date: str) -> pd.DataFrame:
    p = rank_proxy(path)
    p = p[p["race_date"].astype(str).eq(target_date)].copy()
    if p.empty:
        raise ValueError(f"No proxy ranked runners for {target_date}")
    p = add_market_rank(p)
    p["race_id"] = p["race_id"].astype(str)
    p["horse_id"] = p["horse_id"].astype(str)
    return p


def full_ranked(path: Path, target_date: str) -> pd.DataFrame:
    f = pd.read_csv(path, dtype={"race_id": str, "horse_id": str}, low_memory=False)
    f["race_date"] = f["race_date"].astype(str)
    f = f[f["race_date"].eq(target_date)].copy()
    if f.empty:
        raise ValueError(f"No full reasoning runners for {target_date}")
    f = score_ranked(f, "active_model_score")
    f["race_id"] = f["race_id"].astype(str)
    f["horse_id"] = f["horse_id"].astype(str)
    return f


def parse_pattern(pattern: Any, race_ids: list[str]) -> dict[str, int]:
    parts = [int(float(x)) for x in str(pattern).split("|") if str(x).strip()]
    return {rid: int(parts[i]) if i < len(parts) else 0 for i, rid in enumerate(race_ids)}


def selected_proxy_ids(proxy: pd.DataFrame, race_id: str, count: int) -> set[str]:
    g = proxy[proxy["race_id"].eq(str(race_id))].sort_values("high_model_rank")
    return set(g[g["high_model_rank"].le(int(count))]["horse_id"].astype(str))


def build_candidate_table(proxy: pd.DataFrame, full: pd.DataFrame, race_id: str) -> pd.DataFrame:
    pcols = [
        "race_id",
        "horse_id",
        "horse_name",
        "horse_no",
        "frame_no",
        "high_model_rank",
        "high_model_score",
        "market_rank",
        "_market_pop",
        "_market_odds",
    ]
    fcols = [
        "race_id",
        "horse_id",
        "high_model_rank",
        "high_model_score",
        "reasoning_score",
        "scenario_fit_score",
        "win_path_count",
        "fragility_score",
        "do_not_drop",
        "decision_type",
        "final_decision",
    ]
    p = proxy[proxy["race_id"].eq(str(race_id))][[c for c in pcols if c in proxy.columns]].copy()
    p = p.rename(columns={"high_model_rank": "proxy_rank", "high_model_score": "proxy_score"})
    f = full[full["race_id"].eq(str(race_id))][[c for c in fcols if c in full.columns]].copy()
    f = f.rename(columns={"high_model_rank": "reasoning_rank", "high_model_score": "full_score"})
    c = p.merge(f, on=["race_id", "horse_id"], how="outer")
    c["horse_id"] = c["horse_id"].astype(str)
    for col in ["horse_no", "frame_no"]:
        c[col] = num(c.get(col, pd.Series(index=c.index)))
    for col in ["proxy_rank", "reasoning_rank", "market_rank"]:
        c[col] = num(c.get(col, pd.Series(index=c.index))).fillna(999)
    for col in ["proxy_score", "full_score", "reasoning_score", "scenario_fit_score", "win_path_count", "fragility_score"]:
        c[col] = num(c.get(col, pd.Series(index=c.index))).fillna(0.0)
    c["do_not_drop"] = boolish(c.get("do_not_drop", pd.Series(False, index=c.index))).astype(bool)
    c["proxy_rank_score"] = (9 - c["proxy_rank"].clip(1, 9)) / 8
    c["reasoning_rank_score"] = (9 - c["reasoning_rank"].clip(1, 9)) / 8
    # View builder uses direct candidate-level score. This is not a horse ranking replacement.
    fit_norm = c["scenario_fit_score"].clip(0, 1)
    paths_norm = (c["win_path_count"] / max(1.0, float(c["win_path_count"].max()))).clip(0, 1)
    reasoning_norm = c["reasoning_score"].rank(pct=True).fillna(0)
    frag_safe = (1 - c["fragility_score"].clip(0, 1)).fillna(0)
    c["add_score"] = (
        0.45 * c["proxy_rank_score"]
        + 0.25 * reasoning_norm
        + 0.15 * fit_norm
        + 0.10 * paths_norm
        + 0.05 * c["do_not_drop"].astype(float)
        + 0.03 * frag_safe
    )
    return c.sort_values(["proxy_rank", "reasoning_rank", "market_rank"])


def choose_guard_additions(candidates: pd.DataFrame, selected: set[str], add_slots: int = 2) -> pd.DataFrame:
    c = candidates[~c["horse_id"].isin(selected)].copy()
    c = c[(c["proxy_rank"].le(8)) | (c["reasoning_rank"].le(8)) | (c["market_rank"].le(8))]
    return c.sort_values(["add_score", "proxy_rank"], ascending=[False, True]).head(add_slots)


def risk_status(proxy_count: int, final_count: int, guard: bool, risk_decile: int) -> str:
    if guard:
        return "guard protected"
    if proxy_count >= 7:
        return "already wide"
    if risk_decile >= 8:
        return "watch"
    return "proxy stable"


def build_payload(
    target_date: str,
    policy: str,
    output_dir: Path,
    proxy_ranked_path: Path,
    full_runner_path: Path,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    target_date = clean_date(target_date)
    proxy_daily = load_proxy_daily(output_dir)
    day_row = proxy_daily[proxy_daily["race_date"].eq(target_date)]
    if day_row.empty:
        available = sorted(proxy_daily["race_date"].astype(str).unique())
        raise ValueError(f"No WIN5 proxy baseline day for {target_date}. Latest available: {available[-1] if available else 'NONE'}")
    day_row = day_row.iloc[0]
    risk = pd.read_csv(output_dir / "proxy_failure_risk_dataset.csv", dtype={"race_id": str}, low_memory=False)
    risk["race_date"] = risk["race_date"].astype(str)
    risk_day = risk[risk["race_date"].eq(target_date)].copy()
    if risk_day.empty:
        raise ValueError(f"No proxy failure risk rows for {target_date}")
    risk_day["risk_decile"] = pd.qcut(num(risk["proxy_failure_risk_logistic"]).rank(method="first"), 10, labels=False) + 1
    # Recompute date slice deciles from global mapping via merge-safe rank.
    global_dec = risk[["race_date", "race_id", "proxy_failure_risk_logistic"]].copy()
    global_dec["risk_decile"] = pd.qcut(num(global_dec["proxy_failure_risk_logistic"]).rank(method="first"), 10, labels=False) + 1
    risk_day = risk_day.drop(columns=["risk_decile"], errors="ignore").merge(global_dec[["race_date", "race_id", "risk_decile"]], on=["race_date", "race_id"], how="left")
    proxy = market_ranked_proxy(proxy_ranked_path, target_date)
    full = full_ranked(full_runner_path, target_date)
    race_ids = sorted(risk_day["race_id"].astype(str).unique())
    base_counts = parse_pattern(day_row["selected_count_pattern"], race_ids)
    risk_threshold = float(num(risk["proxy_failure_risk_logistic"]).quantile(0.90))
    protect_candidates = risk_day[
        (num(risk_day["proxy_failure_risk_logistic"]).ge(risk_threshold))
        & (num(risk_day["proxy_selected_count"]).le(5))
    ].sort_values("proxy_failure_risk_logistic", ascending=False)
    protect_rid = str(protect_candidates.iloc[0]["race_id"]) if not protect_candidates.empty else None

    races: list[dict[str, Any]] = []
    race_summary_rows: list[dict[str, Any]] = []
    horse_rows: list[dict[str, Any]] = []
    base_pattern: list[int] = []
    final_pattern: list[int] = []
    for idx, rid in enumerate(race_ids, start=1):
        rr = risk_day[risk_day["race_id"].eq(rid)].iloc[0]
        ctab = build_candidate_table(proxy, full, rid)
        base_count = int(base_counts.get(rid, int(rr.get("proxy_selected_count", 0))))
        selected_proxy = selected_proxy_ids(proxy, rid, base_count)
        guard_triggered = protect_rid == rid
        additions = choose_guard_additions(ctab, selected_proxy, 2) if guard_triggered else ctab.head(0)
        guard_ids = set(additions["horse_id"].astype(str))
        final_ids = selected_proxy | guard_ids
        final_count = len(final_ids)
        base_pattern.append(base_count)
        final_pattern.append(final_count)
        risk_decile = int(rr.get("risk_decile", 0) or 0)
        added_count = len(guard_ids)
        if guard_triggered:
            guard_reason = f"proxy_failure_risk={float(rr['proxy_failure_risk_logistic']):.3f} >= top10_threshold={risk_threshold:.3f}; add top {added_count} proxy+reasoning hybrid candidates"
        elif base_count >= 7:
            guard_reason = "already_wide"
        elif risk_decile >= 8:
            guard_reason = "risk_watch_but_not_top1_guard_race"
        else:
            guard_reason = "proxy_stable"
        horses = []
        sort_cols = ["horse_no", "frame_no", "proxy_rank", "reasoning_rank"]
        for h in ctab.sort_values([c for c in sort_cols if c in ctab.columns]).itertuples(index=False):
            hid = str(getattr(h, "horse_id", ""))
            selected_by_proxy = hid in selected_proxy
            selected_by_guard = hid in guard_ids
            final_selected = hid in final_ids
            if selected_by_proxy:
                label = "proxy_main"
            elif selected_by_guard:
                label = "guard_added"
            elif guard_triggered and len(additions) == 0:
                label = "risk_but_no_candidate"
            elif base_count >= 7 and int(getattr(h, "proxy_rank", 999)) <= base_count:
                label = "already_wide"
            else:
                label = "not_selected"
            row = {
                "horse_id": hid,
                "horse_name": str(getattr(h, "horse_name", "")),
                "frame_no": safe_int(getattr(h, "frame_no", None)),
                "horse_no": safe_int(getattr(h, "horse_no", None)),
                "proxy_rank": safe_int(getattr(h, "proxy_rank", None)),
                "reasoning_rank": safe_int(getattr(h, "reasoning_rank", None)),
                "market_rank": safe_int(getattr(h, "market_rank", None)),
                "proxy_score": safe_float(getattr(h, "proxy_score", None)),
                "reasoning_score": safe_float(getattr(h, "reasoning_score", None)),
                "scenario_fit_score": safe_float(getattr(h, "scenario_fit_score", None)),
                "win_path_count": safe_int(getattr(h, "win_path_count", None)),
                "do_not_drop": bool(getattr(h, "do_not_drop", False)),
                "decision_type": str(getattr(h, "decision_type", "")),
                "add_score": safe_float(getattr(h, "add_score", None)) if selected_by_guard or (not selected_by_proxy and int(getattr(h, "proxy_rank", 999)) <= 8) else None,
                "selected_by_proxy": selected_by_proxy,
                "selected_by_guard": selected_by_guard,
                "final_selected": final_selected,
                "selection_label": label,
            }
            horses.append(row)
            horse_rows.append({"race_date": target_date, "race_no": idx, "race_id": rid, "race_name": rr.get("race_name", ""), **row})
        race_obj = {
            "race_no": idx,
            "race_id": rid,
            "race_name": str(rr.get("race_name", "")),
            "venue": "",
            "start_time": "",
            "proxy_failure_risk": safe_float(rr.get("proxy_failure_risk_logistic")),
            "risk_decile": risk_decile,
            "proxy_count": base_count,
            "final_count": final_count,
            "guard_triggered": guard_triggered,
            "guard_reason": guard_reason,
            "ticket_multiplier": final_count,
            "added_count": added_count,
            "race_status": risk_status(base_count, final_count, guard_triggered, risk_decile),
            "horses": horses,
        }
        races.append(race_obj)
        race_summary_rows.append(
            {
                "race_date": target_date,
                "race_no": idx,
                "race_id": rid,
                "race_name": rr.get("race_name", ""),
                "proxy_failure_risk": rr.get("proxy_failure_risk_logistic"),
                "risk_decile": risk_decile,
                "proxy_count": base_count,
                "final_count": final_count,
                "guard_triggered": guard_triggered,
                "guard_reason": guard_reason,
                "added_count": added_count,
                "race_status": risk_status(base_count, final_count, guard_triggered, risk_decile),
            }
        )
    base_ticket_count = int(product(base_pattern))
    final_ticket_count = int(product(final_pattern))
    payload = {
        "date": target_date,
        "policy": policy,
        "summary": {
            "base_ticket_count": base_ticket_count,
            "final_ticket_count": final_ticket_count,
            "added_ticket_count": final_ticket_count - base_ticket_count,
            "guard_triggered_races": int(sum(1 for r in races if r["guard_triggered"])),
            "risk_mode": "proxy_failure_guard",
            "buy_recommendation": "buy",
            "max_proxy_failure_risk": max((r["proxy_failure_risk"] or 0 for r in races), default=0),
            "mean_proxy_failure_risk": float(np.mean([r["proxy_failure_risk"] or 0 for r in races])) if races else 0,
        },
        "races": races,
        "base_pattern": "|".join(str(x) for x in base_pattern),
        "final_pattern": "|".join(str(x) for x in final_pattern),
        "bet_count_breakdown": {
            "race_counts": final_pattern,
            "product": final_ticket_count,
        },
    }
    if final_ticket_count != int(product(final_pattern)):
        raise AssertionError("final ticket count mismatch")
    if payload["summary"]["guard_triggered_races"] > 1:
        raise AssertionError("guard triggered more than one race")
    return payload, pd.DataFrame(race_summary_rows), pd.DataFrame(horse_rows)


def render_html(payload: dict[str, Any]) -> str:
    def fmt(value: Any, digits: int = 3) -> str:
        if value is None:
            return ""
        try:
            return f"{float(value):.{digits}f}"
        except Exception:
            return ""

    def risk_class(dec: int) -> str:
        if dec >= 10:
            return "risk10"
        if dec >= 8:
            return "risk8"
        if dec >= 5:
            return "risk5"
        return "risklow"

    cards = []
    for race in payload["races"]:
        rows = []
        for h in race["horses"]:
            cls = "selected" if h["final_selected"] else ""
            if h["selected_by_guard"]:
                cls += " guard"
            rows.append(
                f"<tr class='{cls.strip()}'>"
                f"<td>{h['frame_no'] or ''}</td><td>{h['horse_no'] or ''}</td>"
                f"<td>{html.escape(str(h['horse_name']))}</td>"
                f"<td>{h['proxy_rank'] or ''}</td><td>{h['reasoning_rank'] or ''}</td><td>{h['market_rank'] or ''}</td>"
                f"<td>{fmt(h['proxy_score'])}</td>"
                f"<td>{fmt(h['reasoning_score'])}</td>"
                f"<td>{fmt(h['scenario_fit_score'], 2)}</td>"
                f"<td>{h['win_path_count'] or ''}</td><td>{'Y' if h['do_not_drop'] else ''}</td>"
                f"<td>{fmt(h['add_score'])}</td>"
                f"<td>{html.escape(h['selection_label'])}</td></tr>"
            )
        table = "\n".join(rows)
        cards.append(
            f"""
            <section class="race-card {risk_class(int(race['risk_decile']))}">
              <header>
                <div class="race-no">Race {race['race_no']}</div>
                <h2>{html.escape(race['race_name'])}</h2>
                <div class="meta">risk {race['proxy_failure_risk']:.3f} / decile {race['risk_decile']} / {html.escape(race['race_status'])}</div>
                <div class="counts">proxy {race['proxy_count']} -> final {race['final_count']} / added {race['added_count']}</div>
                <div class="reason">{html.escape(race['guard_reason'])}</div>
              </header>
              <table>
                <thead><tr><th>枠</th><th>馬番</th><th>Horse</th><th>P</th><th>R</th><th>M</th><th>Proxy</th><th>Reason</th><th>Fit</th><th>Paths</th><th>DND</th><th>Add</th><th>Label</th></tr></thead>
                <tbody>{table}</tbody>
              </table>
            </section>
            """
        )
    summary = payload["summary"]
    return f"""<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<title>WIN5 View {html.escape(payload['date'])}</title>
<style>
body {{ font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 24px; background: #f7f8fa; color: #17202a; }}
.summary {{ display: grid; grid-template-columns: repeat(6, minmax(120px, 1fr)); gap: 12px; margin-bottom: 20px; }}
.summary div {{ background: white; border: 1px solid #d8dee8; border-radius: 6px; padding: 10px; }}
.summary b {{ display:block; font-size: 12px; color:#5d6d7e; }}
.race-grid {{ display: grid; grid-template-columns: repeat(5, minmax(260px, 1fr)); gap: 12px; align-items: start; }}
.race-card {{ background: white; border: 2px solid #d8dee8; border-radius: 8px; overflow: hidden; }}
.race-card header {{ padding: 10px; border-bottom: 1px solid #e5e9f0; }}
.race-card h2 {{ font-size: 16px; margin: 4px 0; }}
.meta,.counts,.reason,.race-no {{ font-size: 12px; color:#566573; }}
.risk10 {{ border-color:#d64045; }}
.risk8 {{ border-color:#f39c12; }}
.risk5 {{ border-color:#d4ac0d; }}
.risklow {{ border-color:#8aa4c8; }}
table {{ width:100%; border-collapse: collapse; font-size: 12px; }}
th,td {{ border-bottom: 1px solid #edf0f5; padding: 5px 6px; text-align: right; white-space: nowrap; }}
th:first-child,td:first-child {{ text-align:left; }}
tr.selected {{ font-weight: 700; background:#f4f8ff; }}
tr.guard {{ background:#e8f8ef; }}
</style>
</head>
<body>
<h1>WIN5 {html.escape(payload['date'])}</h1>
<p>{html.escape(payload['policy'])}</p>
<div class="summary">
  <div><b>Final Pattern</b>{html.escape(payload['final_pattern'])}</div>
  <div><b>Final Tickets</b>{summary['final_ticket_count']}</div>
  <div><b>Base Tickets</b>{summary['base_ticket_count']}</div>
  <div><b>Added Tickets</b>{summary['added_ticket_count']}</div>
  <div><b>Guard Races</b>{summary['guard_triggered_races']}</div>
  <div><b>Max Risk</b>{summary['max_proxy_failure_risk']:.3f}</div>
</div>
<main class="race-grid">
{''.join(cards)}
</main>
</body>
</html>"""


def write_outputs(payload: dict[str, Any], race_summary: pd.DataFrame, horse_selection: pd.DataFrame, output_dir: Path) -> None:
    d = file_date(payload["date"])
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"win5_view_payload_{d}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / f"win5_view_{d}.html").write_text(render_html(payload), encoding="utf-8")
    race_summary.to_csv(output_dir / "win5_view_race_summary.csv", index=False)
    horse_selection.to_csv(output_dir / "win5_view_horse_selection.csv", index=False)
    # Flat debug combines race and horse rows for quick inspection.
    horse_selection.to_csv(output_dir / "win5_view_payload_debug.csv", index=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build WIN5 guard view JSON/HTML.")
    parser.add_argument("--date", default=None, help="Target date, YYYY-MM-DD or YYYYMMDD.")
    parser.add_argument("--latest", action="store_true", help="Use latest available date.")
    parser.add_argument("--policy", default=POLICY_DEFAULT)
    parser.add_argument("--output-dir", default=str(OUT))
    parser.add_argument("--proxy-ranked", default=str(PROXY_RANKED_PATH))
    parser.add_argument("--full-runners", default=str(RUNNER_PATH))
    args = parser.parse_args(argv)
    out = Path(args.output_dir)
    if args.latest:
        target = latest_date(out)
    elif args.date:
        target = clean_date(args.date)
    else:
        raise SystemExit("--date YYYY-MM-DD or --latest is required")
    payload, race_summary, horse_selection = build_payload(target, args.policy, out, Path(args.proxy_ranked), Path(args.full_runners))
    write_outputs(payload, race_summary, horse_selection, out)
    print(out / f"win5_view_payload_{file_date(target)}.json")
    print(out / f"win5_view_{file_date(target)}.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
