from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd


WIN5_IDS_20260614 = [
    "202605030410",  # Tokyo 10R
    "202609030410",  # Hanshin 10R
    "202602010211",  # Hakodate 11R
    "202605030411",  # Tokyo 11R
    "202609030411",  # Hanshin 11R
]

JRA_VENUE_BY_CODE = {
    "01": "札幌",
    "02": "函館",
    "03": "福島",
    "04": "新潟",
    "05": "東京",
    "06": "中山",
    "07": "中京",
    "08": "京都",
    "09": "阪神",
    "10": "小倉",
}

POLICIES = {
    "tight_top3": {
        "label": "絞り 3頭固定",
        "description": "各レース multidim rank 上位3頭。点数最小の確認用。",
        "counts": [3, 3, 3, 3, 3],
    },
    "practical_mixed": {
        "label": "実用ミックス",
        "description": "準メインを4頭、11Rを厚め。まず見る本線候補。",
        "counts": [4, 4, 5, 5, 6],
    },
    "standard_top5": {
        "label": "標準 5頭固定",
        "description": "全レース5頭。既存top5の比較基準。",
        "counts": [5, 5, 5, 5, 5],
    },
    "wide_tail": {
        "label": "広め tail確認",
        "description": "11R側と宝塚記念を広げる高点数確認用。",
        "counts": [5, 5, 6, 6, 7],
    },
}


def num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def clean(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def product(values: list[int]) -> int:
    return int(math.prod(values)) if values else 0


def display_date_from_key(date_key: str) -> str:
    value = clean(date_key).replace("-", "")
    if len(value) == 8 and value.isdigit():
        return f"{value[:4]}-{value[4:6]}-{value[6:8]}"
    return clean(date_key)


def infer_venue_from_race_id(race_id: Any) -> str:
    rid = clean(race_id)
    if len(rid) >= 10:
        return JRA_VENUE_BY_CODE.get(rid[4:6], "")
    return ""


def infer_race_no_from_race_id(race_id: Any) -> str:
    rid = clean(race_id)
    if len(rid) >= 2 and rid[-2:].isdigit():
        return str(int(rid[-2:]))
    return ""


def fmt_score(value: Any) -> str:
    try:
        if pd.isna(value):
            return ""
        return f"{float(value):.3f}"
    except Exception:
        return ""


def load_view_frame(rank_csv: Path, shutuba_csv: Path, race_ids: list[str], reasoning_csv: Path | None = None) -> pd.DataFrame:
    rank = pd.read_csv(rank_csv, dtype=str, encoding="utf-8-sig").fillna("")
    shut = pd.read_csv(shutuba_csv, dtype=str, encoding="utf-8-sig").fillna("")
    rank["target_race_id"] = rank["target_race_id"].astype(str)
    shut["target_race_id"] = shut["target_race_id"].astype(str)
    rank = rank[rank["target_race_id"].isin(race_ids)].copy()
    shut = shut[shut["target_race_id"].isin(race_ids)].copy()
    keep = [
        "target_race_id",
        "horse_id",
        "race_date",
        "race_name",
        "course",
        "race_no",
        "entry_order",
        "horse_no",
        "frame_no",
        "sex_age",
        "jockey",
        "surface",
        "distance",
        "class_name",
        "start_time",
        "track_layout",
        "race_data_01",
        "race_data_02",
        "field_size",
        "odds",
        "popularity",
        "predicted_win_odds",
        "predicted_popularity",
        "predicted_odds_status",
        "predicted_odds_official_datetime",
        "source_url",
    ]
    view = rank.merge(shut[[c for c in keep if c in shut.columns]], on=["target_race_id", "horse_id"], how="left", suffixes=("", "_shutuba"))
    for col in ["race_date", "race_name", "course", "race_no", "surface", "distance", "class_name", "field_size"]:
        alt = f"{col}_shutuba"
        if alt in view.columns:
            raw_left = view[col] if col in view.columns else pd.Series("", index=view.index)
            left = raw_left.astype(str).str.strip()
            view[col] = view[col].where(~(raw_left.isna() | left.isin(["", "nan", "None", "<NA>"])), view[alt])
    for col in ["entry_order", "horse_no", "frame_no", "sex_age", "jockey", "odds", "popularity", "predicted_win_odds", "predicted_popularity"]:
        alt = f"{col}_shutuba"
        if alt in view.columns:
            raw_left = view[col] if col in view.columns else pd.Series("", index=view.index)
            left = raw_left.astype(str).str.strip()
            view[col] = view[col].where(~(raw_left.isna() | left.isin(["", "nan", "None", "<NA>"])), view[alt])
    view["_rank"] = num(view["multidim_rank"])
    view["_entry_order"] = num(view.get("entry_order", pd.Series(index=view.index)))
    view["_score"] = num(view.get("multidim_score", pd.Series(index=view.index))).fillna(0)
    if reasoning_csv is not None and reasoning_csv.exists():
        reasoning = pd.read_csv(reasoning_csv, dtype=str, encoding="utf-8-sig").fillna("")
        reasoning["target_race_id"] = reasoning.get("race_id", "").astype(str)
        reasoning["horse_id"] = reasoning["horse_id"].astype(str)
        reasoning_cols = [
            "target_race_id",
            "horse_id",
            "reasoning_score",
            "scenario_fit_score",
            "fragility_score",
            "win_path_count",
            "final_decision",
            "decision_type",
            "do_not_drop",
            "proxy_failure_risk_rule_current",
            "race_risk_score",
            "rank6_8_rescue_prob",
            "rank8_needed_prob",
            "tail_race_score",
            "win_paths",
            "lose_paths",
            "decision_reason",
        ]
        reasoning_cols = [c for c in reasoning_cols if c in reasoning.columns]
        view = view.merge(
            reasoning[reasoning_cols].drop_duplicates(["target_race_id", "horse_id"]),
            on=["target_race_id", "horse_id"],
            how="left",
        )
    return view.sort_values(["target_race_id", "_rank", "_entry_order", "horse_id"])


def build_payload(df: pd.DataFrame, race_ids: list[str], default_policy: str, date_key: str) -> dict[str, Any]:
    race_summaries: list[dict[str, Any]] = []
    races: list[dict[str, Any]] = []
    missing = {
        "frame_no_missing": int(df.get("frame_no", pd.Series("", index=df.index)).astype(str).str.strip().eq("").sum()),
        "horse_no_missing": int(df.get("horse_no", pd.Series("", index=df.index)).astype(str).str.strip().eq("").sum()),
        "odds_missing": int(df.get("odds", pd.Series("", index=df.index)).astype(str).str.strip().eq("").sum()),
        "popularity_missing": int(df.get("popularity", pd.Series("", index=df.index)).astype(str).str.strip().eq("").sum()),
        "predicted_odds_missing": int(df.get("predicted_win_odds", pd.Series("", index=df.index)).astype(str).str.strip().eq("").sum()),
        "predicted_popularity_missing": int(df.get("predicted_popularity", pd.Series("", index=df.index)).astype(str).str.strip().eq("").sum()),
        "rows": int(len(df)),
    }
    policy_summary = []
    default_counts = [int(x) for x in POLICIES[default_policy]["counts"]]
    default_ticket_count = product(default_counts)
    for key, spec in POLICIES.items():
        counts = [int(x) for x in spec["counts"]]
        policy_summary.append(
            {
                "policy": key,
                "label": spec["label"],
                "description": spec["description"],
                "pattern": "|".join(str(x) for x in counts),
                "ticket_count": product(counts),
                "default": key == default_policy,
            }
        )

    for leg_no, rid in enumerate(race_ids, start=1):
        g = df[df["target_race_id"].eq(rid)].copy()
        if g.empty:
            continue
        first = g.iloc[0]
        venue = clean(first.get("course")) or infer_venue_from_race_id(rid)
        jra_race_no = clean(first.get("race_no")) or infer_race_no_from_race_id(rid)
        race_counts = {k: int(v["counts"][leg_no - 1]) for k, v in POLICIES.items()}
        race_summaries.append(
            {
                "leg_no": leg_no,
                "race_id": rid,
                "race_date": clean(first.get("race_date")),
                "venue": venue,
                "jra_race_no": jra_race_no,
                "race_name": clean(first.get("race_name")),
                "start_time": clean(first.get("start_time")),
                "surface": clean(first.get("surface")),
                "distance": clean(first.get("distance")),
                "class_name": clean(first.get("class_name")),
                "field_size": int(float(first.get("field_size") or len(g))),
                "decision_type": clean(first.get("decision_type")),
                "proxy_failure_risk": clean(first.get("proxy_failure_risk_rule_current")),
                "race_risk_score": clean(first.get("race_risk_score")),
                "rank6_8_rescue_prob": clean(first.get("rank6_8_rescue_prob")),
                "rank8_needed_prob": clean(first.get("rank8_needed_prob")),
                "counts_by_policy": race_counts,
                "frame_no_available": int(g.get("frame_no", pd.Series("", index=g.index)).astype(str).str.strip().ne("").sum()),
                "horse_no_available": int(g.get("horse_no", pd.Series("", index=g.index)).astype(str).str.strip().ne("").sum()),
            }
        )
        horses = []
        for _, row in g.sort_values(["_rank", "_entry_order"]).iterrows():
            rank = int(float(row["_rank"])) if pd.notna(row["_rank"]) else None
            selected = {k: bool(rank is not None and rank <= count) for k, count in race_counts.items()}
            horses.append(
                {
                    "horse_id": clean(row.get("horse_id")),
                    "horse_name": clean(row.get("horse_name")),
                    "entry_order": clean(row.get("entry_order")),
                    "frame_no": clean(row.get("frame_no")),
                    "horse_no": clean(row.get("horse_no")),
                    "sex_age": clean(row.get("sex_age")),
                    "jockey": clean(row.get("jockey")),
                    "odds": clean(row.get("odds")),
                    "popularity": clean(row.get("popularity")),
                    "predicted_win_odds": clean(row.get("predicted_win_odds")),
                    "predicted_popularity": clean(row.get("predicted_popularity")),
                    "predicted_odds_status": clean(row.get("predicted_odds_status")),
                    "predicted_odds_official_datetime": clean(row.get("predicted_odds_official_datetime")),
                    "multidim_rank": rank,
                    "multidim_score": float(row["_score"]),
                    "reasoning_score": clean(row.get("reasoning_score")),
                    "scenario_fit_score": clean(row.get("scenario_fit_score")),
                    "fragility_score": clean(row.get("fragility_score")),
                    "win_path_count": clean(row.get("win_path_count")),
                    "final_decision": clean(row.get("final_decision")),
                    "decision_type": clean(row.get("decision_type")),
                    "do_not_drop": clean(row.get("do_not_drop")),
                    "proxy_failure_risk": clean(row.get("proxy_failure_risk_rule_current")),
                    "rank6_8_rescue_prob": clean(row.get("rank6_8_rescue_prob")),
                    "rank8_needed_prob": clean(row.get("rank8_needed_prob")),
                    "win_paths": clean(row.get("win_paths")),
                    "lose_paths": clean(row.get("lose_paths")),
                    "decision_reason": clean(row.get("decision_reason")),
                    "recommendation_type": clean(row.get("recommendation_type")),
                    "multidim_reason": clean(row.get("multidim_reason")),
                    "selected_by_policy": selected,
                    "default_selected": selected.get(default_policy, False),
                }
            )
        races.append(
            {
                "leg_no": leg_no,
                "race_id": rid,
                "race_date": clean(first.get("race_date")),
                "race_name": clean(first.get("race_name")),
                "venue": venue,
                "jra_race_no": jra_race_no,
                "start_time": clean(first.get("start_time")),
                "surface": clean(first.get("surface")),
                "distance": clean(first.get("distance")),
                "class_name": clean(first.get("class_name")),
                "decision_type": clean(first.get("decision_type")),
                "proxy_failure_risk": clean(first.get("proxy_failure_risk_rule_current")),
                "race_risk_score": clean(first.get("race_risk_score")),
                "rank6_8_rescue_prob": clean(first.get("rank6_8_rescue_prob")),
                "rank8_needed_prob": clean(first.get("rank8_needed_prob")),
                "counts_by_policy": race_counts,
                "horses": horses,
            }
        )

    return {
        "date": display_date_from_key(date_key),
        "policy": default_policy,
        "summary": {
            "default_policy": default_policy,
            "default_pattern": "|".join(str(x) for x in default_counts),
            "default_ticket_count": default_ticket_count,
            "race_count": len(races),
            "runner_count": int(len(df)),
            "frame_no_missing": missing["frame_no_missing"],
            "horse_no_missing": missing["horse_no_missing"],
        },
        "policy_summary": policy_summary,
        "data_diagnostics": missing,
        "races": races,
        "race_summary": race_summaries,
    }


def render_html(payload: dict[str, Any]) -> str:
    policy_buttons = []
    for p in payload["policy_summary"]:
        active = " active" if p["default"] else ""
        policy_buttons.append(
            f"<button class='policy-btn{active}' data-policy='{html.escape(p['policy'])}'>"
            f"<b>{html.escape(p['label'])}</b><span>{html.escape(p['pattern'])} / {p['ticket_count']:,}点</span></button>"
        )

    cards = []
    for race in payload["races"]:
        rows = []
        for h in race["horses"]:
            selected_classes = " ".join(f"sel-{k}" for k, v in h["selected_by_policy"].items() if v)
            dnd = str(h.get("do_not_drop", "")).lower() in {"true", "1", "yes"}
            protect = "<b class='protect'>KEEP</b>" if dnd else ""
            rows.append(
                f"<tr class='horse-row {selected_classes}'>"
                f"<td class='num'>{html.escape(str(h['entry_order']))}</td>"
                f"<td class='num muted'>{html.escape(str(h['frame_no'] or '未'))}</td>"
                f"<td class='num muted'>{html.escape(str(h['horse_no'] or '未'))}</td>"
                f"<td class='horse'><b>{html.escape(h['horse_name'])}</b><span>{html.escape(h['sex_age'])} {html.escape(h['jockey'])}</span></td>"
                f"<td class='num rank'>{h['multidim_rank'] or ''}</td>"
                f"<td><div class='bar'><i style='width:{max(4, min(100, h['multidim_score'] * 100)):.1f}%'></i></div><span class='score'>{fmt_score(h['multidim_score'])}</span></td>"
                f"<td class='num market'>{html.escape(str(h['predicted_popularity'] or h['popularity'] or ''))}</td>"
                f"<td class='num market'>{html.escape(str(h['predicted_win_odds'] or h['odds'] or ''))}</td>"
                f"<td class='num'>{html.escape(fmt_score(h.get('reasoning_score')))}</td>"
                f"<td class='num'>{html.escape(fmt_score(h.get('scenario_fit_score')))}</td>"
                f"<td class='num'>{html.escape(str(h.get('win_path_count') or ''))}</td>"
                f"<td>{protect}<span class='role'>{html.escape(str(h.get('final_decision') or ''))}</span></td>"
                f"<td class='label'>{html.escape(h['recommendation_type'])}</td>"
                f"</tr>"
            )
        meta = " / ".join(x for x in [race["start_time"], race["surface"] + race["distance"] if race["surface"] or race["distance"] else "", race["class_name"]] if x)
        risk = " / ".join(
            x
            for x in [
                f"decision={race.get('decision_type')}" if race.get("decision_type") else "",
                f"fail={fmt_score(race.get('proxy_failure_risk'))}" if race.get("proxy_failure_risk") else "",
                f"r6-8={fmt_score(race.get('rank6_8_rescue_prob'))}" if race.get("rank6_8_rescue_prob") else "",
                f"r8={fmt_score(race.get('rank8_needed_prob'))}" if race.get("rank8_needed_prob") else "",
            ]
            if x
        )
        cards.append(
            f"<section class='race-card'>"
            f"<header><div class='leg'>WIN5-{race['leg_no']}</div><h2>{html.escape(race['venue'])} {html.escape(str(race['jra_race_no']))}R {html.escape(race['race_name'])}</h2>"
            f"<p>{html.escape(meta or '距離/条件未取得')}<span>{html.escape(race['race_id'])}</span></p>"
            f"<p class='riskline'>{html.escape(risk)}</p>"
            f"<div class='count-strip'>{''.join(f'<em data-policy={html.escape(k)}>{html.escape(k)}: {v}頭</em>' for k, v in race['counts_by_policy'].items())}</div></header>"
            f"<table><thead><tr><th>順</th><th>枠</th><th>馬番</th><th>馬</th><th>R</th><th>Score</th><th>予人</th><th>予オ</th><th>Rsn</th><th>Fit</th><th>Path</th><th>保護</th><th>判定</th></tr></thead><tbody>{''.join(rows)}</tbody></table>"
            f"</section>"
        )
    diag = payload["data_diagnostics"]
    date_label = html.escape(clean(payload.get("date")) or "")
    default_policy = html.escape(clean(payload.get("policy")) or "practical_mixed")
    return f"""<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<title>WIN5 Modern View {date_label}</title>
<style>
:root {{ --bg:#f4f6f8; --ink:#15202b; --muted:#667085; --line:#d8dee8; --card:#fff; --blue:#2563eb; --green:#0f9f6e; --orange:#d97706; }}
body {{ margin:0; background:var(--bg); color:var(--ink); font-family:Inter, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }}
.wrap {{ max-width:1720px; margin:0 auto; padding:22px; }}
.hero {{ display:flex; justify-content:space-between; gap:18px; align-items:flex-end; margin-bottom:18px; }}
h1 {{ margin:0; font-size:28px; letter-spacing:0; }}
.sub {{ color:var(--muted); margin:6px 0 0; }}
.diag {{ display:grid; grid-template-columns:repeat(6, minmax(112px,1fr)); gap:10px; min-width:720px; }}
.diag div {{ background:var(--card); border:1px solid var(--line); border-radius:8px; padding:10px 12px; }}
.diag b {{ display:block; font-size:12px; color:var(--muted); font-weight:600; }}
.diag span {{ font-size:20px; font-weight:750; }}
.policies {{ display:grid; grid-template-columns:repeat(4, minmax(190px,1fr)); gap:10px; margin:16px 0 18px; }}
.policy-btn {{ text-align:left; background:#fff; border:1px solid var(--line); border-radius:8px; padding:12px; cursor:pointer; color:var(--ink); }}
.policy-btn b {{ display:block; font-size:15px; margin-bottom:4px; }}
.policy-btn span {{ color:var(--muted); font-size:13px; }}
.policy-btn.active {{ border-color:var(--blue); box-shadow:0 0 0 3px rgba(37,99,235,.12); }}
.grid {{ display:flex; gap:16px; align-items:flex-start; overflow-x:auto; padding-bottom:12px; scroll-snap-type:x proximity; }}
.race-card {{ flex:0 0 680px; background:#fff; border:1px solid var(--line); border-radius:10px; overflow:hidden; box-shadow:0 1px 2px rgba(16,24,40,.04); scroll-snap-align:start; }}
.race-card header {{ padding:12px; border-bottom:1px solid #edf0f5; }}
.leg {{ display:inline-flex; background:#edf4ff; color:#1d4ed8; border-radius:999px; padding:3px 8px; font-size:12px; font-weight:700; }}
h2 {{ font-size:16px; margin:8px 0 5px; line-height:1.25; }}
.race-card p {{ margin:0; color:var(--muted); font-size:12px; display:flex; justify-content:space-between; gap:8px; }}
.count-strip {{ display:flex; flex-wrap:wrap; gap:5px; margin-top:9px; }}
.count-strip em {{ font-style:normal; font-size:11px; color:#475467; background:#f2f4f7; border-radius:999px; padding:3px 7px; }}
table {{ width:100%; min-width:660px; border-collapse:collapse; font-size:12px; table-layout:auto; }}
th,td {{ border-bottom:1px solid #eef1f5; padding:7px 5px; vertical-align:middle; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }}
th {{ color:#667085; font-weight:650; background:#fbfcfe; }}
.num {{ text-align:center; width:30px; }}
.muted {{ color:#98a2b3; }}
.horse {{ width:210px; min-width:210px; max-width:260px; }}
.horse b {{ display:block; font-size:13px; line-height:1.2; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
.horse span {{ display:block; color:#667085; margin-top:2px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
.rank {{ font-weight:800; color:#111827; }}
.bar {{ width:58px; height:7px; background:#eef2f7; border-radius:999px; overflow:hidden; display:inline-block; vertical-align:middle; }}
.bar i {{ display:block; height:100%; background:linear-gradient(90deg, #60a5fa, #22c55e); }}
.score {{ margin-left:5px; color:#475467; }}
.label {{ color:#475467; max-width:58px; }}
.market {{ color:#344054; font-weight:650; }}
.riskline {{ margin-top:6px !important; color:#b45309 !important; font-weight:650; }}
.protect {{ display:inline-flex; font-size:10px; color:#047857; background:#d1fae5; border-radius:999px; padding:2px 6px; margin-right:4px; }}
.role {{ color:#667085; font-size:11px; }}
.horse-row {{ display:none; }}
body.policy-tight_top3 .sel-tight_top3,
body.policy-practical_mixed .sel-practical_mixed,
body.policy-standard_top5 .sel-standard_top5,
body.policy-wide_tail .sel-wide_tail {{ display:table-row; }}
body.show-all .horse-row {{ display:table-row; }}
body.policy-tight_top3 .sel-tight_top3,
body.policy-practical_mixed .sel-practical_mixed,
body.policy-standard_top5 .sel-standard_top5,
body.policy-wide_tail .sel-wide_tail {{ background:#f0fdf4; }}
.tools {{ display:flex; gap:8px; margin-bottom:14px; }}
.tools button {{ border:1px solid var(--line); background:white; border-radius:7px; padding:8px 10px; cursor:pointer; }}
@media (max-width: 1400px) {{ .hero {{ display:block; }} .diag {{ min-width:0; margin-top:12px; }} .race-card {{ flex-basis:640px; }} }}
@media (max-width: 760px) {{ .wrap {{ padding:14px; }} .policies {{ grid-template-columns:1fr; }} .diag {{ grid-template-columns:repeat(2, 1fr); }} .race-card {{ flex-basis:94vw; overflow-x:auto; }} }}
</style>
</head>
<body class="policy-{default_policy}">
<div class="wrap">
  <div class="hero">
    <div><h1>WIN5 {date_label}</h1><p class="sub">netkeiba出馬表 + local multidim score。予人/予オはnetkeiba予想オッズAPI、実オッズとは別列。</p></div>
    <div class="diag">
      <div><b>Rows</b><span>{diag['rows']}</span></div>
      <div><b>枠番 missing</b><span>{diag['frame_no_missing']}</span></div>
      <div><b>馬番 missing</b><span>{diag['horse_no_missing']}</span></div>
      <div><b>Odds missing</b><span>{diag['odds_missing']}</span></div>
      <div><b>予想人気 missing</b><span>{diag['predicted_popularity_missing']}</span></div>
      <div><b>予想オッズ missing</b><span>{diag['predicted_odds_missing']}</span></div>
    </div>
  </div>
  <div class="policies">{''.join(policy_buttons)}</div>
  <div class="tools"><button id="showSelected">選択馬だけ</button><button id="showAll">全馬表示</button></div>
  <main class="grid">{''.join(cards)}</main>
</div>
<script>
const body = document.body;
document.querySelectorAll('.policy-btn').forEach(btn => {{
  btn.addEventListener('click', () => {{
    document.querySelectorAll('.policy-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    body.className = body.className.replace(/policy-[^\\s]+/g, '').replace('show-all','').trim();
    body.classList.add('policy-' + btn.dataset.policy);
  }});
}});
document.getElementById('showAll').onclick = () => body.classList.add('show-all');
document.getElementById('showSelected').onclick = () => body.classList.remove('show-all');
</script>
</body>
</html>"""


def write_outputs(payload: dict[str, Any], df: pd.DataFrame, out_dir: Path, date_key: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"win5_view_payload_{date_key}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / f"win5_view_{date_key}.html").write_text(render_html(payload), encoding="utf-8")
    pd.DataFrame(payload["policy_summary"]).to_csv(out_dir / f"win5_view_policy_summary_{date_key}.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(payload["race_summary"]).to_csv(out_dir / f"win5_view_race_summary_{date_key}.csv", index=False, encoding="utf-8-sig")
    rows = []
    for race in payload["races"]:
        for horse in race["horses"]:
            rows.append({k: v for k, v in race.items() if k != "horses"} | horse)
    pd.DataFrame(rows).to_csv(out_dir / f"win5_view_horse_selection_{date_key}.csv", index=False, encoding="utf-8-sig")
    df.to_csv(out_dir / f"win5_view_source_rows_{date_key}.csv", index=False, encoding="utf-8-sig")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date-key", default="20260614")
    ap.add_argument("--rank-csv", type=Path, default=Path("reports/weekend/weekend_multidim_rank_2026-06-14_2026-06-15.csv"))
    ap.add_argument("--shutuba-csv", type=Path, default=Path("reports/weekend/weekend_shutuba_2026-06-14_2026-06-15.csv"))
    ap.add_argument("--output-dir", type=Path, default=Path("outputs/reasoning"))
    ap.add_argument("--default-policy", default="practical_mixed", choices=sorted(POLICIES))
    ap.add_argument("--reasoning-csv", type=Path, default=None)
    ap.add_argument(
        "--race-id",
        action="append",
        default=[],
        help="WIN5 race_id to include. Repeat for all 5 races. Defaults to the 20260614 WIN5 set.",
    )
    args = ap.parse_args()
    race_ids = args.race_id or WIN5_IDS_20260614
    reasoning_csv = args.reasoning_csv
    if reasoning_csv is None:
        reasoning_csv = args.output_dir / f"current_win5_reasoning_features_{args.date_key}.csv"
    df = load_view_frame(args.rank_csv, args.shutuba_csv, race_ids, reasoning_csv=reasoning_csv)
    payload = build_payload(df, race_ids, args.default_policy, args.date_key)
    write_outputs(payload, df, args.output_dir, args.date_key)
    print(args.output_dir / f"win5_view_{args.date_key}.html")
    print(args.output_dir / f"win5_view_payload_{args.date_key}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
