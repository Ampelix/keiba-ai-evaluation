from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .components import esc, fmt, horse_explanation, table


def race_diagnosis_block(sub: pd.DataFrame) -> str:
    pure_gap = 0.0
    if len(sub) >= 2:
        ordered = sub.sort_values("pure_rank_score", ascending=False)
        pure_gap = float(ordered.iloc[0]["pure_rank_score"] - ordered.iloc[1]["pure_rank_score"])
    market_gap_max = float(pd.to_numeric(sub.get("market_gap_score"), errors="coerce").max())
    risk_avg = float(pd.to_numeric(sub.get("risk_score"), errors="coerce").mean())
    upset = market_gap_max * 0.55 + risk_avg * 0.45
    axis_clear = "高" if pure_gap >= 0.12 else "中" if pure_gap >= 0.06 else "低"
    return f"""
    <div class="diagnosis-grid">
      <div><span>混戦度</span><strong>{fmt(1.0 - min(pure_gap * 5, 1), 2)}</strong></div>
      <div><span>上位信頼度</span><strong>{fmt(min(pure_gap * 5, 1), 2)}</strong></div>
      <div><span>市場とのズレ</span><strong>{fmt(market_gap_max, 2)}</strong></div>
      <div><span>距離/不確実性リスク</span><strong>{fmt(risk_avg, 2)}</strong></div>
      <div><span>荒れ期待</span><strong>{fmt(upset, 2)}</strong></div>
      <div><span>first-pass軸明確さ</span><strong>{axis_clear}</strong></div>
    </div>
    """


def what_if_block(sub: pd.DataFrame) -> str:
    tmp = sub.copy()
    tmp["risk_stronger_rank"] = (tmp["market_adjusted_score"] - tmp["risk_score"] * 0.20).rank(method="min", ascending=False).astype(int)
    tmp["market_removed_rank"] = (tmp["pure_rank_score"] * 0.74 + tmp["probability_block_score"] * 0.26 - tmp["risk_score"] * 0.12).rank(method="min", ascending=False).astype(int)
    time_col = pd.to_numeric(tmp.get("race_absolute_time_field_deviation"), errors="coerce").fillna(0)
    time_scaled = (time_col - time_col.min()) / (time_col.max() - time_col.min()) if time_col.max() != time_col.min() else 0.5
    tmp["time_weaker_rank"] = (tmp["market_adjusted_score"] - time_scaled * 0.06).rank(method="min", ascending=False).astype(int)
    tmp["uncertainty_stronger_rank"] = (tmp["market_adjusted_score"] - tmp["uncertainty_score"] * 0.22).rank(method="min", ascending=False).astype(int)
    return table(
        tmp.sort_values("market_adjusted_rank_in_race").head(8),
        ["horse_no", "horse_name", "market_adjusted_rank_in_race", "risk_stronger_rank", "market_removed_rank", "time_weaker_rank", "uncertainty_stronger_rank"],
    )


def race_card(race_id: str, sub: pd.DataFrame) -> str:
    sub = sub.sort_values("market_adjusted_rank_in_race").copy()
    top = sub.iloc[0]
    pure = sub.sort_values("pure_rank_in_race").head(8)
    market = sub.sort_values(["market_gap_score", "pure_rank_score"], ascending=[False, False]).head(8)
    risk = sub.sort_values(["risk_score", "pure_rank_score"], ascending=[False, False]).head(8)
    explanations = "".join(
        f"<li><strong>{esc(row.get('horse_no'))} {esc(row.get('horse_name'))}</strong>: {horse_explanation(row)}</li>"
        for _, row in sub.head(8).iterrows()
    )
    return f"""
    <section class="race-card">
      <h2>{esc(top.get('race', race_id))}</h2>
      <p class="muted">first-pass label は観察ラベルです。final action は未実装で、後段の fluid/action-aware strategy layer が決定します。</p>
      <h3>Race Diagnosis</h3>
      {race_diagnosis_block(sub)}
      <h3>Pure Ranking Table</h3>
      {table(pure, ['pure_rank_in_race','horse_no','horse_name','pure_rank_score','strength_deviation','race_absolute_time_field_deviation','probability_block_score','first_pass_label'])}
      <h3>Market Gap Table</h3>
      {table(market, ['horse_no','horse_name','pure_rank_in_race','popularity','odds','market_gap_score','market_adjusted_rank_in_race','first_pass_label'])}
      <h3>Risk Table</h3>
      {table(risk, ['horse_no','horse_name','risk_score','uncertainty_score','distance_risk_score','distance_cut_flag','first_pass_label'])}
      <h3>What-if Rank Shift</h3>
      {what_if_block(sub)}
      <h3>First-pass Betting Hint</h3>
      {table(sub.head(8), ['horse_no','horse_name','recommendation_type','first_pass_label','betting_hint_legacy','market_adjusted_score','v2_explanation'])}
      <ul class="explanations">{explanations}</ul>
    </section>
    """


def render_html(df: pd.DataFrame, title: str) -> str:
    detail_json = json.dumps(df.fillna("").to_dict(orient="records"), ensure_ascii=False)
    cards = "\n".join(race_card(str(race_id), sub) for race_id, sub in df.groupby("target_race_id", sort=False))
    return f"""<!doctype html>
<html lang="ja">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{esc(title)}</title>
  <style>
    body {{ font-family: system-ui, -apple-system, Segoe UI, sans-serif; margin: 0; color: #17202a; background: #f7f8fa; }}
    header {{ padding: 24px 32px; background: #ffffff; border-bottom: 1px solid #d8dde6; }}
    main {{ max-width: 1480px; margin: 0 auto; padding: 24px; }}
    .race-card {{ background: #fff; border: 1px solid #d8dde6; border-radius: 8px; padding: 18px; margin-bottom: 20px; }}
    .muted {{ color: #667085; }}
    .diagnosis-grid {{ display: grid; grid-template-columns: repeat(6, minmax(120px, 1fr)); gap: 8px; }}
    .diagnosis-grid div {{ border: 1px solid #e4e7ec; padding: 10px; border-radius: 6px; background: #fbfcfe; }}
    .diagnosis-grid span {{ display: block; color: #667085; font-size: 12px; }}
    .diagnosis-grid strong {{ font-size: 18px; }}
    .table {{ width: 100%; border-collapse: collapse; font-size: 13px; margin: 8px 0 18px; }}
    .table th, .table td {{ border-bottom: 1px solid #edf0f4; padding: 7px 8px; text-align: left; vertical-align: top; }}
    .table th {{ background: #f0f3f7; position: sticky; top: 0; }}
    h2 {{ margin-top: 0; }}
    h3 {{ margin: 18px 0 6px; }}
    .explanations {{ margin: 6px 0 0; padding-left: 22px; }}
    @media (max-width: 900px) {{ .diagnosis-grid {{ grid-template-columns: repeat(2, minmax(120px, 1fr)); }} main {{ padding: 12px; }} }}
  </style>
</head>
<body>
  <header>
    <h1>{esc(title)}</h1>
    <p class="muted">V2: ranking / market / risk / first-pass label separated. Final betting action is intentionally not implemented here.</p>
  </header>
  <main>{cards}</main>
  <script type="application/json" id="weekend-dashboard-v2-data">{detail_json}</script>
</body>
</html>
"""


def write_html(df: pd.DataFrame, path: Path, title: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_html(df, title), encoding="utf-8")
