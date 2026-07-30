#!/usr/bin/env python3
from __future__ import annotations

import argparse
import html
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.weekend_dashboard.config import default_config
from src.weekend_dashboard.io.csv_io import read_csv


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Render action layer V1 dashboard.")
    ap.add_argument("--start-date", default="2026-05-30")
    ap.add_argument("--end-date", default="2026-05-31")
    ap.add_argument("--horse-csv", type=Path, default=None)
    ap.add_argument("--race-csv", type=Path, default=None)
    ap.add_argument("--output", type=Path, default=None)
    return ap.parse_args()


def esc(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    return html.escape(str(value))


def table(df: pd.DataFrame, cols: list[str]) -> str:
    view = df[[c for c in cols if c in df.columns]].copy()
    return view.to_html(index=False, escape=True, classes="table", border=0, float_format=lambda x: f"{x:.3f}".rstrip("0").rstrip("."))


def race_card(race: pd.Series, horses: pd.DataFrame) -> str:
    race_id = str(race["race_id"])
    sub = horses[horses["race_id"].astype(str).eq(race_id)].copy()
    sub = sub.sort_values(["horse_action_label", "market_adjusted_rank_in_race", "pure_rank_in_race"])
    sections = []
    for label, title in [
        ("core", "Core"),
        ("partner", "Partner"),
        ("value_watch", "Value"),
        ("risk_watch", "Risk"),
        ("thin_pick", "Thin"),
        ("cut", "Cut"),
    ]:
        part = sub[sub["horse_action_label"].eq(label)].copy()
        if part.empty:
            continue
        sections.append(
            f"<h3>{title}</h3>"
            + table(
                part,
                [
                    "horse_no",
                    "horse_name",
                    "popularity",
                    "odds",
                    "pure_rank_in_race",
                    "market_adjusted_rank_in_race",
                    "probability_block_score",
                    "market_gap_score",
                    "risk_score",
                    "horse_action_label",
                    "action_confidence",
                    "action_reason_1",
                    "action_reason_2",
                    "action_reason_3",
                    "action_rule_trace",
                ],
            )
        )
    return f"""
    <section class="race-card">
      <h2>{esc(race.get('race_name'))} <span>{esc(race_id)}</span></h2>
      <div class="summary">
        <div><span>race_action_type</span><strong>{esc(race.get('race_action_type'))}</strong></div>
        <div><span>confidence</span><strong>{float(race.get('race_confidence', 0)):.3f}</strong></div>
        <div><span>chaos</span><strong>{float(race.get('race_chaos_level', 0)):.3f}</strong></div>
        <div><span>value</span><strong>{float(race.get('race_value_level', 0)):.3f}</strong></div>
        <div><span>risk</span><strong>{float(race.get('race_risk_level', 0)):.3f}</strong></div>
      </div>
      <p class="reasons">{esc(race.get('race_strategy_reason_1'))} / {esc(race.get('race_strategy_reason_2'))} / {esc(race.get('race_strategy_reason_3'))}</p>
      <p class="reasons">{esc(race.get('race_rule_trace'))} {esc(race.get('race_reject_reason'))}</p>
      {''.join(sections)}
    </section>
    """


def render(horses: pd.DataFrame, races: pd.DataFrame) -> str:
    cards = "\n".join(race_card(row, horses) for _, row in races.sort_values(["race_date", "race_id"]).iterrows())
    return f"""<!doctype html>
<html lang="ja">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Action Layer V1</title>
  <style>
    body {{ margin: 0; font-family: system-ui, -apple-system, Segoe UI, sans-serif; background: #f7f8fb; color: #1f2937; }}
    header {{ padding: 24px 32px; background: #fff; border-bottom: 1px solid #d9dee8; }}
    main {{ max-width: 1480px; margin: 0 auto; padding: 20px; }}
    .race-card {{ background: #fff; border: 1px solid #d9dee8; border-radius: 8px; padding: 18px; margin-bottom: 18px; }}
    .race-card h2 span {{ color: #667085; font-size: 13px; font-weight: 500; }}
    .summary {{ display: grid; grid-template-columns: repeat(5, minmax(120px, 1fr)); gap: 8px; }}
    .summary div {{ border: 1px solid #e5e7eb; border-radius: 6px; padding: 10px; background: #fbfcfe; }}
    .summary span {{ display: block; color: #667085; font-size: 12px; }}
    .summary strong {{ font-size: 18px; }}
    .table {{ width: 100%; border-collapse: collapse; font-size: 13px; margin: 8px 0 18px; }}
    .table th, .table td {{ border-bottom: 1px solid #edf0f4; padding: 7px 8px; text-align: left; vertical-align: top; }}
    .table th {{ background: #f0f3f7; }}
    .notice {{ color: #667085; }}
    @media (max-width: 900px) {{ .summary {{ grid-template-columns: repeat(2, minmax(120px, 1fr)); }} main {{ padding: 12px; }} }}
  </style>
</head>
<body>
  <header>
    <h1>Weekend Action Layer V1</h1>
    <p class="notice">これは最終馬券購入指示ではありません。first-pass rankingをsecond-stageで解釈した戦略候補です。資金配分や買い目生成は別レイヤーで行います。</p>
  </header>
  <main>{cards}</main>
</body>
</html>
"""


def main() -> int:
    args = parse_args()
    cfg = default_config(args.start_date, args.end_date)
    horse_csv = args.horse_csv or Path(f"outputs/weekend/action_layer_v1_{cfg.stem}.csv")
    race_csv = args.race_csv or Path(f"outputs/weekend/race_strategy_v1_{cfg.stem}.csv")
    output = args.output or Path(f"outputs/weekend/action_layer_dashboard_v1_{cfg.stem}.html")
    horses = read_csv(horse_csv)
    races = read_csv(race_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render(horses, races), encoding="utf-8")
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
