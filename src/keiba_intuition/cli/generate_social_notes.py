from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

_TEXT_TEMPLATES = [
    "対象は race_id={race_id} horse_id={horse_id}。前走は着順以上の内容。今回は条件好転。",
    "対象は race_id={race_id} horse_id={horse_id}。前走は不利があり見直し余地。今回は展開向く可能性。",
    "対象は race_id={race_id} horse_id={horse_id}。近走内容は地味だが条件替わりで上振れ余地。",
    "対象は race_id={race_id} horse_id={horse_id}。人気先行なら危険もあるが馬場替わりはプラス材料。",
    "対象は race_id={race_id} horse_id={horse_id}。調整過程は悪くなく今回は一変余地。",
]

_ACCOUNTS = [
    ("sharp_observer", "Sharp Observer", "high", 0.85),
    ("paddock_eye", "Paddock Eye", "medium", 0.70),
    ("trip_note_lab", "Trip Note Lab", "high", 0.80),
    ("value_hunter", "Value Hunter", "medium", 0.65),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-path", default="artifacts/intuition/generated_social_notes.csv")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    entries_path = Path(args.data_dir) / "entries.parquet"
    if not entries_path.exists():
        entries_path = Path(args.data_dir) / "entries.csv"
    entries = pd.read_parquet(entries_path) if entries_path.suffix == ".parquet" else pd.read_csv(entries_path)
    frame = entries[["race_id", "horse_id"]].drop_duplicates().copy()
    frame["race_id"] = frame["race_id"].astype(str)
    frame["horse_id"] = frame["horse_id"].astype(str)
    if args.limit is not None:
        frame = frame.head(args.limit).copy()

    rows: list[dict[str, object]] = []
    base_ts = pd.Timestamp("2026-07-09T00:00:00+09:00")
    for index, row in enumerate(frame.to_dict(orient="records")):
        race_id = str(row["race_id"])
        horse_id = str(row["horse_id"])
        handle, display_name, trust_tier, source_weight = _ACCOUNTS[index % len(_ACCOUNTS)]
        text = _TEXT_TEMPLATES[index % len(_TEXT_TEMPLATES)].format(race_id=race_id, horse_id=horse_id)
        rows.append(
            {
                "platform": "x",
                "account_handle": handle,
                "display_name": display_name,
                "trust_tier": trust_tier,
                "source_weight": source_weight,
                "post_url": f"https://x.example/{handle}/{index + 1}",
                "posted_at": (base_ts + pd.Timedelta(minutes=index)).isoformat(),
                "race_id": race_id,
                "horse_id": horse_id,
                "title": f"{handle} note {race_id} {horse_id}",
                "source_text": text,
            }
        )

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False)
    print(output_path)


if __name__ == "__main__":
    main()
