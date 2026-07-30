from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml

_TEXT_TEMPLATES = [
    "対象は race_id={race_id} horse_id={horse_id}。前走は着順以上の内容。今回は条件好転。",
    "対象は race_id={race_id} horse_id={horse_id}。前走は不利があり見直し余地。今回は展開向く可能性。",
    "対象は race_id={race_id} horse_id={horse_id}。近走内容は地味だが条件替わりで上振れ余地。",
    "対象は race_id={race_id} horse_id={horse_id}。人気先行なら危険もあるが馬場替わりはプラス材料。",
    "対象は race_id={race_id} horse_id={horse_id}。調整過程は悪くなく今回は一変余地。",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-path", default="artifacts/intuition/generated_manual_sources.yaml")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--enabled", action="store_true")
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

    sources: list[dict[str, object]] = []
    for index, row in enumerate(frame.to_dict(orient="records")):
        race_id = str(row["race_id"])
        horse_id = str(row["horse_id"])
        text = _TEXT_TEMPLATES[index % len(_TEXT_TEMPLATES)].format(race_id=race_id, horse_id=horse_id)
        sources.append(
            {
                "source_url": f"manual://{race_id}::{horse_id}",
                "source_type": "manual_note",
                "title": f"manual seed {race_id} {horse_id}",
                "text": text,
                "enabled": bool(args.enabled),
                "priority_score": 0.9 if index < 100 else 0.6,
                "race_id": race_id,
                "horse_id": horse_id,
            }
        )

    output = {"sources": sources}
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(yaml.safe_dump(output, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(output_path)


if __name__ == "__main__":
    main()
