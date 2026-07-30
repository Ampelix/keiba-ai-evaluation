from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from keiba_ai.review_ai.common import dump_json, review_root


def normalize_race_class(raw: object, race_name: object, race_type_code: object | None = None) -> str:
    raw_text = "" if pd.isna(raw) else str(raw).strip()
    name = "" if pd.isna(race_name) else str(race_name)
    race_type = "" if pd.isna(race_type_code) else str(race_type_code).strip()
    if raw_text == "A":
        return "G1"
    if raw_text == "B":
        return "G2"
    if raw_text == "C":
        return "G3"
    if raw_text == "L":
        return "Listed"
    if raw_text == "D":
        return "Open"
    if raw_text == "F":
        return "J-G1"
    if raw_text == "G":
        return "J-G2"
    if raw_text == "H":
        return "J-G3"
    if "新馬" in name:
        return "Newcomer"
    if "未勝利" in name:
        return "Maiden"
    if "1勝" in name:
        return "1-win"
    if "2勝" in name:
        return "2-win"
    if "3勝" in name:
        return "3-win"
    if "オープン" in name or "ステークス" in name:
        return "Allowance" if raw_text == "E" else "Open"
    if race_type in {"18", "19"}:
        return "Obstacle"
    if raw_text == "E":
        return "Allowance"
    return "unknown"


def build_race_class_map(output_dir: str | Path) -> pd.DataFrame:
    races = pd.read_parquet("artifacts/keiba_ai/realdata_full/adapted/races.parquet").copy()
    races["race_class_raw"] = races["race_class"].astype("string")
    races["race_class_normalized"] = races.apply(
        lambda row: normalize_race_class(row["race_class"], row["race_name"]),
        axis=1,
    )
    mapping = (
        races[["race_class_raw", "race_name", "race_class_normalized"]]
        .drop_duplicates()
        .sort_values(["race_class_raw", "race_name"])
        .reset_index(drop=True)
    )
    coverage = (
        races.groupby("race_class_normalized", dropna=False)
        .agg(n_races=("race_id", "nunique"))
        .reset_index()
        .sort_values("n_races", ascending=False)
    )
    out_root = review_root(output_dir)
    mapping.to_csv(out_root / "race_class_normalization_map_v1.csv", index=False)
    coverage.to_csv(out_root / "race_class_normalization_coverage_v1.csv", index=False)
    dump_json(
        out_root / "race_class_normalization_meta_v1.json",
        {"coverage": coverage.to_dict(orient="records")},
    )
    return races[["race_id", "race_class_raw", "race_class_normalized"]].drop_duplicates()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="artifacts/review_ai_v1")
    args = parser.parse_args()
    mapping = build_race_class_map(args.output_dir)
    print({"normalized_races": int(len(mapping))})


if __name__ == "__main__":
    main()
