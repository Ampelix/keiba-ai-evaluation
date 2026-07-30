import json
import math
from pathlib import Path
from io import StringIO
import os
import sys

import pandas as pd
from bs4 import BeautifulSoup
from sqlalchemy import create_engine, text

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw_html" / "race"

DB_URL = os.environ.get("DATABASE_URL")
if not DB_URL:
    raise RuntimeError("DATABASE_URL is not set")

engine = create_engine(DB_URL, future=True)

if len(sys.argv) < 2:
    raise SystemExit("usage: python src/load_one_race_raw.py RACE_ID")

race_id = sys.argv[1]
path = RAW_DIR / f"{race_id}.html"

if not path.exists():
    print(f"skip missing file: {path}")
    raise SystemExit(0)


def clean_value(v):
    """JSONBに入れられないNaNなどをNoneに変換する"""
    if v is None:
        return None

    if isinstance(v, float) and math.isnan(v):
        return None

    if pd.isna(v):
        return None

    return v


def clean_record(record):
    return {k: clean_value(v) for k, v in record.items()}


html = path.read_bytes()

decoded = None
for enc in ["EUC-JP", "cp932", "utf-8"]:
    try:
        decoded = html.decode(enc)
        print("encoding:", enc)
        break
    except UnicodeDecodeError:
        continue

if decoded is None:
    decoded = html.decode("utf-8", errors="ignore")

soup = BeautifulSoup(decoded, "lxml")
title = soup.find("title")
page_title = title.get_text(strip=True) if title else ""

tables = pd.read_html(StringIO(decoded))

result_df = tables[0].copy()

result_df.columns = [
    str(c).replace("\n", "").replace(" ", "").replace("\u3000", "")
    for c in result_df.columns
]

records = result_df.to_dict(orient="records")
records = [clean_record(r) for r in records]

data_json = json.dumps(records, ensure_ascii=False, allow_nan=False)

with engine.begin() as conn:
    conn.execute(text("""
        INSERT INTO raw_race_results
            (race_id, data, page_title, table_count)
        VALUES
            (:race_id, CAST(:data AS jsonb), :page_title, :table_count)
        ON CONFLICT (race_id)
        DO UPDATE SET
            data = EXCLUDED.data,
            page_title = EXCLUDED.page_title,
            table_count = EXCLUDED.table_count
    """), {
        "race_id": race_id,
        "data": data_json,
        "page_title": page_title,
        "table_count": len(tables),
    })

print("loaded:", race_id)
print("rows:", len(records))
print("title:", page_title)
print("columns:", list(result_df.columns))
