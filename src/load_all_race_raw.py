import json
import math
import os
import re
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup
from sqlalchemy import create_engine, text

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw_html" / "race"

DB_URL = os.environ.get("DATABASE_URL")
if not DB_URL:
    raise RuntimeError("DATABASE_URL is not set")

engine = create_engine(DB_URL, future=True)


def decode_html(html: bytes) -> str:
    for enc in ["EUC-JP", "cp932", "utf-8"]:
        try:
            return html.decode(enc)
        except UnicodeDecodeError:
            continue
    return html.decode("utf-8", errors="ignore")


def clean_value(v):
    if v is None:
        return None
    if isinstance(v, float) and math.isnan(v):
        return None
    if pd.isna(v):
        return None
    if isinstance(v, str):
        v = v.strip()
        return v if v != "" else None
    return v


def normalize_header(s: str) -> str:
    return (
        s.replace("\n", "")
         .replace(" ", "")
         .replace("\u3000", "")
         .replace("\xa0", "")
         .strip()
    )


def parse_race_meta(soup: BeautifulSoup) -> dict:
    title = soup.find("title")
    page_title = title.get_text(strip=True) if title else ""

    race_name_tag = soup.select_one("dl.racedata h1")
    race_name = race_name_tag.get_text(strip=True) if race_name_tag else None

    info_tag = soup.select_one("dl.racedata span")
    info_text = info_tag.get_text(" ", strip=True) if info_tag else ""

    small_tag = soup.select_one("p.smalltxt")
    small_text = small_tag.get_text(" ", strip=True) if small_tag else ""

    race_date = None
    m = re.search(r"(\d{4})年(\d{1,2})月(\d{1,2})日", small_text)
    if not m:
        m = re.search(r"(\d{4})年(\d{1,2})月(\d{1,2})日", page_title)

    if m:
        y, mo, d = m.groups()
        race_date = f"{int(y):04d}-{int(mo):02d}-{int(d):02d}"

    surface = None
    direction = None
    distance = None
    weather = None
    track_condition = None
    start_time = None

    # 例: ダ右1800m / 天候 : 晴 / ダート : 良 / 発走 : 10:01
    m = re.search(r"(芝|ダ|障)(右|左|直線)?(\d+)m", info_text)
    if m:
        surface = m.group(1)
        direction = m.group(2)
        distance = int(m.group(3))

    m = re.search(r"天候\s*:\s*([^/]+)", info_text)
    if m:
        weather = m.group(1).strip()

    m = re.search(r"(芝|ダート|障害)\s*:\s*([^/]+)", info_text)
    if m:
        track_condition = m.group(2).strip()

    m = re.search(r"発走\s*:\s*([0-9:]+)", info_text)
    if m:
        start_time = m.group(1).strip()

    return {
        "page_title": page_title,
        "race_name": race_name,
        "race_date": race_date,
        "race_info": info_text,
        "race_detail": small_text,
        "surface": surface,
        "direction": direction,
        "distance": distance,
        "weather": weather,
        "track_condition": track_condition,
        "start_time": start_time,
    }


def parse_result_table(soup: BeautifulSoup):
    table = soup.find("table", class_="race_table_01")
    if table is None:
        raise ValueError("race_table_01 not found")

    rows = table.find_all("tr")
    headers = [normalize_header(th.get_text(" ", strip=True)) for th in rows[0].find_all("th")]

    records = []

    for tr in rows[1:]:
        cells = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
        if not cells:
            continue

        record = {}

        for h, v in zip(headers, cells):
            record[h] = clean_value(v)

        # horse_id抽出
        horse_link = tr.select_one('a[href^="/horse/"]')
        if horse_link:
            href = horse_link.get("href", "")
            m = re.search(r"/horse/(\d+)/", href)
            record["horse_id"] = m.group(1) if m else None
        else:
            record["horse_id"] = None

        # jockey_id抽出
        jockey_link = tr.select_one('a[href^="/jockey/"]')
        if jockey_link:
            href = jockey_link.get("href", "")
            m = re.search(r"/jockey/result/recent/(\d+)/", href)
            record["jockey_id"] = m.group(1) if m else None
        else:
            record["jockey_id"] = None

        # trainer_id抽出
        trainer_link = tr.select_one('a[href^="/trainer/"]')
        if trainer_link:
            href = trainer_link.get("href", "")
            m = re.search(r"/trainer/result/recent/(\d+)/", href)
            record["trainer_id"] = m.group(1) if m else None
        else:
            record["trainer_id"] = None

        # 分析に使いづらい列を一旦除外
        for key in list(record.keys()):
            if "指数" in key or "調教" in key or "厩舎" in key or "備考" in key or "馬主" in key or "賞金" in key:
                record.pop(key, None)

        records.append(record)

    return records


def load_one(path: Path):
    race_id = path.stem
    decoded = decode_html(path.read_bytes())
    soup = BeautifulSoup(decoded, "lxml")

    meta = parse_race_meta(soup)
    records = parse_result_table(soup)

    for r in records:
        r["race_id"] = race_id
        r["race_name"] = meta["race_name"]
        r["race_date"] = meta["race_date"]
        r["surface"] = meta["surface"]
        r["direction"] = meta["direction"]
        r["distance"] = meta["distance"]
        r["weather"] = meta["weather"]
        r["track_condition"] = meta["track_condition"]
        r["start_time"] = meta["start_time"]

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
            "page_title": meta["page_title"],
            "table_count": 1,
        })

    print(
        "loaded:",
        race_id,
        "rows:",
        len(records),
        "date:",
        meta["race_date"],
        "race:",
        meta["race_name"],
        "distance:",
        meta["distance"],
    )


def main():
    paths = sorted(RAW_DIR.glob("*.html"))
    print("html files:", len(paths))

    for path in paths:
        try:
            load_one(path)
        except Exception as e:
            print("ERROR:", path.name, e)


if __name__ == "__main__":
    main()
