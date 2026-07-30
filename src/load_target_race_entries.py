import re
from pathlib import Path

from bs4 import BeautifulSoup
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
import os

BASE_DIR = Path(__file__).resolve().parents[1]
TARGET_DIR = BASE_DIR / "data" / "raw_html" / "target_race"

load_dotenv(BASE_DIR / ".env")

DB_URL = os.getenv("DATABASE_URL")
if not DB_URL:
    raise RuntimeError("DATABASE_URL is required")

engine = create_engine(DB_URL)


def decode_html(content: bytes) -> str:
    for enc in ["utf-8", "EUC-JP", "cp932"]:
        try:
            return content.decode(enc)
        except UnicodeDecodeError:
            pass
    return content.decode("utf-8", errors="ignore")


def parse_file(path: Path):
    m = re.search(r"(\d{12})", path.name)
    if not m:
        return []

    target_race_id = m.group(1)
    html = decode_html(path.read_bytes())
    soup = BeautifulSoup(html, "lxml")

    rows = {}
    for a in soup.select('a[href*="/horse/"]'):
        href = a.get("href", "")
        hm = re.search(r"/horse/(\d+)/?", href)
        if not hm:
            continue

        horse_id = hm.group(1)
        horse_name = a.get_text(" ", strip=True)

        if horse_id and horse_name:
            rows[horse_id] = horse_name

    return [
        {
            "target_race_id": target_race_id,
            "horse_id": horse_id,
            "horse_name": horse_name,
            "source_file": str(path),
        }
        for horse_id, horse_name in sorted(rows.items())
    ]


def main():
    files = sorted(TARGET_DIR.glob("*_shutuba.html"))
    print("target files:", len(files))

    all_rows = []
    for path in files:
        rows = parse_file(path)
        print(path.name, "horses:", len(rows))
        all_rows.extend(rows)

    with engine.begin() as conn:
        conn.execute(text("""
            create table if not exists target_race_entries (
              target_race_id text not null,
              horse_id text not null,
              horse_name text,
              source_file text,
              created_at timestamp default now(),
              primary key (target_race_id, horse_id)
            );
        """))

        for r in all_rows:
            conn.execute(text("""
                insert into target_race_entries
                  (target_race_id, horse_id, horse_name, source_file)
                values
                  (:target_race_id, :horse_id, :horse_name, :source_file)
                on conflict (target_race_id, horse_id)
                do update set
                  horse_name = excluded.horse_name,
                  source_file = excluded.source_file;
            """), r)

    print("inserted/upserted:", len(all_rows))


if __name__ == "__main__":
    main()
