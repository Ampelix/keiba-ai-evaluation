import re
import time
import random
from pathlib import Path
from datetime import date, timedelta

import requests
from bs4 import BeautifulSoup

BASE_DIR = Path(__file__).resolve().parents[1]
OUT = BASE_DIR / "data" / "target_race_ids_2021_2026_candidates.tsv"

START_DATE = date(2021, 1, 1)
END_DATE = date(2026, 5, 18)  # 必要なら伸ばす

HEADERS = {
    "User-Agent": "Mozilla/5.0 personal research crawler"
}

SLEEP_MIN = 0.8
SLEEP_MAX = 1.8

GRADE_PAT = re.compile(r"(G1|G2|G3|Ｇ１|Ｇ２|Ｇ３|Jpn1|Jpn2|Jpn3|重賞)")


def decode_html(content: bytes) -> str:
    for enc in ["EUC-JP", "cp932", "utf-8"]:
        try:
            return content.decode(enc)
        except UnicodeDecodeError:
            pass
    return content.decode("utf-8", errors="ignore")


def daterange(start, end):
    d = start
    while d <= end:
        yield d
        d += timedelta(days=1)


def main():
    found = {}

    for d in daterange(START_DATE, END_DATE):
        ymd = d.strftime("%Y%m%d")
        url = f"https://db.netkeiba.com/race/list/{ymd}/"

        try:
            time.sleep(random.uniform(SLEEP_MIN, SLEEP_MAX))
            res = requests.get(url, headers=HEADERS, timeout=30)
        except Exception as e:
            print("error:", ymd, e)
            continue

        if res.status_code != 200:
            continue

        html = decode_html(res.content)
        soup = BeautifulSoup(html, "lxml")

        for a in soup.select('a[href*="/race/"]'):
            href = a.get("href", "")
            m = re.search(r"/race/(\d{12})/", href)
            if not m:
                continue

            race_id = m.group(1)
            text = a.get_text(" ", strip=True)

            # aタグ本文だけで足りない場合に備えて親要素の文字も見る
            parent_text = a.parent.get_text(" ", strip=True) if a.parent else text
            around = f"{text} {parent_text}"

            if GRADE_PAT.search(around):
                found[race_id] = {
                    "date": ymd,
                    "race_id": race_id,
                    "name": text or parent_text,
                    "around": around[:120],
                }

        print(ymd, "found_total:", len(found))

    OUT.parent.mkdir(parents=True, exist_ok=True)

    with OUT.open("w", encoding="utf-8") as f:
        f.write("date\trace_id\tname\taround\n")
        for r in sorted(found.values(), key=lambda x: x["race_id"]):
            f.write(f'{r["date"]}\t{r["race_id"]}\t{r["name"]}\t{r["around"]}\n')

    print("saved:", OUT)
    print("count:", len(found))


if __name__ == "__main__":
    main()
