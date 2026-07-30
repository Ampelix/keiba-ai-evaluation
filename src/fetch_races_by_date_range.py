import re
import time
import random
from pathlib import Path
from datetime import date, timedelta

import requests

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw_html" / "race"
RAW_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": "Mozilla/5.0 personal research crawler"
}

# まずは2016年1月1日〜2016年5月20日
START_DATE = date(2016, 1, 1)
END_DATE = date(2016, 5, 20)

# 既に取れている2016/5/21は除外して、過去実績用に前日まで取る
LIST_SLEEP_SEC = 1.5
RACE_SLEEP_MIN = 2.5
RACE_SLEEP_MAX = 5.0


def decode_html(content: bytes) -> str:
    for enc in ["EUC-JP", "cp932", "utf-8"]:
        try:
            return content.decode(enc)
        except UnicodeDecodeError:
            continue
    return content.decode("utf-8", errors="ignore")


def daterange(start: date, end: date):
    d = start
    while d <= end:
        yield d
        d += timedelta(days=1)


def fetch_url(url: str) -> requests.Response:
    res = requests.get(url, headers=HEADERS, timeout=30)
    return res


def collect_race_ids_for_date(d: date):
    ymd = d.strftime("%Y%m%d")
    url = f"https://db.netkeiba.com/race/list/{ymd}/"

    print("list:", ymd, url)

    try:
        res = fetch_url(url)
    except Exception as e:
        print("  list error:", ymd, e)
        return []

    if res.status_code != 200:
        print("  list status:", ymd, res.status_code)
        return []

    text = decode_html(res.content)

    # /race/201608030901/ のようなリンクからrace_idを取る
    race_ids = sorted(set(re.findall(r"/race/(\d{12})/", text)))

    print("  race_ids:", len(race_ids))
    return race_ids


def fetch_race(race_id: str):
    save_path = RAW_DIR / f"{race_id}.html"

    if save_path.exists() and save_path.stat().st_size > 0:
        print("  skip:", race_id)
        return

    url = f"https://db.netkeiba.com/race/{race_id}/"
    print("  fetch:", race_id)

    try:
        time.sleep(random.uniform(RACE_SLEEP_MIN, RACE_SLEEP_MAX))
        res = fetch_url(url)
        print("    status:", res.status_code)

        if res.status_code == 200:
            save_path.write_bytes(res.content)
            print("    saved:", save_path)
        else:
            print("    failed:", race_id, res.status_code)

    except Exception as e:
        print("    error:", race_id, e)


def main():
    total_ids = 0

    for d in daterange(START_DATE, END_DATE):
        race_ids = collect_race_ids_for_date(d)
        total_ids += len(race_ids)

        for race_id in race_ids:
            fetch_race(race_id)

        time.sleep(LIST_SLEEP_SEC)

    print("done")
    print("total race ids found:", total_ids)
    print("html files:", len(list(RAW_DIR.glob('*.html'))))


if __name__ == "__main__":
    main()
