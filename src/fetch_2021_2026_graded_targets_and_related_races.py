import re
import time
import random
from pathlib import Path

import requests
from bs4 import BeautifulSoup

BASE_DIR = Path(__file__).resolve().parents[1]

TARGET_FILE = BASE_DIR / "data" / "target_race_ids_2021_2026.txt"
RACE_DIR = BASE_DIR / "data" / "raw_html" / "race"
TARGET_RACE_DIR = BASE_DIR / "data" / "raw_html" / "target_race"
HORSE_DIR = BASE_DIR / "data" / "raw_html" / "horse"

RACE_DIR.mkdir(parents=True, exist_ok=True)
TARGET_RACE_DIR.mkdir(parents=True, exist_ok=True)
HORSE_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": "Mozilla/5.0 personal research crawler"
}

CURRENT_YEAR = 2026
MIN_YEAR = CURRENT_YEAR - 10

MAX_PAST_RACES_PER_HORSE = 12
SLEEP_MIN = 2.5
SLEEP_MAX = 5.0


def sleep():
    time.sleep(random.uniform(SLEEP_MIN, SLEEP_MAX))


def decode_html(content: bytes) -> str:
    for enc in ["utf-8", "EUC-JP", "cp932"]:
        try:
            return content.decode(enc)
        except UnicodeDecodeError:
            continue
    return content.decode("utf-8", errors="ignore")


def fetch_url(url: str) -> bytes | None:
    sleep()
    try:
        res = requests.get(url, headers=HEADERS, timeout=30)
        print("status:", res.status_code, url)
        if res.status_code == 200:
            return res.content
        return None
    except Exception as e:
        print("error:", url, e)
        return None


def read_target_race_ids():
    if not TARGET_FILE.exists():
        raise FileNotFoundError(TARGET_FILE)

    race_ids = []
    for line in TARGET_FILE.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        race_ids.append(line)

    return race_ids


def get_or_fetch_target_shutuba_page(race_id: str) -> str | None:
    path = TARGET_RACE_DIR / f"{race_id}_shutuba.html"

    if path.exists() and path.stat().st_size > 0:
        return decode_html(path.read_bytes())

    url = f"https://race.netkeiba.com/race/shutuba.html?race_id={race_id}"
    print("fetch target shutuba:", race_id)

    content = fetch_url(url)
    if content is None:
        return None

    path.write_bytes(content)
    return decode_html(content)


def get_or_fetch_horse_page(horse_id: str) -> str | None:
    path = HORSE_DIR / f"{horse_id}.html"

    if path.exists() and path.stat().st_size > 0:
        return decode_html(path.read_bytes())

    url = f"https://db.netkeiba.com/horse/{horse_id}/"
    print("fetch horse:", horse_id)

    content = fetch_url(url)
    if content is None:
        return None

    path.write_bytes(content)
    return decode_html(content)


def get_or_fetch_db_race_page(race_id: str) -> str | None:
    path = RACE_DIR / f"{race_id}.html"

    if path.exists() and path.stat().st_size > 0:
        return decode_html(path.read_bytes())

    url = f"https://db.netkeiba.com/race/{race_id}/"
    print("fetch db race:", race_id)

    content = fetch_url(url)
    if content is None:
        return None

    path.write_bytes(content)
    return decode_html(content)


def extract_horse_ids_from_target_page(html: str):
    # race.netkeiba.com は /horse/123 や https://db.netkeiba.com/horse/123/ が混ざることがある
    ids = set()

    for m in re.finditer(r"/horse/(\d+)/?", html):
        ids.add(m.group(1))

    # data-horse-id 等の保険
    for m in re.finditer(r"horse_id[\"'=:\s]+(\d+)", html):
        ids.add(m.group(1))

    return sorted(ids)


def extract_past_race_ids_from_horse_page(html: str):
    race_ids = sorted(set(re.findall(r"/race/(\d{12})/", html)), reverse=True)

    filtered = []
    for race_id in race_ids:
        try:
            year = int(race_id[:4])
        except ValueError:
            continue

        if MIN_YEAR <= year <= CURRENT_YEAR:
            filtered.append(race_id)

    return filtered[:MAX_PAST_RACES_PER_HORSE]


def main():
    target_race_ids = read_target_race_ids()
    print("target race ids:", target_race_ids)

    target_horse_ids = set()

    # 1. 2026年対象重賞の出馬表からhorse_idを抽出
    for race_id in target_race_ids:
        html = get_or_fetch_target_shutuba_page(race_id)
        if html is None:
            print("skip target race:", race_id)
            continue

        horse_ids = extract_horse_ids_from_target_page(html)
        print("race:", race_id, "horses:", len(horse_ids))

        if len(horse_ids) == 0:
            print("WARNING: no horse ids found. Check saved HTML:")
            print(TARGET_RACE_DIR / f"{race_id}_shutuba.html")

        for horse_id in horse_ids:
            target_horse_ids.add(horse_id)

    print("target horses:", len(target_horse_ids))

    related_race_ids = set()

    # 2. 各horse_idの馬ページから過去走race_idを抽出
    for horse_id in sorted(target_horse_ids):
        html = get_or_fetch_horse_page(horse_id)
        if html is None:
            continue

        past_race_ids = extract_past_race_ids_from_horse_page(html)
        print("horse:", horse_id, "past races:", len(past_race_ids))

        for race_id in past_race_ids:
            related_race_ids.add(race_id)

    print("related race ids:", len(related_race_ids))

    # 3. 過去走レースHTMLをdb.netkeibaから保存
    for race_id in sorted(related_race_ids, reverse=True):
        get_or_fetch_db_race_page(race_id)

    print("done")
    print("target horses:", len(target_horse_ids))
    print("related races:", len(related_race_ids))


if __name__ == "__main__":
    main()
