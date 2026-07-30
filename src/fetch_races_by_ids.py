import time
import random
from pathlib import Path

import requests

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw_html" / "race"
RAW_DIR.mkdir(parents=True, exist_ok=True)

race_ids = [f"2016080309{i:02d}" for i in range(1, 13)]

headers = {
    "User-Agent": "Mozilla/5.0 personal research crawler"
}

for race_id in race_ids:
    url = f"https://db.netkeiba.com/race/{race_id}/"
    save_path = RAW_DIR / f"{race_id}.html"

    if save_path.exists() and save_path.stat().st_size > 0:
        print("skip:", race_id)
        continue

    print("fetch:", race_id, url)

    try:
        time.sleep(3 + random.uniform(0.5, 2.0))
        res = requests.get(url, headers=headers, timeout=30)
        print("status:", res.status_code)

        if res.status_code == 200:
            save_path.write_bytes(res.content)
            print("saved:", save_path)
        else:
            print("failed:", race_id, res.status_code)

    except Exception as e:
        print("error:", race_id, e)
