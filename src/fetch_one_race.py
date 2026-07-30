import time
from pathlib import Path

import requests

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw_html" / "race"
RAW_DIR.mkdir(parents=True, exist_ok=True)

race_id = "201608030901"
url = f"https://db.netkeiba.com/race/{race_id}/"
save_path = RAW_DIR / f"{race_id}.html"

headers = {
    "User-Agent": "Mozilla/5.0 personal research crawler"
}

if save_path.exists() and save_path.stat().st_size > 0:
    print(f"already exists: {save_path}")
else:
    print(f"fetch: {url}")
    time.sleep(3)
    res = requests.get(url, headers=headers, timeout=30)
    print("status:", res.status_code)
    res.raise_for_status()
    save_path.write_bytes(res.content)
    print(f"saved: {save_path}")
