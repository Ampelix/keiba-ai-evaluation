from pathlib import Path
from bs4 import BeautifulSoup

BASE_DIR = Path(__file__).resolve().parents[1]
path = BASE_DIR / "data" / "raw_html" / "race" / "201608030901.html"

html = path.read_bytes()

text = None
for enc in ["EUC-JP", "cp932", "utf-8"]:
    try:
        text = html.decode(enc)
        print("encoding:", enc)
        break
    except UnicodeDecodeError:
        pass

if text is None:
    text = html.decode("utf-8", errors="ignore")

soup = BeautifulSoup(text, "lxml")

title = soup.find("title")
print("title:", title.get_text(strip=True) if title else "")

table = soup.find("table", class_="race_table_01")
print("race_table_found:", table is not None)

if table:
    headers = []
    for th in table.find_all("th"):
        headers.append(th.get_text(" ", strip=True))

    print("columns:")
    for h in headers:
        print("  -", h)

    rows = table.find_all("tr")
    print("row_count_including_header:", len(rows))
