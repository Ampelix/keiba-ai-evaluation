from pathlib import Path
from bs4 import BeautifulSoup

path = Path("data/raw_html/race/201608030901.html")
html = path.read_bytes()

for enc in ["EUC-JP", "cp932", "utf-8"]:
    try:
        text = html.decode(enc)
        break
    except UnicodeDecodeError:
        pass

soup = BeautifulSoup(text, "lxml")
table = soup.find("table", class_="race_table_01")

rows = table.find_all("tr")
header = [th.get_text("", strip=True).replace("\n", "") for th in rows[0].find_all("th")]

print("headers:")
for i, h in enumerate(header):
    print(i, h)

print()
print("first 5 rows:")
for tr in rows[1:6]:
    cells = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
    print(cells)
