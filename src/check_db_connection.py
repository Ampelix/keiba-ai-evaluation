import os
from sqlalchemy import create_engine, text
from dotenv import load_dotenv

load_dotenv()

DB_URL = os.getenv("DATABASE_URL")

if not DB_URL:
    raise RuntimeError("DATABASE_URL is not set")

engine = create_engine(DB_URL, future=True)

print("DB_URL loaded")

with engine.begin() as conn:
    try:
        race_count = conn.execute(text("""
            select count(*) from jv_race_metadata
        """)).scalar_one()
    except Exception:
        race_count = conn.execute(text("""
            select count(*) from raw_race_results
        """)).scalar_one()

print("DB connection OK")
print("race_count:", race_count)

try:
    with engine.begin() as conn:
        result = conn.execute(text("""
            select
              count(*) as entry_count,
              count(distinct horse_id) as horse_count
            from v_entries
        """)).mappings().one()

    print("entry_count:", result["entry_count"])
    print("horse_count:", result["horse_count"])

except Exception as e:
    print("v_entries check skipped:", e)
