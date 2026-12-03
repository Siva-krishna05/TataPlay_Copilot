
import pandas as pd
import sqlite3
from pathlib import Path

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

CLEAN_DIR = BASE_DIR / "data" / "clean"
DB_PATH = BASE_DIR / "data" / "tataplay.db"

DB_PATH.parent.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD CLEAN DATA
# --------------------------------------------------

subscribers = pd.read_csv(CLEAN_DIR / "subscribers.csv")
recharges = pd.read_csv(CLEAN_DIR / "recharges.csv")
plans = pd.read_csv(CLEAN_DIR / "plans.csv")

# Convert date column to datetime
recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"]
)


# --------------------------------------------------
# 3. CREATE SQLITE DATABASE
# --------------------------------------------------

connection = sqlite3.connect(DB_PATH)


# --------------------------------------------------
# 4. STORE DATAFRAMES AS TABLES
# --------------------------------------------------

subscribers.to_sql(
    "subscribers",
    connection,
    if_exists="replace",
    index=False
)

recharges.to_sql(
    "recharges",
    connection,
    if_exists="replace",
    index=False
)

plans.to_sql(
    "plans",
    connection,
    if_exists="replace",
    index=False
)


# --------------------------------------------------
# 5. VERIFY DATABASE
# --------------------------------------------------

cursor = connection.cursor()

tables = cursor.execute(
    """
    SELECT name
    FROM sqlite_master
    WHERE type = 'table'
    """
).fetchall()

print("=" * 50)
print("SQLITE DATABASE CREATED")
print("=" * 50)

for table in tables:
    table_name = table[0]

    count = cursor.execute(
        f"SELECT COUNT(*) FROM {table_name}"
    ).fetchone()[0]

    print(f"{table_name}: {count} rows")

connection.close()

print("\nDatabase saved at:", DB_PATH)
