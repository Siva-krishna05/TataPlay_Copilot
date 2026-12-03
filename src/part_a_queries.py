
import pandas as pd
import sqlite3
from pathlib import Path

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

DB_PATH = BASE_DIR / "data" / "tataplay.db"
SQL_PATH = BASE_DIR / "sql" / "queries.sql"

# --------------------------------------------------
# 2. CONNECT TO DATABASE
# --------------------------------------------------

connection = sqlite3.connect(DB_PATH)


# --------------------------------------------------
# 3. READ SQL FILE
# --------------------------------------------------

with open(SQL_PATH, "r", encoding="utf-8") as file:
    sql_content = file.read()

queries = [
    query.strip()
    for query in sql_content.split(";")
    if query.strip()
]


# --------------------------------------------------
# 4. EXECUTE QUERIES
# --------------------------------------------------

for index, query in enumerate(queries, start=1):

    print("\n" + "=" * 60)
    print(f"QUERY {index} RESULTS")
    print("=" * 60)

    result = pd.read_sql_query(
        query,
        connection
    )

    print(result.to_string(index=False))

    if index == 1:
        # Verify Q1 using pandas groupby
        subscribers = pd.read_sql_query(
            "SELECT * FROM subscribers",
            connection
        )

        recharges = pd.read_sql_query(
            """
            SELECT *
            FROM recharges
            WHERE status = 'success'
            """,
            connection
        )

        plans = pd.read_sql_query(
            "SELECT * FROM plans",
            connection
        )

        merged = (
            recharges
            .merge(
                subscribers[["subscriber_id", "plan_id"]],
                on="subscriber_id"
            )
            .merge(
                plans[["plan_id", "plan_name"]],
                on="plan_id"
            )
        )

        pandas_check = (
            merged.groupby("plan_name")
            .agg(
                total_revenue=("amount_inr", "sum"),
                average_revenue=("amount_inr", "mean"),
                unique_subscribers=("subscriber_id", "nunique")
            )
            .sort_values(
                "total_revenue",
                ascending=False
            )
        )

        print("\nPandas GROUPBY verification:")
        print(pandas_check)


# --------------------------------------------------
# 5. EXTRA Q3 CHECK: NUMBER OF TOP RANKED PEOPLE
# --------------------------------------------------

q3 = pd.read_sql_query(
    queries[2],
    connection
)

print("\nNumber of subscribers with RANK = 1 per city:")

print(
    q3[q3["revenue_rank"] == 1]
    .groupby("city")
    .size()
)

print("\nKolkata first four rows:")

print(
    q3[q3["city"] == "Kolkata"]
    .head(4)
    .to_string(index=False)
)


# --------------------------------------------------
# 6. CLOSE CONNECTION
# --------------------------------------------------

connection.close()

print("\nAll SQL queries executed successfully!")
