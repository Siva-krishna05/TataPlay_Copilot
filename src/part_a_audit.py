
import pandas as pd
from pathlib import Path

# Project's main folder
BASE_DIR = Path(__file__).resolve().parents[1]

# Load raw datasets
subscribers = pd.read_csv(BASE_DIR / "data" / "raw" / "subscribers.csv")
recharges = pd.read_csv(BASE_DIR / "data" / "raw" / "recharges.csv")

# Function to audit a dataset
def audit_dataset(df, name):

    print(f"\n{'=' * 50}")
    print(f"AUDIT: {name}")
    print(f"{'=' * 50}")

    # 1. Dataset dimensions
    print("\nShape:", df.shape)

    # 2. Column data types
    print("\nData Types:")
    print(df.dtypes)

    # 3. Missing values and percentages
    missing = pd.DataFrame({
        "Missing Count": df.isnull().sum(),
        "Missing Percentage": (df.isnull().sum() / len(df)) * 100
    })

    print("\nMissing Values:")
    print(missing)

    # 4. Exact duplicate rows
    print("\nDuplicate Rows:", df.duplicated().sum())


# Audit both datasets
audit_dataset(subscribers, "SUBSCRIBERS")
audit_dataset(recharges, "RECHARGES")
