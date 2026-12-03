
import pandas as pd
from pathlib import Path
import shutil

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

RAW_DIR = BASE_DIR / "data" / "raw"
CLEAN_DIR = BASE_DIR / "data" / "clean"

CLEAN_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD RAW DATA
# --------------------------------------------------

subscribers = pd.read_csv(RAW_DIR / "subscribers.csv")
recharges = pd.read_csv(RAW_DIR / "recharges.csv")

print("=" * 60)
print("PART A - DATA CLEANING")
print("=" * 60)

print("Original subscribers:", subscribers.shape)
print("Original recharges:", recharges.shape)


# --------------------------------------------------
# 3. CLEAN SUBSCRIBERS
# --------------------------------------------------

# Remove exact duplicate rows
before = len(subscribers)

subscribers = subscribers.drop_duplicates()

print("\nSubscriber duplicates removed:", before - len(subscribers))


# Convert age to numeric
subscribers["age"] = pd.to_numeric(
    subscribers["age"],
    errors="coerce"
)

# Replace impossible ages with missing values
invalid_age = (
    (subscribers["age"] < 10) |
    (subscribers["age"] > 100)
)

invalid_age_count = invalid_age.sum()

subscribers.loc[invalid_age, "age"] = pd.NA

print("Impossible ages converted to missing:", invalid_age_count)


# Standardize city names
city_mapping = {
    "chennai": "Chennai",
    "madras": "Chennai",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
    "pune": "Pune",
    "kolkata": "Kolkata",
    "calcutta": "Kolkata"
}

subscribers["city"] = (
    subscribers["city"]
    .astype("string")
    .str.strip()
    .str.lower()
    .map(city_mapping)
)

# Standardize auto-renew values
auto_mapping = {
    "yes": "Yes",
    "y": "Yes",
    "no": "No",
    "n": "No"
}

subscribers["auto_renew"] = (
    subscribers["auto_renew"]
    .astype("string")
    .str.strip()
    .str.lower()
    .map(auto_mapping)
)

# Clean payment mode whitespace
subscribers["payment_mode"] = (
    subscribers["payment_mode"]
    .replace(r"^\s*$", pd.NA, regex=True)
)

subscribers["payment_mode"] = (
    subscribers["payment_mode"].str.strip()
)

# Save cleaned subscribers
subscribers.to_csv(
    CLEAN_DIR / "subscribers.csv",
    index=False
)


# --------------------------------------------------
# 4. CLEAN RECHARGES
# --------------------------------------------------

# Remove exact duplicate recharge rows
before = len(recharges)

recharges = recharges.drop_duplicates()

print("\nRecharge duplicates removed:", before - len(recharges))


# Remove recharge rows belonging to unknown subscribers
valid_ids = set(subscribers["subscriber_id"])

before = len(recharges)

recharges = recharges[
    recharges["subscriber_id"].isin(valid_ids)
].copy()

print("Invalid subscriber recharge rows removed:", before - len(recharges))


# Standardize recharge status
recharges["status"] = (
    recharges["status"]
    .astype("string")
    .str.strip()
    .str.lower()
)


# Convert recharge amounts to numeric
# Preserve original values to identify non-plain numbers
amount_text = (
    recharges["amount_inr"]
    .astype("string")
    .str.strip()
)

# Identify values that contain only numeric characters
plain_numeric = amount_text.str.fullmatch(
    r"\d+(?:\.\d+)?"
)

# Convert plain numeric values
recharges["amount_inr"] = pd.to_numeric(
    amount_text.where(plain_numeric),
    errors="coerce"
)

# Rebuild invalid amounts using subscriber monthly recharge
monthly_amounts = subscribers.set_index(
    "subscriber_id"
)["monthly_recharge_inr"]

missing_amount = recharges["amount_inr"].isna()

rebuild_count = missing_amount.sum()

recharges.loc[missing_amount, "amount_inr"] = (
    recharges.loc[missing_amount, "subscriber_id"]
    .map(monthly_amounts)
)

print("Recharge amounts rebuilt:", rebuild_count)


# Parse recharge dates
recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"],
    errors="coerce"
).dt.strftime("%Y-%m-%d")


# Save cleaned recharges
recharges.to_csv(
    CLEAN_DIR / "recharges.csv",
    index=False
)


# --------------------------------------------------
# 5. COPY PLANS WITHOUT CHANGES
# --------------------------------------------------

shutil.copy2(
    RAW_DIR / "plans.csv",
    CLEAN_DIR / "plans.csv"
)


# --------------------------------------------------
# 6. FINAL VALIDATION
# --------------------------------------------------

print("\n" + "=" * 60)
print("CLEANING COMPLETED")
print("=" * 60)

print("\nCleaned subscribers:", subscribers.shape)
print("Cleaned recharges:", recharges.shape)

print("\nCity counts:")
print(subscribers["city"].value_counts())

print("\nAuto-renew counts:")
print(subscribers["auto_renew"].value_counts())

print("\nAge missing:", subscribers["age"].isna().sum())
print("Payment mode missing:", subscribers["payment_mode"].isna().sum())

print("\nRecharge status counts:")
print(recharges["status"].value_counts())

print(
    "\nSuccessful recharge total:",
    recharges.loc[
        recharges["status"] == "success",
        "amount_inr"
    ].sum()
)

print("\nClean files saved successfully!")
