
"""Shared feature engineering functions for Part B and Part D."""

import pandas as pd


AS_OF_DATE = pd.Timestamp("2026-03-31")


def build_recharge_features(recharge_df):
    """Calculate six-month recharge counts and successful-recharge recency."""

    recharge_df = recharge_df.copy()

    required_columns = {
        "subscriber_id",
        "recharge_date",
        "status",
    }

    missing_columns = required_columns - set(recharge_df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing recharge columns: {sorted(missing_columns)}"
        )

    recharge_df["recharge_date"] = pd.to_datetime(
        recharge_df["recharge_date"],
        errors="coerce",
    )

    recharge_df["status"] = (
        recharge_df["status"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    window_start = AS_OF_DATE - pd.DateOffset(months=6)

    before_snapshot = recharge_df[
        recharge_df["recharge_date"] <= AS_OF_DATE
    ].copy()

    six_months = before_snapshot[
        before_snapshot["recharge_date"] > window_start
    ].copy()

    successful_six_months = six_months[
        six_months["status"] == "success"
    ]

    failed_six_months = six_months[
        six_months["status"] == "failed"
    ]

    success_total = (
        successful_six_months
        .groupby("subscriber_id")
        .size()
        .rename("n_success_6m")
    )

    failed_total = (
        failed_six_months
        .groupby("subscriber_id")
        .size()
        .rename("n_failed_6m")
    )

    all_successful = before_snapshot[
        before_snapshot["status"] == "success"
    ]

    last_success_date = (
        all_successful
        .groupby("subscriber_id")["recharge_date"]
        .max()
    )

    days_since_success = (
        AS_OF_DATE - last_success_date
    ).dt.days.rename("recency_days")

    features = pd.concat(
        [
            success_total,
            failed_total,
            days_since_success,
        ],
        axis=1,
    )

    features = features.reindex(
        columns=[
            "n_success_6m",
            "n_failed_6m",
            "recency_days",
        ]
    )

    return features
