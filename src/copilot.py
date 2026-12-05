
"""Generate validated retention briefs for priority subscribers."""

import os
import sys
import json
import sqlite3

import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ValidationError
from langchain_core.output_parsers import PydanticOutputParser

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from features import build_recharge_features
from part_d_rag import build_vector_store, retrieve
from llm_client import call_llm, reset_recovered_rate_limits

import mock_llm


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DB_PATH = ROOT / "data" / "tataplay.db"

OUTPUT_DIR = ROOT / "outputs"

PRIORITY_PATH = OUTPUT_DIR / "retention_priority.csv"
SEGMENTS_PATH = OUTPUT_DIR / "segments.csv"
MODEL_PATH = OUTPUT_DIR / "churn_model.joblib"

OUTPUT_PATH = OUTPUT_DIR / "retention_briefs.jsonl"

AS_OF_DATE = pd.Timestamp("2026-03-31")


# --------------------------------------------------
# 2. MODEL FEATURES
# --------------------------------------------------

NUMBER_COLUMNS = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
]

CATEGORY_COLUMNS = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew",
]

MODEL_INPUTS = NUMBER_COLUMNS + CATEGORY_COLUMNS


# --------------------------------------------------
# 3. POLICY FILES
# --------------------------------------------------

POLICY_FILES = [
    "cancellation_policy.txt",
    "plan_change_policy.txt",
    "recharge_and_refund_policy.txt",
    "retention_offers_policy.txt",
    "technical_support_policy.txt",
]


# --------------------------------------------------
# 4. PYDANTIC MODEL
# --------------------------------------------------

class RetentionBrief(BaseModel):
    """Validate the generated retention brief."""

    subscriber_id: str

    risk_band: Literal[
        "High",
        "Medium",
        "Low",
    ]

    recommended_action: str

    policy_source: str


PARSER = PydanticOutputParser(
    pydantic_object=RetentionBrief
)


# --------------------------------------------------
# 5. LOAD INPUT FILES
# --------------------------------------------------

def load_priority_subscribers():
    """Load the 15 priority subscribers from Part C."""

    if not PRIORITY_PATH.exists():
        raise FileNotFoundError(
            f"Missing file: {PRIORITY_PATH}"
        )

    priority_df = pd.read_csv(PRIORITY_PATH)

    required = {
        "subscriber_id",
        "churn_probability",
    }

    missing = required - set(priority_df.columns)

    if missing:
        raise ValueError(
            f"Missing columns in retention_priority.csv: {missing}"
        )

    if len(priority_df) != 15:
        raise ValueError(
            f"Expected 15 priority subscribers, found {len(priority_df)}"
        )

    return priority_df


def load_segments():
    """Load subscriber segment assignments from Part C."""

    if not SEGMENTS_PATH.exists():
        raise FileNotFoundError(
            f"Missing file: {SEGMENTS_PATH}"
        )

    segments_df = pd.read_csv(SEGMENTS_PATH)

    if "subscriber_id" not in segments_df.columns:
        raise ValueError(
            "segments.csv must contain subscriber_id."
        )

    possible_segment_columns = [
        "segment_name",
        "segment",
        "cluster_name",
        "assigned_segment",
    ]

    segment_column = next(
        (
            column
            for column in possible_segment_columns
            if column in segments_df.columns
        ),
        None,
    )

    if segment_column is None:
        raise ValueError(
            "Could not find a segment-name column in segments.csv. "
            f"Available columns: {segments_df.columns.tolist()}"
        )

    return segments_df.set_index(
        "subscriber_id"
    )[segment_column].to_dict()


# --------------------------------------------------
# 6. DATABASE CONNECTION
# --------------------------------------------------

def get_subscriber_and_recharge_data(subscriber_id):
    """Read one subscriber and their recharge history using SQL."""

    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"Database not found: {DB_PATH}"
        )

    connection = sqlite3.connect(DB_PATH)

    try:
        subscriber_df = pd.read_sql_query(
            """
            SELECT *
            FROM subscribers
            WHERE subscriber_id = ?
            """,
            connection,
            params=(subscriber_id,),
        )

        recharge_df = pd.read_sql_query(
            """
            SELECT
                subscriber_id,
                recharge_date,
                status
            FROM recharges
            WHERE subscriber_id = ?
            """,
            connection,
            params=(subscriber_id,),
        )

    finally:
        connection.close()

    if subscriber_df.empty:
        raise ValueError(
            f"Subscriber {subscriber_id} not found in database."
        )

    return subscriber_df, recharge_df


# --------------------------------------------------
# 7. BUILD THE COMPLETE FEATURE ROW
# --------------------------------------------------

def build_subscriber_feature_row(subscriber_id):
    """Build one subscriber's model input using the shared Part B function."""

    subscriber_df, recharge_df = (
        get_subscriber_and_recharge_data(subscriber_id)
    )

    # Use exactly the same feature engineering as Part B.
    recharge_features = build_recharge_features(
        recharge_df
    )

    # Include subscribers with no recharge records.
    recharge_features = recharge_features.reindex(
        [subscriber_id]
    )

    recharge_features["n_success_6m"] = (
        recharge_features["n_success_6m"].fillna(0)
    )

    recharge_features["n_failed_6m"] = (
        recharge_features["n_failed_6m"].fillna(0)
    )

    # Merge subscriber data and recharge features.
    subscriber_df = subscriber_df.set_index(
        "subscriber_id"
    )

    feature_df = subscriber_df.join(
        recharge_features,
        how="left",
    )

    # Convert Python None values to proper NaN values.
    feature_df = feature_df.replace(
        {None: np.nan}
    )

    # Ensure all model inputs exist.
    missing_columns = [
        column
        for column in MODEL_INPUTS
        if column not in feature_df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing model input columns: {missing_columns}"
        )

    feature_df = feature_df[MODEL_INPUTS].copy()

    # Convert numerical features.
    for column in NUMBER_COLUMNS:
        feature_df[column] = pd.to_numeric(
            feature_df[column],
            errors="coerce",
        )

    return feature_df


# --------------------------------------------------
# 8. RESCORE SUBSCRIBER WITH THE SAVED MODEL
# --------------------------------------------------

def verify_churn_probability(
    subscriber_id,
    stored_probability,
    model,
):
    """Rescore the subscriber and compare against Part C probability."""

    feature_df = build_subscriber_feature_row(
        subscriber_id
    )

    model_probability = float(
        model.predict_proba(feature_df)[0][1]
    )

    stored_probability = float(
        stored_probability
    )

    if round(model_probability, 4) != round(
        stored_probability, 4
    ):
        raise ValueError(
            f"Probability mismatch for {subscriber_id}: "
            f"stored={stored_probability:.4f}, "
            f"model={model_probability:.4f}"
        )

    return model_probability, feature_df


# --------------------------------------------------
# 9. DETERMINE RISK BAND
# --------------------------------------------------

def determine_risk_band(probability):
    """Convert churn probability into a risk category."""

    if probability >= 0.40:
        return "High"

    if probability >= 0.20:
        return "Medium"

    return "Low"


# --------------------------------------------------
# 10. GET SUBSCRIBER FACTS
# --------------------------------------------------

def get_subscriber_facts(
    subscriber_id,
    probability,
    feature_df,
    segment_name,
):
    """Prepare the subscriber facts required for the retention brief."""

    risk_band = determine_risk_band(
        probability
    )

    tenure = feature_df.iloc[0]["tenure_months"]

    failed_recharges = feature_df.iloc[0]["n_failed_6m"]

    # Convert pandas values safely into integers.
    tenure = int(tenure) if pd.notna(tenure) else 0

    failed_recharges = (
        int(failed_recharges)
        if pd.notna(failed_recharges)
        else 0
    )

    return {
        "subscriber_id": str(subscriber_id),
        "risk_band": risk_band,
        "tenure_months": tenure,
        "failed_recharges_6m": failed_recharges,
        "segment": str(segment_name),
    }


# --------------------------------------------------
# 11. BUILD THE POLICY RETRIEVAL QUERY
# --------------------------------------------------

def retrieve_policy_context(collection, facts):
    """Retrieve the three most relevant policy chunks."""

    query = (
        "retention offer for a "
        f"{facts['risk_band']} risk subscriber with "
        f"{facts['tenure_months']} months tenure and "
        f"{facts['failed_recharges_6m']} failed recharges"
    )

    retrieved = retrieve(
        collection,
        query,
        k=3,
    )

    if not retrieved:
        raise ValueError(
            f"No policy context retrieved for {facts['subscriber_id']}"
        )

    return retrieved


def format_policy_context(retrieved):
    """Format the retrieved policy chunks using their source filenames."""

    parts = []

    for item in retrieved:
        parts.append(
            f"[{item['source']}]\n{item['text']}"
        )

    return "\n\n".join(parts)


# --------------------------------------------------
# 12. BUILD THE EXACT USER MESSAGE
# --------------------------------------------------

def build_user_message(facts, retrieved):
    """Build the required FACTS and POLICY CONTEXT message."""

    context = format_policy_context(
        retrieved
    )

    user_message = (
        "FACTS:\n"
        f"subscriber_id: {facts['subscriber_id']}\n"
        f"risk_band: {facts['risk_band']}\n"
        f"tenure_months: {int(facts['tenure_months'])}\n"
        f"failed_recharges_6m: {int(facts['failed_recharges_6m'])}\n"
        f"segment: {facts['segment']}\n"
        "\n"
        "POLICY CONTEXT:\n"
        f"{context}"
    )

    return user_message


# --------------------------------------------------
# 13. CHECK BUSINESS RULE CONSISTENCY
# --------------------------------------------------

def validate_action_consistency(brief, facts):
    """Check that the recommended action follows the retention rules."""

    action = brief.recommended_action.strip().lower()

    risk_band = facts["risk_band"]

    tenure = facts["tenure_months"]

    failed = facts["failed_recharges_6m"]

    if risk_band == "High" and failed >= 3:

        valid = (
            "auto-renew" in action
            and (
                "grace" in action
                or "7-day" in action
                or "7 day" in action
            )
        )

    elif risk_band == "High" and tenure >= 12:

        valid = (
    ("15%" in action or "15 percent" in action)
    and "loyalty" in action
)

    elif risk_band == "High":

        valid = (
            "free add-on" in action
            or "free add on" in action
        ) and (
            "2 months" in action
            or "two months" in action
        )

    else:

        valid = (
            "no retention offer" in action
        )

    if not valid:
        raise ValueError(
            "Recommended action does not follow the retention policy "
            f"for risk={risk_band}, tenure={tenure}, failed={failed}. "
            f"Received action: {brief.recommended_action}"
        )


# --------------------------------------------------
# 14. CONVERT LANGCHAIN MESSAGE TO LLM MESSAGE
# --------------------------------------------------

def convert_messages(messages):
    """Convert LangChain messages into the LLM client's message format."""

    converted = []

    for message in messages:

        role = {
            "system": "system",
            "human": "user",
            "ai": "assistant",
        }.get(message.type, "user")

        converted.append({
            "role": role,
            "content": str(message.content),
        })

    return converted


# --------------------------------------------------
# 15. GENERATE AND VALIDATE ONE RETENTION BRIEF
# --------------------------------------------------

def generate_retention_brief(facts, retrieved):
    """Generate a retention brief and retry invalid responses up to twice."""

    system_prompt = """
RETENTION BRIEF

You are a customer retention assistant.

Generate exactly one JSON object and nothing else.

The JSON object must contain these fields:
- subscriber_id
- risk_band
- recommended_action
- policy_source

Rules:
1. Use only the supplied POLICY CONTEXT.
2. Do not invent policy rules or offers.
3. subscriber_id must exactly match the FACTS section.
4. risk_band must exactly match the FACTS section.
5. policy_source must be retention_offers_policy.txt.
6. Follow the retention rules in the policy context:
   - High risk with 3 or more failed recharges:
     auto-renew setup call and 7-day grace extension.
   - Otherwise, High risk with at least 12 months tenure:
     15 percent loyalty discount on the next 3 recharges.
   - Otherwise, High risk:
     free add-on pack for 2 months.
   - Medium or Low risk:
     No retention offer applies.

Return valid JSON only.
""".strip()

    user_prompt = build_user_message(
        facts,
        retrieved,
    )

    messages = [
        {
            "role": "system",
            "content": system_prompt,
        },
        {
            "role": "user",
            "content": user_prompt,
        },
    ]

    attempts = 0
    last_error = None

    # Initial attempt + maximum two retries.
    for attempt in range(3):

        attempts += 1

        try:
            raw_reply = call_llm(
                messages,
                temperature=0.0,
                max_tokens=500,
            )

            brief = PARSER.parse(
                raw_reply
            )

            # Consistency check 1.
            if brief.subscriber_id != facts["subscriber_id"]:
                raise ValueError(
                    "Returned subscriber_id does not match input."
                )

            # Consistency check 2.
            if brief.risk_band != facts["risk_band"]:
                raise ValueError(
                    "Returned risk_band does not match input."
                )

            # Consistency check 3.
            if brief.policy_source not in POLICY_FILES:
                raise ValueError(
                    "Returned policy_source is not a valid policy file."
                )

            if brief.policy_source != "retention_offers_policy.txt":
                raise ValueError(
                    "Retention brief must use retention_offers_policy.txt."
                )

            # Consistency check 4.
            validate_action_consistency(
                brief,
                facts,
            )

            return {
                "status": "valid",
                "attempts": attempts,
                "brief": brief,
                "error": None,
            }

        except Exception as error:

            last_error = str(error)

            if attempt == 2:
                break

            # Append the failed response and validation feedback.
            if "raw_reply" in locals():
                messages.append({
                    "role": "assistant",
                    "content": raw_reply,
                })

            messages.append({
                "role": "user",
                "content": (
                    "VALIDATION ERROR:\n"
                    + last_error
                    + "\nPlease correct the JSON response."
                ),
            })

    return {
        "status": "manual_review",
        "attempts": attempts,
        "brief": None,
        "error": last_error,
    }


# --------------------------------------------------
# 16. PROCESS ALL PRIORITY SUBSCRIBERS
# --------------------------------------------------

def run_copilot():
    """Generate and save validated briefs for all 15 priority subscribers."""

    print("\n" + "=" * 60)
    print("PART D - RETENTION BRIEF COPILOT")
    print("=" * 60)

    # Load Part C files.
    priority_df = load_priority_subscribers()

    segment_map = load_segments()

    # Load Part B model.
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Churn model not found: {MODEL_PATH}"
        )

    model = joblib.load(
        MODEL_PATH
    )

    # Build the Part D policy vector store.
    collection = build_vector_store(
        size=400,
        overlap=60,
    )

    # Reset mock state before the 15 brief-generation run.
    mock_llm.reset()
    reset_recovered_rate_limits()

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True,
    )

    output_records = []

    for index, row in priority_df.iterrows():

        subscriber_id = str(
            row["subscriber_id"]
        )

        print(
            f"\nProcessing {index + 1}/{len(priority_df)}: "
            f"{subscriber_id}"
        )

        stored_probability = float(
            row["churn_probability"]
        )

        if subscriber_id not in segment_map:
            raise ValueError(
                f"Segment missing for subscriber {subscriber_id}"
            )

        segment_name = segment_map[
            subscriber_id
        ]

        # Rescore with Part B model and verify Part C probability.
        model_probability, feature_df = (
            verify_churn_probability(
                subscriber_id,
                stored_probability,
                model,
            )
        )

        risk_band = determine_risk_band(
            model_probability
        )

        # Build subscriber facts.
        facts = get_subscriber_facts(
            subscriber_id,
            model_probability,
            feature_df,
            segment_name,
        )

        # Verify risk band is based on the stored probability.
        if facts["risk_band"] != risk_band:
            raise ValueError(
                f"Risk band mismatch for {subscriber_id}"
            )

        # Retrieve policy context.
        retrieved = retrieve_policy_context(
            collection,
            facts,
        )

        # Generate and validate brief.
        result = generate_retention_brief(
            facts,
            retrieved,
        )

        record = {
            "subscriber_id": subscriber_id,
            "status": result["status"],
            "attempts": result["attempts"],
            "churn_probability": round(
                model_probability,
                4,
            ),
            "facts": facts,
            "brief": (
                result["brief"].model_dump()
                if result["brief"] is not None
                else None
            ),
            "error": result["error"],
        }

        output_records.append(
            record
        )

        print("Risk band:", risk_band)
        print("Status:", result["status"])
        print("Attempts:", result["attempts"])

        if result["brief"] is not None:
            print(
                "Recommended action:",
                result["brief"].recommended_action,
            )

    # Save one JSON object per line.
    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8",
    ) as file:

        for record in output_records:
            file.write(
                json.dumps(record, ensure_ascii=False)
                + "\n"
            )

    return output_records


# --------------------------------------------------
# 17. PRINT FINAL EVALUATION
# --------------------------------------------------

def print_copilot_summary(records):
    """Print brief validity, risk-band and recommended-action counts."""

    valid_records = [
        record
        for record in records
        if record["status"] == "valid"
    ]

    failed_records = [
        record
        for record in records
        if record["status"] == "manual_review"
    ]

    print("\n" + "=" * 60)
    print("RETENTION BRIEF SUMMARY")
    print("=" * 60)

    print("Total subscribers:", len(records))
    print("Valid briefs:", len(valid_records))
    print("Manual review:", len(failed_records))

    risk_counts = {}

    action_counts = {}

    for record in valid_records:

        brief = record["brief"]

        risk = brief["risk_band"]

        action = brief["recommended_action"]

        risk_counts[risk] = (
            risk_counts.get(risk, 0) + 1
        )

        action_counts[action] = (
            action_counts.get(action, 0) + 1
        )

    print("\nRisk-band counts:")

    for risk, count in sorted(risk_counts.items()):
        print(f"{risk}: {count}")

    print("\nRecommended-action counts:")

    for action, count in action_counts.items():
        print(f"{action}: {count}")

    print("\nSaved output:", OUTPUT_PATH)

    print("=" * 60)


# --------------------------------------------------
# 18. MAIN
# --------------------------------------------------

def main():
    """Run the retention copilot workflow."""

    records = run_copilot()

    print_copilot_summary(
        records
    )

    print("\nRetention Copilot execution completed.")


if __name__ == "__main__":
    main()
