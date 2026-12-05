
"""Extract structured ticket information using Pydantic validation."""

import json
import os
import sys
from typing import Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field, ValidationError
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from llm_client import call_llm, reset_recovered_rate_limits
import mock_llm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "data", "raw")
OUTPUT_DIR = os.path.join(ROOT, "outputs")


class TicketRecord(BaseModel):
    """Validated structured information extracted from a support ticket."""

    subscriber_id: Optional[str] = None

    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation",
        "other",
    ]

    urgency: int = Field(ge=1, le=5)

    wants_refund: bool


def show_validation_examples():
    """Demonstrate Pydantic conversion and validation failures."""
    print("\nPydantic validation demonstrations")

    valid = TicketRecord(
        subscriber_id="TP00001",
        category="billing",
        urgency="3",
        wants_refund=True,
    )

    print("String urgency converted to:", valid.urgency)
    print("Urgency type:", type(valid.urgency).__name__)

    invalid_examples = [
        {
            "subscriber_id": "TP00001",
            "category": "billing",
            "urgency": 9,
            "wants_refund": True,
        },
        {
            "subscriber_id": "TP00001",
            "category": "refund",
            "urgency": 3,
            "wants_refund": True,
        },
    ]

    for example in invalid_examples:
        try:
            TicketRecord.model_validate(example)
        except ValidationError as error:
            for item in error.errors():
                print(
                    "Field:",
                    item["loc"],
                    "| Error type:",
                    item["type"],
                )


def langchain_llm(prompt_value):
    """Send LangChain messages to the configured LLM client."""
    messages = []

    for message in prompt_value.to_messages():
        role = {
            "system": "system",
            "human": "user",
            "ai": "assistant",
        }.get(message.type, "user")

        messages.append({
            "role": role,
            "content": str(message.content),
        })

    return call_llm(messages)


def build_extraction_chain():
    """Build a prompt and Pydantic parser chain."""
    parser = PydanticOutputParser(
        pydantic_object=TicketRecord
    )

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "TICKET EXTRACTOR\n"
            "Extract the ticket details into the required JSON structure.\n"
            "Use category other if no supplied category fits.\n"
            "{format_instructions}",
        ),
        ("human", "{ticket_text}"),
    ]).partial(
        format_instructions=parser.get_format_instructions()
    )

    chain = prompt | langchain_llm | parser

    return chain, parser


def extract_one_ticket(chain, parser, ticket_text):
    """Extract one ticket and retry validation failures up to two times."""
    messages = [
        {
            "role": "system",
            "content": (
                "TICKET EXTRACTOR\n"
                + parser.get_format_instructions()
            ),
        },
        {
            "role": "user",
            "content": ticket_text,
        },
    ]

    for attempt in range(1, 4):
        try:
            if attempt == 1:
                record = chain.invoke({
                    "ticket_text": ticket_text
                })
            else:
                reply = call_llm(messages)

                record = parser.parse(reply)

            if isinstance(record, TicketRecord):
                return {
                    "status": "valid",
                    "attempts": attempt,
                    "record": record.model_dump(),
                }

        except Exception as error:
            error_message = str(error)

            if attempt == 3:
                break

            messages.append({
                "role": "assistant",
                "content": (
                    error_message
                    if attempt == 1
                    else reply
                ),
            })

            messages.append({
                "role": "user",
                "content": (
                    "VALIDATION ERROR: "
                    + error_message
                    + "\nPlease return corrected JSON only."
                ),
            })

    return {
        "status": "manual_review",
        "attempts": 3,
        "record": None,
    }


def run_extraction():
    """Process all 150 tickets and save JSON Lines output."""
    show_validation_examples()

    tickets_path = os.path.join(RAW_DIR, "tickets.csv")
    tickets = pd.read_csv(tickets_path).fillna("")

    mock_llm.reset()
    reset_recovered_rate_limits()

    chain, parser = build_extraction_chain()

    output_path = os.path.join(
        OUTPUT_DIR, "ticket_extractions.jsonl"
    )

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    counts = {
        "valid_first_attempt": 0,
        "valid_after_retry": 0,
        "manual_review": 0,
    }

    with open(output_path, "w", encoding="utf-8") as file:
        for _, row in tickets.iterrows():
            ticket_text = str(row["text"]).strip()

            if ticket_text == "...":
                result = {
                    "status": "manual_review",
                    "attempts": 1,
                    "record": None,
                }
            else:
                result = extract_one_ticket(
                    chain,
                    parser,
                    ticket_text,
                )

            if result["status"] == "manual_review":
                counts["manual_review"] += 1
            elif result["attempts"] == 1:
                counts["valid_first_attempt"] += 1
            else:
                counts["valid_after_retry"] += 1

            output = {
                "ticket_id": row["ticket_id"],
                **result,
            }

            file.write(
                json.dumps(output, ensure_ascii=False) + "\n"
            )

    print("\nExtraction results:")
    print(counts)
    print("Saved:", output_path)


if __name__ == "__main__":
    run_extraction()
