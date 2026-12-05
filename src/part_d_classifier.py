
"""Classify support tickets using weak, zero-shot and few-shot prompts."""

import csv
import os
import sys

import pandas as pd
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from llm_client import call_llm, reset_recovered_rate_limits
import mock_llm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "data", "raw")
OUTPUT_DIR = os.path.join(ROOT, "outputs")

VALID_LABELS = {"billing", "signal", "plan_change", "cancellation"}


def langchain_llm(prompt_value):
    """Convert LangChain messages to the mock chat API format."""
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


def build_chain(system_prompt):
    """Create a LangChain prompt-to-LLM-to-string chain."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{ticket}"),
    ])

    return prompt | langchain_llm | StrOutputParser()


def load_few_shot_examples():
    """Read the 13 labelled examples from the supplied CSV."""
    path = os.path.join(RAW_DIR, "few_shot_examples.csv")
    examples = pd.read_csv(path)

    lines = []

    for _, row in examples.iterrows():
        lines.append(
            f"Ticket: {row['text']}\n"
            f"Category: {row['label']}"
        )

    return "\n\n".join(lines)


def classify_tickets():
    """Run all three classification prompts and save the results."""
    tickets_path = os.path.join(RAW_DIR, "tickets.csv")
    tickets = pd.read_csv(tickets_path)

    tickets = tickets[tickets["text"].astype(str).str.strip() != "..."].copy()

    weak_prompt = (
        "TICKET CLASSIFIER. Classify the ticket."
    )

    strong_prompt = """
TICKET CLASSIFIER

You are a customer-support ticket classification assistant.

Classify the customer's ticket into exactly one of these four categories:
billing
signal
plan_change
cancellation

Choose the category that best represents the customer's main request.
Do not create new labels.
Respond with only the category label. Do not explain your answer.
""".strip()

    examples = load_few_shot_examples()

    few_shot_prompt = (
        strong_prompt
        + "\n\nHere are labelled examples. Follow their exact format:\n\n"
        + examples
    )

    prompts = {
        "weak": weak_prompt,
        "zero_shot": strong_prompt,
        "few_shot": few_shot_prompt,
    }

    results = tickets[["ticket_id", "true_category"]].copy()
    report = {}

    for prompt_name, system_prompt in prompts.items():
        print(f"\nRunning {prompt_name} classification...")

        mock_llm.reset()
        reset_recovered_rate_limits()

        chain = build_chain(system_prompt)

        predictions = []

        for _, row in tickets.iterrows():
            prediction = chain.invoke({
                "ticket": str(row["text"])
            })

            predictions.append(prediction.strip().lower())

        results[prompt_name] = predictions

        valid_count = sum(
            prediction in VALID_LABELS
            for prediction in predictions
        )

        correct_count = sum(
            prediction == actual
            for prediction, actual in zip(
                predictions, tickets["true_category"]
            )
        )

        accuracy = correct_count / len(tickets) * 100

        from llm_client import RECOVERED_RATE_LIMITS

        report[prompt_name] = {
            "valid_labels": valid_count,
            "correct": correct_count,
            "accuracy_percent": round(accuracy, 2),
            "recovered_rate_limits": RECOVERED_RATE_LIMITS,
        }

        print(report[prompt_name])

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    output_path = os.path.join(
        OUTPUT_DIR, "ticket_classification.csv"
    )

    results = results[
        ["ticket_id", "true_category", "zero_shot", "few_shot"]
    ]

    results.to_csv(output_path, index=False)

    print("\nFour few-shot mistakes:")

    mistakes = results[
        results["few_shot"] != results["true_category"]
    ]

    print(mistakes.to_string(index=False))

    print("\nSaved:", output_path)

    return report


if __name__ == "__main__":
    classify_tickets()
