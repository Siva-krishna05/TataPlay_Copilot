
"""Reliable client for the supplied offline mock LLM and optional live API."""

import os
import sys
import time
import warnings

# Get the project root directory (parent of src)
PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

# Add project root to Python's module search path
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Now Python can find mock_llm.py in the project root
import mock_llm

BASE_DELAY = 0.05
MODEL = "openai/gpt-4o-mini"
LIVE_URL = "https://openrouter.ai/api/v1/chat/completions"

RECOVERED_RATE_LIMITS = 0


BASE_DELAY = 0.05
MODEL = "openai/gpt-4o-mini"
LIVE_URL = "https://openrouter.ai/api/v1/chat/completions"

# Count successful recoveries from HTTP 429 responses.
RECOVERED_RATE_LIMITS = 0


def call_llm(messages, temperature=0.0, max_tokens=300):
    """
    Send chat messages to the offline mock or configured live endpoint.

    Retries HTTP 429 responses at most three times. Other errors are raised
    immediately. Returns the assistant response text on HTTP 200.
    """
    global RECOVERED_RATE_LIMITS

    mode = os.getenv("LLM_MODE", "mock").lower()

    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    if mode == "live":
        import requests

        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError(
                "LLM_MODE=live requires OPENROUTER_API_KEY in environment."
            )

        url = os.getenv("LLM_BASE_URL", LIVE_URL)
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://localhost",
            "X-Title": "Tata Play Support Copilot",
        }
        post_function = requests.post
    else:
        url = mock_llm.URL
        headers = {
            "Authorization": "Bearer offline-token",
            "Content-Type": "application/json",
        }
        post_function = mock_llm.post

    for retry_number in range(4):
        response = post_function(url, headers=headers, json=payload)

        if response.status_code == 200:
            data = response.json()
            choice = data["choices"][0]
            finish_reason = choice.get("finish_reason")

            if finish_reason == "length":
                warnings.warn(
                    "LLM response was truncated because max_tokens was reached.",
                    RuntimeWarning,
                )

            return choice["message"]["content"].strip()

        if response.status_code == 429:
            if retry_number == 3:
                raise RuntimeError(
                    "LLM rate limit persisted after 3 retries."
                )

            RECOVERED_RATE_LIMITS += 1
            delay = BASE_DELAY * (2 ** retry_number)
            time.sleep(delay)
            continue

        try:
            error_data = response.json()
            error_message = error_data.get("error", {}).get(
                "message", "Unknown API error"
            )
        except (ValueError, AttributeError):
            error_message = getattr(response, "text", "Unknown API error")

        if response.status_code == 400:
            raise RuntimeError(f"Bad request (400): {error_message}")

        if response.status_code == 401:
            raise RuntimeError(f"Unauthorized (401): {error_message}")

        if response.status_code == 404:
            raise RuntimeError(f"Endpoint not found (404): {error_message}")

        raise RuntimeError(
            f"Unexpected LLM HTTP error {response.status_code}: "
            f"{error_message}"
        )

    raise RuntimeError("LLM request failed unexpectedly.")


def reset_recovered_rate_limits():
    """Reset the local counter of recovered rate-limit responses."""
    global RECOVERED_RATE_LIMITS
    RECOVERED_RATE_LIMITS = 0
