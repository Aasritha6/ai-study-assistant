"""Groq client and helpers for getting JSON back from the model."""
from __future__ import annotations

import json
import os
import re

from groq import Groq

MODEL = "openai/gpt-oss-120b"
MAX_TOKENS = 4000  # covers the model's reasoning as well as its answer


def get_api_key() -> str:
    key = os.getenv("GROQ_API_KEY", "")
    if not key:
        try:  # Streamlit Cloud keeps it in st.secrets
            import streamlit as st

            key = st.secrets.get("GROQ_API_KEY", "")
        except Exception:  # noqa: BLE001 - no secrets file locally is fine
            key = ""
    return key


def complete(prompt: str, system: str = "You are a helpful study assistant.", temperature: float = 0.4) -> str:
    key = get_api_key()
    if not key:
        raise RuntimeError("GROQ_API_KEY is not set. Put it in .env or .streamlit/secrets.toml.")
    response = Groq(api_key=key).chat.completions.create(
        model=MODEL,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=MAX_TOKENS,
    )
    text = response.choices[0].message.content
    if not text:
        raise RuntimeError("The model returned an empty answer. Try again.")
    return text


def extract_json_list(raw: str) -> list:
    """Models often wrap JSON in ```json fences or add a sentence before it.
    Take the outermost [...] and parse that."""
    start, end = raw.find("["), raw.rfind("]")
    if start == -1 or end <= start:
        raise ValueError("no JSON list in model output")
    data = json.loads(re.sub(r",\s*([\]}])", r"\1", raw[start : end + 1]))  # tolerate trailing commas
    if not isinstance(data, list):
        raise ValueError("expected a JSON list")
    return data


def valid_questions(items: list) -> list[dict]:
    """Drops malformed MCQs instead of crashing mid-quiz."""
    good = []
    for q in items:
        if not isinstance(q, dict):
            continue
        opts = q.get("options")
        if (
            isinstance(q.get("question"), str)
            and isinstance(opts, dict)
            and set(opts) == {"A", "B", "C", "D"}
            and q.get("answer") in opts
        ):
            q.setdefault("topic", "General")
            q.setdefault("explanation", "")
            good.append(q)
    return good


def valid_flashcards(items: list) -> list[dict]:
    return [c for c in items if isinstance(c, dict) and c.get("question") and c.get("answer")]
