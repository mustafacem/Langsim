"""Tolerant extraction of structured answers from model text.

Channel reliability is a measurement precondition here: a parse failure must
be rare and, when it happens, recorded as a channel error rather than as a
communication failure. JSON is preferred but never required.
"""

from __future__ import annotations

import json
import re
from typing import Any


def parse_json_object(text: str) -> dict[str, Any]:
    """Find a JSON object without saving a model's raw response.

    Some providers preface the answer with prose that itself contains braces.
    Scan candidates rather than assuming the first brace starts the payload.
    """
    decoder = json.JSONDecoder()
    for start, character in enumerate(text):
        if character != "{":
            continue
        try:
            payload, _ = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            return payload
    raise ValueError("No JSON object in model response")


def extract_utterance(text: str, validator: Any, max_words: int) -> str | None:
    """Best-effort recovery of a well-formed utterance from model text.

    Preference order: a JSON `utterance` value, then the first line whose
    words the validator accepts outright. Prose lines fail validation, so
    English cannot leak through this path.
    """
    try:
        candidate = parse_json_object(text).get("utterance")
        if isinstance(candidate, str) and candidate.strip():
            return candidate
    except ValueError:
        pass
    for line in text.splitlines():
        words = re.findall(r"[a-z]+", line.lower())
        if not 1 <= len(words) <= max_words:
            continue
        candidate = " ".join(words)
        if validator.validate(candidate).accepted:
            return candidate
    return None


def extract_choice(text: str, choice_count: int) -> str | None:
    """Recover a candidate choice such as `c2` from model text."""
    valid = {f"c{index}" for index in range(choice_count)}
    try:
        candidate = parse_json_object(text).get("choice")
        if isinstance(candidate, str) and candidate.strip().lower() in valid:
            return candidate.strip().lower()
    except ValueError:
        pass
    matches = re.findall(r"\bc([0-9]+)\b", text.lower())
    for match in matches:
        candidate = f"c{match}"
        if candidate in valid:
            return candidate
    return None
