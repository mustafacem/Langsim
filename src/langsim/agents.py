"""LLM policies whose public outputs pass through the language boundary."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from .culture import AgentCulture
from .language import LanguageValidator
from .openrouter import ChatClient, OpenRouterError
from .world import ReferenceTrial


@dataclass(frozen=True)
class UtteranceDecision:
    utterance: str | None
    valid: bool
    reason: str | None


@dataclass(frozen=True)
class ChoiceDecision:
    choice: str | None
    valid: bool


class ConstrainedSpeaker:
    def __init__(self, client: ChatClient, model: str, validator: LanguageValidator) -> None:
        self.client = client
        self.model = model
        self.validator = validator

    def produce(
        self,
        agent: AgentCulture,
        trial: ReferenceTrial,
        model: str | None = None,
        max_tokens: int = 96,
    ) -> UtteranceDecision:
        messages = [
            {
                "role": "system",
                "content": (
                    "You are participating in a repeated reference game. You may reason privately, "
                    "but your public message must be a compact invented-language utterance. "
                    "Return exactly one JSON object with one key, utterance. Do not add Markdown "
                    "or explanation. The value must contain one to eight space-separated tokens from "
                    f"this closed inventory only: {', '.join(sorted(self.validator.tokens))}."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Your target is [{trial.sender_observation()}].\n"
                    "These are public examples from past games; outcomes marked 1 succeeded.\n"
                    f"{agent.render_examples()}\n"
                    "If a successful example has the same target, reuse its message exactly. "
                    "Otherwise coin a concise distinct utterance. Create the best useful public utterance now."
                ),
            },
        ]
        try:
            response = self.client.complete(
                messages, model or self.model, max_tokens=max_tokens
            )
        except OpenRouterError:
            return UtteranceDecision(None, False, "model_error")
        try:
            payload = _parse_object(response)
            candidate = payload.get("utterance")
        except (ValueError, json.JSONDecodeError, TypeError):
            return UtteranceDecision(None, False, "invalid_model_json")
        validation = self.validator.validate(candidate)
        return UtteranceDecision(validation.utterance, validation.accepted, validation.reason)


class Listener:
    def __init__(self, client: ChatClient, model: str) -> None:
        self.client = client
        self.model = model

    def choose(
        self,
        agent: AgentCulture,
        trial: ReferenceTrial,
        utterance: str,
        model: str | None = None,
        max_tokens: int = 64,
    ) -> ChoiceDecision:
        messages = [
            {
                "role": "system",
                "content": (
                    "You are receiving an invented-language message in a reference game. "
                    "Return exactly one JSON object with one key, choice. Its value must be one of "
                    + ", ".join(f'\"c{index}\"' for index in range(len(trial.candidates)))
                    + ". Do not include explanation."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Public message: [{utterance}]\n"
                    f"Candidate meanings: {trial.receiver_observation()}\n"
                    "Public examples available to you:\n"
                    f"{agent.render_examples()}\n"
                    "Treat successful examples as reliable lexical evidence before choosing."
                ),
            },
        ]
        try:
            response = self.client.complete(
                messages, model or self.model, max_tokens=max_tokens
            )
            choice = _parse_object(response).get("choice")
        except (OpenRouterError, ValueError, json.JSONDecodeError, TypeError):
            return ChoiceDecision(None, False)
        valid_choices = {f"c{index}" for index in range(len(trial.candidates))}
        return ChoiceDecision(choice, isinstance(choice, str) and choice in valid_choices)


def _parse_object(text: str) -> dict[str, Any]:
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
