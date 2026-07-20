"""LLM speaker/listener policies behind the public language boundary."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from random import Random

from .language import LanguageValidator
from .openrouter import BudgetExhausted, ChatClient, DailyQuotaExhausted, OpenRouterError
from .parsing import extract_choice, extract_utterance
from .population import Agent
from .world import Episode


logger = logging.getLogger("langsim.policies")

SPEAKER_MAX_TOKENS = 128
LISTENER_MAX_TOKENS = 96


@dataclass(frozen=True)
class UtteranceDecision:
    utterance: str | None
    valid: bool
    reason: str | None
    channel_error: bool
    retries: int


@dataclass(frozen=True)
class ChoiceDecision:
    choice: str | None
    valid: bool
    channel_error: bool
    retries: int


class SpeakerPolicy:
    def __init__(self, client: ChatClient, validator: LanguageValidator) -> None:
        self.client = client
        self.validator = validator

    def produce(
        self, agent: Agent, episode: Episode, model: str, rng: Random
    ) -> UtteranceDecision:
        # The inventory is shown in a per-call shuffled order: a stable sorted
        # listing taught earlier models to echo its prefix for every meaning.
        inventory = list(self.validator.tokens)
        rng.shuffle(inventory)
        system = (
            "You are a speaker in a repeated cooperative reference game. Your "
            "public message must be an invented-language utterance of "
            f"{self.validator.min_tokens} to {self.validator.max_tokens} "
            "space-separated tokens, each drawn only from this inventory "
            f"(order is arbitrary): {' '.join(inventory)}. "
            "Consistency wins the game: if your evidence shows a proven form for "
            "this exact meaning, repeat it exactly. Otherwise coin a short new "
            "utterance that you could reuse for this meaning forever, and that "
            "differs clearly from forms proven for other meanings. "
            'Reply with exactly one JSON object: {"utterance": "..."}.'
        )
        user = (
            f"Secret target meaning: [{episode.sender_observation()}] "
            f"(task type: {episode.kind}).\n"
            "Your public evidence so far:\n"
            f"{agent.render_context()}\n"
            "Produce the public utterance now."
        )
        reminder = (
            "Your previous reply was not a valid utterance. Reply with only "
            '{"utterance": "..."} using inventory tokens.'
        )
        retries = 0
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        for attempt in range(2):
            try:
                response = self.client.complete(messages, model, SPEAKER_MAX_TOKENS)
            except (BudgetExhausted, DailyQuotaExhausted):
                raise
            except OpenRouterError as error:
                logger.warning("speaker call failed for %s: %s", model, error)
                return UtteranceDecision(None, False, "model_error", True, retries)
            candidate = extract_utterance(
                response, self.validator.tokens, self.validator.max_tokens
            )
            validation = self.validator.validate(candidate)
            if validation.accepted:
                return UtteranceDecision(
                    validation.utterance, True, None, False, retries
                )
            if attempt == 0:
                retries += 1
                messages = messages + [{"role": "user", "content": reminder}]
        reason = validation.reason if candidate is not None else "unparseable"
        return UtteranceDecision(None, False, reason, True, retries)


class ListenerPolicy:
    def __init__(self, client: ChatClient) -> None:
        self.client = client

    def choose(
        self, agent: Agent, episode: Episode, utterance: str, model: str
    ) -> ChoiceDecision:
        count = len(episode.candidates)
        system = (
            "You are a listener in a repeated cooperative reference game played "
            "in an invented language. Treat proven form-meaning pairs in your "
            "evidence as reliable lexical knowledge; match the message against "
            "them before guessing. Reply with exactly one JSON object: "
            '{"choice": "cN"} where cN is one of '
            + ", ".join(f"c{index}" for index in range(count))
            + "."
        )
        user = (
            f"Public message: [{utterance}] (task type: {episode.kind}).\n"
            f"Candidate meanings: {episode.receiver_observation()}\n"
            "Your public evidence so far:\n"
            f"{agent.render_context()}\n"
            "Choose now."
        )
        reminder = (
            'Your previous reply was not a valid choice. Reply with only {"choice": "cN"}.'
        )
        retries = 0
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        for attempt in range(2):
            try:
                response = self.client.complete(messages, model, LISTENER_MAX_TOKENS)
            except (BudgetExhausted, DailyQuotaExhausted):
                raise
            except OpenRouterError as error:
                logger.warning("listener call failed for %s: %s", model, error)
                return ChoiceDecision(None, False, True, retries)
            choice = extract_choice(response, count)
            if choice is not None:
                return ChoiceDecision(choice, True, False, retries)
            if attempt == 0:
                retries += 1
                messages = messages + [{"role": "user", "content": reminder}]
        return ChoiceDecision(None, False, True, retries)
