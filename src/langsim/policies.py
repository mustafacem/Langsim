"""LLM speaker/listener policies behind the public language boundary."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from random import Random

from .language import LanguageValidator
from .openrouter import BudgetExhausted, ChatClient, DailyQuotaExhausted, OpenRouterError
from .parsing import extract_choice, extract_utterance
from .population import Agent
from .world import Episode


logger = logging.getLogger("langsim.policies")

SPEAKER_MAX_TOKENS = 160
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

    def prompt(
        self,
        agent: Agent,
        episode: Episode,
        rng: Random,
        board: dict[str, str] | None = None,
    ) -> list[dict[str, str]]:
        syllables = self.validator.sample_syllables(rng)
        # Worked examples must be built from the syllabary actually shown, and
        # spelled out syllable-by-syllable. A hand-written example that does
        # not itself validate teaches models to produce rejected words: an
        # earlier fixed example cost a third of all utterances.
        examples = self._examples(syllables, rng)
        system = (
            "You are a speaker in a repeated cooperative reference game played "
            "in an invented language.\n"
            "WORD FORMATION: build each word by joining 1-3 syllables from this "
            f"syllabary, with no spaces inside a word: {' '.join(syllables)}\n"
            f"An utterance is {self.validator.min_words}-{self.validator.max_words} "
            f"such words separated by single spaces. Valid examples: {examples}\n"
            "Every syllable you use must appear in the list above; a word made "
            "of anything else is rejected, and so is any real English word.\n"
            "THE ONE RULE THAT WINS: one meaning, one form. Reuse the proven "
            "form for this exact meaning; never reuse a form listed as taken by "
            "another meaning. A form that names several meanings is worthless "
            "because your partner cannot tell them apart.\n"
            "Related meanings may share a syllable to mark what they share, but "
            "each distinct meaning needs its own distinguishable word.\n"
            'Reply with exactly one JSON object: {"utterance": "..."}.'
        )
        user = (
            f"Secret target meaning: [{episode.sender_observation()}] "
            f"(task type: {episode.kind}).\n"
            f"{agent.render_context(episode.target_signature, board=board)}\n"
            "Give the public utterance now."
        )
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    def _examples(self, syllables: list[str], rng: Random) -> str:
        """Two worked examples drawn from the syllables shown in this prompt."""
        picks: list[str] = []
        for size in (2, 3):
            parts = [rng.choice(syllables) for _ in range(size)]
            word = "".join(parts)
            if self.validator.validate(word).accepted:
                picks.append(f"'{word}' (= {' + '.join(parts)})")
        return "; ".join(picks) if picks else "'" + syllables[0] + "'"

    def produce(
        self,
        agent: Agent,
        episode: Episode,
        model: str,
        rng: Random,
        board: dict[str, str] | None = None,
    ) -> UtteranceDecision:
        messages = self.prompt(agent, episode, rng, board=board)
        reminder = (
            "That reply was not usable. Reply with only "
            '{"utterance": "..."} where the words are built from the syllabary.'
        )
        retries = 0
        candidate: str | None = None
        validation = self.validator.validate(None)
        for attempt in range(2):
            try:
                response = self.client.complete(messages, model, SPEAKER_MAX_TOKENS)
            except (BudgetExhausted, DailyQuotaExhausted):
                raise
            except OpenRouterError as error:
                logger.warning("speaker call failed for %s: %s", model, error)
                return UtteranceDecision(None, False, "model_error", True, retries)
            candidate = extract_utterance(
                response, self.validator, self.validator.max_words
            )
            validation = self.validator.validate(candidate)
            if validation.accepted:
                return UtteranceDecision(validation.utterance, True, None, False, retries)
            if attempt == 0:
                retries += 1
                messages = messages + [{"role": "user", "content": reminder}]
        reason = validation.reason if candidate is not None else "unparseable"
        return UtteranceDecision(None, False, reason, True, retries)

    async def produce_async(
        self,
        agent: Agent,
        episode: Episode,
        model: str,
        rng: Random,
        board: dict[str, str] | None = None,
    ) -> UtteranceDecision:
        return await asyncio.to_thread(self.produce, agent, episode, model, rng, board)


class ListenerPolicy:
    def __init__(self, client: ChatClient) -> None:
        self.client = client

    def choose(
        self, agent: Agent, episode: Episode, utterance: str, model: str
    ) -> ChoiceDecision:
        count = len(episode.candidates)
        system = (
            "You are a listener in a repeated cooperative reference game played "
            "in an invented language. Words are built from syllables; meanings "
            "that share syllables are often related. Match the message against "
            "the form-meaning pairs you have already seen before guessing. "
            'Reply with exactly one JSON object: {"choice": "cN"} where cN is one of '
            + ", ".join(f"c{index}" for index in range(count))
            + "."
        )
        user = (
            f"Public message: [{utterance}] (task type: {episode.kind}).\n"
            f"Candidate meanings: {episode.receiver_observation()}\n"
            f"{agent.render_context(episode.target_signature)}\n"
            "Choose now."
        )
        reminder = (
            'That reply was not usable. Reply with only {"choice": "cN"}.'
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

    async def choose_async(
        self, agent: Agent, episode: Episode, utterance: str, model: str
    ) -> ChoiceDecision:
        return await asyncio.to_thread(self.choose, agent, episode, utterance, model)
