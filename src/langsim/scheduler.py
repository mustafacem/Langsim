"""Epoch loop joining world, population, policies, OASIS, and checkpoints.

An epoch runs as a batch, not as a sequence of independent episodes: all
speakers are queried concurrently, every resulting post is published in a
single `env.step`, then all listeners are queried concurrently and their
comments and likes are published in one step each. OASIS refreshes its
recommendation table once per step, so batching turns three refreshes per
episode into three per epoch — the difference between a run that takes hours
and one that takes minutes.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from random import Random
from typing import Any

from .config import RunConfig
from .evolution import EvolutionLog
from .language import LanguageValidator, word_complexity
from .metrics import InteractionEvent, Metrics
from .oasis_layer import OasisSocialLayer
from .openrouter import BudgetExhausted, ChatClient, DailyQuotaExhausted
from .policies import ListenerPolicy, SpeakerPolicy
from .population import Example, Population
from .report import write_report
from .world import Episode, World


logger = logging.getLogger("langsim.scheduler")

FEED_LIMIT = 6
CHECKPOINT_NAME = "checkpoint.json"


class ChannelSaturated(RuntimeError):
    """Every model in the pool has been failing back-to-back.

    A transient 429 is retried by the OpenRouter client's own backoff; if
    channel errors keep coming after that, the cause is almost always a
    daily free-tier quota, which retrying cannot fix within a session.
    """


@dataclass
class _Turn:
    """One planned interaction, filled in as the epoch's phases run."""

    sender_id: int
    listener_id: int
    episode: Episode
    sender_model: str
    listener_model: str
    utterance: str | None = None
    speaker_valid: bool = False
    speaker_reason: str | None = None
    speaker_retries: int = 0
    speaker_channel_error: bool = False
    mutated: bool = False
    parent_form: str | None = None
    post_id: int | None = None
    choice: str | None = None
    listener_valid: bool = False
    listener_retries: int = 0
    success: bool = False
    homonym_of: str | None = None
    novel: bool = False
    energy_delta: float = 0.0


class SimulationRunner:
    def __init__(
        self,
        config: RunConfig,
        client: ChatClient,
        run_directory: Path,
        model_pool: tuple[str, ...],
    ) -> None:
        self.config = config
        self.client = client
        self.run_directory = run_directory
        self.model_pool = model_pool
        self.rng = Random(config.seed)
        self.world = World(self.rng, config)
        self.population = Population(config)
        self.validator = LanguageValidator()
        self.speaker = SpeakerPolicy(client, self.validator)
        self.listener = ListenerPolicy(client)
        self.metrics = Metrics(run_directory)
        self.evolution = EvolutionLog(self.validator)
        self.start_epoch = 0
        self.session = 0
        self._post_examples: dict[int, Example] = {}
        self._consecutive_channel_errors = 0
        # Tolerance before declaring the pool dead. A single-model pool behind a
        # bursty upstream rate limit can produce a dozen consecutive failures
        # and then recover, so the floor is set well above that; the breaker is
        # meant to catch an exhausted quota, not a provider hiccup.
        self._channel_error_limit = max(30, 6 * len(model_pool))
        self._semaphore = asyncio.Semaphore(config.concurrency)

    # -- resume ------------------------------------------------------------

    @classmethod
    def resume(
        cls, client: ChatClient, run_directory: Path, model_pool: tuple[str, ...]
    ) -> "SimulationRunner":
        state = json.loads((run_directory / CHECKPOINT_NAME).read_text(encoding="utf-8"))
        config = RunConfig.from_json(state["config"])
        runner = cls(config, client, run_directory, model_pool)
        runner.world.restore_state(state["world"])
        runner.population.restore_state(state["population"])
        runner.evolution.restore_state(state["evolution"])
        runner.rng.setstate(_rng_state_from_json(state["rng"]))
        runner.start_epoch = int(state["epoch_completed"]) + 1
        runner.session = int(state["session"]) + 1
        runner.metrics.load_existing()
        return runner

    # -- main loop ---------------------------------------------------------

    async def run(self) -> dict[str, Any]:
        db_name = "oasis.db" if self.session == 0 else f"oasis-{self.session}.db"
        social = OasisSocialLayer(
            self.run_directory, self.config.population_size, db_name=db_name
        )
        await social.start(self.population.social_edges())
        stopped = False
        stop_reason: str | None = None
        epoch = self.start_epoch - 1
        try:
            for epoch in range(self.start_epoch, self.config.epochs):
                try:
                    await self._run_epoch(epoch, social)
                except BudgetExhausted:
                    stopped, stop_reason = True, "budget_exhausted"
                except DailyQuotaExhausted as error:
                    logger.error("%s", error)
                    stopped, stop_reason = True, "daily_quota_exhausted"
                except ChannelSaturated as error:
                    logger.error("%s", error)
                    stopped, stop_reason = True, "channel_saturated"

                self._diffuse_feeds(social)
                ecology = self.world.advance_epoch(epoch)
                demography = self.population.epoch_update(epoch, self.rng)
                for record in ecology:
                    self.evolution.note(epoch, record["type"], **{
                        k: v for k, v in record.items() if k not in {"epoch", "type"}
                    })
                for record in demography:
                    self.evolution.note(epoch, "agent_replaced", **{
                        k: v for k, v in record.items() if k != "epoch"
                    })
                self.evolution.snapshot(epoch, self.population, self.world.active_count)
                self._append_records("ecology.jsonl", ecology)
                self._append_records("demography.jsonl", demography)
                self._write_checkpoint(epoch)
                logger.info(
                    "epoch %d done: %d interactions logged", epoch, len(self.metrics.events)
                )
                if stopped:
                    break
        finally:
            await social.close()
            summary = self.metrics.write(self._config_record())
            self.evolution.write(self.run_directory, max(epoch, 0))
            write_report(self.run_directory, self.config, summary)
        summary["stopped_early"] = stopped
        summary["stop_reason"] = stop_reason
        return summary

    async def _run_epoch(self, epoch: int, social: OasisSocialLayer) -> None:
        turns = self._plan_turns()

        await self._phase_speak(turns)
        published = [t for t in turns if t.speaker_valid and t.utterance]
        await self._phase_publish(published, social)

        answerable = [t for t in published if t.post_id is not None]
        await self._phase_listen(answerable)
        await self._phase_react(answerable, social)

        for turn in turns:
            self._settle(turn, epoch)

    def _plan_turns(self) -> list[_Turn]:
        turns: list[_Turn] = []
        for _ in range(self.config.episodes_per_epoch):
            sender_id, listener_id = self.population.choose_pair(self.rng)
            turns.append(
                _Turn(
                    sender_id=sender_id,
                    listener_id=listener_id,
                    episode=self.world.next_episode(),
                    sender_model=self._model_for(self.population[sender_id].community),
                    listener_model=self._model_for(
                        self.population[listener_id].community
                    ),
                )
            )
        return turns

    async def _phase_speak(self, turns: list[_Turn]) -> None:
        # Each speaker gets its own RNG stream so concurrent prompt shuffling
        # stays reproducible from the run seed.
        seeds = [self.rng.randrange(2**32) for _ in turns]
        # Under the broadcast intervention every speaker is shown its
        # community's shared convention table, computed once per epoch so it is
        # a slowly-updated public record rather than a per-utterance oracle.
        boards: dict[int, dict[str, str]] = {}
        if self.config.broadcast_conventions:
            boards = {
                community: self.population.convention_board(community)
                for community in {a.community for a in self.population.agents.values()}
            }

        async def one(turn: _Turn, seed: int) -> None:
            board = boards.get(self.population[turn.sender_id].community) if boards else None
            async with self._semaphore:
                decision = await self.speaker.produce_async(
                    self.population[turn.sender_id],
                    turn.episode,
                    turn.sender_model,
                    Random(seed),
                    board=board,
                )
            turn.utterance = decision.utterance
            turn.speaker_valid = decision.valid
            turn.speaker_reason = decision.reason
            turn.speaker_retries = decision.retries
            turn.speaker_channel_error = decision.channel_error

        await asyncio.gather(*(one(t, s) for t, s in zip(turns, seeds)))

        for turn in turns:
            if turn.speaker_valid and turn.utterance:
                if self.rng.random() < self.config.mutation_rate:
                    parent = turn.utterance
                    mutated = self.validator.mutate(parent, self.rng)
                    if mutated != parent:
                        turn.utterance = mutated
                        turn.mutated = True
                        turn.parent_form = parent

    async def _phase_publish(self, turns: list[_Turn], social: OasisSocialLayer) -> None:
        if not turns:
            return
        by_agent: dict[int, list[str]] = {}
        for turn in turns:
            by_agent.setdefault(turn.sender_id, []).append(turn.utterance or "")
        await social.publish_batch(by_agent)
        assigned = social.resolve_post_ids(by_agent)
        counters: dict[int, int] = {}
        for turn in turns:
            index = counters.get(turn.sender_id, 0)
            counters[turn.sender_id] = index + 1
            ids = assigned.get(turn.sender_id, [])
            turn.post_id = ids[index] if index < len(ids) else None

    async def _phase_listen(self, turns: list[_Turn]) -> None:
        async def one(turn: _Turn) -> None:
            async with self._semaphore:
                decision = await self.listener.choose_async(
                    self.population[turn.listener_id],
                    turn.episode,
                    turn.utterance or "",
                    turn.listener_model,
                )
            turn.choice = decision.choice
            turn.listener_valid = decision.valid
            turn.listener_retries = decision.retries
            turn.success = decision.valid and decision.choice == turn.episode.target_choice

        await asyncio.gather(*(one(turn) for turn in turns))

    async def _phase_react(self, turns: list[_Turn], social: OasisSocialLayer) -> None:
        merged_comments: dict[int, list[tuple[int, str]]] = {}
        for turn in turns:
            if turn.listener_valid and turn.post_id is not None:
                merged_comments.setdefault(turn.listener_id, []).append(
                    (turn.post_id, turn.choice or "c?")
                )
        if merged_comments:
            await social.comment_batch(merged_comments)
        likes: dict[int, list[int]] = {}
        for turn in turns:
            if turn.success and turn.post_id is not None:
                likes.setdefault(turn.listener_id, []).append(turn.post_id)
        if likes:
            await social.like_batch(likes)

    def _settle(self, turn: _Turn, epoch: int) -> None:
        sender = self.population[turn.sender_id]
        listener = self.population[turn.listener_id]
        if turn.speaker_valid and turn.utterance and turn.post_id is not None:
            meaning = turn.episode.target_signature
            turn.homonym_of = self.population.is_homonym(
                sender.community, turn.utterance, meaning
            )
            # Novelty is judged against the convention that stood *before* this
            # interaction was recorded, so a first coinage is not itself novel.
            turn.novel = self.population.novelty(sender.community, turn.utterance, meaning)
            example = Example(
                meaning=meaning,
                utterance=turn.utterance,
                success=turn.success,
                speaker_id=turn.sender_id,
                epoch=epoch,
                kind=turn.episode.kind,
            )
            turn.energy_delta = self.population.record_interaction(
                turn.sender_id,
                turn.listener_id,
                example,
                turn.success,
                evidence=turn.listener_valid,
                homonym_of=turn.homonym_of,
                novel=turn.novel,
            )
            if turn.listener_valid:
                self._post_examples[turn.post_id] = example
            self.evolution.observe_utterance(
                form=turn.utterance,
                epoch=epoch,
                speaker_id=turn.sender_id,
                community=sender.community,
                meaning=turn.episode.target_signature,
                success=turn.success,
                parent=turn.parent_form,
            )

        self.metrics.add(
            InteractionEvent(
                epoch=epoch,
                kind=turn.episode.kind,
                sender_id=turn.sender_id,
                listener_id=turn.listener_id,
                sender_community=sender.community,
                listener_community=listener.community,
                sender_model=turn.sender_model,
                listener_model=turn.listener_model,
                meaning=turn.episode.target_signature,
                utterance=turn.utterance,
                utterance_valid=turn.speaker_valid,
                utterance_reason=turn.speaker_reason,
                speaker_retries=turn.speaker_retries,
                mutated=turn.mutated,
                choice=turn.choice,
                target_choice=turn.episode.target_choice,
                listener_valid=turn.listener_valid,
                listener_retries=turn.listener_retries,
                clean_channel=turn.speaker_valid and turn.listener_valid,
                success=turn.success,
                chance=round(1.0 / len(turn.episode.candidates), 4),
                post_id=turn.post_id,
                energy_delta_sender=round(turn.energy_delta, 4),
                homonym_of=turn.homonym_of,
                word_complexity=round(
                    word_complexity(turn.utterance, self.validator), 3
                )
                if turn.utterance
                else None,
                novel=turn.novel,
            )
        )
        self._track_channel_health(
            speaker_failed=turn.speaker_channel_error,
            listener_failed=turn.speaker_valid and not turn.listener_valid,
        )

    def _track_channel_health(self, speaker_failed: bool, listener_failed: bool) -> None:
        if speaker_failed or listener_failed:
            self._consecutive_channel_errors += 1
        else:
            self._consecutive_channel_errors = 0
        if self._consecutive_channel_errors >= self._channel_error_limit:
            count = self._consecutive_channel_errors
            raise ChannelSaturated(
                f"{count} consecutive channel errors across the model pool "
                f"{self.model_pool}; stopping and checkpointing rather than "
                "spending the remaining budget on calls that cannot succeed."
            )

    def _diffuse_feeds(self, social: OasisSocialLayer) -> None:
        """Expose each agent to what OASIS's recommender shows it."""
        for agent_id, agent in self.population.agents.items():
            for post_id, _, _ in social.feed(agent_id, limit=FEED_LIMIT):
                example = self._post_examples.get(post_id)
                if example is not None and example.speaker_id != agent_id:
                    agent.observe(example, self.config.memory_examples)

    def _model_for(self, community: int) -> str:
        return self.model_pool[community % len(self.model_pool)]

    # -- persistence -------------------------------------------------------

    def _config_record(self) -> dict[str, Any]:
        record = self.config.as_json()
        record["model_pool"] = list(self.model_pool)
        return record

    def _write_checkpoint(self, epoch_completed: int) -> None:
        state = {
            "config": self.config.as_json(),
            "epoch_completed": epoch_completed,
            "session": self.session,
            "world": self.world.to_state(),
            "population": self.population.to_state(),
            "evolution": self.evolution.to_state(),
            "rng": _rng_state_to_json(self.rng.getstate()),
        }
        (self.run_directory / CHECKPOINT_NAME).write_text(
            json.dumps(state) + "\n", encoding="utf-8"
        )

    def _append_records(self, name: str, records: list[dict[str, Any]]) -> None:
        if not records:
            return
        with (self.run_directory / name).open("a", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, sort_keys=True) + "\n")


def _rng_state_to_json(state: Any) -> Any:
    version, internal, gauss = state
    return [version, list(internal), gauss]


def _rng_state_from_json(state: Any) -> Any:
    version, internal, gauss = state
    return (version, tuple(internal), gauss)
