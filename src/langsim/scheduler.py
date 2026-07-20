"""Epoch loop joining world, population, policies, OASIS, and checkpoints."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from random import Random
from typing import Any

from .config import RunConfig
from .language import LanguageValidator
from .metrics import InteractionEvent, Metrics
from .oasis_layer import OasisSocialLayer
from .openrouter import BudgetExhausted, ChatClient, DailyQuotaExhausted
from .policies import ListenerPolicy, SpeakerPolicy
from .population import Example, Population
from .report import write_report
from .world import World


logger = logging.getLogger("langsim.scheduler")

FEED_LIMIT = 6

CHECKPOINT_NAME = "checkpoint.json"


class ChannelSaturated(RuntimeError):
    """Every model in the pool has been failing back-to-back.

    A transient 429 is retried by the OpenRouter client's own backoff; if
    channel errors keep coming after that, the cause is almost always a
    daily free-tier quota, which retrying cannot fix within a session. This
    stops the run instead of silently spending the rest of the episode
    budget on backoff delays that produce no data (as happened in a run
    where 216 of 360 episodes were burned this way after quota exhaustion).
    """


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
        self.start_epoch = 0
        self.session = 0
        # Maps a published OASIS post to its cultural example so that feed
        # exposure can turn recommendations into observed evidence.
        self._post_examples: dict[int, Example] = {}
        self._consecutive_channel_errors = 0
        # Every pool model would need to have just failed, twice over, before
        # this trips; an occasional bad episode must not stop a healthy run.
        self._channel_error_limit = max(6, 3 * len(model_pool))

    # -- resume ------------------------------------------------------------

    @classmethod
    def resume(
        cls, client: ChatClient, run_directory: Path, model_pool: tuple[str, ...]
    ) -> "SimulationRunner":
        state = json.loads(
            (run_directory / CHECKPOINT_NAME).read_text(encoding="utf-8")
        )
        config = RunConfig.from_json(state["config"])
        runner = cls(config, client, run_directory, model_pool)
        runner.world.restore_state(state["world"])
        runner.population.restore_state(state["population"])
        runner.rng.setstate(_rng_state_from_json(state["rng"]))
        runner.start_epoch = int(state["epoch_completed"]) + 1
        runner.session = int(state["session"]) + 1
        runner.metrics.load_existing()
        return runner

    # -- main loop ---------------------------------------------------------

    async def run(self) -> dict[str, Any]:
        # Each session (initial run or resume) gets its own OASIS database:
        # re-running sign-up against an existing db would duplicate users.
        db_name = "oasis.db" if self.session == 0 else f"oasis-{self.session}.db"
        social = OasisSocialLayer(
            self.run_directory, self.config.population_size, db_name=db_name
        )
        await social.start(self.population.social_edges())
        stopped = False
        stop_reason: str | None = None
        try:
            for epoch in range(self.start_epoch, self.config.epochs):
                for _ in range(self.config.episodes_per_epoch):
                    try:
                        await self._run_episode(epoch, social)
                    except BudgetExhausted:
                        stopped, stop_reason = True, "budget_exhausted"
                        break
                    except DailyQuotaExhausted as error:
                        logger.error("%s", error)
                        stopped, stop_reason = True, "daily_quota_exhausted"
                        break
                    except ChannelSaturated as error:
                        logger.error("%s", error)
                        stopped, stop_reason = True, "channel_saturated"
                        break
                self._diffuse_feeds(social)
                ecology = self.world.advance_epoch(epoch)
                demography = self.population.epoch_update(epoch, self.rng)
                self._append_records("ecology.jsonl", ecology)
                self._append_records("demography.jsonl", demography)
                self._write_checkpoint(epoch)
                if stopped:
                    break
        finally:
            await social.close()
            summary = self.metrics.write(self._config_record())
            write_report(self.run_directory, self.config, summary)
        summary["stopped_early"] = stopped
        summary["stop_reason"] = stop_reason
        return summary

    async def _run_episode(self, epoch: int, social: OasisSocialLayer) -> None:
        sender_id, listener_id = self.population.choose_pair(self.rng)
        sender = self.population[sender_id]
        listener = self.population[listener_id]
        sender_model = self._model_for(sender.community)
        listener_model = self._model_for(listener.community)
        episode = self.world.next_episode()

        decision = await asyncio.to_thread(
            self.speaker.produce, sender, episode, sender_model, self.rng
        )
        utterance = decision.utterance
        mutated = False
        post_id: int | None = None
        choice: str | None = None
        listener_valid = False
        listener_retries = 0
        success = False
        energy_delta = 0.0

        if decision.valid and utterance:
            if self.rng.random() < self.config.mutation_rate:
                utterance = self.validator.mutate(utterance, self.rng)
                mutated = True
            post_id = await social.publish(sender_id, utterance)
            listener_decision = await asyncio.to_thread(
                self.listener.choose, listener, episode, utterance, listener_model
            )
            choice = listener_decision.choice
            listener_valid = listener_decision.valid
            listener_retries = listener_decision.retries
            success = listener_valid and choice == episode.target_choice
            example = Example(
                meaning=episode.target_signature,
                utterance=utterance,
                success=success,
                speaker_id=sender_id,
                epoch=epoch,
                kind=episode.kind,
            )
            energy_delta = self.population.record_interaction(
                sender_id, listener_id, example, success, evidence=listener_valid
            )
            if listener_valid:
                self._post_examples[post_id] = example
                await social.comment(listener_id, post_id, choice or "c?")
            if success:
                await social.like(listener_id, post_id)

        self.metrics.add(
            InteractionEvent(
                epoch=epoch,
                kind=episode.kind,
                sender_id=sender_id,
                listener_id=listener_id,
                sender_community=sender.community,
                listener_community=listener.community,
                sender_model=sender_model,
                listener_model=listener_model,
                meaning=episode.target_signature,
                utterance=utterance,
                utterance_valid=decision.valid,
                utterance_reason=decision.reason,
                speaker_retries=decision.retries,
                mutated=mutated,
                choice=choice,
                target_choice=episode.target_choice,
                listener_valid=listener_valid,
                listener_retries=listener_retries,
                clean_channel=decision.valid and listener_valid,
                success=success,
                chance=round(1.0 / len(episode.candidates), 4),
                post_id=post_id,
                energy_delta_sender=round(energy_delta, 4),
            )
        )
        listener_ran = decision.valid
        self._track_channel_health(
            speaker_failed=decision.channel_error,
            listener_failed=listener_ran and not listener_valid,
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
                f"{self.model_pool}; this is very likely a persistent daily "
                "quota or outage rather than a transient rate limit, since "
                "the client already retries transient 429s with backoff. "
                "Stopping and checkpointing instead of burning the budget."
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
            "rng": _rng_state_to_json(self.rng.getstate()),
        }
        path = self.run_directory / CHECKPOINT_NAME
        path.write_text(json.dumps(state) + "\n", encoding="utf-8")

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
