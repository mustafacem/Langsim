"""Generation loop joining the task world, language agents, culture, and OASIS."""

from __future__ import annotations

import asyncio
from pathlib import Path
from random import Random

from .agents import ConstrainedSpeaker, Listener
from .config import RunConfig
from .culture import CulturalExample, Population
from .language import LanguageValidator
from .metrics import InteractionEvent, Metrics
from .oasis_adapter import OasisSocialLayer
from .openrouter import ChatClient
from .report import write_report
from .world import ReferenceWorld


class SimulationRunner:
    def __init__(self, config: RunConfig, client: ChatClient, run_directory: Path) -> None:
        self.config = config
        self.rng = Random(config.seed)
        self.population = Population(
            config.population_size, config.communities, config.memory_examples
        )
        self.world = ReferenceWorld(self.rng, concept_count=config.concept_count)
        self.models = config.model_pool
        self.validator = LanguageValidator()
        self.speaker = ConstrainedSpeaker(client, config.model, self.validator)
        self.listener = Listener(client, config.model)
        self.metrics = Metrics()
        self.social = OasisSocialLayer(run_directory, config.population_size)
        self.run_directory = run_directory

    async def run(self) -> dict[str, object]:
        await self.social.start(self.population.social_edges())
        try:
            for generation in range(self.config.generations):
                for _ in range(self.config.trials_per_generation):
                    await self._run_trial(generation)
                self.population.turnover(self.config.turnover_fraction, self.rng)
            summary = self.metrics.write(self.run_directory, self.config.as_json())
            write_report(self.run_directory, self.config, summary, self.metrics.events)
            return summary
        finally:
            await self.social.close()

    async def _run_trial(self, generation: int) -> None:
        sender_id, listener_id = self.population.choose_pair(
            self.rng, self.config.cross_community_rate
        )
        sender = self.population[sender_id]
        listener = self.population[listener_id]
        sender_model = self._model_for(sender.community)
        listener_model = self._model_for(listener.community)
        trial = self.world.next_trial()
        decision = await asyncio.to_thread(
            self.speaker.produce,
            sender,
            trial,
            sender_model,
            self._token_budget(sender_model, speaker=True),
        )
        post_id: int | None = None
        choice: str | None = None
        success = False
        mutated = False
        utterance = decision.utterance

        if decision.valid and utterance:
            if self.rng.random() < self.config.mutation_rate:
                utterance = self.validator.mutate(utterance, self.rng)
                mutated = True
            post_id = await self.social.publish(sender_id, utterance)
            listener_decision = await asyncio.to_thread(
                self.listener.choose,
                listener,
                trial,
                utterance,
                listener_model,
                self._token_budget(listener_model, speaker=False),
            )
            choice = listener_decision.choice
            success = listener_decision.valid and choice == trial.target_choice
            if success:
                await self.social.like(listener_id, post_id)

        fitness_delta = 0.0
        if utterance is not None:
            fitness_delta = (1.0 if success else -0.1) - (
                self.config.message_cost * len(utterance.split())
            )
            example = CulturalExample(
                meaning=trial.sender_observation(),
                utterance=utterance,
                successful=success,
                speaker_id=sender_id,
                generation=generation,
            )
            self.population.record_interaction(
                sender_id, listener_id, example, fitness_delta
            )
            if success:
                self.population.expose_neighbors(sender_id, example)

        self.metrics.add(
            InteractionEvent(
                generation=generation,
                sender_id=sender_id,
                listener_id=listener_id,
                sender_community=sender.community,
                listener_community=listener.community,
                meaning=trial.sender_observation(),
                utterance=utterance,
                utterance_valid=decision.valid,
                utterance_reason=decision.reason,
                mutated=mutated,
                choice=choice,
                success=success,
                post_id=post_id,
                sender_model=sender_model,
                listener_model=listener_model,
                fitness_delta=fitness_delta,
            )
        )

    def _model_for(self, community: int) -> str:
        return self.models[community % len(self.models)]

    @staticmethod
    def _token_budget(model: str, speaker: bool) -> int:
        """Leave room for a final JSON answer after models' hidden reasoning."""
        if model.startswith("nvidia/nemotron-3-ultra-"):
            return 256 if speaker else 160
        return 96 if speaker else 64
