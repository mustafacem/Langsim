"""Social learning, prestige, and population turnover."""

from __future__ import annotations

from dataclasses import dataclass, field
from random import Random
from typing import Iterable


@dataclass(frozen=True)
class CulturalExample:
    meaning: str
    utterance: str
    successful: bool
    speaker_id: int
    generation: int


@dataclass
class AgentCulture:
    agent_id: int
    community: int
    prestige: float = 1.0
    examples: list[CulturalExample] = field(default_factory=list)

    def observe(self, example: CulturalExample, limit: int) -> None:
        self.examples.append(example)
        if len(self.examples) > limit:
            del self.examples[:-limit]

    def render_examples(self, limit: int = 8) -> str:
        successful = [example for example in self.examples if example.successful]
        relevant = (successful or self.examples)[-limit:]
        if not relevant:
            return "(no previous public examples)"
        return "\n".join(
            f"meaning=[{item.meaning}] message=[{item.utterance}] outcome={int(item.successful)}"
            for item in relevant
        )


class Population:
    """Cultural state is separate from an OASIS user account.

    This allows a replacement generation to retain its account ID while its
    linguistic knowledge comes only from sampled public teachers.
    """

    def __init__(self, size: int, communities: int, memory_limit: int) -> None:
        self.memory_limit = memory_limit
        per_community = size // communities
        self.agents = {
            agent_id: AgentCulture(
                agent_id=agent_id, community=agent_id // per_community
            )
            for agent_id in range(size)
        }

    def __getitem__(self, agent_id: int) -> AgentCulture:
        return self.agents[agent_id]

    def social_edges(self) -> list[tuple[int, int]]:
        """A directed local ring gives every community a social backbone."""
        edges: list[tuple[int, int]] = []
        by_community: dict[int, list[int]] = {}
        for agent in self.agents.values():
            by_community.setdefault(agent.community, []).append(agent.agent_id)
        for members in by_community.values():
            for index, member in enumerate(members):
                edges.append((member, members[(index + 1) % len(members)]))
                edges.append((member, members[(index - 1) % len(members)]))
        return edges

    def expose_neighbors(self, speaker_id: int, example: CulturalExample) -> None:
        """Diffuse a successful public post over the local social ring."""
        speaker = self[speaker_id]
        neighbors = [
            agent_id
            for source, agent_id in self.social_edges()
            if source == speaker_id and agent_id != speaker_id
        ]
        for neighbor_id in neighbors:
            self[neighbor_id].observe(example, self.memory_limit)

    def choose_pair(self, rng: Random, cross_community_rate: float) -> tuple[int, int]:
        sender = rng.choice(tuple(self.agents))
        sender_group = self.agents[sender].community
        if rng.random() < cross_community_rate:
            candidates = [
                agent_id for agent_id, agent in self.agents.items()
                if agent.community != sender_group
            ]
        else:
            candidates = [
                agent_id for agent_id, agent in self.agents.items()
                if agent.community == sender_group and agent_id != sender
            ]
        return sender, rng.choice(candidates)

    def record_interaction(
        self,
        sender_id: int,
        listener_id: int,
        example: CulturalExample,
        fitness_delta: float,
    ) -> None:
        self[sender_id].observe(example, self.memory_limit)
        self[listener_id].observe(example, self.memory_limit)
        self[sender_id].prestige = max(
            0.1, self[sender_id].prestige + fitness_delta
        )

    def turnover(self, fraction: float, rng: Random) -> list[int]:
        count = int(len(self.agents) * fraction)
        if fraction > 0 and count == 0:
            count = 1
        if count == 0:
            return []
        lowest = sorted(self.agents.values(), key=lambda agent: agent.prestige)
        replacement_ids = [agent.agent_id for agent in lowest[:count]]
        for agent_id in replacement_ids:
            old = self[agent_id]
            teachers = self._teachers_for(old.community, excluded={agent_id})
            # A learner must encounter an actual public convention if one is
            # available locally. Prestige resolves *which* informed teacher it
            # sees; it should not randomly erase cultural transmission by
            # selecting an otherwise silent account.
            informed_teachers = [teacher for teacher in teachers if teacher.examples]
            teacher = self._weighted_teacher(informed_teachers or teachers, rng)
            inherited = list(teacher.examples[-self.memory_limit:]) if teacher else []
            self.agents[agent_id] = AgentCulture(
                agent_id=agent_id,
                community=old.community,
                prestige=1.0,
                examples=inherited,
            )
        return replacement_ids

    def _teachers_for(self, community: int, excluded: set[int]) -> list[AgentCulture]:
        return [
            agent for agent in self.agents.values()
            if agent.community == community and agent.agent_id not in excluded
        ]

    @staticmethod
    def _weighted_teacher(
        teachers: Iterable[AgentCulture], rng: Random
    ) -> AgentCulture | None:
        candidates = list(teachers)
        if not candidates:
            return None
        return rng.choices(
            candidates, weights=[agent.prestige for agent in candidates], k=1
        )[0]
