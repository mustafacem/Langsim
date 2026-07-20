"""Agents with lineage, energy, and the iterated-learning bottleneck."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from random import Random
from typing import Any

from .config import RunConfig


# Energy economics: metabolic drain makes silence unsustainable; talkers pay
# per token; only communicative success replenishes. Values are per event.
METABOLIC_COST = 0.05
SENDER_SUCCESS_REWARD = 0.3
SENDER_FAILURE_COST = 0.05
LISTENER_SUCCESS_REWARD = 0.15
PRESTIGE_FLOOR = 0.1


@dataclass(frozen=True)
class Example:
    """One public form-meaning pairing an agent has witnessed."""

    meaning: str
    utterance: str
    success: bool
    speaker_id: int
    epoch: int
    kind: str


@dataclass
class Agent:
    agent_id: int
    community: int
    family: int
    generation: int = 0
    birth_epoch: int = 0
    age: int = 0
    prestige: float = 1.0
    energy: float = 1.0
    examples: list[Example] = field(default_factory=list)

    def observe(self, example: Example, limit: int) -> None:
        self.examples.append(example)
        if len(self.examples) > limit:
            del self.examples[:-limit]

    def lexicon(self) -> dict[str, Counter[str]]:
        """meaning -> counted successful public forms."""
        mapping: dict[str, Counter[str]] = {}
        for example in self.examples:
            if example.success:
                mapping.setdefault(example.meaning, Counter())[example.utterance] += 1
        return mapping

    def render_context(self, limit: int = 10) -> str:
        """Public evidence for prompts: the proven lexicon first, then recents."""
        lines: list[str] = []
        for meaning, forms in sorted(self.lexicon().items()):
            form, count = forms.most_common(1)[0]
            lines.append(f"meaning=[{meaning}] proven_form=[{form}] wins={count}")
        if not lines:
            recent = self.examples[-limit:]
            lines = [
                f"meaning=[{item.meaning}] form=[{item.utterance}] outcome={int(item.success)}"
                for item in recent
            ]
        if not lines:
            return "(no public examples yet)"
        return "\n".join(lines[-limit:])


class Population:
    """Cultural state is separate from an OASIS user account.

    A dead agent's OASIS account slot is reused by its replacement child, so
    the platform population is stable while lineages and knowledge change.
    """

    def __init__(self, config: RunConfig) -> None:
        self.config = config
        per_community = config.population_size // config.communities
        self.agents = {
            agent_id: Agent(
                agent_id=agent_id,
                community=agent_id // per_community,
                family=agent_id,
            )
            for agent_id in range(config.population_size)
        }

    def __getitem__(self, agent_id: int) -> Agent:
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

    def choose_pair(self, rng: Random) -> tuple[int, int]:
        sender = rng.choice(tuple(self.agents))
        sender_group = self.agents[sender].community
        cross_community = [
            agent_id for agent_id, agent in self.agents.items()
            if agent.community != sender_group
        ]
        # With one community (or a fully connected run), there is no "other"
        # community to cross into; fall back to within-community selection
        # rather than crashing on an empty candidate list.
        if cross_community and rng.random() < self.config.cross_community_rate:
            candidates = cross_community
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
        example: Example,
        success: bool,
        evidence: bool = True,
    ) -> float:
        """Apply energy/prestige economics; return the sender's energy delta.

        With `evidence=False` (a listener channel error) the sender still pays
        for the message, but nothing is stored as cultural evidence and no
        prestige moves: a transport failure says nothing about the form.
        """
        sender = self[sender_id]
        listener = self[listener_id]
        message_cost = self.config.message_cost * len(example.utterance.split())
        if not evidence:
            sender.energy -= message_cost
            return -message_cost
        sender.observe(example, self.config.memory_examples)
        listener.observe(example, self.config.memory_examples)
        delta = (
            SENDER_SUCCESS_REWARD if success else -SENDER_FAILURE_COST
        ) - message_cost
        sender.energy += delta
        sender.prestige = max(PRESTIGE_FLOOR, sender.prestige + (1.0 if success else -0.1))
        if success:
            listener.energy += LISTENER_SUCCESS_REWARD
        return delta

    # -- demography --------------------------------------------------------

    def epoch_update(self, epoch: int, rng: Random) -> list[dict[str, Any]]:
        """Age, metabolic drain, deaths, and bottlenecked births."""
        records: list[dict[str, Any]] = []
        for agent in self.agents.values():
            agent.age += 1
            agent.energy -= METABOLIC_COST
        dying = [
            agent for agent in self.agents.values()
            if agent.age > self.config.max_age or agent.energy <= 0
        ]
        for old in dying:
            parent = self._choose_parent(old.community, excluded={old.agent_id}, rng=rng)
            inherited = self._bottleneck_sample(parent)
            child = Agent(
                agent_id=old.agent_id,
                community=old.community,
                family=parent.family if parent else old.agent_id,
                generation=(parent.generation + 1) if parent else old.generation + 1,
                birth_epoch=epoch + 1,
                examples=inherited,
            )
            records.append(
                {
                    "epoch": epoch,
                    "died": old.agent_id,
                    "age": old.age,
                    "energy": round(old.energy, 4),
                    "parent": parent.agent_id if parent else None,
                    "family": child.family,
                    "generation": child.generation,
                    "inherited_examples": len(inherited),
                }
            )
            self.agents[old.agent_id] = child
        return records

    def _choose_parent(
        self, community: int, excluded: set[int], rng: Random
    ) -> Agent | None:
        candidates = [
            agent for agent in self.agents.values()
            if agent.community == community and agent.agent_id not in excluded
        ]
        # A learner must encounter an actual public convention if one exists
        # locally; prestige decides *which* informed parent teaches it.
        informed = [agent for agent in candidates if agent.examples]
        pool = informed or candidates
        if not pool:
            return None
        return rng.choices(pool, weights=[agent.prestige for agent in pool], k=1)[0]

    def _bottleneck_sample(self, parent: Agent | None) -> list[Example]:
        """The iterated-learning bottleneck: a child sees only K examples.

        Successful examples are preferred; the cap forces generalization,
        which is the mechanism known to drive regularity and structure.
        """
        if parent is None:
            return []
        successful = [item for item in parent.examples if item.success]
        others = [item for item in parent.examples if not item.success]
        limit = self.config.bottleneck
        sample = successful[-limit:]
        remaining = limit - len(sample)
        if remaining > 0 and others:
            sample = others[-remaining:] + sample
        return list(sample)

    # -- checkpointing -----------------------------------------------------

    def to_state(self) -> dict[str, Any]:
        return {
            "agents": [
                {**asdict(agent), "examples": [asdict(item) for item in agent.examples]}
                for agent in self.agents.values()
            ]
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        agents: dict[int, Agent] = {}
        for values in state["agents"]:
            examples = [Example(**item) for item in values.pop("examples")]
            agent = Agent(**values, examples=examples)
            agents[agent.agent_id] = agent
        self.agents = agents
