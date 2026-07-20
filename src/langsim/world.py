"""Grounded, objectively scored reference games."""

from __future__ import annotations

from dataclasses import dataclass
from random import Random


@dataclass(frozen=True)
class Meaning:
    """A latent item represented without natural-language category names."""

    shape: int
    hue: int
    size: int

    def signature(self) -> str:
        return f"{self.shape}:{self.hue}:{self.size}"


@dataclass(frozen=True)
class ReferenceTrial:
    target: Meaning
    candidates: tuple[Meaning, ...]

    @property
    def target_choice(self) -> str:
        return f"c{self.candidates.index(self.target)}"

    def sender_observation(self) -> str:
        return self.target.signature()

    def receiver_observation(self) -> str:
        return "; ".join(
            f"c{index}=[{candidate.signature()}]"
            for index, candidate in enumerate(self.candidates)
        )


class ReferenceWorld:
    """Generates scenes where only communication can identify the target."""

    def __init__(self, rng: Random, choices: int = 4, concept_count: int = 12) -> None:
        if choices < 2:
            raise ValueError("A reference game needs at least two choices")
        if concept_count < choices:
            raise ValueError("concept_count must be at least the number of choices")
        self.rng = rng
        self.choices = choices
        self.concepts = self._make_concepts(concept_count)

    def _make_concepts(self, concept_count: int) -> tuple[Meaning, ...]:
        concepts: list[Meaning] = []
        while len(concepts) < concept_count:
            item = Meaning(
                shape=self.rng.randrange(1, 5),
                hue=self.rng.randrange(1, 6),
                size=self.rng.randrange(1, 4),
            )
            if item not in concepts:
                concepts.append(item)
        return tuple(concepts)

    def next_trial(self) -> ReferenceTrial:
        target = self.rng.choice(self.concepts)
        distractors = self.rng.sample(
            [item for item in self.concepts if item != target], self.choices - 1
        )
        candidates = [target, *distractors]
        self.rng.shuffle(candidates)
        return ReferenceTrial(
            target=target, candidates=tuple(candidates)
        )
