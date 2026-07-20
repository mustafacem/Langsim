"""Configuration for reproducible language-evolution runs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RunConfig:
    """Controls one pilot experiment.

    `communities` must divide `population_size`; this keeps the initial social
    graph balanced and makes dialect comparisons interpretable.
    """

    population_size: int = 24
    communities: int = 3
    generations: int = 10
    trials_per_generation: int = 12
    turnover_fraction: float = 0.15
    cross_community_rate: float = 0.12
    memory_examples: int = 20
    concept_count: int = 12
    mutation_rate: float = 0.08
    message_cost: float = 0.05
    seed: int = 7
    model: str = "auto"
    models: tuple[str, ...] = ()
    output_root: Path = Path("outputs")

    def __post_init__(self) -> None:
        if self.population_size < 4:
            raise ValueError("population_size must be at least 4")
        if self.communities < 1 or self.population_size % self.communities:
            raise ValueError("communities must divide population_size")
        if self.generations < 1 or self.trials_per_generation < 1:
            raise ValueError("generations and trials_per_generation must be positive")
        if not 0 <= self.turnover_fraction < 1:
            raise ValueError("turnover_fraction must be in [0, 1)")
        if not 0 <= self.cross_community_rate <= 1:
            raise ValueError("cross_community_rate must be in [0, 1]")
        if not 0 <= self.mutation_rate <= 1:
            raise ValueError("mutation_rate must be in [0, 1]")
        if self.message_cost < 0:
            raise ValueError("message_cost cannot be negative")
        if self.memory_examples < 1:
            raise ValueError("memory_examples must be positive")
        if not 4 <= self.concept_count <= 60:
            raise ValueError("concept_count must be between 4 and 60")
        if any(not model.strip() for model in self.models):
            raise ValueError("models cannot contain empty model IDs")

    def as_json(self) -> dict[str, Any]:
        values = asdict(self)
        values["output_root"] = str(self.output_root)
        return values

    @property
    def model_pool(self) -> tuple[str, ...]:
        return self.models or (self.model,)
