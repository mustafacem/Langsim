"""Configuration for reproducible language-evolution runs."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RunConfig:
    """Controls one experiment.

    `communities` must divide `population_size`; this keeps the initial social
    graph balanced and makes dialect comparisons interpretable.
    """

    population_size: int = 24
    communities: int = 3
    epochs: int = 20
    episodes_per_epoch: int = 18
    reference_weight: float = 0.5
    direction_weight: float = 0.25
    quantity_weight: float = 0.25
    choices: int = 4
    locations: int = 4
    max_quantity: int = 4
    initial_concepts: int = 6
    max_concepts: int = 16
    concept_growth_every: int = 4
    drift_every: int = 5
    bottleneck: int = 12
    memory_examples: int = 30
    max_age: int = 6
    cross_community_rate: float = 0.15
    mutation_rate: float = 0.06
    message_cost: float = 0.03
    novelty_cost: float = 0.0
    broadcast_conventions: bool = False
    seed: int = 7
    models: tuple[str, ...] = ("auto",)
    budget: int = 0
    concurrency: int = 8
    output_root: Path = Path("outputs")

    def __post_init__(self) -> None:
        if self.population_size < 4:
            raise ValueError("population_size must be at least 4")
        if self.communities < 1 or self.population_size % self.communities:
            raise ValueError("communities must divide population_size")
        if self.epochs < 1 or self.episodes_per_epoch < 1:
            raise ValueError("epochs and episodes_per_epoch must be positive")
        weights = (self.reference_weight, self.direction_weight, self.quantity_weight)
        if any(weight < 0 for weight in weights) or not any(weights):
            raise ValueError("episode weights must be non-negative and not all zero")
        if self.choices < 2:
            raise ValueError("choices must be at least 2")
        if self.locations < 2:
            raise ValueError("locations must be at least 2")
        if self.max_quantity < 2:
            raise ValueError("max_quantity must be at least 2")
        if not self.choices <= self.initial_concepts <= self.max_concepts <= 60:
            raise ValueError(
                "need choices <= initial_concepts <= max_concepts <= 60"
            )
        if self.concept_growth_every < 1 or self.drift_every < 1:
            raise ValueError("concept_growth_every and drift_every must be positive")
        if self.bottleneck < 1 or self.memory_examples < self.bottleneck:
            raise ValueError("need 1 <= bottleneck <= memory_examples")
        if self.max_age < 2:
            raise ValueError("max_age must be at least 2")
        if not 0 <= self.cross_community_rate <= 1:
            raise ValueError("cross_community_rate must be in [0, 1]")
        if not 0 <= self.mutation_rate <= 1:
            raise ValueError("mutation_rate must be in [0, 1]")
        if self.message_cost < 0:
            raise ValueError("message_cost cannot be negative")
        if self.novelty_cost < 0:
            raise ValueError("novelty_cost cannot be negative (0 disables the reuse incentive)")
        if self.budget < 0:
            raise ValueError("budget cannot be negative (0 means unlimited)")
        if not 1 <= self.concurrency <= 64:
            raise ValueError("concurrency must be between 1 and 64")
        if any(not model.strip() for model in self.models):
            raise ValueError("models cannot contain empty model IDs")

    def as_json(self) -> dict[str, Any]:
        values = asdict(self)
        values["output_root"] = str(self.output_root)
        values["models"] = list(self.models)
        return values

    @classmethod
    def from_json(cls, values: dict[str, Any]) -> "RunConfig":
        known = {field.name for field in fields(cls)}
        unknown = set(values) - known
        if unknown:
            raise ValueError(f"Unknown config keys: {', '.join(sorted(unknown))}")
        prepared = dict(values)
        if "output_root" in prepared:
            prepared["output_root"] = Path(prepared["output_root"])
        if "models" in prepared:
            prepared["models"] = tuple(prepared["models"])
        return cls(**prepared)

    @classmethod
    def from_file(cls, path: Path, overrides: dict[str, Any] | None = None) -> "RunConfig":
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(values, dict):
            raise ValueError("A config file must contain one JSON object")
        config = cls.from_json(values)
        return replace(config, **overrides) if overrides else config

    def episode_weights(self) -> dict[str, float]:
        return {
            "reference": self.reference_weight,
            "direction": self.direction_weight,
            "quantity": self.quantity_weight,
        }
