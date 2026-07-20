"""Grounded world: non-English meanings, episode generators, ecological drift."""

from __future__ import annotations

from dataclasses import dataclass
from random import Random
from typing import Any

from .config import RunConfig


OBJECT_FEATURE_RANGES = ((1, 4), (1, 5), (1, 3))
PLACE_FEATURE_RANGES = ((1, 4), (1, 3))


@dataclass(frozen=True)
class Meaning:
    """A latent referent represented without natural-language category names."""

    kind: str  # "object" or "place"
    features: tuple[int, ...]

    def signature(self) -> str:
        return f"{self.kind[0]}:" + ":".join(str(value) for value in self.features)


@dataclass(frozen=True)
class Episode:
    """One communication task; all kinds share the choose-`cN` interface."""

    kind: str  # "reference" | "direction" | "quantity"
    target_signature: str
    candidates: tuple[str, ...]
    target_index: int

    @property
    def target_choice(self) -> str:
        return f"c{self.target_index}"

    def sender_observation(self) -> str:
        return self.target_signature

    def receiver_observation(self) -> str:
        return "; ".join(
            f"c{index}=[{signature}]" for index, signature in enumerate(self.candidates)
        )


class World:
    """Generates scenes where only communication identifies the target.

    The active object inventory starts small (curriculum) and grows; ecological
    drift periodically retires a referent for a near neighbor in feature space,
    creating measurable pressure for semantic drift in the public code.
    """

    def __init__(self, rng: Random, config: RunConfig) -> None:
        self.rng = rng
        self.config = config
        self.objects = self._sample_unique(
            "object", OBJECT_FEATURE_RANGES, config.max_concepts
        )
        self.places = self._sample_unique("place", PLACE_FEATURE_RANGES, config.locations)
        self.active_count = config.initial_concepts
        self.drift_events: list[dict[str, Any]] = []

    # -- episode generation ------------------------------------------------

    def next_episode(self) -> Episode:
        weights = self.config.episode_weights()
        kinds = [kind for kind, weight in weights.items() if weight > 0]
        kind = self.rng.choices(
            kinds, weights=[weights[k] for k in kinds], k=1
        )[0]
        if kind == "reference":
            return self._reference_episode()
        if kind == "direction":
            return self._direction_episode()
        return self._quantity_episode()

    def _reference_episode(self) -> Episode:
        pool = self.active_objects()
        target = self.rng.choice(pool)
        distractors = self.rng.sample(
            [item for item in pool if item != target], self.config.choices - 1
        )
        return self._episode("reference", target.signature(),
                             [item.signature() for item in [target, *distractors]])

    def _direction_episode(self) -> Episode:
        target = self.rng.choice(self.places)
        return self._episode("direction", target.signature(),
                             [place.signature() for place in self.places])

    def _quantity_episode(self) -> Episode:
        """Candidates form a complete object x count grid.

        The grid is essential, not cosmetic. An earlier version added
        same-object and same-count distractors around the target, which made
        the target the only candidate whose object *and* count both recurred
        in the set — identifiable by set logic alone, with no message read.
        Every candidate must share its object with exactly as many others as
        every other candidate does, so only the message can discriminate.
        """
        pool = self.active_objects()
        counts = list(range(1, self.config.max_quantity + 1))
        rows, columns = _grid_shape(self.config.choices, len(pool), len(counts))
        chosen_objects = self.rng.sample(pool, rows)
        chosen_counts = self.rng.sample(counts, columns)
        candidates = [
            _quantity_signature(item, count)
            for item in chosen_objects
            for count in chosen_counts
        ]
        target = _quantity_signature(
            self.rng.choice(chosen_objects), self.rng.choice(chosen_counts)
        )
        return self._episode("quantity", target, candidates)

    def _episode(self, kind: str, target: str, candidates: list[str]) -> Episode:
        shuffled = list(candidates)
        self.rng.shuffle(shuffled)
        return Episode(
            kind=kind,
            target_signature=target,
            candidates=tuple(shuffled),
            target_index=shuffled.index(target),
        )

    def active_objects(self) -> list[Meaning]:
        return list(self.objects[: self.active_count])

    # -- ecology and curriculum -------------------------------------------

    def advance_epoch(self, epoch: int) -> list[dict[str, Any]]:
        """Apply curriculum growth and ecological drift after an epoch."""
        events: list[dict[str, Any]] = []
        completed = epoch + 1
        if completed % self.config.concept_growth_every == 0:
            if self.active_count < self.config.max_concepts:
                self.active_count += 1
                events.append(
                    {
                        "epoch": epoch,
                        "type": "concept_growth",
                        "active_count": self.active_count,
                        "added": self.objects[self.active_count - 1].signature(),
                    }
                )
        if completed % self.config.drift_every == 0:
            events.append(self._drift(epoch))
        self.drift_events.extend(
            event for event in events if event["type"] == "ecological_drift"
        )
        return events

    def _drift(self, epoch: int) -> dict[str, Any]:
        index = self.rng.randrange(self.active_count)
        old = self.objects[index]
        replacement = self._near_neighbor(old)
        objects = list(self.objects)
        objects[index] = replacement
        self.objects = tuple(objects)
        return {
            "epoch": epoch,
            "type": "ecological_drift",
            "old": old.signature(),
            "new": replacement.signature(),
        }

    def _near_neighbor(self, meaning: Meaning) -> Meaning:
        """A fresh referent one step away in feature space."""
        for _ in range(200):
            features = list(meaning.features)
            slot = self.rng.randrange(len(features))
            low, high = OBJECT_FEATURE_RANGES[slot]
            step = self.rng.choice((-1, 1))
            features[slot] = min(high, max(low, features[slot] + step))
            candidate = Meaning("object", tuple(features))
            if candidate != meaning and candidate not in self.objects:
                return candidate
        # Feature space is nearly saturated; fall back to any unused point.
        return self._sample_unique(
            "object", OBJECT_FEATURE_RANGES, 1, excluded=set(self.objects)
        )[0]

    def _sample_unique(
        self,
        kind: str,
        ranges: tuple[tuple[int, int], ...],
        count: int,
        excluded: set[Meaning] | None = None,
    ) -> tuple[Meaning, ...]:
        capacity = 1
        for low, high in ranges:
            capacity *= high - low + 1
        if count > capacity - len(excluded or ()):
            raise ValueError(f"Cannot sample {count} unique {kind} meanings")
        seen: set[Meaning] = set(excluded or ())
        items: list[Meaning] = []
        while len(items) < count:
            candidate = Meaning(
                kind,
                tuple(self.rng.randrange(low, high + 1) for low, high in ranges),
            )
            if candidate not in seen:
                seen.add(candidate)
                items.append(candidate)
        return tuple(items)

    # -- checkpointing -----------------------------------------------------

    def to_state(self) -> dict[str, Any]:
        return {
            "objects": [list(item.features) for item in self.objects],
            "places": [list(item.features) for item in self.places],
            "active_count": self.active_count,
            "drift_events": self.drift_events,
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        self.objects = tuple(
            Meaning("object", tuple(features)) for features in state["objects"]
        )
        self.places = tuple(
            Meaning("place", tuple(features)) for features in state["places"]
        )
        self.active_count = int(state["active_count"])
        self.drift_events = list(state["drift_events"])


def _grid_shape(choices: int, objects: int, counts: int) -> tuple[int, int]:
    """Factor `choices` into rows x columns that the world can actually fill.

    Prefers the squarest factorisation so both dimensions vary, and falls back
    to the largest feasible grid when the world is too small for an exact fit.
    """
    best: tuple[int, int] | None = None
    for rows in range(1, choices + 1):
        if choices % rows:
            continue
        columns = choices // rows
        if rows > objects or columns > counts:
            continue
        if best is None or abs(rows - columns) < abs(best[0] - best[1]):
            best = (rows, columns)
    if best is not None:
        return best
    return min(objects, choices), min(counts, max(1, choices // max(1, objects)))


def _quantity_signature(meaning: Meaning, count: int) -> str:
    return f"q:{meaning.signature()}*{count}"
