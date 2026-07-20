"""Persist public events and compute compact linguistic outcome metrics."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class InteractionEvent:
    generation: int
    sender_id: int
    listener_id: int
    sender_community: int
    listener_community: int
    meaning: str
    utterance: str | None
    utterance_valid: bool
    utterance_reason: str | None
    mutated: bool
    choice: str | None
    success: bool
    post_id: int | None
    sender_model: str
    listener_model: str
    fitness_delta: float


class Metrics:
    def __init__(self) -> None:
        self.events: list[InteractionEvent] = []

    def add(self, event: InteractionEvent) -> None:
        self.events.append(event)

    def summary(self) -> dict[str, Any]:
        total = len(self.events)
        valid = [event for event in self.events if event.utterance_valid]
        successful = [event for event in self.events if event.success]
        vocabulary = Counter(
            token
            for event in valid
            for token in (event.utterance or "").split()
        )
        lengths = [len((event.utterance or "").split()) for event in valid]
        within = [
            event for event in self.events
            if event.sender_community == event.listener_community
        ]
        cross = [
            event for event in self.events
            if event.sender_community != event.listener_community
        ]
        return {
            "interactions": total,
            "task_accuracy": _ratio(len(successful), total),
            "valid_public_language_rate": _ratio(len(valid), total),
            "mean_message_length": _mean(lengths),
            "vocabulary_types": len(vocabulary),
            "top_tokens": vocabulary.most_common(10),
            "invalid_utterance_reasons": Counter(
                event.utterance_reason
                for event in self.events
                if not event.utterance_valid and event.utterance_reason
            ).most_common(),
            "mutation_rate_observed": _ratio(
                sum(event.mutated for event in self.events), total
            ),
            "within_community_accuracy": _ratio(sum(event.success for event in within), len(within)),
            "cross_community_accuracy": _ratio(sum(event.success for event in cross), len(cross)),
            "by_sender_model": self._by_sender_model(),
            "by_generation": self._by_generation(),
        }

    def _by_sender_model(self) -> dict[str, dict[str, float | int | None]]:
        result: dict[str, dict[str, float | int | None]] = {}
        for model in sorted({event.sender_model for event in self.events}):
            events = [event for event in self.events if event.sender_model == model]
            result[model] = _event_stats(events)
        return result

    def _by_generation(self) -> list[dict[str, float | int | None]]:
        rows: list[dict[str, float | int | None]] = []
        for generation in sorted({event.generation for event in self.events}):
            row = _event_stats(
                [event for event in self.events if event.generation == generation]
            )
            row["generation"] = generation
            rows.append(row)
        return rows

    def write(self, directory: Path, config: dict[str, Any]) -> dict[str, Any]:
        directory.mkdir(parents=True, exist_ok=True)
        event_path = directory / "events.jsonl"
        with event_path.open("w", encoding="utf-8") as handle:
            for event in self.events:
                handle.write(json.dumps(asdict(event), sort_keys=True) + "\n")
        summary = {"config": config, "metrics": self.summary()}
        (directory / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return summary


def _ratio(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def _mean(values: list[int]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def _event_stats(events: list[InteractionEvent]) -> dict[str, float | int | None]:
    total = len(events)
    valid = [event for event in events if event.utterance_valid]
    lengths = [len((event.utterance or "").split()) for event in valid]
    return {
        "interactions": total,
        "task_accuracy": _ratio(sum(event.success for event in events), total),
        "valid_public_language_rate": _ratio(len(valid), total),
        "mean_message_length": _mean(lengths),
        "mean_fitness_delta": round(
            sum(event.fitness_delta for event in events) / total, 4
        ) if total else None,
    }
