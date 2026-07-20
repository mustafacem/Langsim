"""Persist public events and compute linguistic outcome metrics.

Channel failures and communication failures are strictly separated: the
headline `accuracy_clean` conditions on a clean channel (valid utterance and
valid listener reply) and is reported next to the exact chance baseline.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class InteractionEvent:
    epoch: int
    kind: str
    sender_id: int
    listener_id: int
    sender_community: int
    listener_community: int
    sender_model: str
    listener_model: str
    meaning: str
    utterance: str | None
    utterance_valid: bool
    utterance_reason: str | None
    speaker_retries: int
    mutated: bool
    choice: str | None
    target_choice: str
    listener_valid: bool
    listener_retries: int
    clean_channel: bool
    success: bool
    chance: float
    post_id: int | None
    energy_delta_sender: float


class Metrics:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.events: list[InteractionEvent] = []
        self._events_path = directory / "events.jsonl"

    def load_existing(self) -> None:
        if not self._events_path.is_file():
            return
        for line in self._events_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                self.events.append(InteractionEvent(**json.loads(line)))

    def add(self, event: InteractionEvent) -> None:
        self.events.append(event)
        self.directory.mkdir(parents=True, exist_ok=True)
        with self._events_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(asdict(event), sort_keys=True) + "\n")

    # -- summaries ---------------------------------------------------------

    def summary(self) -> dict[str, Any]:
        events = self.events
        published = [event for event in events if event.utterance_valid]
        clean = [event for event in events if event.clean_channel]
        successes = [event for event in clean if event.success]
        vocabulary = Counter(
            token
            for event in published
            for token in (event.utterance or "").split()
        )
        lengths = [len((event.utterance or "").split()) for event in published]
        return {
            "interactions": len(events),
            "speaker_valid_rate": _ratio(len(published), len(events)),
            "listener_valid_rate": _ratio(
                sum(event.listener_valid for event in published), len(published)
            ),
            "clean_channel_rate": _ratio(len(clean), len(events)),
            "accuracy_clean": _ratio(len(successes), len(clean)),
            "chance_baseline": _mean([event.chance for event in clean]),
            "accuracy_all": _ratio(sum(event.success for event in events), len(events)),
            "mean_message_length": _mean(lengths),
            "vocabulary_types": len(vocabulary),
            "top_tokens": vocabulary.most_common(10),
            "zipf_frequency_length_r": _zipf_correlation(vocabulary),
            "convention_consistency": _convention_consistency(clean),
            "invalid_utterance_reasons": Counter(
                event.utterance_reason
                for event in events
                if not event.utterance_valid and event.utterance_reason
            ).most_common(),
            "mutation_rate_observed": _ratio(
                sum(event.mutated for event in events), len(events)
            ),
            "within_community": _accuracy_block(
                [e for e in events if e.sender_community == e.listener_community]
            ),
            "cross_community": _accuracy_block(
                [e for e in events if e.sender_community != e.listener_community]
            ),
            "by_kind": {
                kind: _accuracy_block([e for e in events if e.kind == kind])
                for kind in sorted({event.kind for event in events})
            },
            "by_sender_model": {
                model: _accuracy_block([e for e in events if e.sender_model == model])
                for model in sorted({event.sender_model for event in events})
            },
            "by_epoch": [
                {
                    "epoch": epoch,
                    **_accuracy_block([e for e in events if e.epoch == epoch]),
                }
                for epoch in sorted({event.epoch for event in events})
            ],
        }

    def write(self, config: dict[str, Any]) -> dict[str, Any]:
        self.directory.mkdir(parents=True, exist_ok=True)
        summary = {"config": config, "metrics": self.summary()}
        (self.directory / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return summary


def _accuracy_block(events: list[InteractionEvent]) -> dict[str, Any]:
    published = [event for event in events if event.utterance_valid]
    clean = [event for event in events if event.clean_channel]
    lengths = [len((event.utterance or "").split()) for event in published]
    return {
        "interactions": len(events),
        "clean_channel_rate": _ratio(len(clean), len(events)),
        "accuracy_clean": _ratio(sum(event.success for event in clean), len(clean)),
        "chance_baseline": _mean([event.chance for event in clean]),
        "speaker_valid_rate": _ratio(len(published), len(events)),
        "mean_message_length": _mean(lengths),
    }


def _convention_consistency(clean: list[InteractionEvent]) -> float | None:
    """Mean modal-form share across meanings expressed at least twice."""
    by_meaning: dict[str, Counter[str]] = {}
    for event in clean:
        if event.utterance:
            by_meaning.setdefault(event.meaning, Counter())[event.utterance] += 1
    shares = [
        forms.most_common(1)[0][1] / total
        for forms in by_meaning.values()
        if (total := sum(forms.values())) >= 2
    ]
    return round(sum(shares) / len(shares), 4) if shares else None


def _zipf_correlation(vocabulary: Counter[str]) -> float | None:
    """Pearson r between log token frequency and token length.

    Natural-language efficiency predicts a negative value: frequent tokens
    become short.
    """
    if len(vocabulary) < 3:
        return None
    points = [
        (math.log(count), float(len(token))) for token, count in vocabulary.items()
    ]
    return _pearson(points)


def _pearson(points: list[tuple[float, float]]) -> float | None:
    n = len(points)
    if n < 3:
        return None
    xs = [x for x, _ in points]
    ys = [y for _, y in points]
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    cov = sum((x - mean_x) * (y - mean_y) for x, y in points)
    var_x = sum((x - mean_x) ** 2 for x in xs)
    var_y = sum((y - mean_y) ** 2 for y in ys)
    if var_x == 0 or var_y == 0:
        return None
    return round(cov / math.sqrt(var_x * var_y), 4)


def _ratio(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def _mean(values: list) -> float | None:
    return round(sum(values) / len(values), 4) if values else None
