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
    homonym_of: str | None = None
    word_complexity: float | None = None
    novel: bool = False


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
            "mean_word_complexity": _mean(
                [e.word_complexity for e in published if e.word_complexity]
            ),
            "homonym_rate": _ratio(
                sum(1 for e in published if e.homonym_of), len(published)
            ),
            "ambiguity": _ambiguity(clean),
            "novelty_rate": _ratio(sum(event.novel for event in published), len(published)),
            "convergence": _convergence(clean),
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


def _ambiguity(clean: list[InteractionEvent]) -> dict[str, Any]:
    """How much of the successful lexicon is carried by overloaded forms.

    This is the measure that exposed the earlier collapse, where a handful of
    forms served eleven meanings apiece and accuracy stalled near chance.
    """
    form_to_meanings: dict[str, set[str]] = {}
    for event in clean:
        if event.success and event.utterance:
            form_to_meanings.setdefault(event.utterance, set()).add(event.meaning)
    if not form_to_meanings:
        return {"forms": 0, "overloaded_forms": 0, "overloaded_link_share": None,
                "max_meanings_per_form": 0, "mean_meanings_per_form": None}
    sizes = [len(meanings) for meanings in form_to_meanings.values()]
    links = sum(sizes)
    overloaded = sum(size for size in sizes if size > 1)
    return {
        "forms": len(form_to_meanings),
        "overloaded_forms": sum(1 for size in sizes if size > 1),
        "overloaded_link_share": round(overloaded / links, 4) if links else None,
        "max_meanings_per_form": max(sizes),
        "mean_meanings_per_form": round(links / len(sizes), 3),
    }


def _convergence(clean: list[InteractionEvent], tail_fraction: float = 0.25) -> dict[str, Any]:
    """How settled the naming is over the final `tail_fraction` of epochs.

    The central quantity for the question of whether a shared code formed.
    For each meaning named at least twice in the tail, `naming_entropy` is the
    Shannon entropy (bits) of its form distribution — 0 when one form owns the
    meaning, higher as competing forms split it. `modal_share` is the fraction
    of tail uses carried by each meaning's single most common form.
    """
    if not clean:
        return {"epochs_considered": 0, "meanings": 0,
                "mean_naming_entropy": None, "mean_modal_share": None}
    epochs = sorted({event.epoch for event in clean})
    cutoff = epochs[int(len(epochs) * (1 - tail_fraction))] if epochs else 0
    tail = [e for e in clean if e.epoch >= cutoff and e.utterance]
    by_meaning: dict[str, Counter[str]] = {}
    for event in tail:
        by_meaning.setdefault(event.meaning, Counter())[event.utterance] += 1
    entropies: list[float] = []
    shares: list[float] = []
    for forms in by_meaning.values():
        total = sum(forms.values())
        if total < 2:
            continue
        entropies.append(
            -sum((c / total) * math.log2(c / total) for c in forms.values())
        )
        shares.append(forms.most_common(1)[0][1] / total)
    return {
        "epochs_considered": len([e for e in epochs if e >= cutoff]),
        "meanings": len(entropies),
        "mean_naming_entropy": round(sum(entropies) / len(entropies), 4) if entropies else None,
        "mean_modal_share": round(sum(shares) / len(shares), 4) if shares else None,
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
