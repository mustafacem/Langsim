"""Post-hoc linguistic analysis of a run's public event log.

Everything here derives from `events.jsonl`, so it can be re-run on any
completed or partially completed run directory.
"""

from __future__ import annotations

import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any

from .metrics import _pearson


DRIFT_BUCKET_EPOCHS = 5


def load_events(run_directory: Path) -> list[dict[str, Any]]:
    path = Path(run_directory) / "events.jsonl"
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def analyze(run_directory: Path) -> dict[str, Any]:
    events = load_events(run_directory)
    clean = [event for event in events if event.get("clean_channel")]
    successful = [event for event in clean if event.get("success")]
    return {
        "events": len(events),
        "dialects": _dialects(successful),
        "intelligibility": _intelligibility(clean),
        "drift_timeline": _drift_timeline(successful),
        "topographic_similarity_r": _topographic_similarity(successful),
        "composition": _composition_probe(successful),
        "morphology": _morphology(successful),
        "interactions": _interaction_dynamics(events, clean),
        "trajectory": _trajectory(clean),
    }


# -- morphology -----------------------------------------------------------


def _morphology(successful: list[dict[str, Any]]) -> dict[str, Any]:
    """Do meanings that share features share syllables?

    A syllable that recurs across related meanings is the beginning of
    morphology: a piece of a word carrying part of the meaning.
    """
    from .language import LanguageValidator

    validator = LanguageValidator()
    lexicon: dict[str, Counter[str]] = {}
    for event in successful:
        lexicon.setdefault(event["meaning"], Counter())[event["utterance"]] += 1
    modal = {m: forms.most_common(1)[0][0] for m, forms in lexicon.items()}

    def syllables(form: str) -> set[str]:
        found: set[str] = set()
        for word in form.split():
            found.update(validator.segment(word) or ())
        return found

    related: list[float] = []
    unrelated: list[float] = []
    for one, two in combinations(sorted(modal), 2):
        distance = _meaning_distance(one, two)
        if distance is None:
            continue
        overlap = _jaccard(syllables(modal[one]), syllables(modal[two]))
        (related if distance <= 1 else unrelated).append(overlap)

    counts = Counter()
    for form in modal.values():
        counts.update(syllables(form))
    return {
        "distinct_syllables_used": len(counts),
        "top_syllables": counts.most_common(10),
        "syllable_overlap_related_meanings": _mean(related),
        "syllable_overlap_unrelated_meanings": _mean(unrelated),
        "pairs": {"related": len(related), "unrelated": len(unrelated)},
    }


# -- agent interaction dynamics -------------------------------------------


def _interaction_dynamics(
    events: list[dict[str, Any]], clean: list[dict[str, Any]]
) -> dict[str, Any]:
    """Who talked to whom, who succeeded, and whose coinages spread."""
    spoke = Counter(event["sender_id"] for event in events)
    heard = Counter(event["listener_id"] for event in events)
    wins = Counter(event["sender_id"] for event in clean if event["success"])

    # A speaker's influence: distinct other agents who later used a form this
    # speaker was the first to utter.
    first_use: dict[str, tuple[int, int]] = {}
    for event in sorted(events, key=lambda e: (e["epoch"], e.get("post_id") or 0)):
        form = event.get("utterance")
        if form and form not in first_use:
            first_use[form] = (event["sender_id"], event["epoch"])
    adopters: dict[int, set[int]] = {}
    for event in events:
        form = event.get("utterance")
        if not form:
            continue
        originator, _ = first_use[form]
        if event["sender_id"] != originator:
            adopters.setdefault(originator, set()).add(event["sender_id"])

    influence = sorted(
        ((len(users), agent) for agent, users in adopters.items()), reverse=True
    )
    pairs = Counter(
        (event["sender_id"], event["listener_id"]) for event in events
    )
    return {
        "distinct_speakers": len(spoke),
        "busiest_speakers": [
            {"agent": agent, "spoke": count, "wins": wins.get(agent, 0)}
            for agent, count in spoke.most_common(10)
        ],
        "most_influential": [
            {
                "agent": agent,
                "adopters": count,
                "forms_originated": sum(
                    1 for f, (a, _) in first_use.items() if a == agent
                ),
            }
            for count, agent in influence[:10]
        ],
        "busiest_pairs": [
            {"sender": s, "listener": l, "interactions": n}
            for (s, l), n in pairs.most_common(8)
        ],
        "mean_partners_per_agent": round(
            sum(len({e["listener_id"] for e in events if e["sender_id"] == a})
                for a in spoke) / len(spoke), 2
        ) if spoke else None,
        "listener_load_spread": {
            "min": min(heard.values()) if heard else None,
            "max": max(heard.values()) if heard else None,
        },
    }


def _trajectory(clean: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per-epoch accuracy, ambiguity, and word complexity."""
    rows: list[dict[str, Any]] = []
    for epoch in sorted({event["epoch"] for event in clean}):
        window = [event for event in clean if event["epoch"] == epoch]
        wins = [event for event in window if event["success"]]
        forms: dict[str, set[str]] = {}
        for event in wins:
            forms.setdefault(event["utterance"], set()).add(event["meaning"])
        sizes = [len(m) for m in forms.values()]
        complexities = [
            event["word_complexity"] for event in window
            if event.get("word_complexity")
        ]
        rows.append(
            {
                "epoch": epoch,
                "interactions": len(window),
                "accuracy": round(len(wins) / len(window), 4) if window else None,
                "distinct_successful_forms": len(forms),
                "max_meanings_per_form": max(sizes) if sizes else 0,
                "mean_word_complexity": _mean(complexities),
            }
        )
    return rows


def write_analysis(run_directory: Path) -> dict[str, Any]:
    result = analyze(run_directory)
    (Path(run_directory) / "analysis.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result


# -- dialects -------------------------------------------------------------


def _dialects(successful: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per community: the dominant successful form for each meaning."""
    by_community: dict[int, dict[str, Counter[str]]] = {}
    for event in successful:
        community = int(event["sender_community"])
        lexicon = by_community.setdefault(community, {})
        lexicon.setdefault(event["meaning"], Counter())[event["utterance"]] += 1
    result: dict[str, dict[str, Any]] = {}
    for community, lexicon in sorted(by_community.items()):
        result[str(community)] = {
            meaning: {
                "form": forms.most_common(1)[0][0],
                "uses": sum(forms.values()),
            }
            for meaning, forms in sorted(lexicon.items())
        }
    return result


def _intelligibility(clean: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Clean-channel accuracy for every sender->listener community pair."""
    cells: dict[tuple[int, int], list[bool]] = {}
    for event in clean:
        key = (int(event["sender_community"]), int(event["listener_community"]))
        cells.setdefault(key, []).append(bool(event["success"]))
    return {
        f"{sender}->{listener}": {
            "interactions": len(outcomes),
            "accuracy": round(sum(outcomes) / len(outcomes), 4),
        }
        for (sender, listener), outcomes in sorted(cells.items())
    }


# -- drift ----------------------------------------------------------------


def _drift_timeline(successful: list[dict[str, Any]]) -> dict[str, Any]:
    """Dominant form per meaning per epoch bucket, plus observed changes."""
    buckets: dict[str, dict[int, Counter[str]]] = {}
    for event in successful:
        bucket = int(event["epoch"]) // DRIFT_BUCKET_EPOCHS
        per_meaning = buckets.setdefault(event["meaning"], {})
        per_meaning.setdefault(bucket, Counter())[event["utterance"]] += 1
    timeline: dict[str, Any] = {}
    changes = 0
    for meaning, per_bucket in sorted(buckets.items()):
        dominant = {
            str(bucket): forms.most_common(1)[0][0]
            for bucket, forms in sorted(per_bucket.items())
        }
        forms_seen = list(dominant.values())
        changed = any(a != b for a, b in zip(forms_seen, forms_seen[1:]))
        changes += int(changed)
        timeline[meaning] = {"dominant_by_bucket": dominant, "changed": changed}
    return {"per_meaning": timeline, "meanings_with_form_change": changes}


# -- structure ------------------------------------------------------------


def _topographic_similarity(successful: list[dict[str, Any]]) -> float | None:
    """Pearson r between meaning distance and form edit distance.

    A positive value indicates compositional structure: nearby meanings get
    similar forms.
    """
    lexicon: dict[str, Counter[str]] = {}
    for event in successful:
        lexicon.setdefault(event["meaning"], Counter())[event["utterance"]] += 1
    modal = {
        meaning: forms.most_common(1)[0][0] for meaning, forms in lexicon.items()
    }
    points: list[tuple[float, float]] = []
    for one, two in combinations(sorted(modal), 2):
        distance = _meaning_distance(one, two)
        if distance is None:
            continue
        points.append(
            (float(distance), float(_edit_distance(modal[one].split(), modal[two].split())))
        )
    return _pearson(points)


def _composition_probe(successful: list[dict[str, Any]]) -> dict[str, Any]:
    """Token overlap between quantity meanings sharing object or count.

    If forms decompose into an object part and an amount part, same-object
    pairs and same-count pairs share more tokens than unrelated pairs.
    """
    lexicon: dict[str, Counter[str]] = {}
    for event in successful:
        if event["meaning"].startswith("q:"):
            lexicon.setdefault(event["meaning"], Counter())[event["utterance"]] += 1
    modal = {
        meaning: forms.most_common(1)[0][0] for meaning, forms in lexicon.items()
    }
    same_object: list[float] = []
    same_count: list[float] = []
    unrelated: list[float] = []
    for one, two in combinations(sorted(modal), 2):
        object_one, count_one = _parse_quantity(one)
        object_two, count_two = _parse_quantity(two)
        overlap = _jaccard(set(modal[one].split()), set(modal[two].split()))
        if object_one == object_two and count_one != count_two:
            same_object.append(overlap)
        elif count_one == count_two and object_one != object_two:
            same_count.append(overlap)
        elif object_one != object_two and count_one != count_two:
            unrelated.append(overlap)
    return {
        "same_object_overlap": _mean(same_object),
        "same_count_overlap": _mean(same_count),
        "unrelated_overlap": _mean(unrelated),
        "pairs": {
            "same_object": len(same_object),
            "same_count": len(same_count),
            "unrelated": len(unrelated),
        },
    }


# -- meaning space --------------------------------------------------------


def _meaning_distance(one: str, two: str) -> int | None:
    kind_one, features_one = _parse_meaning(one)
    kind_two, features_two = _parse_meaning(two)
    if kind_one != kind_two or len(features_one) != len(features_two):
        return None
    return sum(int(a != b) for a, b in zip(features_one, features_two))


def _parse_meaning(signature: str) -> tuple[str, tuple[int, ...]]:
    if signature.startswith("q:"):
        object_part, count = _parse_quantity(signature)
        _, features = _parse_meaning(object_part)
        return "q", features + (count,)
    kind, _, rest = signature.partition(":")
    return kind, tuple(int(value) for value in rest.split(":"))


def _parse_quantity(signature: str) -> tuple[str, int]:
    body = signature[2:]
    object_part, _, count = body.rpartition("*")
    return object_part, int(count)


def _edit_distance(one: list[str], two: list[str]) -> int:
    previous = list(range(len(two) + 1))
    for row, token_one in enumerate(one, start=1):
        current = [row]
        for column, token_two in enumerate(two, start=1):
            current.append(
                min(
                    previous[column] + 1,
                    current[-1] + 1,
                    previous[column - 1] + int(token_one != token_two),
                )
            )
        previous = current
    return previous[-1]


def _jaccard(one: set[str], two: set[str]) -> float:
    union = one | two
    return len(one & two) / len(union) if union else 0.0


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None
