"""Tracking the life history of the language itself.

Metrics say how well the population communicates; this module records how the
language got there — when a form was coined and by whom, which forms displaced
which, which survived, and how each community's lexicon looked at every epoch.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .language import LanguageValidator, syllable_profile


@dataclass
class FormRecord:
    """The biography of one word-form."""

    form: str
    coined_epoch: int
    coined_by: int
    community: int
    parent: str | None = None          # the form it mutated from, if any
    origin: str = "coined"             # coined | mutation
    uses: int = 0
    successes: int = 0
    last_epoch: int = 0
    meanings: Counter = field(default_factory=Counter)
    adopters: set = field(default_factory=set)

    def as_json(self) -> dict[str, Any]:
        values = asdict(self)
        values["meanings"] = dict(self.meanings)
        values["adopters"] = sorted(self.adopters)
        return values


class EvolutionLog:
    """Accumulates the language's history across a run."""

    def __init__(self, validator: LanguageValidator) -> None:
        self.validator = validator
        self.forms: dict[str, FormRecord] = {}
        self.events: list[dict[str, Any]] = []
        self.snapshots: list[dict[str, Any]] = []

    # -- recording ---------------------------------------------------------

    def observe_utterance(
        self,
        form: str,
        epoch: int,
        speaker_id: int,
        community: int,
        meaning: str,
        success: bool,
        parent: str | None = None,
    ) -> None:
        record = self.forms.get(form)
        if record is None:
            record = FormRecord(
                form=form,
                coined_epoch=epoch,
                coined_by=speaker_id,
                community=community,
                parent=parent,
                origin="mutation" if parent else "coined",
            )
            self.forms[form] = record
            self.events.append(
                {
                    "epoch": epoch,
                    "type": "form_coined" if not parent else "form_mutated",
                    "form": form,
                    "parent": parent,
                    "by": speaker_id,
                    "community": community,
                    "meaning": meaning,
                }
            )
        record.uses += 1
        record.successes += int(success)
        record.last_epoch = epoch
        record.adopters.add(speaker_id)
        if success:
            record.meanings[meaning] += 1

    def snapshot(self, epoch: int, population: Any, active_meanings: int) -> None:
        """Freeze each community's lexicon and summary stats for this epoch."""
        communities: dict[str, Any] = {}
        for community in sorted({a.community for a in population.agents.values()}):
            lexicon = population.community_lexicon(community)
            dominant = {
                meaning: forms.most_common(1)[0][0]
                for meaning, forms in lexicon.items()
                if forms
            }
            form_to_meanings: dict[str, set[str]] = {}
            for meaning, form in dominant.items():
                form_to_meanings.setdefault(form, set()).add(meaning)
            ambiguous = sum(1 for m in form_to_meanings.values() if len(m) > 1)
            communities[str(community)] = {
                "lexicon_size": len(dominant),
                "distinct_forms": len(form_to_meanings),
                "ambiguous_forms": ambiguous,
                "dominant": dominant,
            }
        self.snapshots.append(
            {
                "epoch": epoch,
                "active_meanings": active_meanings,
                "living_forms": sum(
                    1 for r in self.forms.values() if r.last_epoch >= epoch - 2
                ),
                "total_forms_ever": len(self.forms),
                "communities": communities,
            }
        )

    def note(self, epoch: int, kind: str, **fields: Any) -> None:
        self.events.append({"epoch": epoch, "type": kind, **fields})

    # -- derived history ---------------------------------------------------

    def summary(self, final_epoch: int) -> dict[str, Any]:
        living = [r for r in self.forms.values() if r.last_epoch >= final_epoch - 2]
        extinct = [r for r in self.forms.values() if r.last_epoch < final_epoch - 2]
        successful = [r for r in self.forms.values() if r.successes > 0]
        complexities = [
            len(syllable_profile(r.form, self.validator)) / max(1, len(r.form.split()))
            for r in successful
        ]
        return {
            "forms_ever": len(self.forms),
            "forms_living": len(living),
            "forms_extinct": len(extinct),
            "forms_by_mutation": sum(1 for r in self.forms.values() if r.origin == "mutation"),
            "mean_syllables_per_word": round(sum(complexities) / len(complexities), 3)
            if complexities
            else None,
            "most_successful": [
                {
                    "form": r.form,
                    "successes": r.successes,
                    "uses": r.uses,
                    "coined_epoch": r.coined_epoch,
                    "coined_by": r.coined_by,
                    "adopters": len(r.adopters),
                    "meanings": len(r.meanings),
                }
                for r in sorted(successful, key=lambda r: -r.successes)[:12]
            ],
            "longest_lived": [
                {
                    "form": r.form,
                    "coined_epoch": r.coined_epoch,
                    "last_epoch": r.last_epoch,
                    "lifespan": r.last_epoch - r.coined_epoch + 1,
                    "adopters": len(r.adopters),
                }
                for r in sorted(
                    successful, key=lambda r: -(r.last_epoch - r.coined_epoch)
                )[:10]
            ],
            "mutation_chains": self._chains(),
        }

    def _chains(self, limit: int = 8) -> list[list[str]]:
        """Descent chains showing a form eroding into its descendants."""
        children: dict[str, list[str]] = {}
        for record in self.forms.values():
            if record.parent:
                children.setdefault(record.parent, []).append(record.form)
        roots = [
            form for form, record in self.forms.items()
            if record.parent is None and form in children
        ]
        chains: list[list[str]] = []
        for root in roots:
            chain = [root]
            current = root
            while current in children:
                # Follow the most-used descendant for a representative line.
                current = max(children[current], key=lambda f: self.forms[f].uses)
                chain.append(current)
                if len(chain) > 6:
                    break
            if len(chain) > 1:
                chains.append(chain)
        return sorted(chains, key=len, reverse=True)[:limit]

    # -- persistence -------------------------------------------------------

    def write(self, directory: Path, final_epoch: int) -> dict[str, Any]:
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "evolution_events.jsonl").open("w", encoding="utf-8") as handle:
            for event in self.events:
                handle.write(json.dumps(event, sort_keys=True) + "\n")
        with (directory / "lexicon_history.jsonl").open("w", encoding="utf-8") as handle:
            for snapshot in self.snapshots:
                handle.write(json.dumps(snapshot, sort_keys=True) + "\n")
        payload = {
            "summary": self.summary(final_epoch),
            "forms": [record.as_json() for record in self.forms.values()],
        }
        (directory / "evolution.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return payload

    def to_state(self) -> dict[str, Any]:
        return {
            "forms": [record.as_json() for record in self.forms.values()],
            "events": self.events,
            "snapshots": self.snapshots,
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        self.forms = {}
        for values in state["forms"]:
            meanings = Counter(values.pop("meanings", {}))
            adopters = set(values.pop("adopters", []))
            record = FormRecord(**values)
            record.meanings = meanings
            record.adopters = adopters
            self.forms[record.form] = record
        self.events = list(state["events"])
        self.snapshots = list(state["snapshots"])
