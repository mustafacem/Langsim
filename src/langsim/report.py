"""Markdown report: channel health, learning, dialects, and the dictionary."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .analysis import write_analysis
from .config import RunConfig


def _load(directory: Path, name: str) -> Any:
    path = directory / name
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8")
    if name.endswith(".jsonl"):
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return json.loads(text)


def write_report(directory: Path, config: RunConfig, summary: dict[str, Any]) -> Path:
    metrics = summary["metrics"]
    analysis = write_analysis(directory)
    evolution = _load(directory, "evolution.json") or {}
    history = _load(directory, "lexicon_history.jsonl") or []
    lines: list[str] = ["# Language-evolution simulation report", ""]

    lines += [
        "## Experimental design",
        "",
        f"- Population: {config.population_size} agents in {config.communities} communities.",
        f"- Epochs: {config.epochs}; episodes per epoch: {config.episodes_per_epoch}.",
        f"- Model pool: {', '.join(summary['config'].get('model_pool', config.models))}.",
        f"- Episode mix (reference/direction/quantity): "
        f"{config.reference_weight}/{config.direction_weight}/{config.quantity_weight}.",
        f"- Curriculum: {config.initial_concepts} -> {config.max_concepts} concepts; "
        f"ecological drift every {config.drift_every} epochs.",
        f"- Demography: max age {config.max_age} epochs; inheritance bottleneck "
        f"{config.bottleneck} examples.",
        f"- Mutation probability: {config.mutation_rate}; message-token cost: "
        f"{config.message_cost}.",
        "- Public language: a closed nonce-syllable inventory; English cannot "
        "enter OASIS posts.",
        "",
    ]

    lines += [
        "## Channel health",
        "",
        f"- Interactions: {metrics['interactions']}",
        f"- Speaker-valid rate: {_pct(metrics['speaker_valid_rate'])}",
        f"- Listener-valid rate: {_pct(metrics['listener_valid_rate'])}",
        f"- Clean-channel rate: {_pct(metrics['clean_channel_rate'])}",
        "",
        "## Core results (clean channel only)",
        "",
        f"- Accuracy: {_pct(metrics['accuracy_clean'])} "
        f"(chance: {_pct(metrics['chance_baseline'])})",
        f"- Convention consistency (modal-form share): "
        f"{_pct(metrics['convention_consistency'])}",
        f"- Mean utterance length: {metrics['mean_message_length']} words; "
        f"mean word complexity: {metrics.get('mean_word_complexity')} syllables/word",
        f"- Distinct word-forms used: {metrics['vocabulary_types']}",
        f"- Homonym attempts penalised: {_pct(metrics.get('homonym_rate'))} of posts",
        f"- Zipf frequency-length correlation: {metrics['zipf_frequency_length_r']} "
        "(negative = frequent tokens shorten)",
        f"- Topographic similarity: {analysis['topographic_similarity_r']} "
        "(positive = nearby meanings get similar forms)",
        f"- Within-community accuracy: "
        f"{_pct(metrics['within_community']['accuracy_clean'])}; cross-community: "
        f"{_pct(metrics['cross_community']['accuracy_clean'])}",
        "",
    ]

    ambiguity = metrics.get("ambiguity") or {}
    lines += [
        "## Lexical ambiguity",
        "",
        "One form meaning many things is the failure mode that stalls this "
        "experiment near chance, so it is measured directly.",
        "",
        f"- Distinct successful forms: {ambiguity.get('forms')}",
        f"- Overloaded forms (serving >1 meaning): {ambiguity.get('overloaded_forms')}",
        f"- Share of form-meaning links held by overloaded forms: "
        f"{_pct(ambiguity.get('overloaded_link_share'))}",
        f"- Worst case: one form served "
        f"{ambiguity.get('max_meanings_per_form')} meanings "
        f"(mean {ambiguity.get('mean_meanings_per_form')})",
        "",
    ]

    lines += ["## Learning trajectory", ""]
    lines += [
        "| Epoch | Interactions | Clean | Accuracy | Forms | Worst ambiguity | Syll/word |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    trajectory = {row["epoch"]: row for row in analysis.get("trajectory", [])}
    for row in metrics["by_epoch"]:
        extra = trajectory.get(row["epoch"], {})
        lines.append(
            f"| {row['epoch']} | {row['interactions']} | "
            f"{_pct(row['clean_channel_rate'])} | {_pct(row['accuracy_clean'])} | "
            f"{extra.get('distinct_successful_forms', '-')} | "
            f"{extra.get('max_meanings_per_form', '-')} | "
            f"{extra.get('mean_word_complexity', '-')} |"
        )
    lines.append("")

    lines += ["## Episode kinds", ""]
    lines += [
        "| Kind | Interactions | Accuracy (clean) | Chance |",
        "| --- | ---: | ---: | ---: |",
    ]
    for kind, row in metrics["by_kind"].items():
        lines.append(
            f"| {kind} | {row['interactions']} | {_pct(row['accuracy_clean'])} | "
            f"{_pct(row['chance_baseline'])} |"
        )
    lines.append("")

    intelligibility = analysis["intelligibility"]
    if intelligibility:
        lines += ["## Mutual intelligibility (sender -> listener community)", ""]
        lines += ["| Pair | Interactions | Accuracy |", "| --- | ---: | ---: |"]
        for pair, cell in intelligibility.items():
            lines.append(
                f"| {pair} | {cell['interactions']} | {_pct(cell['accuracy'])} |"
            )
        lines.append("")

    # ---- language evolution -------------------------------------------
    evo = evolution.get("summary", {})
    if evo:
        lines += [
            "## Evolution of the language",
            "",
            f"- Word-forms ever coined: {evo.get('forms_ever')} "
            f"({evo.get('forms_by_mutation')} arose by mutation of an existing form)",
            f"- Still in use at the end: {evo.get('forms_living')}; "
            f"went extinct: {evo.get('forms_extinct')}",
            f"- Mean complexity of successful forms: "
            f"{evo.get('mean_syllables_per_word')} syllables per word",
            "",
        ]

        if history:
            lines += ["### Lexicon growth over time", ""]
            lines += [
                "| Epoch | Meanings in world | Forms alive | Forms ever | "
                "Lexicon (c0) | Ambiguous (c0) |",
                "| ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
            step = max(1, len(history) // 20)
            for snapshot in history[::step]:
                first = snapshot["communities"].get("0", {})
                lines.append(
                    f"| {snapshot['epoch']} | {snapshot['active_meanings']} | "
                    f"{snapshot['living_forms']} | {snapshot['total_forms_ever']} | "
                    f"{first.get('lexicon_size', '-')} | "
                    f"{first.get('ambiguous_forms', '-')} |"
                )
            lines.append("")

        winners = evo.get("most_successful") or []
        if winners:
            lines += ["### The most successful words", ""]
            lines += [
                "| Form | Successes | Uses | Coined (epoch) | By agent | Adopters | Meanings |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
            for item in winners:
                lines.append(
                    f"| `{item['form']}` | {item['successes']} | {item['uses']} | "
                    f"{item['coined_epoch']} | {item['coined_by']} | "
                    f"{item['adopters']} | {item['meanings']} |"
                )
            lines.append("")

        oldest = evo.get("longest_lived") or []
        if oldest:
            lines += ["### Longest-surviving words", ""]
            lines += ["| Form | Coined | Last seen | Lifespan (epochs) | Adopters |",
                      "| --- | ---: | ---: | ---: | ---: |"]
            for item in oldest:
                lines.append(
                    f"| `{item['form']}` | {item['coined_epoch']} | "
                    f"{item['last_epoch']} | {item['lifespan']} | {item['adopters']} |"
                )
            lines.append("")

        chains = evo.get("mutation_chains") or []
        if chains:
            lines += [
                "### Sound change in action",
                "",
                "Each chain follows a form into its most-used descendant, the "
                "way transmission errors accumulate into new words.",
                "",
            ]
            lines.extend(f"- " + " → ".join(f"`{form}`" for form in chain) for chain in chains)
            lines.append("")

    morphology = analysis.get("morphology") or {}
    if morphology.get("pairs", {}).get("related"):
        lines += [
            "### Morphology: are syllables carrying meaning?",
            "",
            f"- Syllable overlap between *related* meanings: "
            f"{morphology.get('syllable_overlap_related_meanings')}",
            f"- Syllable overlap between *unrelated* meanings: "
            f"{morphology.get('syllable_overlap_unrelated_meanings')}",
            f"- Distinct syllables in active use: "
            f"{morphology.get('distinct_syllables_used')}",
            "",
            "A higher figure for related meanings means shared syllables have "
            "started to mark shared features — the beginning of morphology.",
            "",
        ]

    drift = analysis["drift_timeline"]
    lines += [
        "## Semantic drift",
        "",
        f"- Meanings whose dominant form changed across epochs: "
        f"{drift['meanings_with_form_change']}",
        "",
    ]

    # ---- agent interactions --------------------------------------------
    interactions = analysis.get("interactions") or {}
    if interactions:
        lines += [
            "## Agent interactions",
            "",
            f"- Distinct speakers: {interactions.get('distinct_speakers')}; "
            f"mean conversation partners per agent: "
            f"{interactions.get('mean_partners_per_agent')}",
            f"- Listening load ranged from "
            f"{interactions.get('listener_load_spread', {}).get('min')} to "
            f"{interactions.get('listener_load_spread', {}).get('max')} messages per agent",
            "",
        ]
        influential = interactions.get("most_influential") or []
        if influential:
            lines += [
                "### Most influential agents",
                "",
                "Influence is how many *other* agents later used a form this "
                "agent was the first to say.",
                "",
                "| Agent | Other agents who adopted its forms | Forms it originated |",
                "| ---: | ---: | ---: |",
            ]
            for item in influential:
                lines.append(
                    f"| {item['agent']} | {item['adopters']} | {item['forms_originated']} |"
                )
            lines.append("")
        busiest = interactions.get("busiest_speakers") or []
        if busiest:
            lines += ["### Busiest speakers", "",
                      "| Agent | Messages sent | Successful |", "| ---: | ---: | ---: |"]
            for item in busiest:
                lines.append(f"| {item['agent']} | {item['spoke']} | {item['wins']} |")
            lines.append("")
        pairs = interactions.get("busiest_pairs") or []
        if pairs:
            lines += ["### Most frequent conversation pairs", "",
                      "| Speaker → Listener | Interactions |", "| --- | ---: |"]
            for item in pairs:
                lines.append(f"| {item['sender']} → {item['listener']} | {item['interactions']} |")
            lines.append("")

    composition = analysis["composition"]
    if composition["pairs"]["same_object"] or composition["pairs"]["same_count"]:
        lines += [
            "## Composition probe (quantity meanings)",
            "",
            f"- Token overlap, same object / different count: "
            f"{composition['same_object_overlap']}",
            f"- Token overlap, same count / different object: "
            f"{composition['same_count_overlap']}",
            f"- Token overlap, unrelated pairs: {composition['unrelated_overlap']}",
            "",
        ]

    lines += ["## Dictionary of the evolved language", ""]
    dialects = analysis["dialects"]
    if not dialects:
        lines.append("(no successful conventions were established)")
        lines.append("")
    for community, lexicon in dialects.items():
        lines.append(f"### Community {community}")
        lines.append("")
        lines += ["| Meaning | Dominant form | Successful uses |", "| --- | --- | ---: |"]
        for meaning, entry in lexicon.items():
            lines.append(f"| `{meaning}` | `{entry['form']}` | {entry['uses']} |")
        lines.append("")

    lines += [
        "## Interpretation notes",
        "",
        "- This measures an emergent public code, not whether a pretrained "
        "model reasons internally without natural language.",
        "- Channel errors (unparseable model output) are excluded from accuracy "
        "and never stored as cultural evidence.",
        "- `events.jsonl`, `ecology.jsonl`, and `demography.jsonl` contain the "
        "full public history; `analysis.json` holds the derived linguistics.",
    ]

    path = directory / "report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"
