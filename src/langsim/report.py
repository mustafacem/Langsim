"""Markdown report: channel health, learning, dialects, and the dictionary."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .analysis import write_analysis
from .config import RunConfig


def write_report(directory: Path, config: RunConfig, summary: dict[str, Any]) -> Path:
    metrics = summary["metrics"]
    analysis = write_analysis(directory)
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
        f"- Mean message length: {metrics['mean_message_length']} tokens; "
        f"vocabulary types: {metrics['vocabulary_types']}",
        f"- Zipf frequency-length correlation: {metrics['zipf_frequency_length_r']} "
        "(negative = frequent tokens shorten)",
        f"- Topographic similarity: {analysis['topographic_similarity_r']} "
        "(positive = nearby meanings get similar forms)",
        f"- Within-community accuracy: "
        f"{_pct(metrics['within_community']['accuracy_clean'])}; cross-community: "
        f"{_pct(metrics['cross_community']['accuracy_clean'])}",
        "",
    ]

    lines += ["## Learning trajectory", ""]
    lines += [
        "| Epoch | Interactions | Clean | Accuracy (clean) | Mean length |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in metrics["by_epoch"]:
        lines.append(
            f"| {row['epoch']} | {row['interactions']} | "
            f"{_pct(row['clean_channel_rate'])} | {_pct(row['accuracy_clean'])} | "
            f"{row['mean_message_length']} |"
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

    drift = analysis["drift_timeline"]
    lines += [
        "## Semantic drift",
        "",
        f"- Meanings whose dominant form changed across epochs: "
        f"{drift['meanings_with_form_change']}",
        "",
    ]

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
