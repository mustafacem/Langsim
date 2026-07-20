"""Human-readable, reproducible experiment reporting."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

from .config import RunConfig
from .metrics import InteractionEvent


CHANCE_ACCURACY = 0.25  # The reference world presents exactly four choices.


def write_report(
    directory: Path,
    config: RunConfig,
    summary: dict[str, Any],
    events: Iterable[InteractionEvent],
) -> Path:
    """Create a report without exposing raw LLM responses or credentials."""
    metrics = summary["metrics"]
    accuracy = metrics["task_accuracy"]
    conclusion = _accuracy_conclusion(accuracy)
    lines = [
        "# Language-evolution simulation report",
        "",
        "## Experimental design",
        "",
        f"- Population: {config.population_size} agents in {config.communities} communities.",
        f"- Generations: {config.generations}; interactions per generation: {config.trials_per_generation}.",
        f"- Stable semantic inventory: {config.concept_count} reusable referents.",
        f"- Community model assignment: {', '.join(config.model_pool)}.",
        f"- Turnover: {config.turnover_fraction:.0%}; mutation probability: {config.mutation_rate:.0%}; message-token cost: {config.message_cost:.3f}.",
        "- Task: a four-way private-observation reference game; random-choice accuracy is 25%.",
        "- Public language: 1–8 tokens from a closed nonce-syllable inventory; English cannot enter OASIS posts.",
        "",
        "## Core results",
        "",
        f"- Interactions: {metrics['interactions']}",
        f"- Task accuracy: {_percent(accuracy)} (chance: 25.0%)",
        f"- Valid public-language rate: {_percent(metrics['valid_public_language_rate'])}",
        f"- Mean public message length: {metrics['mean_message_length']} tokens",
        f"- Vocabulary types observed: {metrics['vocabulary_types']}",
        f"- Within-community accuracy: {_percent(metrics['within_community_accuracy'])}",
        f"- Cross-community accuracy: {_percent(metrics['cross_community_accuracy'])}",
        f"- Controlled-mutation rate observed: {_percent(metrics['mutation_rate_observed'])}",
        "",
        "## Learning trajectory",
        "",
        "| Generation | Interactions | Accuracy | Valid language | Mean length |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in metrics["by_generation"]:
        lines.append(
            f"| {row['generation']} | {row['interactions']} | {_percent(row['task_accuracy'])} | "
            f"{_percent(row['valid_public_language_rate'])} | {row['mean_message_length']} |"
        )
    lines.extend([
        "",
        "## Sender-model comparison",
        "",
        "| Model | Interactions | Accuracy | Valid language | Mean length |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for model, row in metrics["by_sender_model"].items():
        lines.append(
            f"| {model} | {row['interactions']} | {_percent(row['task_accuracy'])} | "
            f"{_percent(row['valid_public_language_rate'])} | {row['mean_message_length']} |"
        )
    lines.extend([
        "",
        "## Interpretation",
        "",
        conclusion,
        "This measures an emergent public code, not whether a pretrained model reasons internally without natural language.",
        "Raw model responses are intentionally excluded from the report; `events.jsonl` contains only validated public utterances and scored outcomes.",
        "",
        "## Reproducibility",
        "",
        "- `summary.json` contains the full configuration and aggregated metrics.",
        "- `events.jsonl` contains one scored interaction per line.",
        "- `oasis.db` contains OASIS posts, likes, recommendations, and action traces.",
    ])
    path = directory / "report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _accuracy_conclusion(accuracy: float | None) -> str:
    if accuracy is None:
        return "No scored interactions were recorded."
    if accuracy > CHANCE_ACCURACY:
        return "Accuracy is above the chance baseline, consistent with useful conventions emerging in this run."
    if accuracy == CHANCE_ACCURACY:
        return "Accuracy matches chance; this run does not yet show useful shared conventions."
    return "Accuracy is below chance; this run does not yet show reliable shared conventions."
