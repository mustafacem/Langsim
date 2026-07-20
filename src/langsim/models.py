"""Preflight testing of candidate models before they join the population.

A model that cannot return a small parseable answer under the experiment's
real token budget would register as communication failure and poison the
science. Every model is probed first; only reliable ones get communities.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .language import LanguageValidator
from .openrouter import ChatClient, DailyQuotaExhausted, OpenRouterError
from .parsing import extract_utterance, parse_json_object


PROBE_MAX_TOKENS = 128


@dataclass(frozen=True)
class ProbeResult:
    model_id: str
    trials: int
    successes: int
    passed: bool


# The gate exists to exclude models that cannot do the task at all (observed
# scores of 0/3 and 1/3), not to demand perfection. A near-perfect threshold
# on a handful of trials rejects models that then run at 99% in practice, so
# the probe is deliberately wider and more forgiving than it first was.
DEFAULT_PROBE_TRIALS = 5
DEFAULT_PROBE_THRESHOLD = 0.6


def probe_model(
    client: ChatClient,
    model_id: str,
    trials: int = DEFAULT_PROBE_TRIALS,
    threshold: float = DEFAULT_PROBE_THRESHOLD,
) -> ProbeResult:
    """One echo trial plus real constrained-utterance trials.

    An echo alone is not predictive: models have passed it and then burned
    their whole budget reasoning about the speaker task. The probe must be
    the task.
    """
    validator = LanguageValidator()
    successes = 0
    for trial in range(trials):
        if trial == 0:
            passed = _echo_trial(client, model_id, value=11)
        else:
            passed = _utterance_trial(client, model_id, validator, trial)
        successes += int(passed)
    return ProbeResult(
        model_id=model_id,
        trials=trials,
        successes=successes,
        passed=successes / trials >= threshold,
    )


def _echo_trial(client: ChatClient, model_id: str, value: int) -> bool:
    messages = [
        {
            "role": "system",
            "content": (
                "Reply with exactly one JSON object of the form "
                '{"echo": <value>} where <value> is the integer supplied by '
                "the user. No other text, no Markdown."
            ),
        },
        {"role": "user", "content": f"The value is {value}."},
    ]
    try:
        payload = parse_json_object(
            client.complete(messages, model_id, max_tokens=PROBE_MAX_TOKENS)
        )
    except DailyQuotaExhausted:
        raise
    except (OpenRouterError, ValueError):
        return False
    return str(payload.get("echo")) == str(value)


def _utterance_trial(
    client: ChatClient, model_id: str, validator: LanguageValidator, trial: int
) -> bool:
    syllabary = " ".join(validator.syllables)
    messages = [
        {
            "role": "system",
            "content": (
                "You are a speaker in a cooperative reference game. Build each "
                "word by joining 1-3 syllables from this syllabary with no "
                f"spaces inside a word: {syllabary}\n"
                f"An utterance is {validator.min_words} to {validator.max_words} "
                "such words separated by single spaces. "
                'Reply with exactly one JSON object: {"utterance": "..."}.'
            ),
        },
        {
            "role": "user",
            "content": (
                f"Secret target meaning: [o:{trial}:2:1] (task type: reference).\n"
                "Your public evidence so far:\n(no public examples yet)\n"
                "Produce the public utterance now."
            ),
        },
    ]
    try:
        response = client.complete(messages, model_id, max_tokens=PROBE_MAX_TOKENS)
    except DailyQuotaExhausted:
        raise
    except OpenRouterError:
        return False
    candidate = extract_utterance(response, validator, validator.max_words)
    return validator.validate(candidate).accepted


def build_pool(
    client: ChatClient,
    requested: list[str],
    communities: int,
    trials: int = DEFAULT_PROBE_TRIALS,
    threshold: float = DEFAULT_PROBE_THRESHOLD,
    auto_candidates: int = 8,
) -> tuple[tuple[str, ...], list[ProbeResult]]:
    """Preflight requested models (or the live free catalog for `auto`).

    Returns up to `communities` distinct passing models; assignment to
    communities is round-robin over this pool, so one passing model is enough.
    """
    candidate_ids: list[str] = []
    for entry in requested:
        if entry.strip().lower() == "auto":
            catalog = getattr(client, "free_text_candidates", None)
            if catalog is None:
                raise OpenRouterError("This client cannot enumerate free models")
            for item in catalog(limit=auto_candidates):
                if item.model_id not in candidate_ids:
                    candidate_ids.append(item.model_id)
        elif entry not in candidate_ids:
            candidate_ids.append(entry)

    results: list[ProbeResult] = []
    survivors: list[str] = []
    for model_id in candidate_ids:
        result = probe_model(client, model_id, trials=trials, threshold=threshold)
        results.append(result)
        if result.passed:
            survivors.append(model_id)
        if len(survivors) >= communities:
            break
    if not survivors:
        failed = ", ".join(f"{r.model_id} ({r.successes}/{r.trials})" for r in results)
        raise OpenRouterError(
            f"No candidate model passed preflight. Probed: {failed or 'none'}"
        )
    return tuple(survivors), results


def write_preflight_report(directory: Path, results: list[ProbeResult]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "preflight.json").write_text(
        json.dumps([asdict(result) for result in results], indent=2) + "\n",
        encoding="utf-8",
    )
