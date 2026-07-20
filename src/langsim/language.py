"""The public language boundary: validator, inventory, and mutation."""

from __future__ import annotations

from dataclasses import dataclass
from random import Random
from typing import Iterable


# They are deliberately pronounceable but do not encode meanings. The set is
# closed for a run; agents can innovate through ordering and combinations.
DEFAULT_NONCE_TOKENS = (
    "ba", "de", "gi", "ko", "lu", "mi", "na", "po", "ru", "se",
    "ta", "ve", "zu", "kef", "mop", "ril", "suv", "tan", "vik", "zom",
)


@dataclass(frozen=True)
class ValidationResult:
    accepted: bool
    utterance: str | None
    reason: str | None = None


class LanguageValidator:
    """Allows only a bounded sequence of tokens from the public inventory."""

    def __init__(
        self,
        tokens: Iterable[str] = DEFAULT_NONCE_TOKENS,
        min_tokens: int = 1,
        max_tokens: int = 8,
    ) -> None:
        self.tokens = frozenset(tokens)
        self.min_tokens = min_tokens
        self.max_tokens = max_tokens
        if not self.tokens:
            raise ValueError("The nonce inventory cannot be empty")

    def validate(self, candidate: object) -> ValidationResult:
        if not isinstance(candidate, str):
            return ValidationResult(False, None, "not_a_string")
        normalized = " ".join(candidate.lower().strip().split())
        if not normalized:
            return ValidationResult(False, None, "empty")
        parts = normalized.split(" ")
        if not self.min_tokens <= len(parts) <= self.max_tokens:
            return ValidationResult(False, None, "wrong_length")
        unknown = [token for token in parts if token not in self.tokens]
        if unknown:
            # This also rejects English, punctuation, digits, and model prose.
            return ValidationResult(False, None, "out_of_inventory")
        return ValidationResult(True, normalized)

    def mutate(self, utterance: str, rng: Random) -> str:
        """Return one small, valid transmission mutation.

        Mutation never injects a semantic label or an English word. A caller
        chooses whether to apply it, preserving a distinct mutation rate.
        """
        result = self.validate(utterance)
        if not result.accepted or result.utterance is None:
            raise ValueError("Only a valid utterance can mutate")
        parts = result.utterance.split()
        operation = rng.choice(("replace", "insert", "delete"))
        if operation == "replace":
            parts[rng.randrange(len(parts))] = rng.choice(tuple(self.tokens))
        elif operation == "insert" and len(parts) < self.max_tokens:
            parts.insert(rng.randrange(len(parts) + 1), rng.choice(tuple(self.tokens)))
        elif operation == "delete" and len(parts) > self.min_tokens:
            del parts[rng.randrange(len(parts))]
        return " ".join(parts)

