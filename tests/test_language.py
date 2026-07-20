from random import Random

import pytest

from langsim.language import DEFAULT_NONCE_TOKENS, LanguageValidator


ENGLISH_WORDS = {
    "no", "so", "to", "do", "go", "me", "we", "be", "he", "it", "an", "in",
    "on", "at", "lo", "ma", "pa", "la", "ha", "oh", "ah", "am", "as", "by",
    "if", "is", "of", "or", "up", "us",
}


def test_inventory_is_large_unique_and_contains_no_english_words() -> None:
    assert len(DEFAULT_NONCE_TOKENS) == 40
    assert len(set(DEFAULT_NONCE_TOKENS)) == 40
    assert not set(DEFAULT_NONCE_TOKENS) & ENGLISH_WORDS


def test_validator_normalizes_a_valid_nonce_utterance() -> None:
    result = LanguageValidator().validate("  BA   kef\tzu ")
    assert result.accepted
    assert result.utterance == "ba kef zu"


@pytest.mark.parametrize(
    "candidate,reason",
    [
        (None, "not_a_string"),
        ("", "empty"),
        ("the enemy comes", "out_of_inventory"),
        ("ba " * 11, "wrong_length"),
        ("ba!", "out_of_inventory"),
    ],
)
def test_validator_rejects_invalid_candidates(candidate, reason) -> None:
    result = LanguageValidator().validate(candidate)
    assert not result.accepted
    assert result.reason == reason


def test_mutations_stay_valid_and_bounded() -> None:
    validator = LanguageValidator()
    rng = Random(3)
    for _ in range(300):
        mutated = validator.mutate("ba kef zu mi", rng)
        assert validator.validate(mutated).accepted


def test_single_token_utterance_survives_every_mutation_operation() -> None:
    validator = LanguageValidator()
    rng = Random(5)
    for _ in range(100):
        mutated = validator.mutate("ba", rng)
        assert validator.validate(mutated).accepted


def test_only_valid_utterances_can_mutate() -> None:
    with pytest.raises(ValueError):
        LanguageValidator().mutate("hello world", Random(1))
