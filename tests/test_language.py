from random import Random

from langsim.language import LanguageValidator


def test_validator_normalizes_a_valid_nonce_utterance() -> None:
    result = LanguageValidator().validate("  BA   kef  ")
    assert result.accepted
    assert result.utterance == "ba kef"


def test_validator_rejects_english_and_punctuation() -> None:
    validator = LanguageValidator()
    assert validator.validate("the target is red").reason == "out_of_inventory"
    assert validator.validate("ba!").reason == "out_of_inventory"


def test_mutation_remains_valid() -> None:
    validator = LanguageValidator()
    mutated = validator.mutate("ba kef", Random(3))
    assert validator.validate(mutated).accepted

