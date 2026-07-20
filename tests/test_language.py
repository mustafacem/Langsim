from random import Random

import pytest

from langsim.language import (
    DEFAULT_SYLLABARY,
    ENGLISH_BLOCKLIST,
    LanguageValidator,
    syllable_profile,
    word_complexity,
)


def test_syllabary_is_closed_unique_and_spread_across_onsets() -> None:
    assert len(DEFAULT_SYLLABARY) == 64
    assert len(set(DEFAULT_SYLLABARY)) == 64
    # A stride sample must not collapse onto one onset.
    onsets = {syllable[0] for syllable in DEFAULT_SYLLABARY}
    assert len(onsets) >= 8


def test_segmentation_finds_the_fewest_syllable_spelling() -> None:
    validator = LanguageValidator(syllables=("ba", "ken", "baken", "tu"))
    # "baken" is spellable as one syllable or as ba+ken; prefer the shorter.
    assert validator.segment("baken") == ("baken",)
    assert validator.segment("batu") == ("ba", "tu")
    assert validator.segment("zzz") is None


def test_words_may_be_multi_syllable_and_utterances_multi_word() -> None:
    validator = LanguageValidator()
    rng = Random(3)
    word = validator.coin(rng, syllables=3)
    assert len(validator.segment(word) or ()) == 3
    utterance = " ".join(validator.coin(rng) for _ in range(3))
    result = validator.validate(utterance)
    assert result.accepted
    assert word_complexity(result.utterance, validator) >= 1.0


@pytest.mark.parametrize(
    "candidate,reason",
    [
        (None, "not_a_string"),
        ("", "empty"),
        ("dog", "english_word"),
        ("hello", "unspellable"),
        ("ba!", "not_alphabetic"),
        ("ba " * 9, "wrong_length"),
    ],
)
def test_validator_rejects_invalid_candidates(candidate, reason) -> None:
    result = LanguageValidator().validate(candidate)
    assert not result.accepted
    assert result.reason == reason


def test_english_prose_can_never_validate() -> None:
    validator = LanguageValidator()
    for sentence in (
        "the enemy is coming from the north",
        "I do not understand this task",
        "water food shelter",
    ):
        assert not validator.validate(sentence).accepted


def test_blocklisted_words_are_rejected_even_if_spellable() -> None:
    validator = LanguageValidator()
    spellable_english = [
        word for word in ENGLISH_BLOCKLIST if validator.segment(word) is not None
    ]
    assert spellable_english, "blocklist should matter; otherwise it is dead weight"
    for word in spellable_english[:20]:
        assert validator.validate(word).reason == "english_word"


def test_mutation_stays_well_formed_across_long_chains() -> None:
    validator = LanguageValidator()
    rng = Random(11)
    current = " ".join(validator.coin(rng, syllables=3) for _ in range(3))
    for _ in range(200):
        current = validator.mutate(current, rng)
        assert validator.validate(current).accepted


def test_mutation_can_erode_a_word_toward_fewer_syllables() -> None:
    validator = LanguageValidator()
    rng = Random(7)
    start = validator.coin(rng, syllables=3)
    seen_shorter = False
    for _ in range(200):
        mutated = validator.mutate(start, rng)
        if validator.validate(mutated).accepted:
            parts = validator.segment(mutated.split()[0])
            if parts is not None and len(parts) < 3:
                seen_shorter = True
                break
    assert seen_shorter


def test_syllable_profile_exposes_word_internal_structure() -> None:
    validator = LanguageValidator(syllables=("ba", "ken", "tu"))
    profile = syllable_profile("baken tuba", validator)
    assert profile == ["ba", "ken", "tu", "ba"]


def test_only_valid_utterances_can_mutate() -> None:
    with pytest.raises(ValueError):
        LanguageValidator().mutate("hello world", Random(1))
