import pytest

from langsim.language import LanguageValidator
from langsim.parsing import extract_choice, extract_utterance, parse_json_object


# A tiny closed syllabary keeps these cases readable.
VALIDATOR = LanguageValidator(syllables=("ba", "kef", "zu", "mi"), max_words=6)


def test_json_parser_skips_non_json_braces_before_the_answer() -> None:
    payload = parse_json_object('Preamble with {not json}. Final: {"utterance": "ba"}')
    assert payload == {"utterance": "ba"}


def test_json_parser_raises_without_an_object() -> None:
    with pytest.raises(ValueError):
        parse_json_object("no json here")


def test_utterance_extraction_prefers_the_json_value() -> None:
    text = 'bakef\n{"utterance": "zumi"}'
    assert extract_utterance(text, VALIDATOR, 6) == "zumi"


def test_utterance_extraction_recovers_a_bare_line_of_well_formed_words() -> None:
    text = "Sure! Here is my message:\nBAkef zumi\nHope that helps."
    assert extract_utterance(text, VALIDATOR, 6) == "bakef zumi"


def test_utterance_extraction_never_accepts_prose() -> None:
    assert extract_utterance("the target is red", VALIDATOR, 6) is None
    assert extract_utterance("I cannot comply with that", VALIDATOR, 6) is None


def test_utterance_extraction_rejects_unspellable_words() -> None:
    assert extract_utterance("xyzzy plugh", VALIDATOR, 6) is None


def test_choice_extraction_reads_json_then_falls_back_to_pattern() -> None:
    assert extract_choice('{"choice": "c2"}', 4) == "c2"
    assert extract_choice("I pick c1 because of the evidence.", 4) == "c1"
    assert extract_choice("c9", 4) is None
    assert extract_choice("no answer", 4) is None
