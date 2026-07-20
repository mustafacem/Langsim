import pytest

from langsim.parsing import extract_choice, extract_utterance, parse_json_object


INVENTORY = ("ba", "kef", "zu", "mi")


def test_json_parser_skips_non_json_braces_before_the_answer() -> None:
    payload = parse_json_object('Preamble with {not json}. Final: {"utterance": "ba"}')
    assert payload == {"utterance": "ba"}


def test_json_parser_raises_without_an_object() -> None:
    with pytest.raises(ValueError):
        parse_json_object("no json here")


def test_utterance_extraction_prefers_the_json_value() -> None:
    text = 'ba kef\n{"utterance": "zu mi"}'
    assert extract_utterance(text, INVENTORY, 10) == "zu mi"


def test_utterance_extraction_recovers_a_bare_inventory_line() -> None:
    text = "Sure! Here is my message:\nBA kef zu\nHope that helps."
    assert extract_utterance(text, INVENTORY, 10) == "ba kef zu"


def test_utterance_extraction_never_accepts_prose() -> None:
    assert extract_utterance("the target is red", INVENTORY, 10) is None


def test_choice_extraction_reads_json_then_falls_back_to_pattern() -> None:
    assert extract_choice('{"choice": "c2"}', 4) == "c2"
    assert extract_choice("I pick c1 because of the evidence.", 4) == "c1"
    assert extract_choice("c9", 4) is None
    assert extract_choice("no answer", 4) is None
