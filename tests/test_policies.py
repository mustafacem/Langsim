from random import Random

from langsim.config import RunConfig
from langsim.language import LanguageValidator
from langsim.openrouter import OpenRouterError
from langsim.policies import ListenerPolicy, SpeakerPolicy
from langsim.population import Population
from langsim.world import Episode


class ScriptedClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def complete(self, messages, model, max_tokens):
        self.calls += 1
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def _episode() -> Episode:
    return Episode(
        kind="reference",
        target_signature="o:1:2:3",
        candidates=("o:1:2:3", "o:4:1:2", "o:2:2:1", "o:3:3:3"),
        target_index=0,
    )


def _agent():
    return Population(RunConfig())[0]


def test_speaker_accepts_valid_json_utterance_first_try() -> None:
    client = ScriptedClient(['{"utterance": "bagi kolu"}'])
    policy = SpeakerPolicy(client, LanguageValidator())
    decision = policy.produce(_agent(), _episode(), "m", Random(1))
    assert decision.valid and decision.utterance == "bagi kolu"
    assert decision.retries == 0 and not decision.channel_error


def test_every_worked_example_in_the_speaker_prompt_is_itself_valid() -> None:
    # A malformed example teaches the model to produce rejected words; a
    # fixed hand-written one previously caused a third of all failures.
    import re

    validator = LanguageValidator()
    policy = SpeakerPolicy(ScriptedClient([]), validator)
    for seed in range(40):
        prompt = policy.prompt(_agent(), _episode(), Random(seed))
        system = prompt[0]["content"]
        assert "Valid examples:" in system
        for word in re.findall(r"'([a-z]+)'", system):
            assert validator.validate(word).accepted, f"bad example {word!r}"


def test_speaker_prompt_only_offers_syllables_it_also_lists() -> None:
    import re

    validator = LanguageValidator()
    policy = SpeakerPolicy(ScriptedClient([]), validator)
    system = policy.prompt(_agent(), _episode(), Random(5))[0]["content"]
    listed = set(re.search(r"no spaces inside a word: (.+)", system).group(1).split())
    for parts in re.findall(r"\(= ([a-z +]+)\)", system):
        assert set(parts.split(" + ")) <= listed


def test_speaker_retries_once_then_reports_channel_error() -> None:
    client = ScriptedClient(["I refuse to answer.", "still prose"])
    policy = SpeakerPolicy(client, LanguageValidator())
    decision = policy.produce(_agent(), _episode(), "m", Random(1))
    assert not decision.valid and decision.channel_error
    assert decision.retries == 1
    assert client.calls == 2


def test_speaker_recovers_bare_utterance_line_without_json() -> None:
    client = ScriptedClient(["My answer:\nbagi kolu mina"])
    policy = SpeakerPolicy(client, LanguageValidator())
    decision = policy.produce(_agent(), _episode(), "m", Random(1))
    assert decision.valid and decision.utterance == "bagi kolu mina"


def test_speaker_maps_transport_failure_to_channel_error() -> None:
    client = ScriptedClient([OpenRouterError("boom")])
    policy = SpeakerPolicy(client, LanguageValidator())
    decision = policy.produce(_agent(), _episode(), "m", Random(1))
    assert decision.reason == "model_error" and decision.channel_error


def test_listener_parses_choice_with_retry() -> None:
    client = ScriptedClient(["unhelpful text", '{"choice": "c3"}'])
    policy = ListenerPolicy(client)
    decision = policy.choose(_agent(), _episode(), "bagi kolu", "m")
    assert decision.valid and decision.choice == "c3"
    assert decision.retries == 1


def test_listener_gives_up_cleanly_after_two_bad_replies() -> None:
    client = ScriptedClient(["nope", "still nope"])
    policy = ListenerPolicy(client)
    decision = policy.choose(_agent(), _episode(), "bagi kolu", "m")
    assert not decision.valid and decision.channel_error
