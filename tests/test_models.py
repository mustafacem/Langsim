import json

import pytest

from langsim.models import build_pool, probe_model
from langsim.openrouter import OpenRouterError, SelectedModel


class EchoClient:
    """Answers both probe kinds correctly for models in `good`."""

    def __init__(self, good, catalog=()):
        self.good = set(good)
        self.catalog = list(catalog)
        self.probed = []

    def complete(self, messages, model, max_tokens):
        self.probed.append(model)
        if model not in self.good:
            return "As a large language model I cannot comply."
        if '"echo"' in messages[0]["content"]:
            value = messages[-1]["content"].split()[-1].rstrip(".")
            return json.dumps({"echo": int(value)})
        return json.dumps({"utterance": "bagi kolu"})

    def free_text_candidates(self, limit=8):
        return [SelectedModel(model_id, 1000) for model_id in self.catalog][:limit]


def test_probe_passes_a_reliable_model_and_fails_a_prose_model() -> None:
    client = EchoClient(good={"good/model"})
    assert probe_model(client, "good/model").passed
    assert not probe_model(client, "bad/model").passed


class FlakyClient(EchoClient):
    """Answers correctly except on the nth call, like real model variance."""

    def __init__(self, fail_on: set[int]) -> None:
        super().__init__(good={"flaky/model"})
        self.fail_on = fail_on
        self.seen = 0

    def complete(self, messages, model, max_tokens):
        self.seen += 1
        if self.seen in self.fail_on:
            return "I cannot comply."
        return super().complete(messages, model, max_tokens)


def test_one_flaky_reply_does_not_reject_an_otherwise_capable_model() -> None:
    # The gate must exclude models that cannot do the task, not models that
    # occasionally stumble; an all-or-nothing gate rejected a model that then
    # ran at 99% validity in a real run.
    result = probe_model(FlakyClient(fail_on={2}), "flaky/model")
    assert result.successes == result.trials - 1
    assert result.passed


def test_a_mostly_failing_model_is_still_rejected() -> None:
    result = probe_model(FlakyClient(fail_on={1, 2, 3, 4}), "flaky/model")
    assert not result.passed


def test_build_pool_keeps_only_survivors_and_stops_when_full() -> None:
    client = EchoClient(good={"b", "c"}, catalog=["a", "b", "c", "d"])
    pool, results = build_pool(client, ["auto"], communities=2)
    assert pool == ("b", "c")
    assert "d" not in client.probed
    assert any(result.model_id == "a" and not result.passed for result in results)


def test_build_pool_raises_when_nothing_passes() -> None:
    client = EchoClient(good=set(), catalog=["a"])
    with pytest.raises(OpenRouterError):
        build_pool(client, ["auto"], communities=1)


def test_build_pool_accepts_explicit_model_ids() -> None:
    client = EchoClient(good={"x/y"})
    pool, _ = build_pool(client, ["x/y"], communities=3)
    assert pool == ("x/y",)


class FlakyTransportClient(EchoClient):
    """Raises transport errors on the first `n` calls, then answers well."""

    def __init__(self, n_errors: int) -> None:
        super().__init__(good={"m"})
        self.n_errors = n_errors
        self.seen = 0

    def complete(self, messages, model, max_tokens):
        self.seen += 1
        if self.seen <= self.n_errors:
            raise OpenRouterError("OpenRouter HTTP 429: Provider returned error", status=429)
        return super().complete(messages, model, max_tokens)


def test_transport_errors_are_not_counted_as_capability_failures() -> None:
    # Two upstream failures then three good answers: the model is capable and
    # must pass, because 3/3 measured trials succeeded.
    result = probe_model(FlakyTransportClient(2), "m")
    assert result.transport_errors == 2
    assert result.conclusive == 3
    assert result.successes == 3
    assert result.passed


def test_a_model_that_is_mostly_unreachable_yields_no_verdict() -> None:
    # Only two trials ever measured the model: too few to judge it either way.
    result = probe_model(FlakyTransportClient(3), "m")
    assert result.conclusive == 2
    assert not result.passed


def test_capability_failures_still_reject() -> None:
    # Reachable every time, but never produces a valid answer.
    result = probe_model(EchoClient(good=set()), "bad/model")
    assert result.transport_errors == 0
    assert not result.passed
