import pytest

from langsim.openrouter import BudgetExhausted, OpenRouterClient, OpenRouterError


class CatalogClient(OpenRouterClient):
    def __init__(self, catalog):
        super().__init__("not-a-real-key")
        self._test_catalog = catalog

    def list_models(self):
        return self._test_catalog


def test_auto_selection_uses_zero_price_text_models_only() -> None:
    client = CatalogClient([
        {"id": "paid", "pricing": {"prompt": "0.1", "completion": "0"}},
        {"id": "image", "pricing": {"prompt": "0", "completion": "0"}, "architecture": {"output_modalities": ["image"]}},
        {"id": "audio", "pricing": {"prompt": "0", "completion": "0"}, "context_length": 10000, "architecture": {"output_modalities": ["text", "audio"]}},
        {"id": "short", "pricing": {"prompt": "0", "completion": "0"}, "context_length": 100},
        {"id": "long", "pricing": {"prompt": "0.0", "completion": 0}, "context_length": 1000},
    ])
    assert client.resolve_model("auto") == "long"
    assert [item.model_id for item in client.free_text_candidates()] == ["long", "short"]


def test_retryable_statuses_back_off_and_eventually_surface() -> None:
    sleeps = []
    client = OpenRouterClient("key", max_attempts=3, sleeper=sleeps.append)
    attempts = []

    def failing_once(path, method, body=None):
        attempts.append(1)
        raise OpenRouterError("OpenRouter HTTP 429", status=429)

    client._request_once = failing_once
    with pytest.raises(OpenRouterError):
        client._request("/chat/completions", "POST", {})
    assert len(attempts) == 3
    assert len(sleeps) == 2


def test_non_retryable_errors_fail_fast() -> None:
    client = OpenRouterClient("key", max_attempts=3, sleeper=lambda _: None)
    attempts = []

    def failing(path, method, body=None):
        attempts.append(1)
        raise OpenRouterError("OpenRouter HTTP 401", status=401)

    client._request_once = failing
    with pytest.raises(OpenRouterError):
        client._request("/x", "GET")
    assert len(attempts) == 1


def test_budget_caps_chat_calls() -> None:
    client = OpenRouterClient("key")
    client.set_budget(2)
    client._request = lambda path, method, body=None: {
        "choices": [{"message": {"content": "ok"}}]
    }
    messages = [{"role": "user", "content": "hi"}]
    assert client.complete(messages, "m", 10) == "ok"
    assert client.complete(messages, "m", 10) == "ok"
    with pytest.raises(BudgetExhausted):
        client.complete(messages, "m", 10)
    assert client.calls_made == 2
