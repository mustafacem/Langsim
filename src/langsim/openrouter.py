"""OpenRouter client: free-model selection, capability-aware calls, backoff."""

from __future__ import annotations

import json
import os
import random
import threading
import time
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Callable, Protocol, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

_RETRYABLE_STATUSES = frozenset({429, 500, 502, 503, 504})


class OpenRouterError(RuntimeError):
    """A request failed without exposing an authorization credential."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class BudgetExhausted(OpenRouterError):
    """The configured per-run LLM call budget has been spent."""


class DailyQuotaExhausted(OpenRouterError):
    """The account's daily free-model allowance is gone until it resets.

    OpenRouter returns 429 both for short bursts and for the account-wide
    daily cap (`free-models-per-day...`), but only the former is worth
    retrying. Treating them alike wastes one quota unit per retry on calls
    that cannot succeed until the reset.
    """


class ChatClient(Protocol):
    def complete(
        self, messages: Sequence[dict[str, str]], model: str, max_tokens: int
    ) -> str:
        ...


@dataclass(frozen=True)
class SelectedModel:
    model_id: str
    context_length: int


class OpenRouterClient:
    def __init__(
        self,
        api_key: str,
        base_url: str = OPENROUTER_BASE_URL,
        max_attempts: int = 5,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        if not api_key:
            raise ValueError("An OpenRouter API key is required")
        self._api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.max_attempts = max_attempts
        self._sleeper = sleeper
        self._catalog: list[dict[str, Any]] | None = None
        self._budget: int | None = None
        self._calls_made = 0
        self._counter_lock = threading.Lock()

    @classmethod
    def from_environment(cls) -> "OpenRouterClient":
        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise OpenRouterError(
                "OPENROUTER_API_KEY is not set. Export it in the shell before running."
            )
        return cls(api_key=api_key)

    # -- budget -----------------------------------------------------------

    def set_budget(self, budget: int | None) -> None:
        """Cap total chat calls for this client; None removes the cap."""
        self._budget = budget if budget and budget > 0 else None

    @property
    def calls_made(self) -> int:
        return self._calls_made

    # -- catalog ----------------------------------------------------------

    def list_models(self) -> list[dict[str, Any]]:
        if self._catalog is None:
            payload = self._request("/models", method="GET")
            data = payload.get("data") if isinstance(payload, dict) else None
            if not isinstance(data, list):
                raise OpenRouterError("OpenRouter returned an invalid model catalog")
            self._catalog = [item for item in data if isinstance(item, dict)]
        return self._catalog

    def free_text_candidates(self, limit: int = 8) -> list[SelectedModel]:
        """Currently free plain-text chat models, largest context first."""
        candidates: list[SelectedModel] = []
        for item in self.list_models():
            model_id = item.get("id")
            pricing = item.get("pricing", {})
            if not isinstance(model_id, str) or not isinstance(pricing, dict):
                continue
            if not (_is_zero(pricing.get("prompt")) and _is_zero(pricing.get("completion"))):
                continue
            architecture = item.get("architecture", {})
            if isinstance(architecture, dict):
                outputs = architecture.get("output_modalities")
                # A mixed text/audio or text/image endpoint may expose a text
                # field while still producing a non-chat response. This
                # experiment needs a plain chat-completions model.
                if isinstance(outputs, list) and set(outputs) != {"text"}:
                    continue
            context = item.get("context_length", 0)
            candidates.append(
                SelectedModel(model_id=model_id, context_length=_as_int(context))
            )
        # A stable order makes a recorded experiment reproducible once the
        # catalog snapshot is saved, while preferring adequate context windows.
        ranked = sorted(candidates, key=lambda item: (-item.context_length, item.model_id))
        return ranked[:limit]

    def select_free_text_model(self) -> SelectedModel:
        candidates = self.free_text_candidates(limit=1)
        if not candidates:
            raise OpenRouterError("No currently free text model was found")
        return candidates[0]

    def resolve_model(self, requested_model: str) -> str:
        if requested_model.strip().lower() != "auto":
            return requested_model
        return self.select_free_text_model().model_id

    def supported_parameters(self, model_id: str) -> frozenset[str]:
        for item in self.list_models():
            if item.get("id") == model_id:
                parameters = item.get("supported_parameters")
                if isinstance(parameters, list):
                    return frozenset(str(p) for p in parameters)
                return frozenset()
        return frozenset()

    # -- chat -------------------------------------------------------------

    def complete(
        self, messages: Sequence[dict[str, str]], model: str, max_tokens: int
    ) -> str:
        body: dict[str, Any] = {
            "model": model,
            "messages": list(messages),
            "max_tokens": max_tokens,
            "temperature": 0.7,
        }
        supported = self.supported_parameters(model) if self._catalog else frozenset()
        if "response_format" in supported or "structured_outputs" in supported:
            body["response_format"] = {"type": "json_object"}
        if "reasoning" in supported or "include_reasoning" in supported:
            # Reasoning must be disabled, not merely hidden: with `exclude`
            # the chain-of-thought still consumes the small answer budget and
            # the reply truncates before the JSON appears.
            body["reasoning"] = {"enabled": False}
        payload = self._request("/chat/completions", method="POST", body=body, metered=True)
        try:
            content = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as error:
            raise OpenRouterError("OpenRouter returned no chat completion") from error
        if not isinstance(content, str):
            raise OpenRouterError("OpenRouter returned non-text completion content")
        return content

    def _spend_one_call(self) -> None:
        with self._counter_lock:
            if self._budget is not None and self._calls_made >= self._budget:
                raise BudgetExhausted(
                    f"LLM call budget of {self._budget} requests is exhausted"
                )
            self._calls_made += 1

    # -- transport --------------------------------------------------------

    def _request(
        self,
        path: str,
        method: str,
        body: dict[str, Any] | None = None,
        metered: bool = False,
    ) -> Any:
        """Issue a request, retrying transient failures.

        `metered` requests spend one budget unit *per HTTP attempt*, because
        that is what the provider's quota counts. Charging once per logical
        call instead lets a retrying call consume several quota units while
        the budget records one, which is how a 1000-request daily allowance
        ran out during a run whose own counter had only reached 521.
        """
        last_error: OpenRouterError | None = None
        for attempt in range(self.max_attempts):
            if metered:
                self._spend_one_call()
            try:
                return self._request_once(path, method, body)
            except DailyQuotaExhausted:
                # Retrying cannot help until the allowance resets, and each
                # attempt would spend another unit of it.
                raise
            except OpenRouterError as error:
                if error.status not in _RETRYABLE_STATUSES:
                    raise
                last_error = error
                if attempt + 1 < self.max_attempts:
                    delay = min(60.0, 2.0**attempt) * (0.5 + random.random())
                    self._sleeper(delay)
        assert last_error is not None
        raise last_error

    def _request_once(
        self, path: str, method: str, body: dict[str, Any] | None = None
    ) -> Any:
        request_body = json.dumps(body).encode("utf-8") if body is not None else None
        request = Request(
            url=f"{self.base_url}{path}",
            data=request_body,
            method=method,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
                "User-Agent": "langsim/0.2",
            },
        )
        try:
            with urlopen(request, timeout=120) as response:
                return json.loads(response.read().decode("utf-8"))
        except HTTPError as error:
            # Do not include the request or authorization header in errors.
            # The provider's own message is safe and says which limit was hit.
            detail = _error_message(error)
            if error.code == 429 and "per-day" in detail:
                raise DailyQuotaExhausted(
                    f"OpenRouter daily free-model allowance exhausted ({detail})",
                    status=error.code,
                ) from error
            suffix = f": {detail}" if detail else ""
            raise OpenRouterError(
                f"OpenRouter HTTP {error.code}{suffix}", status=error.code
            ) from error
        except (URLError, TimeoutError, json.JSONDecodeError) as error:
            raise OpenRouterError("OpenRouter request failed") from error


def _error_message(error: HTTPError) -> str:
    """Read the provider's error text, which never echoes our credentials."""
    try:
        payload = json.loads(error.read().decode("utf-8"))
    except (ValueError, OSError):
        return ""
    message = payload.get("error", {}).get("message") if isinstance(payload, dict) else None
    return str(message).strip() if message else ""


def _is_zero(value: object) -> bool:
    try:
        return Decimal(str(value)) == Decimal("0")
    except (InvalidOperation, ValueError):
        return False


def _as_int(value: object) -> int:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0
