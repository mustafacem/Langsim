"""Small OpenRouter client with live free-model selection."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Protocol, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


class OpenRouterError(RuntimeError):
    """A request failed without exposing an authorization credential."""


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
    def __init__(self, api_key: str, base_url: str = OPENROUTER_BASE_URL) -> None:
        if not api_key:
            raise ValueError("An OpenRouter API key is required")
        self._api_key = api_key
        self.base_url = base_url.rstrip("/")

    @classmethod
    def from_environment(cls) -> "OpenRouterClient":
        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise OpenRouterError(
                "OPENROUTER_API_KEY is not set. Export it in the shell before running."
            )
        return cls(api_key=api_key)

    def list_models(self) -> list[dict[str, Any]]:
        payload = self._request("/models", method="GET")
        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, list):
            raise OpenRouterError("OpenRouter returned an invalid model catalog")
        return [item for item in data if isinstance(item, dict)]

    def select_free_text_model(self) -> SelectedModel:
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
                SelectedModel(model_id=model_id, context_length=_as_int(context)))
        if not candidates:
            raise OpenRouterError("No currently free text model was found")
        # A stable order makes a recorded experiment reproducible once the
        # catalog snapshot is saved, while preferring adequate context windows.
        return sorted(candidates, key=lambda item: (-item.context_length, item.model_id))[0]

    def resolve_model(self, requested_model: str) -> str:
        if requested_model.strip().lower() != "auto":
            return requested_model
        return self.select_free_text_model().model_id

    def complete(
        self, messages: Sequence[dict[str, str]], model: str, max_tokens: int
    ) -> str:
        payload = self._request(
            "/chat/completions",
            method="POST",
            body={"model": model, "messages": list(messages), "max_tokens": max_tokens, "temperature": 0.7},
        )
        try:
            content = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as error:
            raise OpenRouterError("OpenRouter returned no chat completion") from error
        if not isinstance(content, str):
            raise OpenRouterError("OpenRouter returned non-text completion content")
        return content

    def _request(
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
                "User-Agent": "langsim/0.1",
            },
        )
        try:
            with urlopen(request, timeout=60) as response:
                return json.loads(response.read().decode("utf-8"))
        except HTTPError as error:
            # Do not include the request or authorization header in errors.
            raise OpenRouterError(f"OpenRouter HTTP {error.code}") from error
        except (URLError, TimeoutError, json.JSONDecodeError) as error:
            raise OpenRouterError("OpenRouter request failed") from error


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
