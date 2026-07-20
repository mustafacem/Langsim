from langsim.agents import _parse_object
from langsim.openrouter import OpenRouterClient


class CatalogClient(OpenRouterClient):
    def __init__(self, catalog):
        super().__init__("not-a-real-key")
        self.catalog = catalog

    def list_models(self):
        return self.catalog


def test_auto_selection_uses_zero_price_text_models_only() -> None:
    client = CatalogClient([
        {"id": "paid", "pricing": {"prompt": "0.1", "completion": "0"}},
        {"id": "image", "pricing": {"prompt": "0", "completion": "0"}, "architecture": {"output_modalities": ["image"]}},
        {"id": "audio", "pricing": {"prompt": "0", "completion": "0"}, "context_length": 10000, "architecture": {"output_modalities": ["text", "audio"]}},
        {"id": "short", "pricing": {"prompt": "0", "completion": "0"}, "context_length": 100},
        {"id": "long", "pricing": {"prompt": "0.0", "completion": 0}, "context_length": 1000},
    ])
    assert client.resolve_model("auto") == "long"


def test_json_parser_skips_non_json_braces_before_the_answer() -> None:
    payload = _parse_object('Preamble with {not json}. Final: {"utterance": "ba"}')
    assert payload == {"utterance": "ba"}
