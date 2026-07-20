import json

import pytest

from langsim.config import RunConfig


def test_defaults_are_internally_consistent() -> None:
    config = RunConfig()
    assert config.population_size % config.communities == 0
    assert config.bottleneck <= config.memory_examples


@pytest.mark.parametrize(
    "overrides",
    [
        {"population_size": 25, "communities": 3},
        {"bottleneck": 50, "memory_examples": 30},
        {"initial_concepts": 2, "choices": 4},
        {"reference_weight": 0, "direction_weight": 0, "quantity_weight": 0},
        {"budget": -1},
    ],
)
def test_invalid_configurations_are_rejected(overrides) -> None:
    with pytest.raises(ValueError):
        RunConfig(**overrides)


def test_config_files_round_trip_with_overrides(tmp_path) -> None:
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"epochs": 5, "seed": 42}), encoding="utf-8")
    config = RunConfig.from_file(path, {"seed": 99})
    assert config.epochs == 5
    assert config.seed == 99


def test_unknown_config_keys_are_rejected(tmp_path) -> None:
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"generations": 5}), encoding="utf-8")
    with pytest.raises(ValueError, match="generations"):
        RunConfig.from_file(path)
