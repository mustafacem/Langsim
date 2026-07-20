import json

import pytest

from langsim.config import RunConfig
from langsim.openrouter import OpenRouterError
from langsim.population import Example
from langsim.scheduler import CHECKPOINT_NAME, ChannelSaturated, SimulationRunner


class NoNetworkClient:
    def complete(self, messages, model, max_tokens):
        raise AssertionError("The checkpoint test must not call an LLM")


class AlwaysFailingClient:
    """Stands in for a model pool hitting a persistent daily quota."""

    def complete(self, messages, model, max_tokens):
        raise OpenRouterError("OpenRouter HTTP 429", status=429)


def test_checkpoint_round_trips_world_population_and_rng(tmp_path) -> None:
    config = RunConfig(population_size=8, communities=2, epochs=4, seed=13)
    runner = SimulationRunner(config, NoNetworkClient(), tmp_path, ("model-a",))

    runner.world.advance_epoch(0)
    runner.population[2].observe(
        Example(
            meaning="o:1:1:1",
            utterance="bagi kolu",
            success=True,
            speaker_id=2,
            epoch=0,
            kind="reference",
        ),
        limit=30,
    )
    runner.rng.random()
    runner._write_checkpoint(epoch_completed=1)
    assert (tmp_path / CHECKPOINT_NAME).is_file()

    resumed = SimulationRunner.resume(NoNetworkClient(), tmp_path, ("model-a",))
    assert resumed.start_epoch == 2
    assert resumed.session == 1
    assert resumed.world.objects == runner.world.objects
    assert resumed.world.active_count == runner.world.active_count
    assert resumed.population[2].examples == runner.population[2].examples
    # Identical downstream randomness proves the RNG state survived.
    assert resumed.rng.getstate() == runner.rng.getstate()
    assert resumed.rng.random() == runner.rng.random()


def test_checkpoint_preserves_config(tmp_path) -> None:
    config = RunConfig(population_size=8, communities=2, epochs=4, mutation_rate=0.11)
    runner = SimulationRunner(config, NoNetworkClient(), tmp_path, ("m",))
    runner._write_checkpoint(epoch_completed=0)
    stored = json.loads((tmp_path / CHECKPOINT_NAME).read_text(encoding="utf-8"))
    assert stored["config"]["mutation_rate"] == 0.11


def test_channel_health_tracks_consecutive_failures_and_resets_on_success(tmp_path) -> None:
    config = RunConfig(population_size=8, communities=2, epochs=4)
    runner = SimulationRunner(config, NoNetworkClient(), tmp_path, ("m",))
    limit = runner._channel_error_limit
    for _ in range(limit - 1):
        runner._track_channel_health(speaker_failed=True, listener_failed=False)
    assert runner._consecutive_channel_errors == limit - 1
    runner._track_channel_health(speaker_failed=False, listener_failed=False)
    assert runner._consecutive_channel_errors == 0
    with pytest.raises(ChannelSaturated):
        for _ in range(limit):
            runner._track_channel_health(speaker_failed=False, listener_failed=True)


@pytest.mark.asyncio
async def test_a_persistently_failing_pool_stops_early_instead_of_grinding(tmp_path) -> None:
    config = RunConfig(
        population_size=4,
        communities=1,
        epochs=3,
        episodes_per_epoch=50,
        max_age=100,
    )
    runner = SimulationRunner(config, AlwaysFailingClient(), tmp_path, ("m",))
    summary = await runner.run()

    assert summary["stopped_early"]
    assert summary["stop_reason"] == "channel_saturated"
    # The breaker must trip well before all 150 scheduled episodes run.
    assert summary["metrics"]["interactions"] < 50
