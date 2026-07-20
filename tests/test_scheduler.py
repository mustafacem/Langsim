import json

from langsim.config import RunConfig
from langsim.population import Example
from langsim.scheduler import CHECKPOINT_NAME, SimulationRunner


class NoNetworkClient:
    def complete(self, messages, model, max_tokens):
        raise AssertionError("The checkpoint test must not call an LLM")


def test_checkpoint_round_trips_world_population_and_rng(tmp_path) -> None:
    config = RunConfig(population_size=8, communities=2, epochs=4, seed=13)
    runner = SimulationRunner(config, NoNetworkClient(), tmp_path, ("model-a",))

    runner.world.advance_epoch(0)
    runner.population[2].observe(
        Example(
            meaning="o:1:1:1",
            utterance="ba kef",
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
