from random import Random

from langsim.world import ReferenceWorld


def test_reference_trial_contains_target_once() -> None:
    trial = ReferenceWorld(Random(4), choices=4).next_trial()
    assert trial.candidates.count(trial.target) == 1
    assert trial.target_choice in {"c0", "c1", "c2", "c3"}


def test_reference_world_reuses_a_stable_concept_inventory() -> None:
    world = ReferenceWorld(Random(8), choices=4, concept_count=4)
    observed = {world.next_trial().target for _ in range(20)}
    assert observed.issubset(set(world.concepts))
    assert len(world.concepts) == 4
