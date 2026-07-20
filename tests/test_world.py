from collections import Counter
from random import Random

from langsim.config import RunConfig
from langsim.world import World


def _world(seed: int = 4, **overrides) -> World:
    config = RunConfig(**overrides)
    return World(Random(seed), config)


def test_every_episode_kind_contains_its_target_exactly_once() -> None:
    world = _world()
    seen: set[str] = set()
    for _ in range(60):
        episode = world.next_episode()
        seen.add(episode.kind)
        assert episode.candidates.count(episode.target_signature) == 1
        assert episode.candidates[episode.target_index] == episode.target_signature
        assert episode.target_choice == f"c{episode.target_index}"
    assert seen == {"reference", "direction", "quantity"}


def _parse_quantity(signature: str) -> tuple[str, int]:
    body = signature[2:]
    obj, _, count = body.rpartition("*")
    return obj, int(count)


def test_quantity_target_is_not_identifiable_without_the_message() -> None:
    """The message must be the only way to find the target.

    An earlier generator surrounded the target with same-object and
    same-count distractors, making it the unique candidate whose object and
    count both recurred; every such episode was solvable by set logic alone
    and the resulting 'above chance' accuracy was an artifact.
    """
    world = _world(seed=5, reference_weight=0, direction_weight=0, quantity_weight=1)
    for _ in range(400):
        episode = world.next_episode()
        parsed = [_parse_quantity(c) for c in episode.candidates]
        objects = [o for o, _ in parsed]
        counts = [c for _, c in parsed]
        # Every candidate must look structurally alike: the same number of
        # siblings sharing its object, and sharing its count.
        assert len({objects.count(o) for o in objects}) == 1
        assert len({counts.count(c) for c in counts}) == 1
        # Both dimensions must genuinely vary, or one word would suffice.
        assert len(set(objects)) > 1 and len(set(counts)) > 1


def test_reference_and_direction_targets_are_not_positionally_biased() -> None:
    world = _world(seed=8)
    positions = Counter()
    for _ in range(600):
        episode = world.next_episode()
        positions[episode.target_index] += 1
    # No position may dominate; a listener must not learn "always pick c0".
    assert max(positions.values()) < 0.4 * sum(positions.values())


def test_quantity_candidates_vary_count_and_object() -> None:
    world = _world(seed=9, reference_weight=0, direction_weight=0, quantity_weight=1)
    episode = world.next_episode()
    assert episode.kind == "quantity"
    assert all(signature.startswith("q:") for signature in episode.candidates)
    assert len(set(episode.candidates)) == len(episode.candidates)


def test_curriculum_grows_the_active_inventory() -> None:
    world = _world(concept_growth_every=1, drift_every=100)
    before = world.active_count
    world.advance_epoch(0)
    assert world.active_count == before + 1
    assert len(world.active_objects()) == before + 1


def test_ecological_drift_replaces_one_active_concept_with_a_neighbor() -> None:
    world = _world(drift_every=1, concept_growth_every=100)
    before = set(world.objects)
    events = world.advance_epoch(0)
    drift = [event for event in events if event["type"] == "ecological_drift"]
    assert len(drift) == 1
    after = set(world.objects)
    assert len(after) == len(before)
    assert len(before - after) == 1
    assert len(set(world.objects)) == len(world.objects)


def test_world_state_round_trips_through_checkpoint() -> None:
    world = _world(drift_every=1, concept_growth_every=2)
    world.advance_epoch(0)
    world.advance_epoch(1)
    state = world.to_state()

    other = _world(seed=99, drift_every=1, concept_growth_every=2)
    other.restore_state(state)
    assert other.objects == world.objects
    assert other.places == world.places
    assert other.active_count == world.active_count
    assert other.drift_events == world.drift_events
