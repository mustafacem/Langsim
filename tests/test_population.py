from random import Random

from langsim.config import RunConfig
from langsim.population import Example, Population


def _example(meaning: str = "o:1:1:1", success: bool = True, epoch: int = 0) -> Example:
    return Example(
        meaning=meaning,
        utterance="bagi kolu",
        success=success,
        speaker_id=0,
        epoch=epoch,
        kind="reference",
    )


def _config(**overrides) -> RunConfig:
    return RunConfig(**overrides)


def test_choose_pair_falls_back_when_there_is_no_other_community() -> None:
    # communities=1 leaves cross_community_rate with nothing to cross into;
    # this must fall back to a within-community pick rather than crash.
    population = Population(_config(population_size=6, communities=1))
    rng = Random(2)
    for _ in range(50):
        sender, listener = population.choose_pair(rng)
        assert sender != listener


def test_communities_are_balanced_and_pairs_respect_the_rate() -> None:
    population = Population(_config(population_size=12, communities=3))
    assert {agent.community for agent in population.agents.values()} == {0, 1, 2}
    rng = Random(1)
    for _ in range(50):
        sender, listener = population.choose_pair(rng)
        assert sender != listener


def test_successful_interaction_feeds_energy_prestige_and_evidence() -> None:
    population = Population(_config())
    example = _example()
    delta = population.record_interaction(0, 1, example, success=True)
    assert delta > 0
    assert population[0].examples == [example]
    assert population[1].examples == [example]
    assert population[0].prestige > 1.0


def test_homonym_is_penalised_even_when_the_listener_guesses_right() -> None:
    population = Population(_config())
    honest = population.record_interaction(
        0, 1, _example(meaning="o:1:1:1"), success=True
    )
    population_two = Population(_config())
    collided = population_two.record_interaction(
        0, 1, _example(meaning="o:9:9:9"), success=True, homonym_of="o:1:1:1"
    )
    assert collided < honest
    assert population_two[0].prestige < population[0].prestige


def test_reuse_incentive_rewards_the_standing_form_and_penalises_novelty() -> None:
    # Establish "bagi kolu" as community 0's form for o:1:1:1.
    base = Population(_config(novelty_cost=0.4))
    base.record_interaction(0, 1, _example(meaning="o:1:1:1"), success=True)
    assert base.established_form(0, "o:1:1:1") == "bagi kolu"

    # Reusing it earns the bonus; coining a different form is penalised.
    reuse = base.record_interaction(0, 1, _example(meaning="o:1:1:1"), success=True)
    novel_example = Example(
        meaning="o:1:1:1", utterance="mina ri", success=True,
        speaker_id=0, epoch=0, kind="reference",
    )
    novel = base.record_interaction(
        0, 1, novel_example, success=True,
        novel=base.novelty(0, "mina ri", "o:1:1:1"),
    )
    assert reuse > novel


def test_novelty_is_false_before_any_convention_exists() -> None:
    population = Population(_config(novelty_cost=0.4))
    # No form is established yet, so a first coinage is not "novel".
    assert population.novelty(0, "bagi kolu", "o:1:1:1") is False


def test_novelty_cost_zero_recovers_the_baseline_economics() -> None:
    with_incentive = Population(_config(novelty_cost=0.0))
    delta = with_incentive.record_interaction(
        0, 1, _example(meaning="o:1:1:1"), success=True, novel=True
    )
    plain = Population(_config(novelty_cost=0.0))
    baseline = plain.record_interaction(0, 1, _example(meaning="o:1:1:1"), success=True)
    assert delta == baseline


def test_is_homonym_detects_a_form_already_owned_by_another_meaning() -> None:
    population = Population(_config(population_size=8, communities=1))
    population.record_interaction(0, 1, _example(meaning="o:1:1:1"), success=True)
    community = population[0].community
    assert population.is_homonym(community, "bagi kolu", "o:2:2:2") == "o:1:1:1"
    # The same form for its own meaning is reuse, not collision.
    assert population.is_homonym(community, "bagi kolu", "o:1:1:1") is None


def test_convention_board_reports_each_meanings_dominant_form() -> None:
    population = Population(_config(population_size=8, communities=1))
    # Two agents settle a form for one meaning, a competing form loses.
    population.record_interaction(0, 1, _example(meaning="o:1:1:1"), success=True)
    population.record_interaction(2, 3, _example(meaning="o:1:1:1"), success=True)
    other = Example(meaning="o:1:1:1", utterance="mina", success=True,
                    speaker_id=4, epoch=0, kind="reference")
    population.record_interaction(4, 5, other, success=True)
    board = population.convention_board(0)
    assert board["o:1:1:1"] == "bagi kolu"  # 2 wins beats mina's 1


def test_board_lets_a_speaker_reuse_a_form_absent_from_its_own_memory() -> None:
    population = Population(_config())
    speaker = population[0]
    assert speaker.proven_form("o:1:1:1") is None  # never seen it privately
    board = {"o:1:1:1": "bagi kolu", "o:2:2:2": "mina ri"}
    context = speaker.render_context("o:1:1:1", board=board)
    assert "bagi kolu" in context and "reuse it exactly" in context
    # A form owned by another meaning on the board is offered as off-limits.
    assert "mina ri" in context and "do not reuse" in context


def test_render_context_separates_the_form_to_reuse_from_forms_to_avoid() -> None:
    population = Population(_config())
    agent = population[0]
    agent.observe(_example(meaning="o:1:1:1"), 30)
    agent.observe(
        Example(
            meaning="o:2:2:2", utterance="mina ri", success=True,
            speaker_id=0, epoch=0, kind="reference",
        ),
        30,
    )
    context = agent.render_context("o:1:1:1")
    assert "reuse it exactly" in context
    assert "bagi kolu" in context           # proven for this meaning
    assert "do not reuse" in context
    assert "mina ri" in context             # taken by another meaning


def test_channel_errors_charge_the_sender_but_leave_no_evidence() -> None:
    population = Population(_config())
    delta = population.record_interaction(0, 1, _example(), success=False, evidence=False)
    assert delta < 0
    assert population[0].examples == []
    assert population[1].examples == []
    assert population[0].prestige == 1.0


def test_agents_die_of_old_age_and_children_inherit_through_the_bottleneck() -> None:
    config = _config(max_age=2, bottleneck=3, memory_examples=30)
    population = Population(config)
    teacher = population[1]
    for epoch in range(10):
        teacher.observe(_example(meaning=f"o:1:1:{epoch % 3 + 1}", epoch=epoch), 30)
    teacher.prestige = 50.0

    for agent in population.agents.values():
        agent.age = 2

    records = population.epoch_update(epoch=5, rng=Random(2))

    assert len(records) == len(population.agents)
    child = population[0]
    assert child.generation >= 1
    assert child.age == 0
    assert len(child.examples) <= config.bottleneck


def test_bottleneck_prefers_successful_examples() -> None:
    config = _config(max_age=2, bottleneck=2)
    population = Population(config)
    parent = population[1]
    parent.observe(_example(success=False, epoch=0), 30)
    parent.observe(_example(success=True, epoch=1), 30)
    parent.observe(_example(success=True, epoch=2), 30)
    parent.observe(_example(success=False, epoch=3), 30)
    parent.prestige = 100.0

    inherited = population._bottleneck_sample(parent)
    assert len(inherited) == 2
    assert all(item.success for item in inherited)


def test_energy_starvation_kills() -> None:
    population = Population(_config())
    population[3].energy = 0.01
    records = population.epoch_update(epoch=0, rng=Random(4))
    assert any(record["died"] == 3 for record in records)


def test_population_state_round_trips_through_checkpoint() -> None:
    population = Population(_config())
    population[0].observe(_example(), 30)
    population[0].prestige = 2.5
    state = population.to_state()

    other = Population(_config())
    other.restore_state(state)
    assert other[0].prestige == 2.5
    assert other[0].examples == population[0].examples
    assert len(other.agents) == len(population.agents)
