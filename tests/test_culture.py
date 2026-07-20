from random import Random

from langsim.culture import CulturalExample, Population


def test_turnover_inherits_public_examples_not_the_old_agent_state() -> None:
    population = Population(size=6, communities=2, memory_limit=3)
    population[1].prestige = 10
    population[1].observe(
        CulturalExample("1:2:3", "ba kef", True, 1, 0), limit=3
    )
    population[0].prestige = 0.1
    replacement_ids = population.turnover(1 / 6, Random(2))
    assert replacement_ids == [0]
    assert population[0].prestige == 1.0
    assert population[0].examples
    assert population[0].examples[0].utterance == "ba kef"


def test_successful_examples_are_prioritized_in_agent_prompt_memory() -> None:
    agent = Population(size=4, communities=1, memory_limit=3)[0]
    agent.observe(CulturalExample("1:1:1", "ba", False, 0, 0), limit=3)
    agent.observe(CulturalExample("2:2:2", "kef", True, 1, 0), limit=3)
    rendered = agent.render_examples()
    assert "meaning=[2:2:2]" in rendered
    assert "meaning=[1:1:1]" not in rendered
