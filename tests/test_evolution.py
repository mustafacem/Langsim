import json

from langsim.config import RunConfig
from langsim.evolution import EvolutionLog
from langsim.language import LanguageValidator
from langsim.population import Example, Population


def _log() -> EvolutionLog:
    return EvolutionLog(LanguageValidator())


def test_first_sighting_of_a_form_is_recorded_as_a_coinage() -> None:
    log = _log()
    log.observe_utterance("bagi", 0, speaker_id=3, community=0, meaning="o:1:1:1", success=True)
    record = log.forms["bagi"]
    assert record.coined_epoch == 0 and record.coined_by == 3
    assert record.origin == "coined"
    assert any(event["type"] == "form_coined" for event in log.events)


def test_a_mutated_form_records_its_parent() -> None:
    log = _log()
    log.observe_utterance("bagiko", 0, 1, 0, "o:1:1:1", True)
    log.observe_utterance("bagi", 1, 1, 0, "o:1:1:1", True, parent="bagiko")
    assert log.forms["bagi"].origin == "mutation"
    assert log.forms["bagi"].parent == "bagiko"
    assert any(event["type"] == "form_mutated" for event in log.events)


def test_adopters_and_meanings_accumulate_across_speakers() -> None:
    log = _log()
    for speaker in (1, 2, 3):
        log.observe_utterance("bagi", 0, speaker, 0, "o:1:1:1", True)
    log.observe_utterance("bagi", 1, 1, 0, "o:2:2:2", True)
    record = log.forms["bagi"]
    assert record.adopters == {1, 2, 3}
    assert set(record.meanings) == {"o:1:1:1", "o:2:2:2"}
    assert record.uses == 4


def test_snapshot_counts_ambiguous_forms_per_community() -> None:
    config = RunConfig(population_size=8, communities=2)
    population = Population(config)
    # One form made dominant for two different meanings in the same community.
    for meaning in ("o:1:1:1", "o:2:2:2"):
        population.record_interaction(
            0, 1,
            Example(meaning=meaning, utterance="bagi", success=True,
                    speaker_id=0, epoch=0, kind="reference"),
            success=True,
        )
    log = _log()
    log.snapshot(epoch=0, population=population, active_meanings=6)
    community = log.snapshots[0]["communities"]["0"]
    assert community["lexicon_size"] == 2
    assert community["distinct_forms"] == 1
    assert community["ambiguous_forms"] == 1


def test_mutation_chain_follows_descent() -> None:
    log = _log()
    log.observe_utterance("bagikolu", 0, 1, 0, "m", True)
    log.observe_utterance("bagiko", 1, 1, 0, "m", True, parent="bagikolu")
    log.observe_utterance("bagi", 2, 1, 0, "m", True, parent="bagiko")
    chains = log.summary(final_epoch=2)["mutation_chains"]
    assert ["bagikolu", "bagiko", "bagi"] in chains


def test_evolution_state_round_trips_and_writes_files(tmp_path) -> None:
    log = _log()
    log.observe_utterance("bagi", 0, 1, 0, "o:1:1:1", True)
    log.note(0, "ecological_drift", old="o:1:1:1", new="o:1:1:2")
    payload = log.write(tmp_path, final_epoch=0)

    assert (tmp_path / "evolution_events.jsonl").is_file()
    assert (tmp_path / "evolution.json").is_file()
    assert payload["summary"]["forms_ever"] == 1

    restored = _log()
    restored.restore_state(log.to_state())
    assert restored.forms["bagi"].adopters == {1}
    assert restored.forms["bagi"].meanings["o:1:1:1"] == 1
    assert len(restored.events) == len(log.events)


def test_summary_reports_word_complexity() -> None:
    log = _log()
    log.observe_utterance("bagi", 0, 1, 0, "m", True)   # ba + gi
    summary = log.summary(final_epoch=0)
    assert summary["mean_syllables_per_word"] == 2.0
    assert json.dumps(summary)  # summary must stay JSON-serialisable
