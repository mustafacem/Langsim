from langsim.config import RunConfig
from langsim.metrics import InteractionEvent, Metrics
from langsim.report import write_report


def test_report_contains_chance_baseline_dictionary_and_channel_health(tmp_path) -> None:
    metrics = Metrics(tmp_path)
    metrics.add(
        InteractionEvent(
            epoch=0,
            kind="reference",
            sender_id=0,
            listener_id=1,
            sender_community=0,
            listener_community=0,
            sender_model="model-a",
            listener_model="model-a",
            meaning="o:1:2:3",
            utterance="bagi kolu",
            utterance_valid=True,
            utterance_reason=None,
            speaker_retries=0,
            mutated=False,
            choice="c0",
            target_choice="c0",
            listener_valid=True,
            listener_retries=0,
            clean_channel=True,
            success=True,
            chance=0.25,
            post_id=1,
            energy_delta_sender=0.2,
        )
    )
    config = RunConfig(population_size=6, communities=2, models=("model-a",))
    summary = metrics.write(config.as_json())

    report = write_report(tmp_path, config, summary).read_text(encoding="utf-8")

    assert "chance: 25.0%" in report
    assert "Clean-channel rate: 100.0%" in report
    assert "Dictionary of the evolved language" in report
    assert "`o:1:2:3`" in report and "`bagi kolu`" in report
    assert "Lexical ambiguity" in report
    assert (tmp_path / "analysis.json").is_file()
