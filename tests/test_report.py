from langsim.config import RunConfig
from langsim.metrics import InteractionEvent, Metrics
from langsim.report import write_report


def test_report_contains_baseline_and_model_breakdown(tmp_path) -> None:
    metrics = Metrics()
    metrics.add(
        InteractionEvent(
            generation=0,
            sender_id=0,
            listener_id=1,
            sender_community=0,
            listener_community=0,
            meaning="1:2:3",
            utterance="ba kef",
            utterance_valid=True,
            utterance_reason=None,
            mutated=False,
            choice="c0",
            success=True,
            post_id=1,
            sender_model="model-a",
            listener_model="model-a",
            fitness_delta=0.9,
        )
    )
    config = RunConfig(population_size=6, communities=2, model="model-a")
    summary = metrics.write(tmp_path, config.as_json())

    report = write_report(tmp_path, config, summary, metrics.events).read_text(
        encoding="utf-8"
    )

    assert "chance: 25.0%" in report
    assert "model-a" in report
    assert "above the chance baseline" in report
