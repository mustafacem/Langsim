from langsim.metrics import InteractionEvent, Metrics


def _event(**overrides) -> InteractionEvent:
    values = dict(
        epoch=0,
        kind="reference",
        sender_id=0,
        listener_id=1,
        sender_community=0,
        listener_community=0,
        sender_model="m",
        listener_model="m",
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
    values.update(overrides)
    return InteractionEvent(**values)


def test_channel_errors_are_excluded_from_clean_accuracy(tmp_path) -> None:
    metrics = Metrics(tmp_path)
    metrics.add(_event())
    metrics.add(
        _event(
            utterance=None,
            utterance_valid=False,
            utterance_reason="unparseable",
            choice=None,
            listener_valid=False,
            clean_channel=False,
            success=False,
            post_id=None,
        )
    )
    metrics.add(
        _event(listener_valid=False, clean_channel=False, success=False, choice=None)
    )
    summary = metrics.summary()
    assert summary["interactions"] == 3
    assert summary["speaker_valid_rate"] == round(2 / 3, 4)
    assert summary["listener_valid_rate"] == 0.5
    assert summary["clean_channel_rate"] == round(1 / 3, 4)
    assert summary["accuracy_clean"] == 1.0
    assert summary["accuracy_all"] == round(1 / 3, 4)
    assert summary["chance_baseline"] == 0.25


def test_convergence_entropy_is_zero_when_each_meaning_has_one_form(tmp_path) -> None:
    metrics = Metrics(tmp_path)
    for _ in range(4):
        metrics.add(_event(epoch=9, meaning="o:1:1:1", utterance="bagi"))
        metrics.add(_event(epoch=9, meaning="o:2:2:2", utterance="kolu"))
    convergence = metrics.summary()["convergence"]
    assert convergence["meanings"] == 2
    assert convergence["mean_naming_entropy"] == 0.0
    assert convergence["mean_modal_share"] == 1.0


def test_convergence_entropy_rises_when_forms_compete(tmp_path) -> None:
    metrics = Metrics(tmp_path)
    # One meaning split evenly between two forms -> 1 bit of entropy.
    for _ in range(3):
        metrics.add(_event(epoch=9, meaning="o:1:1:1", utterance="bagi"))
        metrics.add(_event(epoch=9, meaning="o:1:1:1", utterance="kolu"))
    convergence = metrics.summary()["convergence"]
    assert convergence["mean_naming_entropy"] == 1.0
    assert convergence["mean_modal_share"] == 0.5


def test_convention_consistency_uses_modal_share(tmp_path) -> None:
    metrics = Metrics(tmp_path)
    metrics.add(_event(utterance="bagi kolu"))
    metrics.add(_event(utterance="bagi kolu"))
    metrics.add(_event(utterance="mina"))
    summary = metrics.summary()
    assert summary["convention_consistency"] == round(2 / 3, 4)


def test_events_stream_to_disk_and_reload(tmp_path) -> None:
    metrics = Metrics(tmp_path)
    metrics.add(_event())
    metrics.add(_event(epoch=1, success=False))

    reloaded = Metrics(tmp_path)
    reloaded.load_existing()
    assert reloaded.events == metrics.events


def test_zipf_correlation_is_negative_when_frequent_tokens_are_short(tmp_path) -> None:
    metrics = Metrics(tmp_path)
    for _ in range(30):
        metrics.add(_event(utterance="bagi"))
    metrics.add(_event(utterance="kolu tinsa vonka"))
    value = metrics.summary()["zipf_frequency_length_r"]
    assert value is not None and value < 0
