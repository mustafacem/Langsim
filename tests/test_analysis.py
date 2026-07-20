import json

from langsim.analysis import analyze, write_analysis


def _event(**overrides) -> dict:
    values = dict(
        epoch=0,
        kind="reference",
        sender_id=0,
        listener_id=1,
        sender_community=0,
        listener_community=0,
        sender_model="m",
        listener_model="m",
        meaning="o:1:1:1",
        utterance="bagi",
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
    return values


def _write_events(directory, events) -> None:
    path = directory / "events.jsonl"
    path.write_text(
        "\n".join(json.dumps(event) for event in events) + "\n", encoding="utf-8"
    )


def test_dialects_and_intelligibility_split_by_community(tmp_path) -> None:
    _write_events(
        tmp_path,
        [
            _event(),
            _event(),
            _event(sender_community=1, listener_community=1, utterance="kolu mina"),
            _event(sender_community=0, listener_community=1, success=False),
        ],
    )
    result = analyze(tmp_path)
    assert result["dialects"]["0"]["o:1:1:1"]["form"] == "bagi"
    assert result["dialects"]["1"]["o:1:1:1"]["form"] == "kolu mina"
    assert result["intelligibility"]["0->0"]["accuracy"] == 1.0
    assert result["intelligibility"]["0->1"]["accuracy"] == 0.0


def test_drift_timeline_flags_a_dominant_form_change(tmp_path) -> None:
    _write_events(
        tmp_path,
        [
            _event(epoch=0, utterance="bagi"),
            _event(epoch=1, utterance="bagi"),
            _event(epoch=7, utterance="mina"),
            _event(epoch=8, utterance="mina"),
        ],
    )
    result = analyze(tmp_path)
    assert result["drift_timeline"]["meanings_with_form_change"] == 1


def test_topographic_similarity_is_positive_for_compositional_toy_lexicon(tmp_path) -> None:
    # Nearby meanings share a token; far meanings share nothing.
    _write_events(
        tmp_path,
        [
            _event(meaning="o:1:1:1", utterance="bagi de"),
            _event(meaning="o:1:1:2", utterance="bagi gi"),
            _event(meaning="o:3:4:1", utterance="kolu mina"),
            _event(meaning="o:3:4:2", utterance="kolu mi"),
        ],
    )
    result = analyze(tmp_path)
    assert result["topographic_similarity_r"] is not None
    assert result["topographic_similarity_r"] > 0


def test_composition_probe_scores_shared_tokens(tmp_path) -> None:
    _write_events(
        tmp_path,
        [
            _event(meaning="q:o:1:1:1*1", utterance="bagi de"),
            _event(meaning="q:o:1:1:1*2", utterance="bagi gi"),
            _event(meaning="q:o:2:2:2*1", utterance="mina de"),
            _event(meaning="q:o:2:2:2*3", utterance="mina mi"),
        ],
    )
    result = analyze(tmp_path)
    composition = result["composition"]
    assert composition["same_object_overlap"] > composition["unrelated_overlap"]
    assert composition["same_count_overlap"] > composition["unrelated_overlap"]


def test_write_analysis_persists_json(tmp_path) -> None:
    _write_events(tmp_path, [_event()])
    write_analysis(tmp_path)
    stored = json.loads((tmp_path / "analysis.json").read_text(encoding="utf-8"))
    assert stored["events"] == 1
