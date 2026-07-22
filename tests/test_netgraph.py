import json
import re

from langsim.netgraph import adoption_svg, interaction_svg, write_graphs


def _event(sender, listener, sc, lc, utterance="bagi", epoch=0, post_id=1):
    return {
        "epoch": epoch, "kind": "reference",
        "sender_id": sender, "listener_id": listener,
        "sender_community": sc, "listener_community": lc,
        "utterance": utterance, "post_id": post_id,
        "clean_channel": True, "success": True,
    }


def _events():
    return [
        _event(0, 1, 0, 0, post_id=1),
        _event(1, 0, 0, 0, post_id=2),
        _event(0, 1, 0, 0, post_id=3),
        _event(2, 3, 1, 1, "kolu", post_id=4),
        # agent 3 later reuses agent 2's coinage -> an adoption edge
        _event(3, 2, 1, 1, "kolu", epoch=1, post_id=5),
        _event(0, 2, 0, 1, post_id=6),
    ]


def test_interaction_graph_has_one_node_per_agent_and_closes() -> None:
    svg = interaction_svg(_events(), size=400, min_weight=1)
    assert svg.startswith("<svg") and svg.endswith("</svg>")
    assert svg.count("<circle") == 4  # agents 0..3
    # every coordinate must fall inside the viewBox
    for value in re.findall(r"c[xy]='([\d.]+)'", svg):
        assert 0 <= float(value) <= 400


def test_interaction_edges_respect_the_weight_threshold() -> None:
    few = interaction_svg(_events(), min_weight=3).count("<path")
    many = interaction_svg(_events(), min_weight=1).count("<path")
    assert many > few


def test_adoption_graph_links_originator_to_adopter() -> None:
    svg = adoption_svg(_events(), size=400)
    assert svg.count("<circle") == 4
    # agent 2 coined "kolu" and agent 3 reused it, so agent 2 has influence
    assert "downstream uses of its coinages" in svg
    assert "<path" in svg


def test_empty_event_log_yields_valid_empty_svg() -> None:
    svg = interaction_svg([])
    assert svg.startswith("<svg") and svg.endswith("</svg>")


def test_write_graphs_emits_both_files(tmp_path) -> None:
    (tmp_path / "events.jsonl").write_text(
        "\n".join(json.dumps(e) for e in _events()) + "\n", encoding="utf-8"
    )
    written = write_graphs(tmp_path)
    assert set(written) == {"interaction_graph.svg", "adoption_graph.svg", "networks.tex"}
    for name, path in written.items():
        text = path.read_text()
        assert text.startswith("<svg" if name.endswith(".svg") else "% generated")


def test_graph_stats_report_density_and_cross_community_share() -> None:
    from langsim.netgraph import graph_stats

    stats = graph_stats(_events())
    assert stats["agents"] == 4
    assert stats["possible_pairs"] == 6
    assert 0 < stats["density"] <= 1
    # one of six events crosses a community boundary (agent 0 -> agent 2)
    assert stats["cross_community_share"] == round(1 / 6, 4)
    assert stats["originators"] >= 1


def test_influence_concentration_is_reported_when_forms_are_adopted() -> None:
    from langsim.netgraph import graph_stats

    stats = graph_stats(_events())
    assert stats["influence_top_decile_share"] is not None
    assert 0 < stats["influence_top_decile_share"] <= 1


def test_auto_threshold_keeps_dense_graphs_legible() -> None:
    from collections import Counter

    from langsim.netgraph import TARGET_EDGES, _auto_threshold

    # A saturated network: 2000 pairs with weights spread 1..20.
    pairs = Counter({i: (i % 20) + 1 for i in range(2000)})
    threshold = _auto_threshold(pairs)
    kept = sum(1 for w in pairs.values() if w >= threshold)
    assert threshold > 1
    assert kept <= TARGET_EDGES


def test_auto_threshold_keeps_everything_in_a_small_graph() -> None:
    from collections import Counter

    from langsim.netgraph import _auto_threshold

    assert _auto_threshold(Counter({1: 1, 2: 1, 3: 5})) == 1


def test_interaction_svg_auto_thresholds_by_default() -> None:
    # Explicit min_weight=1 must draw at least as many edges as the default.
    many = interaction_svg(_events(), min_weight=1).count("<path")
    auto = interaction_svg(_events()).count("<path")
    assert auto <= many


def test_tikz_networks_emits_both_macros_and_colours() -> None:
    from langsim.netgraph import tikz_networks

    tex = tikz_networks(_events())
    assert "\\newcommand{\\interactionnetwork}" in tex
    assert "\\newcommand{\\adoptionnetwork}" in tex
    assert tex.count("\\begin{tikzpicture}") == 2
    assert tex.count("\\end{tikzpicture}") == 2
    assert "\\definecolor{commA}" in tex
    # braces must balance or the include will not compile
    assert tex.count("{") == tex.count("}")


def test_tikz_networks_draws_a_node_per_agent() -> None:
    from langsim.netgraph import tikz_networks

    tex = tikz_networks(_events())
    # four agents, drawn once in each of the two pictures
    assert tex.count("circle (") == 8
