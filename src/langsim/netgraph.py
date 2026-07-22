"""Render interaction and adoption networks from a run's event log as SVG.

Two graphs are produced.

`interaction`  — who spoke to whom. Nodes are agents, laid out on a circle
grouped by community; an edge is drawn between two agents who exchanged
messages, its opacity scaled by how often. Node radius encodes how much an
agent spoke.

`adoption`     — who copied whom. A directed edge runs from the agent that
first uttered a form to each agent that later used it, so hubs are the agents
whose coinages the population took up.

Output is a self-contained SVG string with no external dependencies, so it can
be embedded directly in a report or opened on its own.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

# Community colours chosen to stay legible on both light and dark grounds.
COMMUNITY_COLOURS = ("#2B6B66", "#9C3A4E", "#8A6720", "#3B5378", "#6B4E7D", "#3F7A44")


def load_events(run: Path) -> list[dict[str, Any]]:
    path = Path(run) / "events.jsonl"
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def _layout(agents: dict[int, int], radius: float, cx: float, cy: float) -> dict[int, tuple[float, float]]:
    """Place agents on a circle, contiguous within community, gaps between."""
    by_comm: dict[int, list[int]] = defaultdict(list)
    for agent, comm in sorted(agents.items()):
        by_comm[comm].append(agent)
    order: list[int | None] = []
    for comm in sorted(by_comm):
        order.extend(by_comm[comm])
        order.append(None)  # spacer so communities read as arcs
    positions: dict[int, tuple[float, float]] = {}
    n = len(order)
    for index, agent in enumerate(order):
        if agent is None:
            continue
        angle = 2 * math.pi * index / n - math.pi / 2
        positions[agent] = (cx + radius * math.cos(angle), cy + radius * math.sin(angle))
    return positions


def _edge_path(x1: float, y1: float, x2: float, y2: float, cx: float, cy: float) -> str:
    """A chord bowed toward the centre, so dense graphs stay readable."""
    mx, my = (x1 + x2) / 2, (y1 + y2) / 2
    # pull the control point a third of the way to the centre
    qx, qy = mx + (cx - mx) * 0.45, my + (cy - my) * 0.45
    return f"M{x1:.1f},{y1:.1f} Q{qx:.1f},{qy:.1f} {x2:.1f},{y2:.1f}"


TARGET_EDGES = 260


def _auto_threshold(pairs: Counter, target: int = TARGET_EDGES) -> int:
    """Smallest weight cut-off that keeps the drawing legible.

    Interaction networks saturate: with enough episodes nearly every pair has
    met at least once, and drawing all of them yields a hairball that shows
    nothing. Rather than fix an arbitrary cut-off, keep roughly `target` of the
    heaviest edges, so the same code reads well for a 500-episode pilot and a
    5000-episode run alike.
    """
    if len(pairs) <= target:
        return 1
    for threshold in range(1, 64):
        if sum(1 for w in pairs.values() if w >= threshold) <= target:
            return threshold
    return 64


def interaction_svg(
    events: list[dict[str, Any]], size: int = 620, min_weight: int | None = None
) -> str:
    """Undirected who-spoke-to-whom network.

    `min_weight=None` selects a threshold automatically (see `_auto_threshold`).
    """
    agents: dict[int, int] = {}
    pairs: Counter = Counter()
    spoke: Counter = Counter()
    for e in events:
        agents[e["sender_id"]] = e["sender_community"]
        agents[e["listener_id"]] = e["listener_community"]
        spoke[e["sender_id"]] += 1
        pairs[tuple(sorted((e["sender_id"], e["listener_id"])))] += 1
    if not agents:
        return "<svg xmlns='http://www.w3.org/2000/svg'></svg>"

    if min_weight is None:
        min_weight = _auto_threshold(pairs)
    cx = cy = size / 2
    pos = _layout(agents, radius=size * 0.42, cx=cx, cy=cy)
    heaviest = max(pairs.values()) if pairs else 1
    busiest = max(spoke.values()) if spoke else 1

    parts = [
        f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {size} {size}' "
        f"role='img' aria-label='Agent interaction network grouped by community'>"
    ]
    # edges first so nodes sit on top
    for (a, b), w in sorted(pairs.items(), key=lambda kv: kv[1]):
        if w < min_weight or a not in pos or b not in pos:
            continue
        opacity = 0.06 + 0.5 * (w / heaviest)
        width = 0.4 + 2.2 * (w / heaviest)
        same = agents[a] == agents[b]
        colour = COMMUNITY_COLOURS[agents[a] % len(COMMUNITY_COLOURS)] if same else "#8A8F94"
        x1, y1 = pos[a]
        x2, y2 = pos[b]
        parts.append(
            f"<path d='{_edge_path(x1, y1, x2, y2, cx, cy)}' fill='none' "
            f"stroke='{colour}' stroke-opacity='{opacity:.3f}' stroke-width='{width:.2f}'/>"
        )
    for agent, (x, y) in pos.items():
        r = 2.6 + 5.4 * (spoke.get(agent, 0) / busiest)
        colour = COMMUNITY_COLOURS[agents[agent] % len(COMMUNITY_COLOURS)]
        parts.append(
            f"<circle cx='{x:.1f}' cy='{y:.1f}' r='{r:.2f}' fill='{colour}' "
            f"stroke='none'><title>agent {agent} · community {agents[agent]} · "
            f"{spoke.get(agent, 0)} messages sent</title></circle>"
        )
    parts.append("</svg>")
    return "".join(parts)


def adoption_svg(
    events: list[dict[str, Any]], size: int = 620, top_n: int = 140
) -> str:
    """Directed originator -> adopter network for coined forms."""
    agents: dict[int, int] = {}
    for e in events:
        agents[e["sender_id"]] = e["sender_community"]
        agents[e["listener_id"]] = e["listener_community"]

    first: dict[str, int] = {}
    for e in sorted(events, key=lambda x: (x["epoch"], x.get("post_id") or 0)):
        form = e.get("utterance")
        if form and form not in first:
            first[form] = e["sender_id"]
    flows: Counter = Counter()
    for e in events:
        form = e.get("utterance")
        if not form:
            continue
        origin = first[form]
        if e["sender_id"] != origin:
            flows[(origin, e["sender_id"])] += 1
    influence: Counter = Counter()
    for (origin, _adopter), w in flows.items():
        influence[origin] += w

    cx = cy = size / 2
    pos = _layout(agents, radius=size * 0.42, cx=cx, cy=cy)
    top = dict(flows.most_common(top_n))
    heaviest = max(top.values()) if top else 1
    strongest = max(influence.values()) if influence else 1

    parts = [
        f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {size} {size}' "
        f"role='img' aria-label='Network of which agents adopted whose coinages'>",
        "<defs><marker id='ah' viewBox='0 0 6 6' refX='5' refY='3' markerWidth='4' "
        "markerHeight='4' orient='auto'><path d='M0,0 L6,3 L0,6 z' fill='#8A8F94' "
        "fill-opacity='.5'/></marker></defs>",
    ]
    for (origin, adopter), w in sorted(top.items(), key=lambda kv: kv[1]):
        if origin not in pos or adopter not in pos:
            continue
        x1, y1 = pos[origin]
        x2, y2 = pos[adopter]
        opacity = 0.05 + 0.45 * (w / heaviest)
        parts.append(
            f"<path d='{_edge_path(x1, y1, x2, y2, cx, cy)}' fill='none' "
            f"stroke='#8A8F94' stroke-opacity='{opacity:.3f}' stroke-width='0.8' "
            f"marker-end='url(#ah)'/>"
        )
    for agent, (x, y) in pos.items():
        r = 2.4 + 6.0 * (influence.get(agent, 0) / strongest)
        colour = COMMUNITY_COLOURS[agents[agent] % len(COMMUNITY_COLOURS)]
        parts.append(
            f"<circle cx='{x:.1f}' cy='{y:.1f}' r='{r:.2f}' fill='{colour}'>"
            f"<title>agent {agent} · community {agents[agent]} · "
            f"{influence.get(agent, 0)} downstream uses of its coinages</title></circle>"
        )
    parts.append("</svg>")
    return "".join(parts)


def graph_stats(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Quantities that make the drawn networks interpretable.

    Reports how connected the interaction network actually is, how much of it
    crosses community lines, and how concentrated influence is --- the last via
    the share of downstream adoptions attributable to the top decile of
    originators, which is a plain measure of whether a few agents seeded the
    language or everyone did.
    """
    agents: dict[int, int] = {}
    pairs: Counter = Counter()
    cross = within = 0
    for e in events:
        agents[e["sender_id"]] = e["sender_community"]
        agents[e["listener_id"]] = e["listener_community"]
        pairs[tuple(sorted((e["sender_id"], e["listener_id"])))] += 1
        if e["sender_community"] == e["listener_community"]:
            within += 1
        else:
            cross += 1
    n = len(agents)
    possible = n * (n - 1) / 2 if n > 1 else 1

    first: dict[str, int] = {}
    for e in sorted(events, key=lambda x: (x["epoch"], x.get("post_id") or 0)):
        form = e.get("utterance")
        if form and form not in first:
            first[form] = e["sender_id"]
    influence: Counter = Counter()
    for e in events:
        form = e.get("utterance")
        if form and e["sender_id"] != first[form]:
            influence[first[form]] += 1
    ranked = [c for _, c in influence.most_common()]
    top_decile = max(1, len(agents) // 10)
    top_share = (
        sum(ranked[:top_decile]) / sum(ranked) if ranked and sum(ranked) else None
    )

    degrees = Counter()
    for (a, b) in pairs:
        degrees[a] += 1
        degrees[b] += 1
    return {
        "agents": n,
        "distinct_pairs": len(pairs),
        "possible_pairs": int(possible),
        "density": round(len(pairs) / possible, 4) if possible else None,
        "mean_degree": round(sum(degrees.values()) / n, 2) if n else None,
        "cross_community_share": round(cross / (cross + within), 4) if (cross + within) else None,
        "originators": len(set(first.values())),
        "influence_top_decile_share": round(top_share, 4) if top_share is not None else None,
    }


def write_graphs(run: Path, out_dir: Path | None = None) -> dict[str, Path]:
    """Write both graphs beside the run (or into `out_dir`)."""
    run = Path(run)
    out_dir = Path(out_dir or run)
    out_dir.mkdir(parents=True, exist_ok=True)
    events = load_events(run)
    written = {}
    for name, svg in (
        ("interaction_graph.svg", interaction_svg(events)),
        ("adoption_graph.svg", adoption_svg(events)),
    ):
        path = out_dir / name
        path.write_text(svg, encoding="utf-8")
        written[name] = path
    tikz = out_dir / "networks.tex"
    tikz.write_text(tikz_networks(events), encoding="utf-8")
    written["networks.tex"] = tikz
    return written


# ---------------------------------------------------------------- TikZ ----

_TIKZ_COLOURS = (
    ("commA", "43,107,102"), ("commB", "156,58,78"),
    ("commC", "138,103,32"), ("commD", "59,83,120"),
    ("commE", "107,78,125"), ("commF", "63,122,68"),
)


def _tikz_body(
    pos: dict[int, tuple[float, float]],
    agents: dict[int, int],
    edges: list[tuple[int, int, float, bool]],
    sizes: dict[int, float],
    scale: float = 5.6,
) -> str:
    """Shared TikZ emitter. `edges` is (a, b, weight01, same_community)."""
    lines = [f"\\begin{{tikzpicture}}[scale={scale},every node/.style={{inner sep=0}}]"]
    for a, b, w, same in edges:
        x1, y1 = pos[a]
        x2, y2 = pos[b]
        colour = f"comm{'ABCDEF'[agents[a] % 6]}" if same else "black!35"
        opacity = 0.06 + 0.5 * w
        width = 0.1 + 0.55 * w
        # bow the chord toward the origin so dense graphs stay readable
        qx, qy = (x1 + x2) / 2 * 0.55, (y1 + y2) / 2 * 0.55
        lines.append(
            f"\\draw[{colour},opacity={opacity:.2f},line width={width:.2f}pt] "
            f"({x1:.3f},{y1:.3f}) .. controls ({qx:.3f},{qy:.3f}) .. ({x2:.3f},{y2:.3f});"
        )
    for agent, (x, y) in pos.items():
        colour = f"comm{'ABCDEF'[agents[agent] % 6]}"
        r = 0.9 + 2.1 * sizes.get(agent, 0.0)
        lines.append(f"\\fill[{colour}] ({x:.3f},{y:.3f}) circle ({r:.2f}pt);")
    lines.append("\\end{tikzpicture}")
    return "\n".join(lines)


def tikz_networks(events: list[dict[str, Any]]) -> str:
    """Both networks as a self-contained TikZ include.

    Emitted rather than converted from SVG so that the LaTeX compiles anywhere
    (arXiv included) with no external image files and no conversion step.
    """
    agents: dict[int, int] = {}
    pairs: Counter = Counter()
    spoke: Counter = Counter()
    for e in events:
        agents[e["sender_id"]] = e["sender_community"]
        agents[e["listener_id"]] = e["listener_community"]
        spoke[e["sender_id"]] += 1
        pairs[tuple(sorted((e["sender_id"], e["listener_id"])))] += 1
    pos = _layout(agents, radius=1.0, cx=0.0, cy=0.0)

    threshold = _auto_threshold(pairs)
    heaviest = max(pairs.values()) if pairs else 1
    busiest = max(spoke.values()) if spoke else 1
    inter_edges = [
        (a, b, w / heaviest, agents[a] == agents[b])
        for (a, b), w in pairs.items() if w >= threshold
    ]
    inter_sizes = {a: spoke.get(a, 0) / busiest for a in pos}

    first: dict[str, int] = {}
    for e in sorted(events, key=lambda x: (x["epoch"], x.get("post_id") or 0)):
        form = e.get("utterance")
        if form and form not in first:
            first[form] = e["sender_id"]
    flows: Counter = Counter()
    for e in events:
        form = e.get("utterance")
        if form and e["sender_id"] != first[form]:
            flows[(first[form], e["sender_id"])] += 1
    influence: Counter = Counter()
    for (origin, _a), w in flows.items():
        influence[origin] += w
    top = dict(flows.most_common(140))
    hmax = max(top.values()) if top else 1
    imax = max(influence.values()) if influence else 1
    adopt_edges = [(o, a, w / hmax, False) for (o, a), w in top.items()]
    adopt_sizes = {a: influence.get(a, 0) / imax for a in pos}

    defs = "\n".join(
        f"\\definecolor{{{name}}}{{RGB}}{{{rgb}}}" for name, rgb in _TIKZ_COLOURS
    )
    return (
        "% generated by langsim.netgraph -- do not edit by hand\n"
        + defs
        + "\n\n\\newcommand{\\interactionnetwork}{%\n"
        + _tikz_body(pos, agents, inter_edges, inter_sizes)
        + "\n}\n\n\\newcommand{\\adoptionnetwork}{%\n"
        + _tikz_body(pos, agents, adopt_edges, adopt_sizes)
        + "\n}\n"
    )


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Render interaction networks for a run.")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    for name, path in write_graphs(args.run_dir, args.out).items():
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
