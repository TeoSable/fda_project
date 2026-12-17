"""Inspect saved annealing proposals and apply their DAGs to one trajectory."""

import argparse
from html import escape
import json
from pathlib import Path

import numpy as np

from .graph import OPTIONAL, forecast, make_dag
from .experiment import DISTILLED_INTERVENTIONAL
from .physics import Collection


TEMPLATE = Path(__file__).with_name("annealing_explorer.html")
STARTS = (OPTIONAL, ())
EQUATIONS = ("D", "Hₓ", "Hᵧ")
LABELS = {
    "inverse_epsilon": "κ", "sigma": "σ", "Hx": "Hₓ", "Hy": "Hᵧ",
    "D_t": "∂t D", "Hx_t": "∂t Hₓ", "Hy_t": "∂t Hᵧ",
    "ampere": "a", "faraday": "b", "dielectric": "cε", "ohmic": "cσ",
    "diffusion_d": "νD", "diffusion_h": "νH",
    "add": "+", "sub": "−", "mul": "×", "neg": "−u",
    "dx": "∂x", "dy": "∂y", "square": "u²", "lap": "Δ/100",
    "one": "1",
}


def select_trajectory(path, family):
    """Read the first held-out trajectory from the requested process family."""
    with np.load(path, allow_pickle=False) as saved:
        matches = np.flatnonzero(saved["test_family"] == family)
        if not matches.size:
            raise ValueError(f"No test trajectory for {family!r}")
        selection = slice(matches[0], matches[0] + 1)
        return Collection(*(
            saved[f"test_{key}"][selection]
            for key in ("initial", "material", "future", "family")
        ))


def diagram(terms, signatures):
    """Lay out an expression DAG by depth and give equal subtrees equal IDs."""
    groups, nodes, edges = [], {}, []
    for source in make_dag(terms)["nodes"]:
        name, operation, parents = source["id"], source["op"], source["args"]
        depth = 1 + max((nodes[parent]["depth"] for parent in parents),
                        default=-1)
        if depth == len(groups):
            groups.append([])
        groups[depth].append(name)
        arguments = tuple(nodes[parent]["key"] for parent in parents)
        identity = (operation, arguments if parents else name)
        key = signatures.setdefault(identity, len(signatures))
        kind = operation if not parents else "operation"
        symbol = name if not parents else operation
        label = LABELS.get(symbol, symbol)
        if operation == "=0":
            output = EQUATIONS[int(name.split("_")[-1])]
            kind, label = "equation", f"F({output})=0"
        nodes[name] = dict(key=key, depth=depth, label=label, kind=kind)
        edges.extend((parent, name) for parent in parents)
    height = max(260, 33 * max(map(len, groups)) + 30)
    for depth, layer in enumerate(groups):
        for index, name in enumerate(layer, 1):
            nodes[name].update(x=49 + depth * 85,
                               y=height * index / (len(layer) + 1))
    return {
        "width": 98 + (len(groups) - 1) * 85,
        "height": height,
        "nodes": nodes,
        "edges": edges,
    }


def svg_edge(parent, child, matching, palette):
    """Render the curved connector and arrowhead for one input."""
    start, end = parent["x"] + 32, child["x"] - 34
    bend, py, cy = (end + start) / 2, parent["y"], child["y"]
    points = f"{end},{cy:g} {end - 4},{cy - 2.7:g} {end - 4},{cy + 2.7:g}"
    keys = (parent["key"], child["key"])
    changed = " changed" if matching is not None and not (
        set(keys) <= matching
    ) else ""
    groups = {parent.get("group"), child.get("group")} - {None}
    color = next(iter(groups)) if len(groups) == 1 else None
    stroke = palette[color][0] if color in palette else None
    edge_style = f' style="stroke:{stroke}"' if stroke else ""
    arrow_style = f' style="fill:{stroke}"' if stroke else ""
    return (
        f'<g class="mw-edge{changed}" data-key="{keys[1]}" '
        f'data-parent="{keys[0]}">'
        f'<path d="M{start},{py:g} C{bend:g},{py:g} {bend:g},{cy:g} '
        f'{end},{cy:g}"{edge_style}/>'
        f'<polygon points="{points}"{arrow_style}/></g>'
    )


def svg_node(node, matching, palette):
    """Render a labeled operation, input, or equation node."""
    key, kind, x, y = (node[field] for field in ("key", "kind", "x", "y"))
    differs = matching is not None and key not in matching
    changed = " changed" if differs else ""
    colors = palette.get(node.get("group"))
    style = (
        f' style="stroke:{colors[0]};fill:{colors[1]}"' if colors else ""
    )
    return (
        f'<g class="mw-node {kind}{changed}" data-key="{key}">'
        f'<rect x="{x - 32}" y="{y - 12:g}" '
        f'width="64" height="24" rx="5"{style}/>'
        f'<text x="{x}" y="{y:g}" text-anchor="middle" '
        f'dominant-baseline="central" fill="#192838" font-size="14">'
        f'{escape(node["label"])}</text></g>'
    )


def dag_svg(graph, other=None, palette=None):
    """Draw the same SVG used by the notebook snapshots and the player."""
    matching = None if other is None else {
        node["key"] for node in other["nodes"].values()
    }
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="100%" '
        f'viewBox="0 0 {graph["width"]} {graph["height"]}" role="img" '
        'aria-label="Computational graph nodes and edges">',
        '<style>'
        '.mw-edge {stroke:#93a9ba;fill:none}'
        '.mw-edge polygon {fill:#93a9ba}'
        '.mw-edge.changed {stroke:#bc6940}'
        '.mw-edge.changed polygon {fill:#bc6940}'
        '.mw-node rect {fill:#f4f7f9;stroke:#a5b6c6}'
        '.mw-node.equation rect {fill:#dcebf7}'
        '.mw-node.changed rect {fill:#ffebd8;stroke:#a55139}'
        '</style>',
    ]
    nodes = graph["nodes"]
    palette = palette or {}

    svg.extend(
        svg_edge(nodes[parent], nodes[child], matching, palette)
        for parent, child in graph["edges"]
    )
    svg.extend(svg_node(node, matching, palette) for node in nodes.values())
    return "".join([*svg, "</svg>"])


def replay_trace(initial, history, register):
    """Associate each move with the proposed and retained graph IDs."""
    start = register(initial)
    trace = [{
        "step": 0, "proposal": start, "state": start,
        "previous": start, "edit": "start",
    }]

    for move in history:
        previous = trace[-1]["state"]
        proposal, state = register(move["proposal"]), register(move["state"])
        if state != (proposal if move["accepted"] else previous):
            step = move["step"]
            raise ValueError(f"Inconsistent saved state at step {step}")
        trace.append(move | {
            "previous": previous, "proposal": proposal, "state": state,
        })
    return trace


def probe_graph(terms, candidate, sample, dt, probe, signatures):
    """Attach spot forecasts and field error to one rendered graph."""
    x, y = probe
    reference = sample.future[0]
    initial = float(sample.initial[0, 0, x, y])
    prediction = forecast(
        terms, candidate["coefficients"], sample, dt, len(reference)
    )[0]

    return diagram(terms, signatures) | {
        "terms": terms,
        "score": candidate["score"],
        "probe": [initial, *prediction[:, 0, x, y].tolist()],
        "error": float(100 * np.linalg.norm(prediction - reference)
                       / np.linalg.norm(reference)),
    }


def prepare_trace(root, chain=1, family="conductive"):
    """Reconstruct proposals and retained states from the saved log."""
    root = Path(root)
    source = root / "expressions" / "summary.json"
    run = json.loads(source.read_text(encoding="utf-8"))
    model = run["student"][DISTILLED_INTERVENTIONAL]
    candidates = {tuple(item["terms"]): item for item in model["candidates"]}
    dt = run["config"]["dt"]

    sample = select_trajectory(source.with_name("collection.npz"), family)
    medium = sample.material[0, 1 if family == "conductive" else 0]
    probe = tuple(map(int, np.unravel_index(np.argmax(medium), medium.shape)))
    x, y = probe
    reference = sample.future[0]
    initial = float(sample.initial[0, 0, x, y])
    target = [initial, *reference[:, 0, x, y].tolist()]
    graphs, signatures = {}, {}
    states = {}

    def register(terms):
        """Forecast and lay out each distinct graph on its first appearance."""
        terms = tuple(terms)
        if terms not in states:
            key = str(len(states))
            states[terms] = key
            graphs[key] = probe_graph(
                terms, candidates[terms], sample, dt, probe, signatures
            )
        return states[terms]

    trace = replay_trace(STARTS[chain], model["history"][chain], register)
    return {
        "trace": trace,
        "graphs": graphs,
        "target": target,
        "times": (dt * np.arange(len(target))).tolist(),
        "probe": probe,
        "family": family,
        "seed": run["config"]["seed"] + chain,
        "chain": chain,
    }


def explorer_html(data):
    """Render an offline, scriptable viewer with an embedded trace."""
    fields = ("terms", "score", "error", "probe")
    graphs = {
        key: {field: graph[field] for field in fields} | {
            "svg": dag_svg(graph),
            "keys": [node["key"] for node in graph["nodes"].values()],
        }
        for key, graph in data["graphs"].items()
    }
    payload = json.dumps(
        data | {"graphs": graphs}, ensure_ascii=False, allow_nan=False,
        separators=(",", ":"),
    )
    payload = payload.replace("<", "\\u003c")
    template = TEMPLATE.read_text(encoding="utf-8")
    return template.replace("__TRACE_DATA__", payload)


def main():
    """Parse viewer options and write the standalone replay HTML."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--chain", type=int, choices=(0, 1), default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.results / "expressions/annealing_trace.html"
    data = prepare_trace(args.results, args.chain)
    output.write_text(explorer_html(data), encoding="utf-8")


if __name__ == "__main__":
    main()
