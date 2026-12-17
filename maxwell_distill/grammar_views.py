"""Render the complete Maxwell grammar and its maximum-size DAG."""

import json
from pathlib import Path


from .annealing_views import dag_svg, diagram
from .graph import make_dag
from .rewrites import (
    CORE, EXPRESSION_GRAPHS, OPTIONAL, SLOTS, branch_name, grammar_forms,
)


OUTPUT = Path("results/expressions")
TEMPLATE = Path(__file__).with_name("grammar_explorer.html")
PALETTE = {
    "dielectric": ("#00668c", "#cceaf6"),
    "ohmic": ("#a14318", "#fbe0ca"),
    "diffusion_d": ("#26704b", "#d1eddd"),
    "diffusion_h": ("#69429b", "#eaddf8"),
}
LABELS = {
    "ampere": "Ampère coupling",
    "dielectric": "Dielectric correction (both H equations)",
    "ohmic": "Ohmic loss",
    "diffusion_d": "D diffusion",
    "diffusion_h": "H diffusion (both components)",
}
FORM_LABELS = {
    "ampere:inside": "C(κH)",
    "ampere:outside": "κC(H)",
    "dielectric": "R((κ−1)D)",
    "dielectric:outside": "(κ−1)R(D)",
    "dielectric:split": "(κ−1)R(D) + D R(κ−1)",
    "dielectric:square": "R((κ²−1)D)",
    "dielectric:outside-square": "(κ²−1)R(D)",
    "dielectric:split-square": "(κ²−1)R(D) + D R(κ²−1)",
    "ohmic": "−σκD",
    "ohmic:unweighted": "−σD",
    "ohmic:square": "−σκ²D",
}
FORM_LABELS.update({
    f"diffusion_{field.lower()}{suffix}": expression
    for field in ("D", "H")
    for suffix, expression in (
        ("", f"A({field})"), (":inside", f"A(κ{field})"),
        (":outside", f"κA({field})"),
    )
})


def largest_graph():
    """Maximize the compiled node count within the admissible grammar."""
    def size(terms):
        """Break node-count ties by preferring more optional branches."""
        optional = sum(branch_name(term) in OPTIONAL for term in terms)
        return len(make_dag(terms)["nodes"]), optional

    return max(EXPRESSION_GRAPHS, key=size)


def component_groups(dag):
    """Trace branch dependencies through the actual weighted expression DAG."""
    nodes = {node["id"]: node for node in dag["nodes"]}
    membership = {name: set() for name in nodes}
    weights = set(CORE + OPTIONAL)
    roots = {
        node["id"]: node["args"][0]
        for node in nodes.values()
        if node["op"] == "mul" and node["args"][0] in weights
    }

    def mark(name, group):
        """Mark a node and its dependencies as used by this branch."""
        if group in membership[name]:
            return
        membership[name].add(group)
        for parent in nodes[name]["args"]:
            mark(parent, group)

    for name, group in roots.items():
        mark(name, group)
    for node in nodes.values():
        if node["op"] == "add" and roots.get(node["args"][1]) in OPTIONAL:
            # Removing an additive branch also removes its attachment sum.
            membership[node["id"]].add(roots[node["args"][1]])

    return {
        name: next(iter(groups))
        for name, groups in membership.items()
        if len(groups) == 1 and groups <= set(OPTIONAL)
    }


def grammar_svg(terms):
    """Render colored groups, keeping common and required nodes neutral."""
    dag = make_dag(terms)
    graph = diagram(terms, {})
    nodes = graph["nodes"]
    for name, group in component_groups(dag).items():
        nodes[name]["group"] = group
    # Align the residual outputs in equation order.
    sinks = [node for node in dag["nodes"] if node["op"] == "=0"]
    for index, sink in enumerate(sinks, 1):
        x = graph["width"] - 49
        y = graph["height"] * index / (len(sinks) + 1)
        nodes[sink["id"]].update(x=x, y=y)
        nodes[sink["args"][0]].update(x=x - 85, y=y)
    return dag_svg(graph, palette=PALETTE)


def grammar_catalog():
    """Serialize every compiled variant, sharing identical expression nodes."""
    forms = [grammar_forms(slot) for slot in SLOTS]
    slots = [
        {
            "label": LABELS[slot],
            "optional": slot in OPTIONAL,
            "palette": PALETTE.get(slot),
            "forms": [FORM_LABELS[form] if form else (
                "C(H)" if slot == "ampere" else "Off"
            ) for form in options],
        }
        for slot, options in zip(SLOTS, forms)
    ]
    group_codes = {slot: index for index, slot in enumerate(SLOTS, 1)}
    signatures, expressions, variants = {}, {}, []
    for terms in EXPRESSION_GRAPHS:
        dag = make_dag(terms)
        displayed = diagram(terms, signatures)["nodes"]
        groups = component_groups(dag)
        refs = []
        for node in dag["nodes"]:
            name = node["id"]
            visual = displayed[name]
            key = visual["key"]
            parents = [displayed[parent]["key"] for parent in node["args"]]
            expressions.setdefault(key, [visual["label"], parents,
                                         node["op"] == "=0"])
            refs.append([key, group_codes.get(groups.get(name), 0)])
        active = {branch_name(term): term for term in terms}
        choice = [options.index(active.get(slot))
                  for slot, options in zip(SLOTS, forms)]
        variants.append([choice, refs])
    return {
        "slots": slots,
        "expressions": [expressions[key] for key in range(len(expressions))],
        "variants": variants,
        "largest": EXPRESSION_GRAPHS.index(largest_graph()),
    }


def grammar_html():
    """Build an offline browser for all admissible grammar combinations."""
    data = json.dumps(
        grammar_catalog(), ensure_ascii=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    template = TEMPLATE.read_text(encoding="utf-8")
    return template.replace("__GRAMMAR_DATA__", data)


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "grammar_maximum.svg").write_text(
        grammar_svg(largest_graph()), encoding="utf-8"
    )
    (OUTPUT / "grammar_explorer.html").write_text(
        grammar_html(), encoding="utf-8"
    )
