"""Reversible local edits of Maxwell residual expressions."""

from itertools import product


CORE = ("ampere", "faraday")
OPTIONAL = ("dielectric", "ohmic", "diffusion_d", "diffusion_h")
PHYSICAL = OPTIONAL[:2]
SLOTS = ("ampere", *OPTIONAL)

# A pair specifies an invertible rewrite of the corresponding subtree.
# None denotes an absent optional branch or the default Ampère expression.
REWRITES = {
    "ampere": (
        (None, "ampere:inside"), ("ampere:inside", "ampere:outside"),
    ),
    "dielectric": (
        (None, "dielectric"),
        ("dielectric", "dielectric:outside"),
        ("dielectric", "dielectric:split"),
        ("dielectric", "dielectric:square"),
        ("dielectric:outside", "dielectric:outside-square"),
        ("dielectric:split", "dielectric:split-square"),
        ("dielectric:square", "dielectric:outside-square"),
        ("dielectric:square", "dielectric:split-square"),
    ),
    "ohmic": (
        (None, "ohmic"), ("ohmic", "ohmic:unweighted"),
        ("ohmic", "ohmic:square"),
    ),
    **{
        name: (
            (None, name), (name, f"{name}:inside"),
            (f"{name}:inside", f"{name}:outside"),
        )
        for name in OPTIONAL[-2:]
    },
}


def branch_name(token):
    """Map a structural variant to its shared coefficient name."""
    return token.partition(":")[0]


def parameter_names(terms):
    """Return the coefficient names, with mandatory couplings first."""
    return CORE + tuple(
        branch_name(term) for term in terms if branch_name(term) not in CORE
    )


def grammar_forms(name):
    """List the distinct forms admitted for one branch, including absence."""
    forms = (form for edge in REWRITES[name] for form in edge)
    return tuple(dict.fromkeys(forms))


EXPRESSION_GRAPHS = tuple(
    tuple(token for token in combination if token is not None)
    for combination in product(*(grammar_forms(name) for name in SLOTS))
)


def graph_neighbors(terms):
    """Yield one reversible graph edit at a time in canonical branch order."""
    current = {branch_name(term): term for term in terms}
    for name, rules in REWRITES.items():
        token = current.get(name)
        for first, second in rules:
            if token != first and token != second:
                continue
            replacement = second if token == first else first
            if name == "ampere" or (token and replacement):
                kind = "rewrite"
            else:
                kind = "insert" if replacement else "remove"
            updated = current | {name: replacement}
            moved = tuple(updated[slot] for slot in SLOTS if updated.get(slot))
            yield moved, name, kind


def weight_at(operator, value, weight, form, op):
    """Move a scalar weight through a spatial operator at a subtree root."""
    if form == "inside":
        return op(operator, op("mul", weight, value))
    if form == "outside":
        return op("mul", weight, op(operator, value))
    return op(operator, value)
