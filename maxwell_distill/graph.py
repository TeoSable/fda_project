"""Typed Maxwell DAG grammar and numerical compilation of its residuals."""

from functools import lru_cache
from operator import add, mul, neg, sub

import numpy as np

from .physics import dx, dy, integrate
from .rewrites import CORE, OPTIONAL, PHYSICAL, branch_name, parameter_names
from .rewrites import weight_at

DEFAULTS = dict.fromkeys(CORE + PHYSICAL, 1.0)
DEFAULTS.update(diffusion_d=0.0, diffusion_h=0.0)
FIELDS = ("D", "Hx", "Hy")
INPUTS = FIELDS + ("inverse_epsilon", "sigma") + tuple(
    f"{field}_t" for field in FIELDS
)
ARITIES = {"add": 2, "sub": 2, "mul": 2, "neg": 1, "dx": 1, "dy": 1,
           "lap": 1, "square": 1}


def scalar_operation(operator, *args):
    """Construct one scalar expression with the declared operator arity."""
    if len(args) != ARITIES[operator]:
        raise ValueError(f"Invalid arity for {operator}")
    return operator, args


def compile_residuals(residuals, parameters):
    """Compile scalar residuals into the serialized expression DAG.

    The returned nodes are in dependency order. Equal expression tuples use
    the same node, and each residual equation has its own output node.
    """
    operations = []
    computed = {}
    used = set()
    leaves = {
        **dict.fromkeys(INPUTS, "input"),
        **dict.fromkeys(parameters, "parameter"),
        "one": "constant",
    }

    def node(name, operator, args):
        """Create a scalar node whose arguments are dependency IDs."""
        return {"id": name, "op": operator, "kind": "scalar", "args": args}

    def visit(expression):
        """Resolve a leaf or intern an operation after visiting its inputs."""
        if isinstance(expression, str):
            if expression not in leaves:
                raise ValueError(f"Unknown input {expression}")
            used.add(expression)
            return expression
        if expression not in computed:
            operator, args = expression
            parents = [visit(parent) for parent in args]
            name = f"op_{len(computed)}"
            computed[expression] = name
            operations.append(node(name, operator, parents))
        return computed[expression]

    sinks = [
        node(f"equation_{index}", "=0", [visit(residual)])
        for index, residual in enumerate(residuals)
    ]
    sources = [
        node(name, operator, []) for name, operator in leaves.items()
        if name in used
    ]
    for source in sources:
        if source["id"] == "one":
            source["value"] = 1
    return {
        "nodes": sources + operations + sinks,
        "required_fields": sorted(used.intersection(INPUTS)),
        "parameters": sorted(used.intersection(parameters)),
    }


@lru_cache(maxsize=None)
def make_dag(terms):
    """Build the three-equation residual DAG for the given grammar forms."""
    parameters = parameter_names(terms)
    op = scalar_operation
    forms = {branch_name(term): term.partition(":")[2] for term in terms}
    kappa = "inverse_epsilon"
    ampere_form = forms.get("ampere")
    curl_h = op(
        "sub",
        weight_at("dx", "Hy", kappa, ampere_form, op),
        weight_at("dy", "Hx", kappa, ampere_form, op),
    )
    if ampere_form == "outside":
        # Factor the common material weight out of the two derivatives.
        curl_h = op("mul", kappa, op("sub", op("dx", "Hy"), op("dy", "Hx")))

    rhs = [
        op("mul", "ampere", curl_h),
        op("mul", "faraday", op("neg", op("dy", "D"))),
        op("mul", "faraday", op("dx", "D")),
    ]

    for term in terms:
        name = branch_name(term)
        if name in OPTIONAL:
            for index, expression in branch_expressions(name, forms[name], op):
                rhs[index] = op("add", rhs[index], op("mul", name, expression))

    residuals = [
        op("sub", f"{field}_t", expression)
        for field, expression in zip(FIELDS, rhs)
    ]
    return compile_residuals(residuals, parameters)


def branch_expressions(name, form, op):
    """Build optional terms from typed subtrees and the local rewrite rules."""
    kappa = "inverse_epsilon"
    if name == "dielectric":
        medium = op("square", kappa) if form.endswith("square") else kappa
        contrast = op("sub", medium, "one")
        placement = form.removesuffix("-square")
        derivatives = []
        for direction in ("dy", "dx"):
            if placement == "split":
                derivative = op(
                    "add", op("mul", contrast, op(direction, "D")),
                    op("mul", "D", op(direction, contrast)),
                )
            else:
                order = "outside" if placement == "outside" else "inside"
                derivative = weight_at(direction, "D", contrast, order, op)
            derivatives.append(derivative)
        return ((1, op("neg", derivatives[0])), (2, derivatives[1]))
    if name == "ohmic":
        medium = op("square", kappa) if form == "square" else kappa
        field = "D" if form == "unweighted" else op("mul", medium, "D")
        return ((0, op("neg", op("mul", "sigma", field))),)
    indices = (0,) if name == "diffusion_d" else (1, 2)
    return tuple(
        (index, weight_at("lap", FIELDS[index], kappa, form, op))
        for index in indices
    )


def laplacian(field):
    """Second-order periodic Laplacian scaled by 1/100 for stable fitting."""
    result = np.zeros_like(field)
    for axis in (-2, -1):
        neighbors = np.roll(field, 1, axis) + np.roll(field, -1, axis)
        result += (neighbors - 2 * field) * (field.shape[axis] ** 2 / 100)
    return result


OPERATIONS = {"add": add, "sub": sub, "mul": mul, "neg": neg, "dx": dx,
              "dy": dy, "lap": laplacian, "square": np.square}


@lru_cache(maxsize=None)
def compile_rhs(terms):
    """Translate the DAG into a topologically ordered right-hand side."""
    nodes = make_dag(terms)["nodes"]
    by_id = {node["id"]: node for node in nodes}
    residuals = [node["args"][0] for node in nodes if node["op"] == "=0"]
    outputs = [by_id[name]["args"][1] for name in residuals]
    operations = [
        (node["id"], OPERATIONS[node["op"]], node["args"])
        for node in nodes
        if node["op"] in OPERATIONS and node["id"] not in residuals
    ]

    def evaluate(state, material, coefficients):
        """Evaluate the three time derivatives from the current field state."""
        values = dict(zip(FIELDS, np.moveaxis(state, 1, 0)))
        values.update(
            zip(("inverse_epsilon", "sigma"), np.moveaxis(material, 1, 0))
        )
        values.update(coefficients, one=1)
        for name, operation, parents in operations:
            values[name] = operation(*(values[parent] for parent in parents))
        return np.stack([values[name] for name in outputs], axis=1)

    return evaluate


def forecast(terms, coefficients, collection, dt, frames):
    """Integrate the compiled student DAG from the observed first frame."""
    rhs = compile_rhs(terms)
    return integrate(
        lambda state: rhs(state, collection.material, coefficients),
        collection.initial, dt, frames,
    )
