"""Gaussian distillation, graph parameter fitting, and structure search."""

from dataclasses import dataclass
from math import exp, log
from random import Random

import numpy as np

from .graph import compile_rhs, forecast, make_dag
from .interventions import PARAMETER_MAX
from .rewrites import CORE, graph_neighbors, parameter_names


COMPLEXITY_WEIGHT = 0.0002


def distillation_loss(prediction, labels, teacher, trust):
    """Equation (18) of Grabovoy and Strijov with equal fixed precisions."""
    data_loss = mse(prediction, labels)
    teacher_loss = mse(prediction, teacher)
    return (1 - trust) * data_loss + trust * teacher_loss


def mse(prediction, labels):
    """Return the mean squared error over all supplied entries."""
    return float(np.mean((prediction - labels) ** 2, dtype=np.float64))


def fit_derivatives(terms, data, target, dt):
    """Fit one-step increments as a linear baseline and rollout initializer."""
    rhs = compile_rhs(terms)
    names = parameter_names(terms)
    before = np.concatenate((data.initial[:, None], target[:, :-1]), axis=1)
    midpoint = (before + target) / 2

    material = np.broadcast_to(
        data.material[:, None], midpoint.shape[:2] + data.material.shape[1:]
    )
    flat = midpoint.reshape(-1, *midpoint.shape[2:])
    medium = material.reshape(-1, *material.shape[2:])
    matrix = np.column_stack([
        rhs(flat, medium, dict.fromkeys(names, 0) | {name: 1}).ravel()
        for name in names
    ])
    lhs = ((target - before) / dt).ravel()

    parameters = np.linalg.lstsq(matrix, lhs, rcond=None)[0]
    return dict(zip(names, map(float, project(parameters))))


def project(values):
    """Constrain wave couplings and dissipative terms to stable ranges."""
    return np.clip(values, 0, PARAMETER_MAX)


def gauss_newton_step(simulate, values, prediction, target):
    """Linearize the rollout and solve a damped update for its parameters."""
    residual = (prediction - target).ravel().astype(np.float64)
    columns = []
    for i in range(len(values)):
        shifted = values.copy()
        shifted[i] += 0.001
        columns.append(((simulate(shifted) - prediction) / 0.001).ravel())

    jacobian = np.column_stack(columns).astype(np.float64)
    gram = jacobian.T @ jacobian
    damping = 1e-5 * max(np.trace(gram) / len(values), 1)
    step = np.linalg.solve(
        gram + damping * np.eye(len(values)), -jacobian.T @ residual
    )
    return step, np.mean(residual**2)


def fit_rollout(terms, data, teacher, trust, dt, iterations=5):
    """Fit the actual RK4 rollout by damped finite-difference Gauss–Newton."""
    target = (1 - trust) * data.future + trust * teacher
    frames = target.shape[1]
    names = parameter_names(terms)
    # One-step slopes provide an inexpensive starting point for every graph.
    initial = fit_derivatives(terms, data, target, dt)
    values = np.array(list(initial.values()))

    def simulate(parameters):
        """Map the coefficient vector to a full calibration rollout."""
        return forecast(terms, dict(zip(names, parameters)), data, dt, frames)

    prediction = simulate(values)

    for _ in range(iterations):
        step, loss = gauss_newton_step(simulate, values, prediction, target)

        for scale in (1, 0.5, 0.25, 0.125):
            trial = project(values + scale * step)
            candidate = simulate(trial)
            if mse(candidate, target) < loss:
                values, prediction = trial, candidate
                break
        else:
            break
        if np.linalg.norm(scale * step) < 1e-5:
            break

    return dict(zip(names, map(float, values)))


@dataclass(frozen=True)
class Candidate:
    """Validation objectives for one fitted structure."""

    coefficients: dict
    loss: float
    intervention: dict
    redundancy: dict
    nodes: int

    def score(self, weight):
        """Combine validation loss, node cost and intervention penalty."""
        return (
            self.loss + COMPLEXITY_WEIGHT * self.nodes
            + weight * (self.intervention["penalty"]
                        + sum(self.redundancy.values()))
        )


def assess(terms, coefficients, data, teacher, intervention, trust, dt):
    """Evaluate prediction, parameter sensitivity, and branch removal."""
    frames = data.future.shape[1]
    prediction = forecast(terms, coefficients, data, dt, frames)
    loss = distillation_loss(prediction, data.future, teacher, trust)
    energy = mse(data.future, 0)

    redundancy = {}
    for name in parameter_names(terms):
        if name in CORE:
            continue
        removed = forecast(terms, coefficients | {name: 0}, data, dt, frames)
        signal = mse(removed, prediction) / energy
        redundancy[name] = bool(signal < 1e-6)

    return Candidate(
        coefficients, loss / energy,
        intervention,
        redundancy, len(make_dag(terms)["nodes"]),
    )


def proposal_distribution(graph, redundancy, intervention_weight):
    """Weight reversible edits using the current graph's ablation results."""
    moves = {
        neighbor: (branch, kind)
        for neighbor, branch, kind in graph_neighbors(graph)
    }
    weights = {}
    for neighbor, (branch, kind) in moves.items():
        redundant = redundancy.get(branch, False)
        prefer_removal = kind == "remove" and redundant
        weights[neighbor] = 4 if intervention_weight and prefer_removal else 1

    total = sum(weights.values())
    probabilities = {
        state: weight / total for state, weight in weights.items()
    }
    return probabilities, moves


def anneal(evaluate, initial, seed, intervention_weight, steps=36):
    """Explore reversible edits with asymmetric Metropolis acceptance."""
    rng = Random(seed)
    cache = {}
    history = []

    def score(graph):
        """Evaluate a graph once and return its objective for this chain."""
        if graph not in cache:
            cache[graph] = evaluate(graph)
        return cache[graph].score(intervention_weight)

    def proposals(graph):
        """Return edit probabilities from the graph's cached diagnostics."""
        return proposal_distribution(
            graph, cache[graph].redundancy, intervention_weight
        )

    current = initial
    for step in range(steps):
        before = score(current)
        forward, moves = proposals(current)
        proposed, = rng.choices(list(forward), weights=list(forward.values()))
        after = score(proposed)
        reverse, _ = proposals(proposed)

        temperature = 0.02 * (0.00004 / 0.02) ** (step / (steps - 1))
        log_acceptance = min(0, -(after - before) / temperature
                             + log(reverse[current] / forward[proposed]))
        accepted = rng.random() < exp(log_acceptance)
        if accepted:
            current = proposed

        history.append({
            "step": step + 1, "temperature": temperature, "proposal": proposed,
            "branch": moves[proposed][0], "edit": moves[proposed][1],
            "proposal_score": after, "accepted": accepted, "state": current,
        })

    best = min(cache, key=score)
    return best, history, cache
