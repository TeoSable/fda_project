"""Grouped sparse regression on pointwise and weak Maxwell equations."""

import numpy as np

from .graph import compile_rhs, forecast
from .interventions import PARAMETER_MAX, bounded_refit
from .rewrites import (
    CORE, EXPRESSION_GRAPHS, SLOTS, grammar_forms, parameter_names,
)
from .selection import distillation_loss


def temporal_windows(frames, span):
    """Return normalized temporal test weights on interval midpoints."""
    if not 2 <= span <= frames:
        raise ValueError("The test window must fit the trajectory")
    phase = 2 * (np.arange(span) + 0.5) / span - 1
    bump = (1 - phase ** 2) ** 2
    weights = np.zeros((frames - span + 1, frames))
    for start, row in enumerate(weights):
        row[start:start + span] = bump / bump.sum()
    return weights


def spatial_average(values):
    """Integrate against a separable five-point window on the periodic grid."""
    weights = np.array([1, 4, 6, 4, 1]) / 16
    for axis in (-2, -1):
        values = sum(
            weight * np.roll(values, shift, axis=axis)
            for shift, weight in zip(range(-2, 3), weights)
        )
    return values[..., ::2, ::2]


def regression_library(data, target, dt, weak_span=None):
    """Build the design matrix and response for one regression form.

    A column represents one allowed branch expression. The index mapping
    uses None for the default Ampère form. Rows are grouped by trajectory
    so the ensemble can resample them as complete blocks.
    """
    history = np.concatenate((data.initial[:, None], target), axis=1)
    midpoint = (history[:, :-1] + history[:, 1:]) / 2
    state = midpoint.reshape(-1, *midpoint.shape[2:])
    medium = np.broadcast_to(
        data.material[:, None], midpoint.shape[:2] + data.material.shape[1:]
    ).reshape(-1, *data.material.shape[1:])

    if weak_span is None:
        response = np.diff(history, axis=1) / dt
    else:
        windows = temporal_windows(target.shape[1], weak_span)
        # Summation by parts puts the time difference on the test window.
        dual = -np.diff(np.pad(windows, ((0, 0), (1, 1))), axis=1) / dt
        response = spatial_average(np.einsum("qt,bt...->bq...", dual, history))

    columns = {}
    for slot in SLOTS:
        for form in grammar_forms(slot):
            if form is None and slot != "ampere":
                continue
            terms = () if form is None else (form,)
            rhs = compile_rhs(terms)
            coefficients = dict.fromkeys(parameter_names(terms), 0)
            columns[form] = rhs(
                state, medium, coefficients | {slot: 1}
            ).reshape(midpoint.shape)

    columns["faraday"] = compile_rhs(())(
        state, medium, dict.fromkeys(CORE, 0) | {"faraday": 1}
    ).reshape(midpoint.shape)
    if weak_span is not None:
        # Acting with the spatial adjoint on the test window gives this same
        # weighted sum of the compiled stencil, including variable weights.
        columns = {
            name: spatial_average(np.einsum("qt,bt...->bq...", windows, value))
            for name, value in columns.items()
        }

    indices = {name: i for i, name in enumerate(columns)}
    matrix = np.column_stack([column.ravel() for column in columns.values()])
    return (
        matrix.astype(np.float64), response.ravel().astype(np.float64), indices
    )


def graph_columns(terms, indices):
    """Map a graph to its design columns in coefficient order."""
    if terms and terms[0].startswith("ampere:"):
        ampere, *optional = terms
    else:
        ampere, optional = None, terms
    return [indices[name] for name in (ampere, "faraday", *optional)]


def sparsity_path(matrix, response, indices):
    """Fit the lowest-residual allowed DAG at each number of parameters."""
    gram = matrix.T @ matrix / len(response)
    cross = matrix.T @ response / len(response)
    path = {}

    for terms in EXPRESSION_GRAPHS:
        cols = graph_columns(terms, indices)
        size = len(cols)
        block = gram[np.ix_(cols, cols)]
        rhs = cross[cols]
        penalty = 1e-8 * np.trace(block) / size
        coefficients, = bounded_refit(
            block + (penalty + 1e-12) * np.eye(size),
            rhs[None], np.zeros(size), np.full(size, PARAMETER_MAX),
        )
        # The constant response energy is common to the entire library.
        loss = float(coefficients @ (block @ coefficients - 2 * rhs))
        if size not in path or loss < path[size][0]:
            names = parameter_names(terms)
            values = dict(zip(names, map(float, coefficients)))
            path[size] = loss, terms, values

    return path.values()


def select_regression(data, target, validation, teacher_val, trust, dt,
                      weak_spans=()):
    """Select the sparsity level and window span by validation rollout MSE."""
    models = []
    for span in weak_spans or (None,):
        matrix, response, indices = regression_library(data, target, dt, span)
        for _, terms, coefficients in sparsity_path(matrix, response, indices):
            prediction = forecast(
                terms, coefficients, validation, dt, target.shape[1]
            )
            loss = distillation_loss(
                prediction, validation.future, teacher_val, trust
            )
            models.append((loss, len(coefficients), terms, coefficients, span))

    loss, _, terms, coefficients, span = min(models, key=lambda row: row[:2])
    return terms, coefficients, span, loss
