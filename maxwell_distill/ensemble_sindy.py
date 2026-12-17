"""Bootstrap aggregation of grouped SINDy fits for the Maxwell grammar."""

from dataclasses import dataclass

import numpy as np

from .graph import forecast
from .interventions import PARAMETER_MAX
from .regression import graph_columns, regression_library
from .rewrites import EXPRESSION_GRAPHS, SLOTS, grammar_forms, parameter_names
from .selection import distillation_loss


REPLICATES = 100
THRESHOLDS = (0.4, 0.6, 0.8)


def bootstrap_counts(families, rng, replicates):
    """Resample complete trajectories within each family, keeping its size."""
    counts = np.zeros((replicates, len(families)), dtype=int)
    for family in np.unique(families):
        members = np.flatnonzero(families == family)
        samples = rng.choice(members, (replicates, len(members)), replace=True)
        np.add.at(counts, (np.arange(replicates)[:, None], samples), 1)
    return counts


def fit_bootstrap_supports(grams, crosses, indices):
    """Find each bootstrap's best bounded fit at each parameter count.

    For each count, return a matrix whose rows are bootstrap replicates
    and whose columns follow the full design library. Omitted terms have
    coefficient zero.
    """
    replicates, columns = crosses.shape
    best = {}

    for terms in EXPRESSION_GRAPHS:
        cols = graph_columns(terms, indices)
        size = len(cols)
        blocks = grams[:, np.array(cols)[:, None], cols]
        rhs = crosses[:, cols]
        diagonal = np.diagonal(blocks, axis1=1, axis2=2)
        ridge = 1e-8 * diagonal.mean(axis=1) + 1e-12
        normal = blocks + ridge[:, None, None] * np.eye(size)
        fitted = np.clip(
            np.linalg.solve(normal, rhs[..., None])[..., 0], 0, PARAMETER_MAX
        )
        # Coordinate descent solves the same box-constrained systems in batch.
        for _ in range(24):
            previous = fitted.copy()
            for col in range(size):
                error = rhs[:, col] - np.sum(fitted * normal[:, col], axis=1)
                step = error / (diagonal[:, col] + ridge)
                fitted[:, col] = np.clip(
                    fitted[:, col] + step, 0, PARAMETER_MAX
                )
            if np.max(np.abs(previous - fitted)) < 1e-8:
                break

        quadratic = np.einsum("bi,bij,bj->b", fitted, blocks, fitted)
        losses = quadratic - 2 * np.sum(fitted * rhs, axis=1)
        if size not in best:
            best[size] = (np.full(replicates, np.inf),
                          np.zeros((replicates, columns)))
        current_loss, coefficients = best[size]
        better = losses < current_loss
        current_loss[better] = losses[better]
        coefficients[better] = 0
        coefficients[np.ix_(better, cols)] = fitted[better]

    return {size: coefficients for size, (_, coefficients) in best.items()}


def consensus(draws, indices, threshold):
    """Choose one form per branch by inclusion frequency.

    Average each selected coefficient across all draws, including zeros.
    Keep the most frequent Ampère form and the mandatory Faraday term.
    """
    frequency = (draws > 1e-8).mean(axis=0)
    means = draws.mean(axis=0)
    terms = []
    ampere = None

    for slot in SLOTS:
        forms = [form for form in grammar_forms(slot) if form in indices]
        if slot != "ampere":
            forms = [form for form in forms if form is not None]
        winner = max(forms, key=lambda form: frequency[indices[form]])
        if slot == "ampere":
            ampere = winner
            if winner is not None:
                terms.append(winner)
        elif frequency[indices[winner]] >= threshold:
            terms.append(winner)

    terms = tuple(terms)
    chosen = graph_columns(terms, indices)
    coefficients = dict(zip(parameter_names(terms), map(float, means[chosen])))
    probabilities = {
        name if name is not None else "ampere:default": float(frequency[index])
        for name, index in indices.items()
    }
    return terms, coefficients, probabilities


@dataclass(frozen=True)
class EnsembleFit:
    """Validation-selected aggregate and its bootstrap diagnostics."""

    terms: tuple
    coefficients: dict
    probabilities: dict
    threshold: float
    base_size: int
    span: int | None
    loss: float


def select_ensemble(data, target, validation, teacher_val, trust, dt, seed,
                    weak_spans=(), replicates=REPLICATES):
    """Tune grouped ensemble support and window on validation rollouts."""
    rng = np.random.default_rng(seed)
    counts = bootstrap_counts(data.family, rng, replicates)
    best = None
    for span in weak_spans or (None,):
        matrix, response, indices = regression_library(data, target, dt, span)
        rows = response.size // len(data.family)
        designs = matrix.reshape(len(data.family), rows, -1)
        responses = response.reshape(len(data.family), rows)
        blocks = designs.transpose(0, 2, 1) @ designs / response.size
        cross = np.einsum("bri,br->bi", designs, responses) / response.size
        grams = np.einsum("rb,bij->rij", counts, blocks)
        coefficients = fit_bootstrap_supports(grams, counts @ cross, indices)

        for size, draws in coefficients.items():
            for threshold in THRESHOLDS:
                terms, parameters, frequencies = consensus(
                    draws, indices, threshold
                )
                prediction = forecast(
                    terms, parameters, validation, dt, target.shape[1]
                )
                loss = distillation_loss(
                    prediction, validation.future, teacher_val, trust
                )
                key = (loss, len(terms))
                if best is None or key < (best.loss, len(best.terms)):
                    best = EnsembleFit(
                        terms, parameters, frequencies, threshold, size, span,
                        loss,
                    )

    return best
