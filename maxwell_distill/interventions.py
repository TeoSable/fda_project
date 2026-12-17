"""Conditional response noise and residual-bootstrap parameter sensitivity."""

from dataclasses import dataclass

import numpy as np

from .graph import forecast


LEVELS = (0.0, 0.5, 1.0, 2.0, 4.0)
PARAMETER_MAX = 1.8


def conditional_noise(response, scale, alpha, standard_noise):
    """Add Gaussian noise at fixed inputs using their conditional scale."""
    return response + alpha * scale * standard_noise


def marginal_w1(before, after):
    """Compute marginal W1 for equal-weight samples with equal sizes."""
    return np.mean(np.abs(np.sort(before, axis=0) - np.sort(after, axis=0)),
                   axis=0)


def bounded_refit(gram, rhs, lower, upper):
    """Solve small box-constrained normal systems in parallel."""
    values = np.clip(np.linalg.solve(gram, rhs.T).T, lower, upper)

    for _ in range(24):
        previous = values.copy()
        for j in range(len(gram)):
            error = rhs[:, j] - values @ gram[:, j]
            values[:, j] = np.clip(
                values[:, j] + error / gram[j, j], lower[j], upper[j]
            )
        if np.max(np.abs(previous - values)) < 1e-8:
            break

    return values


def bootstrap_draws(initial, jacobian, standardized, bootstrap):
    """Resample residual trajectories and refit at fixed inputs.

    The Jacobian and responses are already weighted by conditional scale.
    Bootstrap indices select source trajectories for each fixed design block.
    The result has axes (noise condition, replicate, coefficient).
    """
    blocks, p = jacobian.shape[0], jacobian.shape[-1]
    design = jacobian.reshape(blocks, -1, p)
    responses = standardized.reshape(len(standardized), blocks, -1)

    full = design.reshape(-1, p)
    gram = full.T @ full
    gram += np.eye(p) * (1e-10 * max(np.trace(gram) / p, 1))
    lower, upper = -initial, PARAMETER_MAX - initial
    points = bounded_refit(gram, responses.reshape(len(responses), -1)
                           @ full, lower, upper)
    residual = responses - (points @ full.T).reshape(responses.shape)
    residual -= residual.mean(axis=(1, 2), keepdims=True)

    # Cache the contribution of each source/recipient block pair.
    flattened = residual.reshape(-1, residual.shape[-1])
    transpose = design.transpose(0, 2, 1).reshape(blocks * p, -1)
    products = transpose @ flattened.T
    products = products.reshape(blocks, p, len(points), blocks)
    products = products.transpose(2, 0, 3, 1)
    recipient = np.arange(blocks)[None, :]
    updates = products[:, recipient, bootstrap].sum(2)
    rhs = updates + (points @ gram)[:, None, :]
    draws = initial + bounded_refit(
        gram, rhs.reshape(-1, p), lower, upper
    ).reshape(rhs.shape)
    return draws


def summarize_draws(draws):
    """Compare each intervention distribution with the zero-noise fit."""
    distances = np.array([marginal_w1(draws[0], draw) for draw in draws])
    parameters = draws.shape[-1]
    mean_w1 = np.vstack((
        distances[0],
        distances[1:].reshape(len(LEVELS) - 1, -1, parameters).mean(1),
    ))
    std = draws[0].std(axis=0, ddof=1)
    standardized_w1 = [
        [float(value / spread) if spread > 1e-10 else None
         for value, spread in zip(row, std)] for row in mean_w1
    ]

    boundary = np.mean(
        (draws <= 1e-5) | (draws >= PARAMETER_MAX - 1e-5), axis=(0, 1)
    )
    interval = np.percentile(draws[0], [2.5, 97.5], axis=0).T
    return {
        "w1": mean_w1.tolist(),
        "w1_scaled": standardized_w1,
        "boundary_fraction": boundary.tolist(),
        "baseline_ci": interval.tolist(),
        "penalty": float(mean_w1[1:].mean() / PARAMETER_MAX),
    }


def sampled_rollout(terms, coefficients, data, frames, dt):
    """Return the sampled RK4 forecast and its coefficient Jacobian."""
    initial = np.array(list(coefficients.values()))

    def predict(values):
        """Integrate with the trial coefficients and sample the rollout."""
        parameters = dict(zip(coefficients, values))
        computed = forecast(terms, parameters, data, dt, frames)
        return ConditionalIntervention.sample(computed).astype(np.float64)

    center = predict(initial)
    offsets = np.eye(len(initial)) * 0.001
    derivative = np.stack([
        (predict(initial + offset) - center) / 0.001 for offset in offsets
    ], axis=-1)
    return center, derivative


@dataclass(frozen=True)
class ConditionalIntervention:
    """Fixed calibration design and shared random draws across candidates."""

    scale: np.ndarray
    noise: np.ndarray
    bootstrap: np.ndarray

    @staticmethod
    def sample(trajectories):
        """Take common time and space locations from every trajectory."""
        return trajectories[:, ::2, :, ::3, ::3]

    @classmethod
    def prepare(cls, teacher, teacher_residual, family, noise, trust, seed,
                replicates=300, repeats=5):
        """Construct a positive scale for the mixed calibration response."""
        rng = np.random.default_rng(seed)
        predicted = cls.sample(teacher)
        gain = noise or 0.01
        scale_data = gain * np.sqrt(predicted**2 + 0.25)
        scale_teacher = np.maximum(
            np.sqrt(np.mean(teacher_residual**2, axis=(0, 1, 3, 4))), 1e-4
        ).reshape(1, 1, 3, 1, 1)
        scale = np.hypot((1 - trust) * scale_data, trust * scale_teacher)

        indices = np.empty((replicates, len(family)), dtype=int)
        for group in np.unique(family):
            members = np.flatnonzero(family == group)
            indices[:, members] = rng.choice(
                members, size=(replicates, len(members)), replace=True
            )

        z = rng.normal(size=(repeats, *predicted.shape))
        return cls(scale, z, indices)

    def assess(self, terms, coefficients, data, target, dt):
        """Refit coefficients of a locally linearized RK4 forecast."""
        initial = np.array(list(coefficients.values()))
        center, derivative = sampled_rollout(
            terms, coefficients, data, target.shape[1], dt
        )

        error = self.sample(target) - center
        shifted = [error]
        shifted.extend(
            conditional_noise(error, self.scale, alpha, z)
            for alpha in LEVELS[1:] for z in self.noise
        )
        standardized = np.asarray(shifted) / self.scale
        jacobian = derivative / self.scale[..., None]
        draws = bootstrap_draws(
            initial, jacobian, standardized, self.bootstrap
        )
        return summarize_draws(draws)
