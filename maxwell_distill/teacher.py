"""Train residual periodic convolutional predictors from trajectory frames."""

from dataclasses import dataclass

import numpy as np


def features(state, material, radius, conditioned):
    """Build a periodic receptive field shared by all spatial locations.

    Inputs have axes (trajectory, channel, x, y). Material channels hold
    inverse permittivity and conductivity. The output has axes
    (trajectory, x, y, feature), with neighborhoods flattened into features.
    """
    electric = state[:, :1] * material[:, :1]
    local = np.concatenate((state, electric, electric * material[:, 1:]), 1)
    if conditioned:
        # Allow material at one cell to modulate fields sampled at a neighbor.
        coupled = [
            material[:, :1] * np.roll(state, shift, axis=axis)
            for axis in (-2, -1)
            for shift in (-1, 1)
        ]
        local = np.concatenate((local, *coupled), axis=1)

    offsets = [
        (x, y)
        for x in range(-radius, radius + 1)
        for y in range(-radius, radius + 1)
        if abs(x) + abs(y) <= radius
    ]
    patches = [np.roll(local, shift, axis=(-2, -1)) for shift in offsets]
    return np.moveaxis(np.concatenate(patches, axis=1), 1, -1)


@dataclass(frozen=True)
class Teacher:
    """Residual CNN with a linear skip and a random tanh feature layer."""

    radius: int
    conditioned: bool
    hidden: np.ndarray
    coefficients: np.ndarray

    def predict(self, initial, material, frames):
        """Roll out from the initial frame without future labels."""
        state = initial
        outputs = []
        for _ in range(frames):
            patch = features(state, material, self.radius, self.conditioned)
            increment = design(patch, self.hidden) @ self.coefficients
            state = state + np.moveaxis(increment, -1, 1)
            outputs.append(state)

        return np.stack(outputs, axis=1)


def design(patch, hidden):
    """Apply the shared filters and concatenate the skip features."""
    if not hidden.size:
        return patch
    return np.concatenate((patch, np.tanh(patch @ hidden)), axis=-1)


def train_teacher(
    collection, radius, width, seed, conditioned=False, samples=48_000
):
    """Fit shared output weights by ridge on random training grid points."""
    rng = np.random.default_rng(seed)
    initial, material, future = (
        collection.initial, collection.material, collection.future
    )
    history = np.concatenate((initial[:, None], future[:, :-1]), axis=1)
    frames, grid = history.shape[1], history.shape[-1]
    stride = max(1, frames // 6)
    patches, increments = [], []
    sampled_times = range(0, frames, stride)
    count = min(len(initial) * grid**2, samples // len(sampled_times))

    for time in sampled_times:
        indices = rng.choice(len(initial) * grid**2, count, replace=False)
        patch = features(history[:, time], material, radius, conditioned)
        target = np.moveaxis(future[:, time] - history[:, time], 1, -1)
        patches.append(patch.reshape(-1, patch.shape[-1])[indices])
        increments.append(target.reshape(-1, 3)[indices])

    patch = np.concatenate(patches)
    target = np.concatenate(increments)
    hidden = (
        rng.normal(size=(patch.shape[-1], width)) / np.sqrt(patch.shape[-1])
    ).astype(np.float32)
    matrix = design(patch, hidden).astype(np.float64)
    penalty = np.full(matrix.shape[1], 1e-7 * len(matrix))
    # Shrink nonlinear features more strongly than the convolutional skip.
    penalty[patch.shape[-1]:] *= 100

    coefficients = np.linalg.solve(
        matrix.T @ matrix + np.diag(penalty), matrix.T @ target
    )
    return Teacher(
        radius, conditioned, hidden, coefficients.astype(np.float32)
    )
