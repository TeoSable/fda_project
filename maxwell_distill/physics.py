"""Periodic transverse-magnetic Maxwell processes."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


MATERIAL_DATA = Path(__file__).resolve().parents[1] / "data" / "materials"

FAMILIES = ("vacuum", "silica", "water", "layer", "conductive")


def derivative(field, axis, spacing):
    """Second-order centered difference with periodic indexing."""
    right = np.roll(field, -1, axis=axis)
    left = np.roll(field, 1, axis=axis)
    return (right - left) / (2 * spacing)


def dx(field):
    """Differentiate along the first spatial axis on the unit torus."""
    return derivative(field, -2, 1 / field.shape[-2])


def dy(field):
    """Differentiate along the second spatial axis on the unit torus."""
    return derivative(field, -1, 1 / field.shape[-1])


def rk4_step(rhs, state, dt):
    """Advance the method-of-lines system with classical RK4."""
    first = rhs(state)
    second = rhs(state + dt * first / 2)
    third = rhs(state + dt * second / 2)
    fourth = rhs(state + dt * third)
    return state + dt * (first + 2 * second + 2 * third + fourth) / 6


def integrate(rhs, initial, dt, frames, substeps=1):
    """Integrate batched fields with RK4 and save one state per interval.

    Each interval of length dt is divided into equal substeps. The saved
    array has axes (trajectory, time, component, x, y) and starts at t=dt.
    """
    state = initial
    trajectory = []

    for _ in range(frames):
        for _ in range(substeps):
            state = rk4_step(rhs, state, dt / substeps)
        trajectory.append(state)

    return np.stack(trajectory, axis=1)


def reference(initial, material, dt, frames, substeps=3):
    """Solve Maxwell with relative permittivity and Ohmic conduction."""
    inverse_epsilon, sigma = np.moveaxis(material, 1, 0)

    def rhs(state):
        """Apply the discrete Maxwell curls and Ohmic loss for this medium."""
        displacement, hx, hy = np.moveaxis(state, 1, 0)
        electric = inverse_epsilon * displacement
        return np.stack(
            (dx(hy) - dy(hx) - sigma * electric, -dy(electric), dx(electric)),
            axis=1,
        )

    return integrate(rhs, initial, dt, frames, substeps)


def material_permittivity(filename, wavelength=0.55):
    """Evaluate the two Sellmeier forms distributed with the project."""
    lines = (MATERIAL_DATA / filename).read_text(
        encoding="utf-8"
    ).splitlines()
    coefficients = next(line for line in lines if "coefficients:" in line)
    constant, *coefficients = map(float, coefficients.split(":")[1].split())
    terms = np.array(coefficients).reshape(-1, 2)
    poles = terms[:, 1] ** 2 if "Malitson" in filename else terms[:, 1]
    wavelength_squared = wavelength**2
    return 1 + constant + np.sum(
        terms[:, 0] * wavelength_squared / (wavelength_squared - poles)
    )


@dataclass(frozen=True)
class Collection:
    """Initial states, static material maps, trajectories and family labels."""

    initial: np.ndarray
    material: np.ndarray
    future: np.ndarray
    family: np.ndarray

    def subset(self, indices):
        """Select matching trajectories, material maps, and family labels."""
        return Collection(
            self.initial[indices], self.material[indices],
            self.future[indices], self.family[indices],
        )


def material_map(rng, x, y, family, contrast):
    """Place a periodic inclusion or layer and assign its material values."""
    center = rng.uniform(0, 1, size=2)
    rx = (x - center[0] + 0.5) % 1 - 0.5
    ry = (y - center[1] + 0.5) % 1 - 0.5
    radius = rng.uniform(0.19, 0.28)

    blob = np.exp(-((rx**2 + ry**2) / radius**2) ** 2)
    layer = (1 + np.cos(2 * np.pi * rx)) ** 4 / 16
    epsilon = 1 + contrast * (layer if family == "layer" else blob)
    sigma = rng.uniform(2, 5) * blob if family == "conductive" else 0 * x
    return np.stack((1 / epsilon, sigma))


def initial_fields(rng, x, y):
    """Draw band-limited displacement and divergence-free magnetic fields."""
    modes = rng.integers(-3, 4, size=(8, 2))
    phase = rng.uniform(0, 2 * np.pi, size=(2, 8, 1, 1))
    arguments = 2 * np.pi * (
        modes[:, 0, None, None] * x + modes[:, 1, None, None] * y
    )
    amplitudes = rng.normal(size=(2, 8, 1, 1))
    displacement, potential = np.sum(
        amplitudes * np.cos(arguments + phase), axis=1
    )

    magnetic = np.stack((dy(potential), -dx(potential)))
    displacement /= max(np.std(displacement), 0.01)
    magnetic /= max(np.sqrt(np.mean(magnetic**2)), 0.01)
    state = np.concatenate((displacement[None], magnetic))

    # A common scale for both magnetic components preserves div H.
    state[0] *= rng.uniform(0.55, 1.3)
    state[1:] *= rng.uniform(0.55, 1.3)
    return state


def make_collection(seed, per_family, grid, dt, frames):
    """Generate a balanced batch of independent band-limited trajectories."""
    rng = np.random.default_rng(seed)
    coordinates = np.arange(grid) / grid
    x, y = np.meshgrid(coordinates, coordinates, indexing="ij")
    silica = material_permittivity("SiO2_Malitson.yml")
    water = material_permittivity("H2O_Daimon-20.0C.yml")
    contrasts = {
        "vacuum": 0, "silica": silica - 1, "water": water - 1,
        "layer": silica - 1, "conductive": water - 1,
    }

    initial, material, labels = [], [], []
    for family in FAMILIES:
        for _ in range(per_family):
            material.append(material_map(rng, x, y, family, contrasts[family]))
            initial.append(initial_fields(rng, x, y))
            labels.append(family)

    initial = np.array(initial, dtype=np.float32)
    material = np.array(material, dtype=np.float32)
    return Collection(
        initial, material, reference(initial, material, dt, frames),
        np.array(labels),
    )
