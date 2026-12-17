"""Rank rollout-fitted Maxwell DAGs with an adapted UBIC criterion."""

from dataclasses import dataclass

import numpy as np

from .interventions import ConditionalIntervention, sampled_rollout


@dataclass(frozen=True)
class UbicStatistics:
    """Gaussian fit, parameter count and aggregate coefficient uncertainty."""

    deviance: float
    parameters: int
    uncertainty: float


def ubic_statistics(terms, coefficients, calibration, target, scale, dt):
    """Estimate Gaussian statistics at an existing RK4 calibration fit."""
    center, jacobian = sampled_rollout(
        terms, coefficients, calibration, target.shape[1], dt
    )
    residual = (ConditionalIntervention.sample(target) - center) / scale
    count = len(coefficients)
    design = (jacobian / scale[..., None]).reshape(-1, count)
    variance = max(float(np.mean(residual ** 2)), 1e-10)
    precision = design.T @ design / variance + np.eye(count)
    posterior_std = np.sqrt(np.diag(np.linalg.inv(precision)))
    magnitude = sum(map(abs, coefficients.values()))
    uncertainty = posterior_std.sum() / max(magnitude, 1e-8)
    observations = len(calibration.initial)
    deviance = observations * np.log(2 * np.pi * variance + 1e-5)
    return UbicStatistics(float(deviance), count, float(uncertainty))


def rank_ubic(stats, validation_loss, observations):
    """Use validation to choose the uncertainty weight and UBIC winner."""
    maximum = max(item.uncertainty for item in stats.values()) or 1
    rankings = []
    for weight in (0.1, 1.0, 10.0, 100.0):
        scores = {
            terms: float(item.deviance + np.log(observations) * (
                item.parameters + weight * item.uncertainty / maximum
            ))
            for terms, item in stats.items()
        }
        winner = min(scores, key=scores.get)
        rankings.append((winner, weight, scores))

    return min(rankings, key=lambda row: (validation_loss(row[0]), row[1]))
