"""Check the search-budget and candidate-pool contracts of the baselines."""

import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from maxwell_distill.compare import (
    ANNEALING_CONTROL, STARTS, prepare_comparison, record_annealing_control,
    refit_models, uniform_search,
)
from maxwell_distill.discover import GrammarPolicy, discover
from maxwell_distill.ensemble_sindy import (
    bootstrap_counts, consensus, fit_bootstrap_supports,
)
from maxwell_distill.experiment import Config, make_splits
from maxwell_distill.graph import compile_rhs
from maxwell_distill.physics import make_collection
from maxwell_distill.regression import (
    regression_library, sparsity_path, spatial_average, temporal_windows,
)
from maxwell_distill.rewrites import EXPRESSION_GRAPHS, OPTIONAL
from maxwell_distill.selection import Candidate, fit_rollout
from maxwell_distill.sensor import comparison_echo_errors
from maxwell_distill.ubic import UbicStatistics, rank_ubic


class ComparisonTests(unittest.TestCase):
    """Verify the recurrent grammar policy and the fixed-pool criterion."""

    def test_annealing_control_reuses_seed_and_scores_without_penalty(self):
        """Record the zero-weight objective on the existing paired run."""
        config = Config(grid=8, frames=3)
        data = make_collection(53, 1, config.grid, config.dt, config.frames)
        terms = ("dielectric", "ohmic")
        coefficients = dict.fromkeys(("ampere", "faraday", *terms), 1.0)
        candidate = Candidate(coefficients, 0.1, {"penalty": 5}, {}, 42)

        def evaluate(_):
            """Return a candidate with a nonzero sensitivity penalty."""
            return candidate

        run = {
            "seed": 71,
            "models": {"annealing": {"test": {"per_trajectory": [0.0] * 5}}},
            "difference_to_annealing_ci": {},
        }
        search = {
            "terms": terms, "visited": 2, "proposals": 72,
            "candidates": [{"terms": terms, "score": candidate.score(0)}],
        }
        with patch("maxwell_distill.compare.search_graphs",
                   return_value=search) as paired_search:
            record_annealing_control(run, evaluate, data, data.future, config)
        paired_search.assert_called_once_with(evaluate, 71, 0.5, weight=0)
        model = run["models"][ANNEALING_CONTROL]
        self.assertEqual(model["validation_objective"], candidate.score(0))
        self.assertEqual(run["annealing_no_penalty_proposals"], 72)
        self.assertEqual(run["annealing_no_penalty_budget"], 2)
        self.assertIn(ANNEALING_CONTROL, run["difference_to_annealing_ci"])

    def test_validation_noise_keeps_calibration_teacher_and_test_paired(self):
        """Changing validation noise perturbs only its future field frames."""
        config = Config(grid=8, frames=3, train=1, calibration=1,
                        validation=1, test=1, calibration_noise=0.12)
        clean = make_splits(config)

        class Persistence:
            """Predict using only the initial frame."""

            def predict(self, initial, material, frames):
                """Repeat the initial state at each forecast time."""
                return np.repeat(initial[:, None], frames, axis=1)

        teacher = Persistence()
        baseline = prepare_comparison(config, teacher)
        noisy = prepare_comparison(replace(config, validation_noise=0.12),
                                   teacher)

        np.testing.assert_array_equal(baseline[0].future, noisy[0].future)
        np.testing.assert_array_equal(noisy[1].initial,
                                      clean["validation"].initial)
        np.testing.assert_array_equal(noisy[1].material,
                                      clean["validation"].material)
        self.assertFalse(np.array_equal(baseline[1].future, noisy[1].future))
        np.testing.assert_array_equal(noisy[2].future, clean["test"].future)
        for original, updated in zip(baseline[3:], noisy[3:]):
            np.testing.assert_array_equal(original, updated)

    def test_sensor_comparison_aggregates_absolute_errors(self):
        """Use native graph coefficients and the median over repeats."""
        sensor = {
            "observed_echo_us": {"20": 0.9},
            "calibration_offset_us": 0.0,
            "calibration_scale_us_per_m": 0.05,
        }
        fixed = {"coefficients": {"ampere": 1.0, "faraday": 1.0}}
        fast = {"coefficients": {"ampere": 1.25, "faraday": 1.25}}
        result = {
            "runs": [{"models": {"search": model}} for model in (fixed, fast)],
            "regression_baselines": {"regression": fast},
        }
        errors = comparison_echo_errors(sensor, result)
        self.assertAlmostEqual(errors["search"], 100.0)
        self.assertAlmostEqual(errors["regression"], 100.0)

    def test_common_refit_preserves_selections_and_original_metrics(self):
        """Different methods with the same graph receive the same RK4 fit."""
        config = Config(grid=8, frames=3)
        data = make_collection(53, 1, config.grid, config.dt, config.frames)
        terms = ("dielectric", "ohmic")
        originals = [
            {"terms": list(terms), "coefficients": {"ampere": value},
             "test": {"to_data": value}}
            for value in (0.2, 0.3)
        ]
        with patch("maxwell_distill.compare.fit_rollout",
                   wraps=fit_rollout) as fit:
            count = refit_models(
                originals, data, data, data.future, data.future, config
            )
        self.assertEqual(count, 1)
        fit.assert_called_once_with(terms, data, data.future, 0.5, config.dt)
        self.assertEqual(
            [model["terms"] for model in originals], [list(terms)] * 2
        )
        self.assertEqual([model["test"]["to_data"] for model in originals],
                         [0.2, 0.3])
        self.assertEqual(originals[0]["rollout_refit"],
                         originals[1]["rollout_refit"])

    def test_discover_counts_each_fit_once(self):
        """Request exactly the given number of valid DAGs, including starts."""
        calls = []

        def evaluate(terms):
            """Favor the physical pair with or without optional rewrites."""
            calls.append(terms)
            loss = len(set(terms) ^ {"dielectric", "ohmic"})
            return Candidate({}, loss, {"penalty": 0}, {}, len(terms))

        budget = 19
        winner, visited, trace = discover(evaluate, (OPTIONAL, ()), 9, 0.02,
                                          budget)
        self.assertEqual(calls[:2], [OPTIONAL, ()])
        self.assertEqual(len(set(calls)), budget)
        self.assertEqual(len(calls), budget)
        self.assertEqual(len(trace), budget - 2)
        self.assertEqual(set(calls), set(visited))
        self.assertTrue(set(calls) <= set(EXPRESSION_GRAPHS))
        self.assertEqual(visited[winner], min(visited.values()))

    def test_policy_update_favors_rewarded_path(self):
        """Raise the selected probability with a centered positive gradient."""
        policy = GrammarPolicy(np.random.default_rng(11))
        previous, tape = policy.forward()
        weights = -np.exp(previous)
        weights[123] += 1
        policy.update(tape, weights)
        updated, _ = policy.forward()
        self.assertAlmostEqual(float(np.exp(updated).sum()), 1)
        self.assertGreater(updated[123], previous[123])

    def test_ubic_ranks_only_supplied_candidates(self):
        """Choose the validation winner from the permitted UBIC weights."""
        simple = ("dielectric",)
        uncertain = ("dielectric", "ohmic")
        stats = {
            simple: UbicStatistics(0, 3, 0.1),
            uncertain: UbicStatistics(-10, 4, 0.9),
        }
        losses = {simple: 0, uncertain: 1}
        winner, weight, scores = rank_ubic(stats, losses.__getitem__, 15)
        self.assertEqual(winner, simple)
        self.assertEqual(weight, 10)
        self.assertEqual(set(scores), set(stats))
        self.assertLess(scores[simple], scores[uncertain])

    def test_uniform_uses_the_common_budget(self):
        """Verify unique visits and deterministic draws at a fixed seed."""
        calls = []

        def evaluate(terms):
            """Record visits and assign a cost proportional to graph size."""
            calls.append(terms)
            return Candidate({}, 0.0, {"penalty": 0.0}, {}, len(terms))

        winner, scores = uniform_search(evaluate, 37, 23)
        self.assertEqual(calls[:2], list(STARTS))
        self.assertEqual(len(calls), 23)
        self.assertEqual(len(set(calls)), 23)
        self.assertEqual(scores[winner], min(scores.values()))
        calls.clear()
        self.assertEqual(uniform_search(evaluate, 37, 23), (winner, scores))

    def test_weak_projection_preserves_material_operator_order(self):
        """Match the adjoint regression with direct weighting of stencils."""
        dt, frames, span = 0.015, 5, 4
        collection = make_collection(12, 1, 8, dt, frames)
        target = collection.future
        matrix, response, indices = regression_library(
            collection, target, dt, span
        )
        history = np.concatenate((collection.initial[:, None], target), axis=1)
        windows = temporal_windows(frames, span)
        slopes = np.diff(history, axis=1) / dt
        weak_slopes = spatial_average(
            np.einsum("qt,bt...->bq...", windows, slopes)
        )
        np.testing.assert_allclose(response, weak_slopes.ravel(), atol=1e-6)

        terms = ("ampere:inside", "dielectric:outside", "ohmic")
        weights = {
            "ampere": 0.8, "faraday": 0.5, "dielectric": 0.6, "ohmic": 0.4,
        }
        rhs = compile_rhs(terms)
        direct = np.stack([
            rhs((left + right) / 2, collection.material, weights)
            for left, right in zip(history.swapaxes(0, 1),
                                   target.swapaxes(0, 1))
        ], axis=1)
        weak_rhs = spatial_average(
            np.einsum("qt,bt...->bq...", windows, direct)
        )
        keys = (terms[0], "faraday", *terms[1:])
        np.testing.assert_allclose(
            matrix[:, [indices[key] for key in keys]] @ list(weights.values()),
            weak_rhs.ravel(), atol=1e-6,
        )

    def test_bagged_supports_match_the_single_regression(self):
        """Recover the same sparse path when every trajectory is used once."""
        dt, frames = 0.015, 4
        data = make_collection(19, 1, 8, dt, frames)
        matrix, response, indices = regression_library(data, data.future, dt)
        gram = matrix.T @ matrix / len(response)
        cross = matrix.T @ response / len(response)
        fits = fit_bootstrap_supports(gram[None], cross[None], indices)
        for _, terms, coefficients in sparsity_path(matrix, response, indices):
            draws = fits[len(coefficients)]
            actual, values, _ = consensus(draws, indices, 0.5)
            self.assertTrue(set(actual) <= set(terms))
            np.testing.assert_allclose(
                list(values.values()), [coefficients[key] for key in values],
                atol=1e-7,
            )

    def test_bootstrap_preserves_families_and_exclusive_forms(self):
        """Check stratification and coefficient averaging over absent forms."""
        families = np.array(["a", "a", "a", "b", "b"])
        counts = bootstrap_counts(families, np.random.default_rng(7), 20)
        np.testing.assert_array_equal(counts[:, :3].sum(axis=1), 3)
        np.testing.assert_array_equal(counts[:, 3:].sum(axis=1), 2)
        data = make_collection(8, 1, 8, 0.015, 3)
        _, _, indices = regression_library(data, data.future, 0.015)
        draws = np.zeros((10, len(indices)))
        draws[:, [indices[None], indices["faraday"]]] = 1
        draws[:6, indices["ohmic"]] = 0.5
        draws[6:, indices["ohmic:square"]] = 1
        terms, coefficients, probabilities = consensus(draws, indices, 0.4)
        self.assertEqual(terms, ("ohmic",))
        self.assertAlmostEqual(coefficients["ohmic"], 0.3)
        self.assertEqual(probabilities["ohmic:square"], 0.4)
