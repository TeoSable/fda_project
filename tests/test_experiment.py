"""Regression checks for the numerical, structural, and data interfaces."""

import unittest

import numpy as np

from maxwell_distill.grammar_views import (
    component_groups, grammar_catalog, largest_graph,
)
from maxwell_distill.graph import CORE, OPTIONAL, PHYSICAL, forecast, make_dag
from maxwell_distill.interventions import (
    LEVELS, ConditionalIntervention, conditional_noise, marginal_w1,
)
from maxwell_distill.physics import dx, dy, make_collection
from maxwell_distill.rewrites import (
    EXPRESSION_GRAPHS, graph_neighbors, parameter_names,
)
from maxwell_distill.selection import (
    Candidate, anneal, distillation_loss, fit_rollout,
)
from maxwell_distill.sensor import echo_time, load_trace
from maxwell_distill.teacher import train_teacher


class ExperimentTests(unittest.TestCase):
    """Check the solver, graph search, measurement inputs and viewers."""

    @classmethod
    def setUpClass(cls):
        """Generate a small collection covering every material family."""
        cls.dt = 0.014
        cls.frames = 4
        cls.data = make_collection(31, 2, 12, cls.dt, cls.frames)

    def test_graphs_are_topological_and_have_three_equations(self):
        """Require three residuals and backward references in every graph."""
        for terms in EXPRESSION_GRAPHS:
            nodes = make_dag(terms)["nodes"]
            seen = set()
            for node in nodes:
                self.assertTrue(set(node["args"]) <= seen)
                self.assertNotIn(node["id"], seen)
                seen.add(node["id"])
            self.assertEqual(sum(node["op"] == "=0" for node in nodes), 3)

    def test_physical_graph_reproduces_reference(self):
        """Check the physical rollout and discrete magnetic divergence."""
        coefficients = dict.fromkeys(CORE + PHYSICAL, 1)
        prediction = forecast(
            PHYSICAL, coefficients, self.data, self.dt, self.frames
        )
        np.testing.assert_allclose(prediction, self.data.future, atol=1e-4)
        np.testing.assert_allclose(
            dx(prediction[:, :, 1]) + dy(prediction[:, :, 2]), 0, atol=1e-5
        )

    def test_conditional_noise_uses_the_given_scale(self):
        """Verify conditional noise, its zero-dose case and W1 distance."""
        response, scale = np.array([1., 2.]), np.array([0.1, 0.4])
        z = np.array([1., -1.])
        np.testing.assert_array_equal(conditional_noise(response, scale, 0, z),
                                      response)
        np.testing.assert_allclose(conditional_noise(response, scale, 2, z),
                                   [1.2, 1.2])
        np.testing.assert_allclose(marginal_w1([[0], [2]], [[4], [2]]), [2])

    def test_conditional_bootstrap_refits_have_valid_marginals(self):
        """Check stratified resampling and nonzero coefficient sensitivity."""
        target = self.data.future
        probe = ConditionalIntervention.prepare(
            target, np.zeros_like(target), self.data.family, 0.02, 0.5, 4,
            replicates=20, repeats=2,
        )
        np.testing.assert_array_equal(self.data.family[probe.bootstrap],
                                      np.tile(self.data.family, (20, 1)))
        coefficients = dict.fromkeys(CORE + PHYSICAL, 1)
        stats = probe.assess(
            PHYSICAL, coefficients, self.data, target, self.dt
        )
        expected_shape = (len(LEVELS), len(coefficients))
        self.assertEqual(np.shape(stats["w1"]), expected_shape)
        self.assertEqual(stats["w1"][0], [0, 0, 0, 0])
        self.assertGreater(stats["penalty"], 0)

    def test_fit_recovers_reference_couplings(self):
        """Recover unit coefficients from the simulated Maxwell solution."""
        fit = fit_rollout(PHYSICAL, self.data, self.data.future, 0.5, self.dt)
        np.testing.assert_allclose(list(fit.values()), 1, atol=0.003)

    def test_gaussian_distillation_matches_weighted_pseudotarget(self):
        """Check that the regression objectives differ by a fixed constant."""
        labels = np.arange(10)
        teacher, prediction = labels + 2, labels - 1
        trust = 0.25
        target = (1 - trust) * labels + trust * teacher
        constant = trust * (1 - trust) * np.mean((teacher - labels) ** 2)
        self.assertAlmostEqual(
            distillation_loss(prediction, labels, teacher, trust),
            np.mean((prediction - target) ** 2) + constant,
        )

    def test_training_and_recursive_forecast_are_deterministic(self):
        """Recover identical weights and valid forecasts at a fixed seed."""
        first = train_teacher(self.data, 1, 4, 123, samples=2000)
        second = train_teacher(self.data, 1, 4, 123, samples=2000)
        np.testing.assert_array_equal(first.coefficients, second.coefficients)
        prediction = first.predict(
            self.data.initial, self.data.material, self.frames
        )
        self.assertEqual(prediction.shape, self.data.future.shape)
        self.assertTrue(np.isfinite(prediction).all())

    def test_annealing_tracks_single_branch_edits(self):
        """Check the winner and each proposal against the rewrite grammar."""
        def score(terms):
            """Penalize differences from the physical branches."""
            missing = len(set(PHYSICAL) ^ set(terms))
            return Candidate(
                {}, 0.01 * missing, {"penalty": 0}, {}, len(terms)
            )

        best, history, cache = anneal(score, (), 31, 0.02, steps=40)
        self.assertEqual(best, PHYSICAL)
        self.assertIn(best, cache)
        state = ()
        for move in history:
            proposed = tuple(move["proposal"])
            neighbors = {item[0] for item in graph_neighbors(state)}
            self.assertIn(proposed, neighbors)
            state = move["state"]

    def test_expression_grammar_is_connected_and_reversible(self):
        """Reach every variant and verify the reverse edge of each edit."""
        states = set(EXPRESSION_GRAPHS)
        self.assertEqual(len(states), 1344)
        pending = [()]
        visited = {()}
        while pending:
            state = pending.pop()
            moves = graph_neighbors(state)
            for neighbor, branch, edit in moves:
                reverse = {
                    (moved, name): kind
                    for moved, name, kind in graph_neighbors(neighbor)
                }
                self.assertIn((state, branch), reverse)
                if edit == "rewrite":
                    self.assertEqual(
                        parameter_names(state), parameter_names(neighbor)
                    )
                    self.assertEqual(reverse[state, branch], "rewrite")
                if neighbor not in visited:
                    visited.add(neighbor)
                    pending.append(neighbor)
        self.assertEqual(visited, states)

    def test_all_expression_variants_compile(self):
        """Compile each variant with exactly its expected parameters."""
        for terms in EXPRESSION_GRAPHS:
            dag = make_dag(terms)
            self.assertEqual(
                set(parameter_names(terms)), set(dag["parameters"])
            )

    def test_largest_graph_colors_each_optional_branch_as_a_unit(self):
        """Check group colors on the largest graph and its coupled terms."""
        dag = make_dag(largest_graph())
        self.assertEqual(
            len(dag["nodes"]),
            max(len(make_dag(terms)["nodes"]) for terms in EXPRESSION_GRAPHS),
        )
        groups = component_groups(dag)
        self.assertEqual(set(groups.values()), set(OPTIONAL))
        self.assertNotIn("inverse_epsilon", groups)
        for name in ("dielectric", "diffusion_h"):
            roots = [
                node for node in dag["nodes"]
                if node["op"] == "mul" and node["args"][0] == name
            ]
            self.assertEqual(len(roots), 2)
            self.assertTrue(all(groups[node["id"]] == name for node in roots))

    def test_explorer_catalog_matches_every_compiled_dag(self):
        """Match serialized viewer nodes and edges against the compiler."""
        catalog = grammar_catalog()
        variants = catalog["variants"]
        expressions = catalog["expressions"]
        self.assertEqual(len(variants), len(EXPRESSION_GRAPHS))
        self.assertEqual(len({tuple(choice) for choice, _ in variants}), 1344)
        self.assertEqual(
            EXPRESSION_GRAPHS[catalog["largest"]], largest_graph()
        )
        for terms, (_, refs) in zip(EXPRESSION_GRAPHS, variants):
            nodes = make_dag(terms)["nodes"]
            self.assertEqual(len(refs), len(nodes))
            keys = {node["id"]: key for node, (key, _) in zip(nodes, refs)}
            for node, (key, _) in zip(nodes, refs):
                expected = [keys[parent] for parent in node["args"]]
                self.assertEqual(expressions[key][1], expected)

    def test_moving_the_weight_changes_the_discrete_equation(self):
        """Distinguish material rewrites and recover their vacuum limit."""
        variants = ("dielectric", "dielectric:outside", "dielectric:split")
        coefficients = dict.fromkeys(CORE + ("dielectric",), 1)
        inside, outside, split = [
            forecast((term,), coefficients, self.data, self.dt, self.frames)
            for term in variants
        ]
        self.assertGreater(np.max(np.abs(inside - outside)), 0.01)
        self.assertGreater(np.max(np.abs(inside - split)), 0.001)
        vacuum = self.data.subset(self.data.family == "vacuum")
        common = forecast(
            (), dict.fromkeys(CORE, 1), vacuum, self.dt, self.frames
        )
        for term in ("ampere:inside", "ampere:outside"):
            moved = forecast(
                (term,), dict.fromkeys(CORE, 1), vacuum, self.dt, self.frames
            )
            np.testing.assert_array_equal(common, moved)

    def test_sensor_units_and_echo_detection(self):
        """Check the picked echo times in microseconds against the CSVs."""
        times = [echo_time(load_trace(length)) for length in (5, 10, 20)]
        np.testing.assert_allclose(times, (0.181, 0.446, 0.890), atol=0.001)


if __name__ == "__main__":
    unittest.main()
