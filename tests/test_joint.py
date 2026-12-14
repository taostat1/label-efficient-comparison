"""The fixed plan and fresh-design procedures share the same evidence update."""

import itertools
import unittest

import numpy as np

from whichlabels import (
    audit,
    audit_population,
    choose_fixed,
    population_fallback,
    probabilities,
    stakes,
)
from whichlabels.fixed_grid import fixed_rows, fit_ridge
from whichlabels.joint_demo import example


def seed():
    return np.random.default_rng(42)


class InOrder:
    """Deterministic clocks for checking the logic on a prescribed path."""

    @staticmethod
    def exponential(size):
        return np.geomspace(1.0e-60, 1.0, size)


class Grid(unittest.TestCase):
    def test_two_partitions_score_unequal_folds(self):
        from whichlabels import run_pilot
        from scipy.special import expit

        rng = seed()
        X = [rng.normal(size=(13, 2, d)) for d in (2, 3)]
        truth = rng.choice([-1, 1], size=26)
        order = rng.permutation(13)
        record = []

        def buy(i):
            record.append(i)
            return truth[i]

        levels = (0.1, 0.5)
        res = run_pilot(X, order, buy, g=1.0e-8, rng=seed(), penalties=levels)
        self.assertEqual([i for i, _ in res.stages], [10, 13])
        self.assertEqual(len(set(record)), len(record))
        self.assertEqual(len(record), 26)
        check = seed()
        for b in range(2):
            avg = np.zeros((2, 2))
            for test in np.array_split(order[check.permutation(13)], 5):
                train = np.setdiff1d(order, test)
                for j, x in enumerate(X):
                    for m, lam in enumerate(levels):
                        beta, _ = fit_ridge(
                            x[train].reshape(len(train) * 2, -1),
                            truth.reshape(-1, 2)[train].ravel(),
                            lam,
                        )
                        avg[j, m] -= (
                            np.log(expit((x[test] @ beta) * truth.reshape(-1, 2)[test])).sum() / 26
                        )
            np.testing.assert_allclose(avg, res.losses[b])
        self.assertEqual(res.recommendations, tuple(res.losses.mean(0).argmin(1)))

    def test_population_uses_the_best_encoder_then_largest_nearby_penalty(self):
        from whichlabels import propose_population

        scores = [[0.3, 0.305, 0.33], [0.28, 0.31, 0.29]]
        self.assertEqual(propose_population(scores, g=0.05, penalties=[0.001, 1.0, 0.1]), (1, 2))

    def test_repeated_validation_indices_and_complete_training_entries(self):
        obs = np.array([0, -1, 0, 1, 0])
        pieces = [
            ([1, 2, 0, 2], [[1.0, 3.0, 0.0, -2.0], [-0.2, 1.0, -0.5, 0.4]]),
            ([2, 3, 0], [[-0.3, 0.9, -0.2], [0.3, -0.7, 0.6]]),
        ]
        grid = fixed_rows(pieces, obs)
        np.testing.assert_array_equal(grid.positions, [0, 2])
        for u in itertools.product((-1, 1), repeat=2):
            truth = obs.copy()
            truth[grid.positions] = u
            exact = np.mean(
                [np.logaddexp(0.0, -np.array(z) * truth[i]).mean(1) for i, z in pieces], 0
            )
            np.testing.assert_allclose(grid.predictions(u), exact, rtol=1.0e-14)

    def test_labels_cancel_before_sampling(self):
        p = fixed_rows([([0], [[5.0], [-1.0]]), ([0], [[-5.0], [1.0]])], [0])
        out = choose_fixed(
            p.intercepts, p.coefficients, [0.3], self.fail, g=0.01, delta=0.05, rng=seed()
        )
        self.assertEqual(out.choice, 1)
        self.assertEqual(out.purchases, ())

    def test_every_label_already_known(self):
        out = choose_fixed([0.4, 0.39], [[], []], [], self.fail, g=0.01, delta=0.05, rng=seed())
        self.assertEqual((out.choice, out.completed, out.purchases), (1, False, ()))

    def test_frozen_grid_and_unequal_dimensions(self):
        for d in (1, 3, 11):
            X = seed().normal(size=(8, d))
            s = np.array([1, -1] * 4)
            beta, radius = fit_ridge(X, s, 0.05)
            grad = 0.05 * beta - X.T @ (s / (1 + np.exp(s * (X @ beta)))) / len(s)
            self.assertLess(np.linalg.norm(grad), 0.05 * 1.0e-8)
            self.assertLessEqual(radius, 1.0e-8)

    def test_replacement_keeps_the_first_answer_and_resets_evidence(self):
        calls = []

        def predict(indices, signs):
            self.assertEqual((indices, signs), ((0,), (1,)))
            calls.append("refresh")
            return np.zeros(3)

        def buy(i):
            calls.append(i)
            return 1

        out = choose_fixed(
            [0, 0],
            [[0.3, 0.1, 0.1], [0, 0, 0]],
            [-0.9, 0.1, 0.1],
            buy,
            g=0.05,
            delta=0.05,
            rng=InOrder(),
            review_at=1,
            update=predict,
        )
        self.assertEqual(out.choice, 1)
        self.assertEqual(out.nominees, (0, 1))
        self.assertEqual(calls, [0, "refresh"])
        self.assertEqual([t.status for t in out.attempts], ["review", "range"])
        self.assertEqual(out.attempts[1].closed_at, (0,))

    def test_completion_fits_the_minimum_and_never_repurchases(self):
        count = [0] * 4

        def buy(i):
            count[i] += 1
            return 1

        out = choose_fixed(
            [0, 0], [[1, 1, 1, 1], [0, 0, 0, 0]], [-0.5] * 4, buy, g=0.01, delta=0.01, rng=seed()
        )
        self.assertTrue(out.completed)
        self.assertEqual(out.choice, 1)
        self.assertEqual(count, [1] * 4)

    def test_synthetic_trace_and_replaced_choice(self):
        result = example()
        self.assertEqual(result["combinations"], 22)
        self.assertEqual(len(result["first_passes"]), 21)
        self.assertEqual(result["additional"], 22)
        self.assertEqual(result["total"], 342)
        self.assertLess(result["excess"], result["g"])
        r = example(g=0.001, k=3, reviews=True)
        self.assertGreater(len(r["nominees"]), 1)
        self.assertEqual(
            len({(x["object"], x["attribute"]) for x in r["queries"]}), r["additional"]
        )


class Evidence(unittest.TestCase):
    def test_first_factor_and_predicted_growth(self):
        c = np.array([-0.05, 0.02])
        D = np.array([[0.4, 0.35, -0.25, 0], [-0.1, 0.1, -0.2, 0.3]])
        m = np.array([-0.55, -0.3, 0.4, -0.15])
        t = 0.05
        q = probabilities(c, D, m, t)
        eta = stakes(c, D, m, t, q)
        # Reconstruct the two numerator values by solving the scalar quadratic.
        v = eta[:, None] * D
        beta = (q + np.sqrt(q * q + 4 * q * v * m + 4 * v * v)) / 2
        norm = beta.sum(1) + eta * (c - t)
        for s in itertools.product((-1, 1), repeat=4):
            factors = (beta - v * s) / (q * norm[:, None])
            self.assertTrue(np.all(factors >= 0))
            bad = c + D @ s >= t
            self.assertTrue(np.all((factors @ q)[bad] <= 1.0 + 1.0e-13))
        h = t - c - D @ m
        sd = np.sqrt(1 - m * m)
        hbar = np.maximum(h, (abs(D) * sd).max(1))
        z = (abs(D) / hbar[:, None]) * (1 + np.outer((abs(D) @ sd) / hbar, sd))
        Z = (np.linalg.norm(z, axis=0) / q).max()
        gain = sum(
            (np.log((beta - sign * v) / (q * norm[:, None])) @ (q * (1 + sign * m) / 2))
            for sign in (-1, 1)
        )
        self.assertTrue(np.all(gain >= 3 * (h / hbar) ** 2 / (16 * Z) - 1.0e-12))

    def test_limits_and_allocation(self):
        r = audit([0], [[1, 0]], [0, 0], self.fail, threshold=0.1, level=0.1, rng=seed(), limit=0)
        self.assertFalse(r.passed)
        self.assertEqual(r.positions, ())
        with self.assertRaises(ValueError):
            audit(
                [0],
                [[1, 0]],
                [0, 0],
                self.fail,
                threshold=0.1,
                level=0.1,
                rng=seed(),
                sampling=[1, 0],
            )
        with self.assertRaises(ValueError):
            audit([0], [[1]], [0], lambda _: 0, threshold=0.1, level=0.1, rng=seed())

    def test_strict_integer_error_count(self):
        # Two mistakes violate "at most one", including the equality boundary.
        out = audit_population(
            [1, 1],
            [0.03, 0.1],
            [0],
            [[0.01, 0.01]],
            1,
            lambda _: -1,
            g=0.05,
            delta=0.05,
            design_levels=(0.006, 0.006),
            fallback_level=0.001,
            rng=seed(),
        )
        self.assertFalse(out.passed)
        self.assertEqual(len(out.positions), 2)

    def test_fallback_is_separate(self):
        out = audit_population(
            [1],
            [0.01],
            [0.08],
            [[0.1]],
            1,
            self.fail,
            g=0.05,
            delta=0.05,
            design_levels=[0.006, 0.006],
            fallback_level=0.001,
            rng=seed(),
        )
        self.assertFalse(out.passed)
        self.assertEqual(out.status, "nonpositive margin")
        self.assertIsNone(population_fallback([[0.01, 0.02]] * 4, 1.0, g=0.05, level=0.001))
        self.assertEqual(population_fallback([[0.8, 0.2, 0.65]] * 40, 1.0, g=0.05, level=0.001), 1)
        with self.assertRaises(ValueError):
            population_fallback([[1, 0]], 1.0, g=0.05, level=0.001)
        with self.assertRaises(ValueError):
            audit_population(
                [1],
                [0.1],
                [0],
                [[0.1]],
                1,
                self.fail,
                g=0.05,
                delta=0.05,
                design_levels=[0.025, 0.025],
                fallback_level=0.001,
                rng=seed(),
            )


if __name__ == "__main__":
    unittest.main()
