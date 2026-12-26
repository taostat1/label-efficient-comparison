"""Checks for the two LES procedures and the boundary between fitting and review."""

import unittest

import numpy as np

from whichlabels.les import select
from whichlabels.les.algorithm2 import affordable, levels
from whichlabels.les.simulation import synthetic


class TestLES(unittest.TestCase):
    def test_no_review_for_identical_models(self):
        for adaptive in (False, True):
            out = select(
                np.ones((3, 12)),
                self.fail,
                [0.7] * 12,
                training=4,
                g=0.005,
                adaptive=adaptive,
            )
            self.assertEqual((out.choice, out.reviews, out.total), (0, (), 4))

    def test_oracle_and_refresh(self):
        rng = np.random.default_rng(171)
        z = rng.normal(size=(4, 40))
        y = rng.integers(0, 2, 40)
        for adaptive in (False, True):
            seen = {}
            refresh = []

            def read(i):
                self.assertNotIn(i, seen)
                seen[i] = int(y[i])
                return seen[i]

            def forecast(known, remaining):
                self.assertEqual(sorted(seen), np.flatnonzero(known != -1).tolist())
                np.testing.assert_array_equal(known[list(seen)], y[list(seen)])
                np.testing.assert_array_equal(remaining, np.flatnonzero(known == -1))
                refresh.append(len(seen))
                return np.full(len(remaining), 0.5)

            out = select(
                z, read, forecast, training=10, g=0.001, adaptive=adaptive, batch=4
            )
            self.assertEqual(out.reviews, tuple(seen))
            self.assertEqual(out.total, len(seen) + 10)
            self.assertGreater(len(refresh), 1)
            self.assertEqual(refresh, list(range(0, len(refresh) * 4, 4)))
            self.assertTrue(0 <= out.choice < 4)
            self.assertGreaterEqual(out.tolerance, 0.0)

    def test_binary_and_forecast_checks(self):
        z = np.array([[-1.0, 2.0, 3.0], [1.0, -2.0, -3.0]])
        for adaptive in (False, True):
            with self.assertRaises(ValueError):
                select(
                    z, lambda i: -1, [0.5] * 3, training=1, g=0.01, adaptive=adaptive
                )
            with self.assertRaises(ValueError):
                select(z, self.fail, [1.01] * 3, training=1, g=0.01, adaptive=adaptive)

    def test_ties_and_first_crossing(self):
        # Row 0 temporarily goes negative *within* a tie. A later group
        # crosses below zero. A subsequent recovery must not reopen the prefix.
        V = np.array([[0, 0.1, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6], [0, 0, 0, 0, 0, 0, 0, 0]])
        ok = np.array([[1, 0, 1, 0, 1, 1, 1, 1], [1] * 8], dtype=bool)
        ok[1, 2] = False
        val = affordable(V, ok, ok[1], 0.95, 0.6)
        self.assertEqual(val[0], np.nextafter(0.2, -np.inf))
        self.assertEqual(val[1], 0.6)
        self.assertTrue(np.all(affordable(V, ok, np.zeros(8, bool), 0.95, 0.6) == 0.0))

    def test_first_nomination_budget(self):
        for m in (2, 3, 33, 128):
            self.assertLessEqual(np.exp(-levels(np.arange(m), m, 0.05)).sum(), 0.05)

    def test_paired_gaussian_table(self):
        c, w, m, y, n = synthetic(0)
        z = -2 * len(y) * w
        np.testing.assert_allclose(c + w @ y, np.logaddexp(0.0, -z * y).mean(axis=1))
        for adaptive in (False, True):
            ans = select(
                z,
                lambda i: int(y[i] > 0),
                0.5 * (1 + m),
                training=n,
                g=0.005,
                adaptive=adaptive,
                panel_size=np.inf,
            )
            self.assertLessEqual(ans.total, len(y) + n)
            self.assertLessEqual(
                (c + w @ y)[ans.choice] - (c + w @ y).min(), ans.tolerance
            )
            self.assertEqual(len(set(ans.reviews)), len(ans.reviews))
            if adaptive:
                self.assertTrue(any(v != 0.005 for _, _, v in ans.trace))
