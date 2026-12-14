"""Independent checks for outward rounding. Install the intervals extra."""

from importlib.util import find_spec
from itertools import product
import unittest

import numpy as np
from whichlabels import audit, probabilities, stakes
from whichlabels.fixed_grid import fit_ridge


@unittest.skipUnless(find_spec("flint"), "python-flint is optional")
class Intervals(unittest.TestCase):
    def test_check_every_completion_including_a_repeat(self):
        from whichlabels.interval_certificate import check

        X = np.array([[1.0, -0.1], [0.25, 0.5], [1.0, -0.1], [0.25, 0.7]])
        W = np.array([[1.0, 0.3], [-0.3, 0.25], [-0.5, 0.2]])
        b = np.array([1, -1, 1, -1])
        y = np.array([1, 0, 0])
        for lam, sign in product((0.1, 0.5), (-1, 1)):
            row = check(X, b, W, y, lam, sign, mask=[True, True, True, False])
            self.assertTrue(row.local)
            self.assertTrue(np.all(row.weights >= 0))
            self.assertEqual(row.weights[-1], 0)
            for a, u in product((0, 1), repeat=2):
                miss = np.array([a, u, a, 0])
                theta, err = fit_ridge(X, b * (1 - 2 * miss), lam, accuracy=1.0e-10)
                loss = np.logaddexp(0.0, (1 - 2 * y) * (W @ theta)).mean()
                self.assertLessEqual(sign * loss, row.upper(miss) + 2 * err + 1.0e-14)

    def test_multi_block_test_panel(self):
        from whichlabels.interval_certificate import check

        X = np.array([[0.8], [0.9], [-0.5], [0.1]])
        b = np.array([1, -1, -1, 1])
        W = np.linspace(-1.0, 1.0, 269)[:, None]
        y = (np.arange(len(W)) % 5 == 1).astype(int)
        for sign in (-1, 1):
            row = check(X, b, W, y, 0.15, sign)
            self.assertTrue(row.local)
            for case in product((0, 1), repeat=len(b)):
                theta, err = fit_ridge(X, b * (1 - 2 * np.array(case)), 0.15, accuracy=1.0e-9)
                true = np.logaddexp(0.0, (1 - 2 * y) * (W @ theta)).mean()
                self.assertLessEqual(sign * true, row.upper(case) + err)

    def test_bad_solver_iterate_uses_global_cap(self):
        from whichlabels.interval_certificate import check

        for sign in (1, -1):
            loss = check([[2]], [1], [[1]], [0], 0.1, sign, base=[float("nan")])
            self.assertFalse(loss.local)
            self.assertTrue(loss.intercept > 0 if sign > 0 else loss.intercept == 0)

    def test_chord_bound_for_every_table(self):
        from whichlabels.interval_certificate import Price
        from whichlabels.population import mean_prices, pair_rows

        proposals = [
            Price(-0.1, np.array([0.08, 0.1, 0.0]), True, 0.0, 0.0, "local"),
            Price(-0.4, np.array([0.04, 0.07, 0.1]), True, 0.0, 0.0, "local"),
        ]
        ids = [np.array([0, 0, -1]), np.array([1, 1, 0])]
        a, w = mean_prices(proposals, ids, 2, 0.0, 0.02)
        for i, j in product((0, 1), repeat=2):
            losses = np.minimum(0.0, [-0.1 + 0.18 * i, -0.4 + 0.11 * j + 0.1 * i])
            exact = 0.25 - np.exp((np.log(0.02) + np.log(0.25 - losses).sum()) / 2)
            self.assertLessEqual(exact, a + w @ [i, j] + 1.0e-14)
        c, W = pair_rows((a, w), [(a, w), (0.0, np.zeros(2))])
        self.assertEqual(c.shape, (2,))
        self.assertTrue(np.all(W[0] >= 2 * w))

    def test_invalid_indices_are_rejected(self):
        from whichlabels.population import signed_design_bound

        with self.assertRaises(ValueError):
            signed_design_bound(
                [[[1]], [[1]]],
                [[1], [1]],
                [[0], [0]],
                [[1]],
                [0],
                0.3,
                1,
                n=1,
                draws=1,
                gamma=0.01,
                rng=np.random.default_rng(1),
            )

    def test_early_crossing_and_rejected_prefix(self):
        from whichlabels.check_audit import AffineReplay

        c, D, m = [0.0], np.ones((1, 150)) / 150, [-0.6] * 150
        q = probabilities(c, D, m, 0.1)
        eta = stakes(c, D, m, 0.1, q)
        result = audit(
            c, D, m, lambda _: -1, threshold=0.1, level=0.05, rng=np.random.default_rng(8)
        )
        self.assertTrue(result.passed)
        check = AffineReplay(c, D, m, q, eta, [0.1])
        why = check.check(result.positions, result.signs, result.closed_at, [0.05])
        self.assertEqual(why, ["evidence"])
        with self.assertRaises(ArithmeticError):
            check.check(result.positions, result.signs, [1], [0.05])
        with self.assertRaises(ValueError):
            check.check([0, 0], [-1, -1], [2], [0.05])

    def test_population_example(self):
        from whichlabels.joint_demo import population_example

        result = population_example()
        self.assertEqual(result["decision"], result["proposed"])
        self.assertEqual(result["total"], 31)


if __name__ == "__main__":
    unittest.main()
