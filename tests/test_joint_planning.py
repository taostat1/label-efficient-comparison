import unittest
import numpy as np
from whichlabels.planning import (
    audit_cost,
    count_cost,
    nominal_cost,
    order_cost,
    fixed_budget,
    path_budget,
)
from whichlabels.limits import grid_fallback, grid_limit, path_fallback, path_limit, limited_choice


class TestPlanning(unittest.TestCase):
    def test_count(self):
        for n, b, k in ((7066, 34, 599), (9421, 63, 439), (1, 1, 1)):
            p = count_cost(n, b, 0.049)
            self.assertEqual(p.fixed_size, k)
            self.assertEqual(p.mean, k - 1 + p.probability_of_fixed_size)
            self.assertTrue(k - 1 < p.mean <= k)
        self.assertEqual(count_cost(8, 1, 0.25).mean, 6)
        self.assertAlmostEqual(float(count_cost(8, 8, 0.05).mean), 0.95)
        with self.assertRaises(ValueError):
            count_cost(8, 0, 0.05)

    def test_exact_cost(self):
        # The decision is determined by bit zero. Randomizing the two
        # no-query choices costs .1 in error on each of the two tables.
        a = np.array([[True, False], [False, True]] * 2)
        val, policy = nominal_cost(a, delta=0.1)
        self.assertAlmostEqual(val, 0.8)
        self.assertAlmostEqual(policy.sum(), 1.0)
        self.assertAlmostEqual(nominal_cost(a, delta=0.1, final_mask=1)[0], 1.0)
        self.assertAlmostEqual(nominal_cost(a, delta=0.1, final_mask=2)[0], 1.8)
        common = np.array([[True, True], [True, False]])
        self.assertAlmostEqual(nominal_cost(common, delta=0.1)[0], 0)

    def test_margin_and_tail(self):
        D = np.array([[-0.12, -0.04, 0.01], [-0.11, 0.02, -0.12]])
        for mode in (False, True):
            z = audit_cost(
                [0.0, 0.0],
                D,
                [0.6, 0.5, 0.4],
                threshold=0.15,
                level=0.05,
                errors=1,
                calibrated=mode,
            )
            np.testing.assert_allclose(z.margins, [0.06, 0.12])
            self.assertTrue(np.all(np.diff(z.tail) <= 0))
            self.assertEqual(z.fallback, 0.0)
            self.assertTrue(1 <= z.expected <= 3)
        z = audit_cost([0.0, 0.0], D, [0.6, 0.5, 0.4], threshold=0.15, level=0.05, errors=2)
        self.assertEqual(z.expected, 3)
        self.assertEqual(z.fallback, 1)
        self.assertLess(z.margins.min(), 0)

    def test_closed_and_strict(self):
        kwargs = dict(threshold=1.0, level=0.05, errors=0)
        self.assertEqual(audit_cost([0.0], [[1.0]], [-0.5], **kwargs).expected, 0.0)
        self.assertEqual(audit_cost([0.0], [[1.0]], [-0.5], strict=True, **kwargs).expected, 1.0)
        z = audit_cost([0.0], [[]], [], **kwargs)
        self.assertEqual((z.expected, z.fallback), (0.0, 0.0))

    def test_evidence(self):
        n = 1000
        z = audit_cost(
            [0.0],
            -np.ones((1, n)) / n,
            np.ones(n) * 0.5,
            threshold=0.8,
            errors=10,
            level=0.05,
            calibrated=True,
        )
        self.assertLess(z.expected, n / 3)
        self.assertEqual(z.fallback, 0)

    def test_retained_order(self):
        from itertools import combinations
        from whichlabels.joint import audit

        n = 16
        seed = 19
        q = np.arange(1, n + 1, dtype=float)
        q /= q.sum()
        order = np.argsort(np.random.default_rng(seed).exponential(size=n) / q, kind="stable")
        D = -np.vstack([q, q[::-1]]) * 0.6
        m = np.full(n, 0.75)
        c = [0.02, -0.1]
        kwargs = dict(threshold=0.25, level=0.15, sampling=q, guard=1.0e-9)
        last = 0
        for b in range(3):
            plan = order_cost(c, D, m, errors=b, order=order, **kwargs)
            self.assertTrue(plan.resolved)
            self.assertGreaterEqual(plan.queries, last)
            last = plan.queries
            for flips in combinations(range(n), b):
                signs = np.ones(n, dtype=int)
                signs[list(flips)] = -1
                result = audit(
                    c, D, m, signs.__getitem__, rng=np.random.default_rng(seed), **kwargs
                )
                self.assertLessEqual(len(result.positions), plan.queries)
                if b == 0:
                    self.assertEqual(result.closed_at, plan.closed_by)
        with self.assertRaises(ValueError):
            order_cost(c, D, m, errors=1, order=[0] * n, **kwargs)

    def test_limit_and_tail(self):
        z = order_cost([0.0], [[0.5]], [-0.4], threshold=0.1, level=0.05, errors=1, order=[0])
        self.assertFalse(z.resolved)
        self.assertEqual(z.queries, 1)
        z = order_cost([0.0], [[]], [], threshold=0.1, level=0.05, errors=0, order=[])
        self.assertEqual(z.closed_by, (0,))

    def test_weight_prefix_and_uniform_draws(self):
        D = np.array([[0.0, 0.3, 0.1], [0.0, 0.01, 0.11]])
        plan = fixed_budget(D, g=0.1, delta=0.05)
        self.assertEqual(plan.first, (1,))
        self.assertEqual(plan.expected_upper, 1)
        n = 10000
        uniform = np.vstack([np.zeros(n), np.full(n, 2 / n)])
        z = fixed_budget(uniform, g=1.0, delta=0.05)
        self.assertLess(z.expected_upper, n)
        self.assertGreater(z.proposal_draws, 0)
        self.assertGreater(z.first_audit_limit, 0)
        backup = grid_limit(uniform, g=1.0, level=0.025)
        self.assertEqual(backup.draws, 30)
        self.assertEqual(backup.cap, 30)
        rng = np.random.default_rng(4)
        self.assertEqual(
            grid_fallback([0.0, 0.0], uniform, lambda i: 1, g=1.0, level=0.025, rng=rng), 0
        )
        self.assertEqual(grid_limit(D, g=1.0, level=0.05).cap, 0)
        self.assertEqual(grid_limit(D, g=0.1, level=0.05, fit_error=0.099).cap, 2)

    def test_paths(self):
        self.assertEqual(path_budget(2048, 8, 3, [1.0e-5, 0.01, 1.0], g=0.05, delta=0.025), 16384)
        first = path_limit(100000, 2, 3, [0.5, 1.0], n=64, g=0.8, level=0.025)
        self.assertEqual(first.size, 64)
        self.assertLessEqual(first.size * first.replicates * 2, first.cap)
        other = path_limit(100000, 2, 3, [0.5, 1.0], n=first.cap + 1, g=0.8, level=0.025)
        self.assertEqual(other.replicates, 1)
        self.assertEqual(other.size * 4, first.cap)
        rng = np.random.default_rng(57)
        hits = []

        def loss(size, read, gen):
            hits.append(size)
            return [2.0, 1.0]

        self.assertEqual(path_fallback(first, loss, None, rng=rng), 1)
        self.assertEqual(hits, [64] * first.replicates)

    def test_capped_trial(self):
        calls = []

        def buy(i):
            calls.append(i)
            return 1

        rng = np.random.default_rng(42)

        def trial(read, level, gen):
            self.assertEqual(level, 0.025)
            for k in [0, 0, 1, 2, 3]:
                read(k)
            self.fail("audit exceeded its cap")

        def backup(read, level, gen):
            self.assertEqual(level, 0.025)
            read(1)
            read(2)
            return 0

        result = limited_choice(4, buy, trial, backup, cap=2, delta=0.05, rng=rng)
        self.assertTrue(result.used_fallback)
        self.assertEqual(result.choice, 0)
        self.assertEqual(result.early_count, 2)
        self.assertEqual(calls, [0, 1, 2])
        self.assertEqual(result.purchases, ((0, 1), (1, 1), (2, 1)))
        result = limited_choice(4, buy, lambda r, l, g: 0, backup, cap=0, delta=0.05, rng=rng)
        self.assertFalse(result.used_fallback)
        self.assertEqual(result.purchases, ())
        result = limited_choice(4, buy, trial, backup, cap=2, delta=0.05, rng=rng, early_limit=1)
        self.assertTrue(result.used_fallback)
        self.assertEqual(result.early_count, 1)
        self.assertEqual(len(result.purchases), 3)
        with self.assertRaises(ValueError):
            limited_choice(4, buy, lambda r, l, g: None, backup, cap=1, delta=0.05, rng=rng)


if __name__ == "__main__":
    unittest.main()
