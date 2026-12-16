"""Checks of planning, joint evidence and total purchase accounting."""

import unittest
from types import SimpleNamespace

import numpy as np

from whichlabels import (
    prepare_population_audit as prepare,
    run_population_audit as audit,
)
from whichlabels.auto_limit import count_burden, count_level, list_burden, working_law
from whichlabels.main_audit import plan
from whichlabels.purchase_limit import purchase_limit, select
from whichlabels.selection_demo import example


class PopulationAuditTests(unittest.TestCase):
    def test_bisection_minimizes_the_planning_criterion(self):
        rng = np.random.default_rng(14)
        below = 0
        for n in (12, 24, 77, 180):
            p = rng.uniform(0.04, 0.32, n)
            base = rng.uniform(0.2, 1.0, (3, n))
            for scale in (0.2, 3, 15):

                def price(m):
                    return np.ones(3), base * (scale * (1 + m) / n)

                x = prepare(p, [0, 2, 3], price)
                law = working_law(p, x.ceiling)

                def cost(m):
                    alpha = count_level(m, x.ceiling, 0.05)
                    return max(
                        count_burden(n, m, alpha, law), list_burden(*price(m), p)
                    )

                self.assertAlmostEqual(
                    cost(x.m), min(cost(j) for j in range(x.ceiling + 1))
                )
                below += x.m < x.ceiling
        self.assertGreater(below, 0)

    def test_one_purchase_per_position_and_one_revision(self):
        prob = np.r_[np.full(64, 0.25), np.full(447, 0.01)]
        w = np.zeros((1, len(prob)))
        w[0, :255] = 2 / 512
        x = prepare(prob, [2], lambda j: (np.array([0.05]), w))
        paid, revisions = [], []

        def buy(i):
            self.assertNotIn(i, paid)
            paid.append(i)
            return 1

        def revise(ids, answers):
            revisions.append(ids.tolist())
            self.assertEqual(ids.tolist(), plan(x).J.tolist())
            self.assertTrue(set(ids) <= set(paid))
            np.testing.assert_array_equal(answers, np.ones(len(ids)))
            keep = np.delete(np.arange(len(prob)), ids)
            return SimpleNamespace(h=x.h, w=w[:, keep], retained=keep)

        passed, positions = audit(x, buy, revise, seed=42)
        self.assertTrue(passed)
        self.assertEqual(positions, paid)
        self.assertEqual(len(revisions), 1)
        self.assertLess(len(paid), len(prob))

    def test_initialization_and_limits(self):
        x = prepare([0.1] * 48, [0], lambda j: (np.array([1.0]), np.ones((1, 48))))
        self.assertEqual(audit(x, self.fail, self.fail, 42, limit=0), (False, []))
        with self.assertRaises(ValueError):
            audit(x, self.fail, self.fail, 42, delta=0.02)
        with self.assertRaises(ValueError):
            audit(x, lambda i: 1.5, self.fail, 42)
        with self.assertRaises(ValueError):
            prepare([0.2], [0, 0], self.fail)

    def test_total_includes_final_sample_once(self):
        reads = []
        cap = purchase_limit(2, 1, 0.1, 0.05, 0.05, 8, 2)

        def buy(i):
            reads.append(i)
            return 1

        def initial(read):
            for i in (1, 2, 3, 3):
                read(i)
            return None

        def full(read, level, rng):
            for i in range(8):
                read(i)
            return 0

        result = select(cap, [0, 1, 1], buy, initial, full, None, None, None)
        self.assertEqual(
            (result.final, result.early, result.more, result.total), (2, 2, 4, 8)
        )
        self.assertCountEqual(reads, range(8))

    def test_exact_population_example(self):
        ordinary = example()
        self.assertTrue(ordinary["revised"])
        self.assertEqual(ordinary["total"], 2 + ordinary["audit_purchases"])
        self.assertAlmostEqual(ordinary["excess"], 0.015625)
        self.assertLess(ordinary["total"], ordinary["full_annotation"])
        tight = example(g=0.01)
        self.assertEqual(tight["route"], "full")
        self.assertEqual(tight["total"], tight["full_annotation"])
        self.assertEqual(tight["excess"], 0.0)
        self.assertEqual(example(g=0.20)["list_size"], 0)


if __name__ == "__main__":
    unittest.main()
