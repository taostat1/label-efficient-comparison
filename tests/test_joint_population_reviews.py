import unittest
import numpy as np

from whichlabels import choose_population


def rows(n, k=3, m0=1):
    return dict(
        predicted=np.ones(n),
        error_prob=np.full(n, 0.15),
        margins=np.zeros(k - 1),
        costs=np.zeros((k - 1, n)),
        m0=m0,
        design_levels=(0.0, 0.0),
    )


class PopulationReviews(unittest.TestCase):
    def test_two_replacements(self):
        prefix, levels, starts, seeds = [], [], [], []

        def read(i):
            self.assertNotIn(i, prefix)
            prefix.append(i)
            return 1

        def scores(paid):
            self.assertEqual(set(np.flatnonzero(paid)), set(prefix))
            return np.array([[0.1, 0.2, 0.2], [0.2, 0.1, 0.2], [0.2, 0.2, 0.1]])[
                min(len(prefix), 2)
            ]

        def bound(paid, nominee, level, generator):
            self.assertEqual(set(np.flatnonzero(paid)), set(prefix))
            starts.append((nominee, len(prefix)))
            levels.append(level)
            seeds.append(generator.random())
            return rows(np.count_nonzero(paid == 0))

        result = choose_population(
            12,
            scores,
            bound,
            read,
            g=0.05,
            delta=0.05,
            rng=np.random.default_rng(72),
            review_at=(1, 2),
        )
        self.assertEqual(starts, [(0, 0), (1, 1), (2, 2)])
        self.assertEqual(len(set(seeds)), 3)
        np.testing.assert_allclose(levels, 0.05 * np.array([0.8, 0.15, 0.05]))
        self.assertEqual(result.choice, 2)
        self.assertEqual(result.nominees, (0, 1, 2))
        self.assertEqual(tuple(t.status for t in result.attempts[:2]), ("review", "review"))
        self.assertTrue(result.attempts[-1].passed)
        self.assertEqual(list(result.purchases), [(i, 1) for i in prefix])
        self.assertFalse(result.completed)

    def test_no_replacement(self):
        starts = []

        def build(paid, a, level, rng):
            starts.append((a, len(paid)))
            return rows(len(paid))

        z = choose_population(
            6,
            lambda s: [0.14, 0.16, 0.15],
            build,
            lambda i: 1,
            g=0.05,
            delta=0.05,
            initial=1,
            review_at=(1, 2),
            rng=np.random.default_rng(8),
        )
        self.assertEqual(starts, [(1, 6)])
        self.assertEqual((z.choice, z.nominees), (1, (1,)))

    def test_omitting_rival_fails_before_any_query(self):
        with self.assertRaisesRegex(ValueError, "every rival"):
            choose_population(
                4,
                lambda s: [0.1, 0.15, 0.2],
                lambda *args: rows(4, k=2),
                lambda i: self.fail(),
                g=0.02,
                delta=0.06,
                rng=np.random.default_rng(9),
            )

    def test_fresh_completion(self):
        def build(s, a, allowance, rng):
            self.assertAlmostEqual(allowance, 0.05)
            r = rows(len(s))
            r["margins"][:] = 0.1
            return r

        def complete(paid, rng):
            np.testing.assert_array_equal(paid, [-1, 1, 1, -1])
            return np.tile([0.5, 0.1, 0.25], (400, 1)), np.ones(3), 0.0

        z = choose_population(
            4,
            lambda s: [0.05, 0.2, 0.3],
            build,
            lambda i: [-1, 1, 1, -1][i],
            g=0.05,
            delta=0.06,
            rng=np.random.default_rng(19),
            fallback_level=0.01,
            fallback=complete,
        )
        self.assertEqual(z.choice, 1)
        self.assertEqual(len(z.purchases), 4)
        self.assertTrue(z.completed)

    def test_error_split_and_empty_grid_updates(self):
        def run(build):
            return choose_population(
                0,
                lambda s: [0.1, 0.2],
                build,
                lambda i: self.fail(),
                g=0.05,
                delta=0.05,
                rng=np.random.default_rng(10),
            )

        self.assertEqual(run(lambda *args: rows(0, 2, 0)).choice, 0)
        with self.assertRaises(ValueError):
            run(lambda *args: {**rows(0, 2, 0), "design_levels": (0.025, 0.025)})
        stopped = run(lambda *args: {**rows(0, 2, 0), "margins": [0.1]})
        self.assertIsNone(stopped.choice)
        self.assertFalse(stopped.completed)


if __name__ == "__main__":
    unittest.main()
