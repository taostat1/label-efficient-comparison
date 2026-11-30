import itertools
import unittest

import numpy as np

from whichlabels._batch_math import Terms, bet_interval, cp_partial


class PartiallyRevealedBatchTest(unittest.TestCase):
    def test_binomial_envelope_counts_repeated_and_shared_factors(self):
        terms = Terms([0, 0, 1], [1, 2, 2], [1, -1, 1], multiplicity=np.array([3, 1, 2]))
        partial_signs = np.array([1, 0, 0], dtype=np.int8)
        outer, known, unresolved, _ = cp_partial(0, 1, 0, terms, partial_signs, 2, 10, 0.05)
        self.assertEqual((known, unresolved), (2, 6))
        for s, t in itertools.product((-1, 1), repeat=2):
            completed = np.array([1, s, t], dtype=np.int8)
            inner, positives, missing, _ = cp_partial(0, 1, 0, terms, completed, 2, 10, 0.05)
            self.assertEqual(missing, 0)
            self.assertLessEqual(known, positives)
            self.assertLessEqual(positives, known + unresolved)
            self.assertLessEqual(outer[0], inner[0])
            self.assertLessEqual(inner[1], outer[1])

    def test_varying_block_magnitudes_have_outer_betting_limits(self):
        low = np.array([0.42, -0.8, -0.1, 0.6, -0.42] * 10)
        high = np.array([0.42, 0.4, 0.7, 0.6, -0.12] * 10)
        outer = bet_interval(low, high, 1, 0.02)
        rng = np.random.default_rng(42)
        for _ in range(15):
            suffix = np.where(rng.integers(2, size=len(low)), high, low)
            full = bet_interval(suffix, suffix, 1, 0.02)
            self.assertLessEqual(outer[0], full[0])
            self.assertLessEqual(full[1], outer[1])


if __name__ == "__main__":
    unittest.main()
