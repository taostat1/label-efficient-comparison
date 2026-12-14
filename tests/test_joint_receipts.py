"""Input-contract checks for the public purchase command, with dummy rows only."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "study" / "simulation"
with patch.object(sys, "path", [str(SCRIPT), *sys.path]):
    import purchases


class Bill(unittest.TestCase):
    def test_fixed_plan_counts_opening_and_leaves_unknowns_unread(self):
        paid = np.ones(1024 * 6, dtype=int)
        plan = purchases.samples.fixed("image", 1)
        for col in range(1024):
            if all(col not in plan[f"train{i}"] for i in range(5)):
                break
        paid[6 * col : 6 * col + 6] = 0
        pos = np.flatnonzero(paid == 0)
        rows = dict(
            observed=paid, keys=pos, c=np.full(22, 0.5), d=np.zeros((22, 6)), aux=np.zeros(6)
        )
        seen = []

        def read(i):
            self.assertNotIn(i, pos)
            seen.append(i)
            return 1

        bill = purchases.purchase(
            rows, {}, read, target="fixed", domain="image", pool=0, panel=1, order=1
        )
        self.assertEqual(bill["total"], 1024 * 6 - 6)
        self.assertEqual(bill["total"], len(set(seen)))
        self.assertEqual(bill["queries"], 0)
        self.assertFalse(bill["fallback"])

    def test_population_charges_completion_before_refitting(self):
        pos = np.array([8, 9])
        paid = np.ones(2560 * 8, dtype=int)
        paid[pos] = 0
        data = dict(paid=paid, pred=np.ones(2), err=np.full(2, 0.1))
        rows = dict(
            indices=pos,
            pred=data["pred"],
            err=data["err"],
            margin=np.full(21, 0.6),
            price=np.zeros((21, 2)),
            m0=1,
            nominee=1,
        )
        seen = set()

        def read(i):
            self.assertNotIn(i, seen)
            seen.add(i)
            return 1

        def done(arr, signs, *args):
            self.assertTrue(np.all(signs == 1))
            self.assertEqual(len(seen), 2560 * 8)
            return None

        with patch.object(purchases, "complete", side_effect=done):
            bill = purchases.purchase(
                rows, data, read, target="population", domain="text", pool=2, panel=2, order=2
            )
        self.assertEqual(bill["opening"], 2560 * 8 - 2)
        self.assertEqual(bill["completion_labels"], 2)
        self.assertIsNone(bill["choice"])
        self.assertTrue(bill["fallback"])
        self.assertEqual(bill["total"], 2560 * 8)
        self.assertEqual(np.count_nonzero(paid == 0), 2)

    def test_rejects_unavailable_orders(self):
        for target, j, order in [
            ("fixed", 1, 1),
            ("fixed", 0, 13),
            ("population", 0, 4),
            ("population", 3, 3),
        ]:
            with self.assertRaises(ValueError):
                purchases.order_seed(target, "image", j, 1, order)


if __name__ == "__main__":
    unittest.main()
