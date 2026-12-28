"""Task-level planning and matched controls for LES Algorithm 2."""

import unittest

import numpy as np

from whichlabels.les import algorithm2, select


class TestTaskPlanning(unittest.TestCase):
    def setUp(self):
        self.train = ["lift", "push"]
        self.tasks = np.array(["push", "pull", "lift", "pull", "push", "push"])
        self.W = np.array([[1, 2, 3, 4, 5, 6], [-2, 1, 5, 2, 1, 6]], dtype=float)
        self.prior = np.linspace(-0.5, 0.5, 6)
        self.opening = np.array([0.2, 0.8])

    def plan(self, rule, prior=None):
        return algorithm2.TaskPlan(
            self.train,
            self.tasks,
            self.W,
            self.opening,
            self.prior if prior is None else prior,
            rule,
        )

    def test_correction_weights(self):
        draws = np.array([[1, 2], [4, 5]])
        origin = self.opening[:, None]
        np.testing.assert_allclose(
            self.plan(0).center(draws), np.repeat(origin, 2, axis=1)
        )
        np.testing.assert_allclose(self.plan(1).center(draws), draws)
        np.testing.assert_allclose(
            self.plan("A").center(draws), origin + (draws - origin) / 3
        )
        # The two unseen validation trials have different pairwise influences.
        weights = (1 - self.prior**2) * (self.W[0] - self.W[1]) ** 2
        self.assertAlmostEqual(
            self.plan("V").omega, weights[[1, 3]].sum() / weights.sum()
        )
        self.assertAlmostEqual(self.plan("V", np.ones(6)).omega, self.plan("A").omega)

    def test_cluster_covariance_against_dense_projection(self):
        ids = np.array([1, 2, 5])
        means = np.array([-1.0, 0, 0, 1, 1, 0])
        means[ids] = self.prior[ids]
        loss = self.W * means
        grouped = self.tasks[None, :] == np.unique(self.tasks)[:, None]
        projection = grouped - grouped.mean(axis=1, keepdims=True)
        # Compute the exact expected outer product over all eight completions.
        total = np.zeros((2, 2))
        for y in np.ndindex(2, 2, 2):
            signs = 2 * np.asarray(y) - 1
            probability = np.prod((1 + signs * self.prior[ids]) / 2)
            completed = loss.copy()
            completed[:, ids] = self.W[:, ids] * signs
            sums = completed @ projection.T
            total += probability * (sums @ sums.T)
        expected = total * 3**2 / (2 * 6**2) * (1 / 3 + 1 / 11)
        covariance = self.plan("A").covariance(
            loss - loss.mean(1, keepdims=True), self.W[:, ids], ids, self.prior[ids], 11
        )
        np.testing.assert_allclose(covariance, expected)

    def test_public_defaults_and_ledger(self):
        rng = np.random.default_rng(173)
        z = rng.normal(size=(4, 96))
        y = rng.integers(2, size=96)
        reviews = []

        def read(i):
            self.assertNotIn(i, reviews)
            reviews.append(i)
            return y[i]

        opts = dict(
            training=2,
            adaptive=True,
            training_tasks=self.train,
            validation_tasks=np.tile(self.tasks, 16),
            g=0.005,
            batch=8,
        )
        prior = np.full(96, 0.5)
        answer = select(z, read, prior, **opts)
        self.assertEqual(answer.reviews, tuple(reviews))
        self.assertEqual(answer.total, 2 + len(reviews))
        self.assertGreater(len(answer.trace), 1)
        self.assertEqual(
            answer,
            select(z, y.__getitem__, prior, task_weight="A", panel_size=20, **opts),
        )

    def test_bad_task_inputs_rejected_before_review(self):
        opts = dict(
            training=2,
            adaptive=True,
            training_tasks=self.train,
            validation_tasks=self.tasks,
            g=0.005,
        )
        for override in (
            dict(training_tasks=None),
            dict(validation_tasks=None),
            dict(adaptive=False),
            dict(task_weight=1.1),
            dict(validation_tasks=["one"] * 6),
            dict(training_tasks=["one"]),
            dict(validation_tasks=self.tasks[:4]),
        ):
            with self.subTest(override=override), self.assertRaises(ValueError):
                select(self.W, self.fail, np.full(6, 0.5), **{**opts, **override})

    def test_matched_controls(self):
        data = dict(c=np.zeros(2), W=self.W / 6, opening=2, seed=1)
        seen = []

        def uniform(paid, ids, mu):
            np.testing.assert_array_equal(ids, np.flatnonzero(paid == 0))
            np.testing.assert_allclose(mu, self.prior[ids])
            seen.append(len(ids))
            return np.full(len(ids), 1 / len(ids))

        def run(proposal):
            return algorithm2.select(
                data,
                lambda paid, ids: self.prior[ids],
                lambda i: 1,
                0.01,
                fixed_tolerance=0.02,
                proposal=proposal,
                block=2,
            )

        result = run(uniform)
        self.assertGreater(len(seen), 1)
        self.assertTrue(all(v == 0.02 for _, _, v in result["trace"]))
        self.assertTrue(all(d is None for d in result["diagnostic"]))
        with self.assertRaises(ValueError):
            run(lambda paid, ids, mu: np.zeros(len(ids)))
