"""Prespecified pilot and population nomination over a finite penalty grid."""

from dataclasses import dataclass
from collections.abc import Callable
import numpy as np

from .fixed_grid import fit_ridge
from .joint import _sign


PENALTIES = (1.0e-5, 3.0e-5, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.1, 0.5, 1.0, 2.0)


@dataclass(frozen=True)
class Pilot:
    objects: tuple[int, ...]
    purchases: tuple[tuple[int, int], ...]
    recommendations: tuple[int, ...]  # penalty index within each encoder
    losses: np.ndarray  # partition by encoder by penalty
    stages: tuple[tuple[int, float], ...]  # objects, fold instability


def run_pilot(
    features, priority, buy: Callable[[int], int], *, g, rng, penalties=PENALTIES, solver=fit_ridge
):
    """Predictive tuning on a pilot list and two random five-fold partitions.

    The object order and arrays are public. The list has at least ten unique
    entries. For object i and attribute a the callback receives r*i + a.
    A callable solver returns (coefficient vector, fit error). The default
    dense solver is intended for small examples.
    """
    X = [np.asarray(x, dtype=float) for x in features]
    order = np.asarray(priority)
    grid = np.asarray(penalties, dtype=float)
    if (
        not X
        or any(
            x.ndim != 3
            or x.shape[:2] != X[0].shape[:2]
            or min(x.shape) == 0
            or not np.isfinite(x).all()
            for x in X
        )
        or order.ndim != 1
        or not np.issubdtype(order.dtype, np.integer)
        or len(order) < 10
        or len(np.unique(order)) != len(order)
        or order.min() < 0
        or order.max() >= len(X[0])
        or grid.ndim != 1
        or not len(grid)
        or not np.isfinite(grid).all()
        or (grid <= 0).any()
        or not (g > 0 and np.isfinite(g))
    ):
        raise ValueError("invalid feature maps, candidate penalties, pilot order or tolerance")
    folds = [rng.permutation(len(order)) for _ in range(2)]
    k, r = len(X), X[0].shape[1]
    answers = np.zeros((len(order), r), dtype=int)
    starts, receipt = [], []
    old, n = 0, 10
    while True:
        for p in range(old, n):
            for a in range(r):
                i = int(order[p]) * r + a
                answers[p, a] = _sign(buy, i)
                receipt.append((i, int(answers[p, a])))
        losses = np.zeros((2, k, len(grid)))
        for b, fold in enumerate(folds):
            for test in np.array_split(fold[fold < n], 5):
                train = np.setdiff1d(np.arange(n), test)
                for j, x in enumerate(X):
                    z = x[order[train]].reshape(len(train) * r, -1)
                    for h, lam in enumerate(grid):
                        theta, _ = solver(z, answers[train].ravel(), lam)
                        logits = x[order[test]] @ theta
                        losses[b, j, h] += np.logaddexp(0.0, -logits * answers[test]).sum() / (
                            r * n
                        )
        avg = losses.mean(0)
        idx = int(avg.mean(0).argmin())
        instability = abs(float(losses[0, :, idx].mean() - losses[1, :, idx].mean()))
        starts.append((n, instability))
        if instability <= g / 2 or n == len(order):
            return Pilot(
                tuple(map(int, order[:n])),
                tuple(receipt),
                tuple(map(int, avg.argmin(1))),
                losses,
                tuple(starts),
            )
        old, n = n, min(2 * n, len(order))


def propose_population(loss, *, g, penalties=PENALTIES):
    """Return the encoder index and penalty index of one tentative proposal.

    loss is the mean test loss over exploratory imputed training designs,
    with one row per encoder and one column per penalty. The design samples
    used to certify this choice must be fresh.
    """
    values = np.asarray(loss, dtype=float)
    grid = np.asarray(penalties, dtype=float)
    if (
        values.ndim != 2
        or not len(values)
        or values.shape[1] != len(grid)
        or grid.ndim != 1
        or not len(grid)
        or not np.isfinite(values).all()
        or not np.isfinite(grid).all()
        or (grid <= 0).any()
        or not (g > 0 and np.isfinite(g))
    ):
        raise ValueError("invalid loss matrix, tolerance or penalty grid")
    j = int(values.min(1).argmin())
    near = np.flatnonzero(values[j] <= values[j].min() + g / 3)
    return j, int(near[grid[near].argmax()])
