"""Bounds and acquisition priorities for partly revealed, presampled batches."""

from functools import lru_cache
import numpy as np
from scipy.special import betaincinv, expit, logsumexp
from scipy.optimize import brentq
from scipy.linalg import cho_factor, cho_solve

DEFAULT_BETS = np.array([1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 0.75, 0.9, 0.99])


@lru_cache(maxsize=128)
def cp_grid(n, alpha):
    counts = np.arange(n + 1)
    low = np.zeros(n + 1)
    high = np.ones(n + 1)
    low[1:] = np.maximum(0, betaincinv(counts[1:], n - counts[1:] + 1, alpha / 2) - 2e-12)
    high[:-1] = np.minimum(1, betaincinv(counts[:-1] + 1, n - counts[:-1], 1 - alpha / 2) + 2e-12)
    return low, high


def fit_working(z, cache_y, penalty, previous=None):
    """Fit a ridge logistic model to the purchased training rows used to order a batch."""
    z = z.reshape(-1, z.shape[-1])
    signs = np.nan_to_num(2 * np.asarray(cache_y).ravel() - 1, nan=0.0)
    th = np.zeros(z.shape[-1]) if previous is None else previous.copy()
    if not np.any(signs):
        return np.zeros_like(th)
    n = len(z)
    # The response-dependent linear term uses only acquired training labels.
    active = np.flatnonzero(signs)
    offset = (signs[active] @ z[active]) / (2 * n)
    if z.shape[-1] < 65:
        pre = cho_factor(penalty * np.eye(len(th)) + z.T @ z / (4 * n), check_finite=False)
    else:
        pre = None
    for _ in range(80):
        pseudo = expit(z @ th) - 0.5
        grad = th * penalty - offset + (pseudo @ z) / n
        if np.linalg.norm(grad) < 2e-10 * penalty:
            return th
        if pre is not None:
            th -= cho_solve(pre, grad, check_finite=False)
        elif penalty > 0.25 and np.max(np.einsum("ij,ij->i", z, z)) < 4 * penalty:
            th -= grad / penalty
        else:
            hh = penalty * np.eye(len(th)) + (z.T * (0.25 - pseudo**2)) @ z / n
            th -= np.linalg.solve(hh, grad)
    # A bounded fallback priority leaves the confidence interval unchanged.
    return th if np.all(np.isfinite(th)) else np.zeros(z.shape[-1])


class Terms:
    def __init__(self, left, right, weight, center=0.0, multiplicity=None):
        self.left = np.asarray(left, dtype=int)
        self.right = np.asarray(right, dtype=int)
        self.weight = np.asarray(weight, dtype=float)
        self.center = np.broadcast_to(center, self.weight.shape)
        self.mult = np.ones(len(self.left), dtype=int) if multiplicity is None else multiplicity
        self.batch_size = int(self.mult.sum())
        self.chunk = min(32, max(1, (self.batch_size + 63) // 64))
        self.keys = np.unique(np.r_[self.left[self.left >= 0], self.right[self.right >= 0]])
        self.expected = None

    def predict(self, pilot, edge):
        self.expected = pilot.expected_signs(self.keys, edge) if len(self.keys) else np.array([])

        def side(idx):
            vals = np.ones(len(idx))
            use = idx >= 0
            vals[use] = self.expected[np.searchsorted(self.keys, idx[use])]
            return vals

        self.pred_l = side(self.left)
        self.pred_r = side(self.right)

    def state(self, signs):
        def side(idx):
            v = np.ones(len(idx), dtype=np.int8)
            live = idx >= 0
            v[live] = signs[idx[live]]
            return v

        l, r = side(self.left), side(self.right)
        unknown = (l * r == 0) & (self.weight != 0)
        return l, r, unknown

    def rank(self, l, r, unknown, direction):
        w = np.flatnonzero(unknown)
        if not len(w):
            return np.array([], int), np.array([], float)
        estimate = np.where(l[w] != 0, l[w], self.pred_l[w]) * np.where(r[w] != 0, r[w], self.pred_r[w])
        helpful = (1 + direction * np.sign(self.weight[w]) * estimate) / 2
        cost = (l[w] == 0).astype(int) + (r[w] == 0).astype(int)
        priority = self.mult[w] * np.abs(self.weight[w]) * helpful / cost
        return w, priority

    def requests(self, chosen, signs):
        keys = np.unique(np.r_[self.left[chosen], self.right[chosen]])
        keys = keys[keys >= 0]
        return keys[signs[keys] == 0]

    def completions(self, signs):
        l, r, u = self.state(signs)
        val = self.center + self.weight * l * r
        rad = np.abs(self.weight) * u
        return val - rad, val + rad


def cp_partial(c, mass, guard, terms, signs, previous_pos, n, alpha):
    l, r, un = terms.state(signs)
    pos = previous_pos + int(terms.mult[terms.weight * l * r > 0].sum())
    todo = int(terms.mult[un].sum())
    low, high = cp_grid(n, alpha)
    return (
        (c + mass * (2 * low[pos] - 1) - guard, c + mass * (2 * high[pos + todo] - 1) + guard),
        pos,
        todo,
        (l, r, un),
    )


def bet_lower(values, m, level, frac=DEFAULT_BETS):
    if not len(values) or m == 0:
        return -float(m)
    critical = np.log(2 / level)

    def f(t):
        factors = 1 - frac + (values[:, None] + m) * (frac / (m + t))
        return logsumexp(np.log(factors).sum(0)) - np.log(len(frac)) - critical

    left = np.nextafter(-m, m)
    if f(left) <= 0:
        return -m
    return max(-m, brentq(f, left, m, xtol=2e-12) - 2e-10 * (1 + m))


def bet_interval(lower, upper, m, level, frac=DEFAULT_BETS):
    if m == 0:
        return (0.0, 0.0)
    if np.any(lower < -m - 1e-12) or np.any(upper > m + 1e-12):
        raise ArithmeticError("block exceeds declared support")
    # Roundoff at the declared boundary is covered by extending the range outwards.
    m = m + 2e-12 * (1 + m)
    return bet_lower(lower, m, level, frac), -bet_lower(-upper, m, level, frac)


def edge_priority(terms, state, signs, direction):
    ids, rank = terms.rank(*state, direction)
    order = np.lexsort((ids, -rank))[: terms.chunk]
    return terms.requests(ids[order], signs)
