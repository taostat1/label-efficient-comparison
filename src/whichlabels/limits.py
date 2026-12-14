"""An optional cost limit for a valid prediction audit.

This module implements the purchase-limit corollary. The experiment drivers
use the two fallbacks described in the main algorithms. Only the function
read supplied by limited_choice may access unpaid signs. Use the fixed
fallback with affine losses or the path fallback with a design loss routine.
"""

from dataclasses import dataclass
from math import log, ceil, sqrt, isfinite
import numpy as np

from .joint import _array, _sign
from .planning import _size

_MAX = np.iinfo(np.intp).max


@dataclass(frozen=True)
class GridLimit:
    first: tuple[int, ...]
    draws: int
    mass: float

    @property
    def cap(self):
        return len(self.first) + self.draws


def grid_limit(coefficients, *, g, level, fit_error=0.0):
    """Choose a deterministic prefix and draw count for the fixed CV fallback.

    Use a row per combination on the original paid side. level is the
    fallback allowance (delta/2). fit_error is an absolute bound on each
    loss difference, valid for every completion. Returns a pathwise cap.
    """
    D = _array(coefficients, 2)
    h, n = D.shape
    if h < 2 or not isfinite(g) or not 0 <= fit_error < g or not 0 < level < 1:
        raise ValueError("need at least two rows, 0<=fit_error<g and 0<level<1")
    tol = g - fit_error
    w = np.ptp(D, axis=0)
    order = np.argsort(-w, kind="stable")
    mass = np.r_[np.cumsum(w[order][::-1])[::-1], 0.0]
    if not np.isfinite(mass[0]):
        raise ValueError("rescale the coefficients")
    # Prefer a deterministic completion if it costs the same.
    j = int(np.flatnonzero(mass <= tol)[0])
    best, prefix, draws = j, j, 0
    z = 2 * (log(h - 1) - log(level))
    for a in range(j):
        if a >= best:
            break
        if mass[a] > tol * sqrt((best - a) / z):
            continue
        m = ceil(z * (float(mass[a]) / tol) ** 2)
        if a + m < best:
            best, prefix, draws = a + m, a, m
    return GridLimit(tuple(map(int, order[:prefix])), draws, float(mass[prefix]))


def grid_fallback(c, D, read, *, g, level, rng, fit_error=0.0):
    """Choose the minimum estimated loss using one common importance sample.

    Pass the SAME intercepts and coefficient matrix that were available
    before the early audit. read is the wrapper's cached access function.
    Inputs and guarantees are for exact arithmetic, as in the proof.
    """
    D = _array(D, 2)
    losses = _array(c, 1)
    if len(losses) != len(D):
        raise ValueError("one intercept per combination")
    plan = grid_limit(D, g=g, level=level, fit_error=fit_error)
    for i in plan.first:
        losses += D[:, i] * _sign(read, i)
    if plan.draws:
        w = np.ptp(D, axis=0)
        w[list(plan.first)] = 0.0
        q = w / w.sum()
        sample = rng.choice(len(q), size=plan.draws, replace=True, p=q)
        keys, times = np.unique(sample, return_counts=True)
        for i, t in zip(keys, times):
            losses += D[:, i] * (_sign(read, i) * int(t) / (plan.draws * q[i]))
    return int(losses.argmin())


@dataclass(frozen=True)
class PathLimit:
    """The original population target has training size n.

    size is the sample size used to estimate the path. A fixed plan
    samples one validation object occurrence per replicate, with its
    original split probability. All attributes share a purchase cache.
    """

    cap: int
    replicates: int
    size: int


def path_limit(P, attributes, encoders, penalties, *, g, level, n=1):
    """Section on prescribed grids. Use n=1 for fixed CV, level=delta/2.

    A label budget controls distinct purchases only. A small penalty
    floor can make this particular sufficient simulation size enormous.
    Inspect replicates and size before choosing a computational strategy.
    """
    P = _size(P, "P", 1, _MAX)
    r = _size(attributes, "attributes", 1, _MAX)
    k = _size(encoders, "encoders", 2, _MAX)
    n = _size(n, "n", 1, _MAX)
    grid = _array(penalties, 1)
    if not len(grid) or np.any(grid <= 0) or not (np.isfinite(g) and g > 0 and 0 < level < 1):
        raise ValueError("need positive penalties, g>0 and 0<level<1")
    T = 1 / float(grid.min())
    if not isfinite(T):
        raise ValueError("penalty floor is below numerical range")
    J = len(grid) if T >= len(grid) else min(len(grid), ceil(2 + 1.5 * T + 0.5 * T * T))
    a = T / g * (3.5 + sqrt(2 * (log(k * J) - log(level))))
    if not isfinite(4 * a * a):
        raise ValueError("sample size exceeds numerical range")
    q = max(1, ceil(4 * a * a))
    size = min(n, q)
    m = (q + size - 1) // size
    return PathLimit(r * min(P, 2 * q), m, size)


def path_fallback(plan, draw, read, *, rng):
    """Minimize mean scores on fresh common draws, streaming one draw at a time.

    draw(size,read,rng) returns one finite exact mean loss per combination.
    For population risk it draws size objects with replacement, fits each
    rule and evaluates on the paid test panel. For fixed CV it draws one
    split and validation object uniformly in succession. The caller is
    responsible for these laws and for using only read to obtain signs.
    """
    if not isinstance(plan, PathLimit) or plan.replicates < 1 or plan.size < 1:
        raise ValueError("need a positive path schedule")
    total = None
    for _ in range(plan.replicates):
        losses = _array(draw(plan.size, read, rng), 1)
        if total is None:
            if len(losses) < 2:
                raise ValueError("one loss per combination is required")
            total = np.zeros_like(losses)
        if losses.shape != total.shape:
            raise ValueError("the grid changed")
        total += losses
    if not np.isfinite(total).all():
        raise ArithmeticError("nonfinite total")
    return int(total.argmin())


@dataclass(frozen=True)
class LimitedChoice:
    choice: int
    early_count: int
    used_fallback: bool
    purchases: tuple[tuple[int, int], ...]


class _LimitReached(Exception):
    pass


def limited_choice(n_positions, buy, early, fallback, *, cap, delta, rng, early_limit=None):
    """Run the audit and backup with disjoint streams and a shared label cache.

    Each callback (read, level, rng) must respect its own error allowance,
    returning the selected grid index. early may instead return None. Both
    receive delta/2. Precommit to a fallback costing at most cap on its own.
    Preserve the original problem and sampling law even after a long audit.
    Count pilot purchases beyond the paid side through read as well.
    early_limit may lower the initial cap while reserving the full backup.
    """
    n = _size(n_positions, "n_positions", 0, _MAX)
    cap = _size(cap, "cap", 0, _MAX)
    limit = cap if early_limit is None else _size(early_limit, "early_limit", 0, cap)
    if not 0 < delta < 1 or not delta / 2 > 0:
        raise ValueError("need 0<delta<1")
    gen = [np.random.default_rng(s) for s in rng.integers(0, 2**32, size=(2, 4), dtype=np.uint32)]
    known = {}

    def audit_buy(i):
        i = _size(i, "position", 0, n - 1)
        if i not in known:
            if len(known) >= limit:
                raise _LimitReached
            known[i] = _sign(buy, i)
        return known[i]

    try:
        result = early(audit_buy, delta / 2, gen[0])
    except _LimitReached:
        result = None
    early_count = len(known)
    used = result is None
    if used:
        requested = set()

        def fresh_buy(i):
            i = _size(i, "position", 0, n - 1)
            if i not in requested and len(requested) >= cap:
                raise ValueError("fallback exceeded its declared stand-alone cap")
            requested.add(i)
            if i not in known:
                known[i] = _sign(buy, i)
            return known[i]

        result = fallback(fresh_buy, delta / 2, gen[1])
    return LimitedChoice(_size(result, "choice", 0, _MAX), early_count, used, tuple(known.items()))
