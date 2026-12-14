"""Design-stage label bounds. None of these routines accepts a purchase function.

These calculations are separate from the sequential decision. Audit costs
refer to a single attempt in exact arithmetic, conditional on its initial
rows. Arrays of costs and the small linear program use floating point.
"""

from dataclasses import dataclass
from fractions import Fraction
from math import comb
from numbers import Integral
import numpy as np
from .joint import _setup, _vector, _array, probabilities, stakes


def _size(v, name, low, high):
    if not isinstance(v, Integral) or isinstance(v, bool) or v < low or v > high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")
    return int(v)


@dataclass(frozen=True)
class CountCost:
    """Costs on a completely correct forecast for the count row alone."""

    mean: Fraction
    fixed_size: int
    probability_of_fixed_size: Fraction


def count_cost(n, b, level):
    """Cheapest error-count check at a correct forecast.

    A false pass means passing a table with at least b mistakes among n signs.
    Also returns the best fixed size and the probability of that size in
    the randomized optimum. Otherwise use one fewer sign. If any query
    disagrees with the forecast the count must still be checked exactly.
    """
    n = _size(n, "n", 1, np.iinfo(np.intp).max)
    b = _size(b, "b", 1, n)
    alpha = Fraction(str(level))
    if not 0 < alpha < 1:
        raise ValueError("level must lie in (0,1)")
    cut = alpha * comb(n, b)
    lo, hi = 0, n - b + 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if comb(n - mid, b) > cut:
            lo = mid
        else:
            hi = mid
    mix = (comb(n - lo, b) - cut) / comb(n - hi, b - 1)
    return CountCost(lo + mix, hi, mix)


@dataclass(frozen=True)
class AuditCost:
    """Bound on queries only. tail[-1] bounds an open row at the limit."""

    margins: np.ndarray
    tail: np.ndarray

    @property
    def expected(self):
        return float(np.sum(self.tail[:-1]))

    @property
    def fallback(self):
        return float(self.tail[-1])


def audit_cost(
    c,
    D,
    m,
    *,
    threshold,
    level,
    errors,
    reference=None,
    limit=None,
    sampling=None,
    strict=False,
    calibrated=False,
):
    """Expected audit cost bound when at most errors reference signs are wrong.

    c, D, m are the intercepts, signed coefficients and predicted sign means
    in the common audit. Thresholds, levels and strict may be scalars or
    row vectors. For strict rows equality fails the deterministic check.
    The default uses the predicted-growth stakes. calibrated=True uses
    the sufficient stakes of the large-grid corollary as a comparison.
    The paper's mathematical bound omits numerical guards and replacements.
    """
    c, D, m = _setup(c, D, m)
    n = len(m)
    b = _size(errors, "errors", 0, n)
    J = n if limit is None else _size(limit, "limit", 0, n)
    H = len(c)
    g = _vector(threshold, H)
    alpha = _vector(level, H)
    if np.any((alpha <= 0) | (alpha >= 1)):
        raise ValueError("each row needs a level in (0,1)")
    s0 = np.where(m >= 0, 1.0, -1.0) if reference is None else _array(reference, 1)
    if s0.shape != m.shape or not np.all(np.abs(s0) == 1):
        raise ValueError("reference must contain one sign per position")
    nominal = D * s0
    margins = g - c - nominal.sum(axis=1)
    if b:
        increases = np.maximum(-2 * nominal, 0.0)
        margins -= np.partition(increases, n - b, axis=1)[:, n - b :].sum(axis=1)
    maximum = c + np.abs(D).sum(axis=1)
    opened = np.where(np.asarray(strict, dtype=bool), maximum >= g, maximum > g)
    if opened.shape != (H,):
        raise ValueError("strict must be scalar or one flag per row")
    if not opened.any():
        return AuditCost(margins, np.zeros(J + 1))
    h = margins[opened]
    if not np.all(h > 0) or not n:
        return AuditCost(margins, np.ones(J + 1))
    w = D[opened]
    q = probabilities(c[opened], w, m, g[opened]) if sampling is None else _array(sampling, 1)
    if q.shape != m.shape or np.any(q <= 0) or not np.isfinite(q.sum()):
        raise ValueError("sampling must give each position a positive weight")
    q = q / q.sum()
    M = (abs(w) / q).max(axis=1)
    if calibrated:
        eta = h / (16 * M * M)
    else:
        eta = stakes(c[opened], w, m, g[opened], q)
    v = eta[:, None] * w
    beta = 0.5 * (q + np.hypot(q + 2 * v * m, 2 * v * np.sqrt(1 - m * m)))
    low = ((beta - abs(v)) / q).min(axis=1)
    high = ((beta + abs(v)) / q).max(axis=1)
    # If cancellation obscures a positive lower endpoint, retain just
    # the first (deterministic) bound instead of using inverse evidence.
    use_inverse = np.all(low > 0) and np.all(np.isfinite(high))
    log_rows = -np.log(alpha[opened])
    a = (2 * abs(w) / h[:, None]).max(axis=0)
    remaining = np.cumsum(np.sort(q)[::-1])[::-1]
    survival = np.ones(n)
    tail = np.ones(J + 1)
    for k in range(J):
        Q = remaining[k]
        survival *= np.maximum(1 - q / Q, 0.0)
        tail[k + 1] = min(tail[k], a @ survival)
        if use_inverse:
            with np.errstate(divide="ignore"):
                log_rows += (
                    2 * np.log(np.maximum(low + high - eta * h / Q, 0.0))
                    - np.log(4.0)
                    - np.log(low)
                    - np.log(high)
                )
            if np.max(log_rows) < 0:
                tail[k + 1] = min(tail[k + 1], np.exp(log_rows).sum())
    if J == n:
        tail[-1] = 0.0
    return AuditCost(margins, tail)


def nominal_cost(acceptable, *, delta, final_mask=0):
    """Solve the exact-table cost program numerically for small finite problems.

    Row d of the Boolean matrix marks every acceptable choice when precisely
    the bits of d are flipped from the reference table. Column a is a choice.
    The output is (expected cost, distribution) with mass at [choice, mask].
    A set bit of final_mask means the answer is needed for the final fit.
    There are 2**n rows and up to choices * 3**n constraint entries.
    """
    from scipy import sparse
    from scipy.optimize import linprog

    ok = np.asarray(acceptable)
    if ok.ndim != 2 or ok.dtype.kind != "b" or not ok.shape[0] or not ok.any(axis=1).all():
        raise ValueError("need at least one acceptable choice on each Boolean row")
    size, H = ok.shape
    if size & (size - 1):
        raise ValueError("the number of rows must be a power of two")
    if not 0 < delta < 1:
        raise ValueError("delta must lie in (0,1)")
    F = _size(final_mask, "final_mask", 0, size - 1)
    miss = sparse.csr_matrix([[1.0]])
    for _ in range(size.bit_length() - 1):
        miss = sparse.kron(miss, [[1.0, 1.0], [1.0, 0.0]], format="csr")
    adverse = sparse.hstack([miss.multiply((~col)[:, None]) for col in ok.T], format="csr")
    prices = np.tile([(S | F).bit_count() for S in range(size)], H)
    sol = linprog(
        prices,
        A_ub=adverse,
        b_ub=np.full(size, delta),
        A_eq=np.ones((1, H * size)),
        b_eq=[1.0],
        bounds=(0, None),
        method="highs",
    )
    if not sol.success:
        raise ArithmeticError(sol.message)
    return float(sol.fun), sol.x.reshape(H, size)


@dataclass(frozen=True)
class PrefixCost:
    """Upper bound for one retained order on a class of forecast errors."""

    queries: int
    closed_by: tuple[int | None, ...]

    @property
    def resolved(self):
        return all(t is not None for t in self.closed_by)


def _prefix_largest(x, b):
    """Sum of the b largest nonnegative entries at every prefix, including zero."""
    from heapq import heappush, heapreplace

    path = np.zeros(len(x) + 1)
    if b == 0:
        return path
    active = []
    total = 0.0
    for k, v in enumerate(x, 1):
        if v > 0:
            if len(active) < b:
                heappush(active, v)
                total += v
            elif v > active[0]:
                total += v - heapreplace(active, v)
        path[k] = total
    return path


def order_cost(
    c,
    D,
    m,
    *,
    threshold,
    level,
    errors,
    order,
    reference=None,
    sampling=None,
    strict=False,
    limit=None,
    guard=0.0,
):
    """Bound the number of queries for a fixed, retained random order.

    Draw order with the specified weights, without replacement, and retain
    it even if the forecast bound is poor. This computation uses predicted
    signs only. At errors=0 it gives the crossing times on that table. A
    None entry means no crossing was ensured before the given limit.
    Use exact rule thresholds by default. guard adds the API safety offset
    to range and log comparisons. This calculation is for planning only.
    """
    c, D, m = _setup(c, D, m)
    H, n = D.shape
    b = _size(errors, "errors", 0, n)
    J = n if limit is None else _size(limit, "limit", 0, n)
    idx = np.asarray(order)
    if (
        idx.shape != (n,)
        or (n and idx.dtype.kind not in "iu")
        or not np.array_equal(np.sort(idx), np.arange(n))
    ):
        raise ValueError("order must be a permutation of all unpaid positions")
    idx = idx.astype(np.intp)
    if not np.isfinite(guard) or guard < 0:
        raise ValueError("guard must be finite and nonnegative")
    alpha = _vector(level, H)
    g = _vector(threshold, H)
    if np.any((alpha <= 0) | (alpha >= 1)):
        raise ValueError("level must be in (0,1)")
    s0 = np.where(m >= 0, 1.0, -1.0) if reference is None else _array(reference, 1)
    if s0.shape != m.shape or np.any(abs(s0) != 1):
        raise ValueError("reference must contain exactly n signs")
    strict = np.broadcast_to(np.asarray(strict, dtype=bool), (H,))
    upper = c + abs(D).sum(1)
    live = np.where(strict, upper + guard >= g, upper + guard > g)
    closed = [None if x else 0 for x in live]
    if live.any() and J:
        q = probabilities(c[live], D[live], m, g[live]) if sampling is None else _array(sampling, 1)
        if q.shape != m.shape or np.any(q <= 0) or not np.isfinite(q.sum()):
            raise ValueError("sampling must give every position positive weight")
        q = q / q.sum()
        stake = stakes(c, D, m, g, q)
        Q = np.cumsum(q[idx][::-1])[::-1]
        I = idx[:J]
        logp = np.log(q[I] / Q[:J])
        for l in np.flatnonzero(live):
            a = stake[l]
            u = a * D[l] * s0
            beta = 0.5 * (q + np.hypot(q + 2 * a * D[l] * m, 2 * a * D[l] * np.sqrt(1 - m * m)))
            z = beta - u
            if np.min(beta - abs(u)) <= 0:
                raise ArithmeticError("a positive endpoint could not be resolved")
            correct = D[l, I] * s0[I]
            increases = _prefix_largest(-2 * correct, b)
            cap = upper[l] + np.cumsum(correct - abs(D[l, I])) + increases[1:]
            by_range = (cap + guard < g[l]) if strict[l] else (cap + guard <= g[l])
            penalty = _prefix_largest(np.log(z[I]) - np.log(beta[I] + u[I]), b)
            normal = (
                beta.sum()
                + a * (c[l] - g[l])
                - np.r_[0.0, np.cumsum(z[I])[:-1]]
                + a * increases[:-1]
            )
            # If a row is still open these denominators are positive.
            # A numerical failure of this sign test disables later bets.
            log_den = np.log(np.where(normal > 0, normal, np.inf))
            lower = np.cumsum(np.log(z[I]) - logp - log_den) - penalty[1:]
            passed = np.flatnonzero(by_range | (lower >= -np.log(alpha[l]) + guard))
            if passed.size:
                closed[l] = int(passed[0] + 1)
    return PrefixCost(max(J if x is None else x for x in closed), tuple(closed))


@dataclass(frozen=True)
class FixedBudget:
    """Schedule in the finite-grid theorem. The optimal prefix may be empty."""

    first: tuple[int, ...]
    mass: float
    proposal_draws: int
    first_audit_limit: int
    expected_upper: int


def fixed_budget(coefficients, *, g, delta):
    """Compute the public fixed-plan budget from the full loss coefficient matrix.

    Input one row per rule (before subtracting the proposal). The result
    is for the sufficient schedule in the proof, distinct from the default
    stake optimization. All columns must be initially unpaid positions.
    """
    from math import log, ceil

    W = _array(coefficients, 2)
    H, n = W.shape
    if H < 2 or not (np.isfinite(g) and g > 0 and 0 < delta < 1):
        raise ValueError("need at least two rules, g>0 and 0<delta<1")
    weights = np.ptp(W, axis=0)
    if not np.isfinite(weights).all():
        raise ValueError("rescale coefficients")
    order = np.argsort(-weights, kind="stable")
    tail = np.r_[np.cumsum(weights[order][::-1])[::-1], 0.0]
    best = FixedBudget(tuple(range(n)), 0.0, 0, 0, n)
    for j, S in enumerate(tail):
        if S <= g:
            if j <= best.expected_upper:
                best = FixedBudget(tuple(map(int, order[:j])), float(S), 0, 0, j)
            break
        if S / g >= np.sqrt(n):
            continue
        B = float(S / g) ** 2
        m = ceil(32 * B * log(8 * H))
        limit = ceil(16 * B * (log(8 * H) - log(delta)))
        bill = j + 2 * m + ceil(32 * B * (log(16 * H) - log(delta))) + 2
        if bill < best.expected_upper:
            best = FixedBudget(tuple(map(int, order[:j])), float(S), m, limit, bill)
    return best


def path_budget(P, attributes, encoders, penalties, *, g, delta):
    """Universal cap on labels after conditioning on the paid side.

    Both targets use the same upper bound. P is the number of objects on
    the unpaid side. It counts labels rather than simulation effort.
    """
    from .limits import path_limit

    return path_limit(P, attributes, encoders, penalties, g=g, level=delta).cap
