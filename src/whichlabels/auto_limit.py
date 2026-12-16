"""Choose the population error-count threshold from the opening forecasts."""

import math
import numpy as np


def forecast_limit(prob, alpha):
    """Return the integer working Bernstein threshold before the design draws.

    The working independence assumption only plans the count. The count row
    still has to pass on actual labels, even under misspecified forecasts.
    """
    a = np.asarray(prob, dtype=float)
    if a.ndim != 1 or not np.all((a >= 0) & (a <= 1)) or not 0 < alpha < 1:
        raise ValueError("Expected a probability vector and a level in (0, 1).")
    mean = math.fsum(a)
    variance = math.fsum(a * (1 - a))
    if variance == 0:
        return int(mean)
    x = -math.log(alpha)
    allowance = x / 3 + math.sqrt(2 * variance * x + (x / 3) ** 2)
    return min(len(a), math.floor(mean + allowance))


def count_level(selected, ceiling, delta):
    """Reserve the initial design error when a design-dependent smaller cap is used."""
    if not 0 <= selected <= ceiling:
        raise ValueError("The derived limit is outside its search range")
    return (0.98 if selected == ceiling else 0.74) * delta


def working_law(prob, ceiling):
    """Exact probabilities up to the ceiling. Further counts use one common charge."""
    q = np.ones(1)
    for p in prob:
        q = np.convolve(q, [1.0 - p, p])[: ceiling + 1]
    return q


def count_burden(N, m, alpha, law):
    """Average the interpolated avoidance bound under the working count model."""
    if m == N:
        return 0.0
    total = (1.0 - alpha) * N * max(0.0, 1.0 - math.fsum(law[: m + 1]))
    for d, weight in enumerate(law[: m + 1]):
        if weight == 0:
            continue
        n, b = N - d, m + 1 - d

        def miss(t):
            if t > n - b:
                return 0.0
            return math.prod(1.0 - t / (n - j) for j in range(b))

        lo, hi = 0, n - b + 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if miss(mid) > alpha:
                lo = mid
            else:
                hi = mid
        p, q = miss(lo), miss(hi)
        total += weight * (lo + (p - alpha) / (p - q))
    return float(total)


def list_burden(h, w, prob):
    """Proposition 2, before the trigger and before rounding a list length."""
    N = len(prob)
    if np.any(h <= 0):
        return N + 1
    v = np.sort(w * prob, axis=1)
    # Removing the k largest contributions leaves the N-k smallest.
    return int((v.cumsum(axis=1) > h[:, None]).sum(axis=1).max(initial=0))


def choose_limit(prob, price, delta=0.05):
    """Plan before buying any audit answer. No count is supplied by the caller.

    price(m) returns (h,w) from one common set of design summaries. Its
    intercepts and prices must be nondecreasing in m. Equivalently h must
    be nonincreasing and w nondecreasing. No design may be redrawn here.
    """
    prob = np.asarray(prob, dtype=float)
    N = len(prob)
    if not 0 < delta < 1:
        raise ValueError("delta must lie in (0,1)")
    B = forecast_limit(prob, 0.98 * delta)
    law = working_law(prob, B)
    scores = {}

    def score(m):
        if m not in scores:
            alpha = count_level(m, B, delta)
            h, w = price(m)
            if not np.isfinite(h).all() or not np.isfinite(w).all() or (w < 0).any():
                raise ValueError("Invalid design summaries")
            scores[m] = (count_burden(N, m, alpha, law), list_burden(h, w, prob))
        return scores[m]

    lo, hi = -1, B + 1
    while hi - lo > 1:
        m = (lo + hi) // 2
        t, u = score(m)
        if t > u:
            lo = m
        else:
            hi = m
    # The last point on the left and first on the right bracket a minimum.
    candidates = [m for m in (lo, hi) if 0 <= m <= B]
    best = min(candidates, key=lambda m: (max(score(m)), m))
    score(B)
    return best, B, scores
