"""One probability vector for every comparison, priced for range and variance.

The inputs are certified affine rows, an auxiliary forecast and the tolerance.
Only the buy callback sees the answers. False means use the task's own fallback.
"""

import numpy as np
from joint_audit import audit


def plan(c, D, m, g=0.05, rule="envelope"):
    c, D, m = [np.asarray(x, float) for x in (c, D, m)]
    if (
        D.shape != (len(c), len(m))
        or not all(np.isfinite(x).all() for x in (c, D, m))
        or np.any(abs(m) >= 1.0)
    ):
        raise ValueError("Check inputs or clip forecasts to the open unit interval")
    w = abs(D)
    live = c + w.sum(1) + 1.0e-9 > g
    if not live.any() or not len(m):
        return np.ones(len(m)) / max(len(m), 1), np.zeros(len(c))
    target = g - c + w.sum(1)
    if (target[live] <= 1.0e-13).any():
        return None
    sd = np.sqrt(1.0 - m * m)
    v = w @ sd
    h = np.maximum.reduce([g - c - D @ m, (w * sd).max(1), np.full(len(c), 1.0e-14)])
    exposure = w / h[:, None]
    if rule == "exposure":
        z = exposure
    else:
        z = exposure * (1.0 + (v / h)[:, None] * sd)
    z = z[live]
    if rule in ("envelope", "exposure"):
        q = z.max(0)
    elif rule == "pooled":
        q = z.T @ z.sum(1)
    elif rule == "quadratic":
        q = np.sqrt((z * z).sum(0))
    else:
        raise ValueError(rule)
    q = np.maximum(q, q.mean() * 1.0e-12)
    q /= q.sum()
    # Exact null projection via bisection. A finite bracket is sufficient for validity.
    p = 0.5 * (1.0 + np.sign(D) * m)
    ratio = 2 * w / q
    lo = np.zeros(len(c))
    hi = 5 / np.maximum((2 * w).sum(1), 1.0e-14)
    for _ in range(33):
        eta = 0.5 * (lo + hi)
        x = eta[:, None] * ratio
        d = np.hypot(x - 1.0, 2 * np.sqrt(x * p))
        u = np.where(
            x > 1.0,
            (x - 1.0 + d) / np.maximum(2 * x, 1.0e-15),
            2 * p / np.maximum(1.0 - x + d, 1.0e-15),
        )
        low = (2 * w * u).sum(1) < target
        lo, hi = np.where(low, eta, lo), np.where(low, hi, eta)
    return q, np.where(live, 0.5 * (lo + hi), 0.0)


def inspect(c, D, m, buy, rng, alpha, g=0.05, limit=None, link=None, rule="envelope"):
    schedule = plan(c, D, m, g, rule=rule)
    if schedule is None:
        return False, [], np.full(len(c), -1)
    return audit(
        c,
        D,
        m,
        buy,
        lambda *args: schedule,
        rng,
        alpha,
        g=g,
        batch=max(1, len(m)),
        limit=limit,
        link=link,
    )
