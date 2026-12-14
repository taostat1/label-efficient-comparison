"""Shared proposal for the one-nominee audit. Requires NumPy only.

Inputs are *already certified* affine rows c + D @ signs. See docs/ALGORITHM.md for
the distinction between predicting a missing answer and bounding its cost.
Only the current paid history enters the batch refresh. Nothing here looks
at the table of correct answers.
"""

import numpy as np
from joint_audit import audit


def tilt(w, p, q, margin, steps=8, damping=1.0):
    """Find a Bernoulli tilt that makes the projected adverse total near the null."""
    ratio = w / np.maximum(q, 1.0e-24)
    variance = (ratio * w * p * (1.0 - p)).sum(1)
    need = np.minimum(np.maximum(margin, 0.008 * w.sum(1)), 0.97 * (w * (1.0 - p)).sum(1))
    rate = need / np.maximum(variance, 1.0e-14)
    for step in range(steps + 1):
        if step == steps:
            rate = np.minimum(damping * rate, 1.0e6)
        t = rate[:, None] * ratio
        root = np.sqrt((t - 1.0) ** 2 + 4.0 * t * p)
        u = np.divide(2.0 * p, root + 1.0 - t, out=p.copy(), where=(root + 1.0 - t) > 1.0e-12)
        if step == steps:
            return rate, np.clip(u, p, 1.0 - 1.0e-10)
        gain = (w * (u - p)).sum(1)
        slope = (w * ratio * u * (1.0 - u) / np.maximum(1.0 - t * (1.0 - 2.0 * u), 0.001)).sum(1)
        rate = np.clip(rate + (need - gain) / np.maximum(slope, 1.0e-12), 0.30 * rate, 4.0 * rate)


def design(d, m, slack, rounds=5, demand=None):
    """Predict a shared order that improves the least informative comparisons."""
    x = np.abs(d)
    b = 2.0 * x
    p = 0.5 * (1.0 + np.sign(d) * m)
    sd = np.sqrt(1.0 - m * m)
    z = x * sd / np.maximum(np.maximum(slack, 0.10 * (x @ sd)), 0.0001)[:, None]
    if demand is not None:
        z *= np.sqrt(demand)[:, None]
    else:
        demand = np.ones(len(z))
    # Variance-based initial allocation for a mixture of difficult rows.
    sq = z * z
    r = np.maximum(sq.sum(1), 1.0e-14)
    r /= r.sum()
    for _ in range(12):
        score = sq @ (1.0 / np.maximum(np.sqrt(r @ sq), 1.0e-16))
        r *= np.sqrt(score / max(score.max(), 1.0e-14))
        r /= max(r.sum(), 1.0e-18)
    anchor = np.sqrt(r @ sq) + 0.025 * z.max(0) + 0.001 * x.max(0)
    if anchor.sum() == 0:
        return np.full(len(m), 1.0 / len(m))
    anchor /= anchor.sum()
    mask = (slack < (b * (1.0 - p)).sum(1)) & (demand > 0.0)
    if not mask.any():
        return anchor
    b, p, slack, demand = [v[mask] for v in (b, p, slack, demand)]
    r = z[mask].sum(1) ** 2
    if not np.any(r > 0):
        return anchor
    r /= r.sum()
    q = anchor.copy()
    for _ in range(rounds):
        _, u = tilt(b, p, q, slack, 6)
        kl = p * np.log(p / u) + (1.0 - p) * np.log((1.0 - p) / (1.0 - u))
        r *= np.clip(demand / np.maximum(kl @ q, 0.0001), 1.0e-8, 1.0e6) ** 0.75
        r /= r.sum()
        gain = r @ (kl / demand[:, None])
        q *= np.clip(np.sqrt(gain / max(gain @ q, 1.0e-19)), 0.3, 3.0)
        q /= q.sum()
    return 0.98 * q + 0.02 * anchor


def compare(c, D, m, buy, rng, alpha, g=0.05, batch=28, limit=None, initial=None, design_m=None):
    """One nominee vs all challengers. Supply buy(i) returning one sign in {-1,+1}.

    Provided the certified rows and error allocation are valid, choices of
    design_m and initial only affect power. Issue only on True. A False result
    leaves the task-specific fallback to the caller.
    """
    c, D, m = [np.asarray(x, float) for x in (c, D, m)]
    if c.ndim != 1 or m.ndim != 1 or D.shape != (len(c), len(m)):
        raise ValueError("Use one intercept per row and one prediction per unknown sign.")
    if np.any(np.abs(m) >= 1) or not all(np.isfinite(x).all() for x in (c, D, m)):
        raise ValueError("Use finite prices and sign means strictly between -1 and 1.")
    if not len(c) or not len(m):
        return audit(c, D, m, buy, None, rng, alpha, g, batch, limit)
    if design_m is None:
        design_m = m
    design_m = np.asarray(design_m, float)
    if design_m.shape != m.shape or not np.all(np.abs(design_m) < 1):
        raise ValueError("Use one initial prediction strictly between -1 and 1 per sign.")
    if initial is None:
        initial = design(D, design_m, g - c - D @ design_m)
    if (
        np.shape(initial) != m.shape
        or not np.all(np.isfinite(initial))
        or np.any(np.asarray(initial) < 0)
    ):
        raise ValueError("Invalid initial sample weights.")
    ref = np.maximum(np.asarray(initial, float), 1.0e-22)
    ref = ref / ref.sum()
    needed = -np.log(alpha) + 1.0e-9
    w = 2.0 * np.abs(D)
    p = (1.0 + np.sign(D) * m) * 0.5
    rate, u = tilt(w, p, ref, g - c - D @ m)
    priority = np.maximum(
        0.0002, (p * np.log(p / u) + (1.0 - p) * np.log((1.0 - p) / (1.0 - u))) @ ref
    )

    def prepare(columns, offset, log_e, pending):
        if len(columns) == len(m):
            return ref, rate
        live = np.flatnonzero(pending)
        demand = np.maximum(0.1, needed - log_e)[live]
        top = live[np.argsort(demand / priority[live])[::-1][:10]]
        dx = D[np.ix_(top, columns)]
        mu = m[columns]
        slack = g - offset[top] - dx @ mu
        q = design(dx, mu, slack, rounds=4, demand=np.maximum(0.1, needed - log_e)[top])
        q = 0.96 * q + 0.04 * ref[columns] / ref[columns].sum()
        used = np.ix_(live, columns)
        now = g - offset[live] - D[used] @ mu
        bets = np.zeros(len(c))
        bets[live] = tilt(w[used], p[used], q, now, 5, 0.92)[0]
        return q, bets

    return audit(c, D, m, buy, prepare, rng, alpha, g, batch, limit)
