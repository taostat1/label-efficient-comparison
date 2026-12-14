"""Common online audit for a pre-nominated model and its competitors. NumPy only.

Supply a certified affine upper bound c + D @ s on each directed loss gap.
prepare(columns, c, log_e, pending) returns positive normalized sampling weights
for the remaining columns and a nonnegative stake per row. It must not see future
draws or unknown answers. buy(i) returns the true sign (-1, +1) for one column.
Call the task-specific fallback if the first result is false. The input bounds
and error allocations must be established separately.
"""

import numpy as np


def audit(c, D, m, buy, prepare, rng, alpha, g=0.05, batch=28, limit=None, link=None):
    """link optionally converts risk evidence to a verified lower bound."""
    c = np.array(c, dtype=float, copy=True)
    D, m = np.asarray(D, float), np.asarray(m, float)
    alpha = np.broadcast_to(np.asarray(alpha, float), c.shape)
    if (
        c.ndim != 1
        or m.ndim != 1
        or D.shape != (len(c), len(m))
        or not all(np.all(np.isfinite(v)) for v in (D, c, m, g))
        or np.any(np.abs(m) > 1)
        or not np.all((0 < alpha) & (alpha < 1))
        or not isinstance(batch, (int, np.integer))
        or batch < 1
        or (limit is not None and (not isinstance(limit, (int, np.integer)) or limit < 0))
    ):
        raise ValueError("Invalid input to the signed audit")
    cap = len(m) if limit is None else min(len(m), limit)
    cut = np.where(c + np.abs(D).sum(1) + 1e-9 <= g, 0, -1)
    if link is not None:
        cut[:] = -1  # Initial exclusions already took account of the design uncertainty.
    wealth = np.zeros_like(c)
    keys = np.arange(len(m))
    purchases = []
    while (cut < 0).any() and len(purchases) < cap:
        q, eta = prepare(keys.copy(), c.copy(), wealth.copy(), cut < 0)
        q, eta = np.asarray(q, float), np.broadcast_to(np.asarray(eta, float), c.shape)
        if not (
            q.shape == keys.shape
            and np.all(q > 0)
            and abs(q.sum() - 1.0) < 1e-10
            and np.isfinite(eta).all()
            and np.all(eta >= 0)
        ):
            raise ValueError("Invalid purchase probabilities or stakes")
        shift = eta[:, None] * D[:, keys]
        beta = 0.5 * (q + np.hypot(q + 2 * shift * m[keys], 2 * shift * np.sqrt(1 - m[keys] ** 2)))
        norm = beta.sum(1) + eta * (c - g)
        worst = c + np.abs(D[:, keys]).sum(1)
        mass = q.sum()
        # One exponential order per batch. Reveal only its consumed prefix.
        draws = np.argsort(rng.exponential(size=len(keys)) / q, kind="stable")[
            : min(batch, cap - len(purchases))
        ]
        for j in draws:
            live = cut < 0
            if (norm[live] <= 0).any() or (mass <= 0):
                return False, purchases, cut
            i = int(keys[j])
            s = buy(i)
            if s not in (-1, 1):
                raise ValueError("A purchased sign must be -1 or +1")
            purchases.append((i, int(s)))
            numerator = beta[:, j] - shift[:, j] * s
            if (numerator[live] < 0).any():
                return False, purchases, cut
            with np.errstate(divide="ignore"):
                wealth[live] += np.log(numerator[live] / ((q[j] / mass) * norm[live]))
            c += D[:, i] * s
            worst += D[:, i] * s - np.abs(D[:, i])
            if link is None:
                done = (wealth >= -np.log(alpha) + 1e-9) | (worst + 1e-9 <= g)
            else:
                done = link(wealth, norm, eta, i, s, live, worst)
            norm -= numerator
            mass -= q[j]
            cut[live & done] = len(purchases)
            if (cut >= 0).all():
                return True, purchases, cut
        keys = np.delete(keys, draws)
    return bool((cut >= 0).all()), purchases, cut
