"""One affine, fixed-plan selection rule. Every nonzero tolerance uses
the same allocation and a single test per ordered comparison.
The read callback alone discloses a validation response.
"""

import numpy as np
from scipy.spatial.distance import pdist, squareform
from .soft import bets


def allocation(D, sd, slack, debt):
    """Minimize the sum of the standardized second moments at the forecast."""
    V = np.abs(D) * sd
    h = np.maximum(slack, V.sum(axis=1) / np.sqrt(len(sd)))
    weights = debt / np.maximum(h, 1.0e-15) ** 2
    raw = np.sqrt(weights @ (V**2))
    if raw.sum() <= 0:
        return np.full(len(sd), 1.0 / len(sd))
    return 0.99 * raw / raw.sum() + 0.01 / len(sd)


def fixed(
    c,
    W,
    m,
    read,
    rng,
    g,
    predict,
    delta=0.05,
    *,
    block=128,
    top=1,
    rule="price",
    margin=2.5001e-5,
    observe=None,
):
    if not (0 < delta < 1 and margin > 0 and g > 0):
        raise ValueError(
            "Use positive g and margin, and a level strictly between zero and one."
        )
    cap = g - margin
    W = np.ascontiguousarray(W)
    n, N = W.shape
    base = c.copy()
    assert top == 1, "one nominee per batch"
    allocated = np.zeros(n, bool)
    levels = np.empty((n, n))
    E = np.zeros((n, n))
    done = np.eye(n, dtype=bool)
    paid = np.zeros(N)

    def level(v):
        return -np.log(delta * (0.98 * 0.78 * 0.22**v + 0.02 / n)) + 1.0e-9

    route = []
    prev = None
    while True:
        ids = np.flatnonzero(paid == 0)
        if not len(ids):
            return int((c + W @ paid).argmin()), route
        mu = predict(paid, ids).clip(-0.99999, 0.99999)
        sd = np.sqrt(np.maximum(0.01, 1 - mu * mu))
        w = W[:, ids]
        mean = base + w @ mu
        levels[~allocated] = level(allocated.sum() - allocated.astype(int))
        r = np.maximum(0.0, levels - E)
        r[done] = 0.0
        gap = cap - mean[:, None] + mean[None, :]
        scale = squareform(pdist(w * sd, "cityblock"))
        # Best possible single-rival variance from the forecast.
        cost = r * (scale / np.maximum(1.0e-15, gap)) ** 2
        cost[(gap <= 0) & (~done)] = np.inf
        rank = cost.max(1)
        nominees = np.lexsort((np.arange(n), mean, rank))[:top]
        a = int(nominees[0])
        if prev != a:
            route.append((N - len(ids), a))
            prev = a
        for x in nominees:
            if not allocated[x]:
                levels[x] = level(allocated.sum() - allocated.astype(int))
                allocated[x] = True
        ix = np.flatnonzero(~done[a])
        if not len(ix):
            return a, route
        debt = np.maximum(0.0, levels[a, ix] - E[a, ix])
        q = allocation(w[a] - w[ix], sd, gap[a, ix], debt)
        if rule == "uniform":
            q = np.full(len(ids), 1.0 / len(ids))
        if callable(rule):
            q = rule(ids, mu)
        assert np.min(q) > 0.0 and abs(q.sum() - 1.0) < 1.0e-10
        order = np.argsort(rng.exponential(size=len(ids)) / q, kind="stable")[:block]
        i, j = np.nonzero(~done[nominees])
        i = nominees[i]
        D = np.ascontiguousarray(w[i] - w[j])
        bound = base[i] - base[j] - cap
        pivot = np.maximum(0.0, gap[i, j])
        up, dn, norm, rad, sl = bets(D, mu, q, pivot, bound, order, 0.87, 0.04, 6.0)
        if observe is not None:
            observe(locals())
        exact = rad <= 0.0
        done[i[exact], j[exact]] = True
        active = ~exact
        if done.all(1).any():
            return int(np.flatnonzero(done.all(1))[0]), route
        mass = 1.0
        for t, k in enumerate(order):
            pos = int(ids[k])
            p = q[k] / mass
            s = read(pos)
            assert paid[pos] == 0 and abs(s) == 1.0
            paid[pos] = s
            pay = up[t] if s > 0 else dn[t]
            assert (pay[active] > 0.0).all() and (norm[active] > 0.0).all() and p > 0.0
            ej = (i[active], j[active])
            E[ej] += np.log(pay[active] / (p * norm[active]))
            rad += sl[t] * s - np.abs(sl[t])
            close = active & ((rad <= 0.0) | (E[i, j] >= levels[i, j]))
            done[i[close], j[close]] = True
            active[close] = False
            norm -= pay
            mass -= q[k]
            base += W[:, pos] * s
            if t + 1 == len(ids):
                return int((c + W @ paid).argmin()), route
            if close.any() and done.all(1).any():
                return int(np.flatnonzero(done.all(1))[0]), route
