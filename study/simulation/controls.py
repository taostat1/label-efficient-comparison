"""Finite-plan control policies. Every control pays for its own training union."""

from support import *


def proposals(w, known, folds, r):
    n, L = w.shape
    u = np.zeros_like(w)
    av = np.zeros(L)
    for tr, te in folds:
        ix = cols(te, r)
        u[:, ix] = -2.0 * len(ix) * len(folds) * w[:, ix]
        av[ix] = np.tile(known[cols(tr, r)].reshape(len(tr), r).sum(0) / (len(tr) + 1.0), len(te))
    soft = np.logaddexp(0.0, u)
    p = expit(u)
    out = np.zeros((3, L))
    for i in range(n - 1):
        j = slice(i + 1, None)
        pair = (p[i] + p[j]) * 0.5
        spread = abs(w[i] - w[j])
        a = soft[i] - soft[j]
        b = a + u[j] - u[i]
        scale = 2 * spread / np.maximum(abs(u[i] - u[j]), 1.0e-14)
        for q, f in zip(
            out,
            [
                spread * np.sqrt(np.maximum(0.01, 1.0 - av**2)),
                (soft[i] + soft[j] - pair * (u[i] + u[j])) * 0.5 * scale,
                ((1.0 - pair) * abs(a) + pair * abs(b)) * scale,
            ],
        ):
            f[:, known != 0] = 0.0
            mix = 0.9 * f / np.maximum(
                f.sum(1, keepdims=True), 1.0e-20
            ) + 0.1 * spread / np.maximum(spread.sum(1, keepdims=True), 1.0e-20)
            q += mix.sum(0)
    return dict(zip(("active_cv", "at", "ams"), out)), av


def run(c, w, mu, g, delta, keys, book, rng, offer=None):
    u = c + w @ book.s
    w = w[:, keys]
    mu = mu[keys]
    v = u + w @ mu
    n = len(c)
    i, j = np.where(~np.eye(n, dtype=bool))
    sd = np.sqrt(np.maximum(1.0 - mu**2, 0.01))
    r2 = squareform(pdist(w * sd, "cityblock"))
    gain = (g - GUARD - np.subtract.outer(v, v)) / np.maximum(1.0e-9, r2)
    np.fill_diagonal(gain, np.inf)
    h = int(gain.min(1).argmax())
    if offer is None:
        offset = g - GUARD - v[h] + v
        dist = r2[h]
        emphasis = np.clip((0.4 * dist + 1.0e-8) / np.maximum(offset, 0.001), 0.1, 1.0)
        score = (
            np.max(abs(w - w[h]) * emphasis[:, None], axis=0) + 0.025 * np.ptp(w, axis=0)
        ) * sd**0.8
    else:
        score = offer[keys]
    support = score > 0.0
    assert not np.any(np.ptp(w[:, ~support], axis=0))
    perm = np.flatnonzero(support)
    q = score / score.sum()
    seq = perm[np.argsort(rng.exponential(size=len(perm)) / q[perm], kind="stable")]
    N = len(seq)
    scale = 1.0 / np.maximum(q, 1.0e-18)
    worst = np.empty(len(i))
    for lo in range(0, len(i), 32):
        part = slice(lo, lo + 32)
        b = w[i[part]] - w[j[part]]
        worst[part] = np.max((abs(b) - b * mu) * scale, axis=1)
    var = squareform(pdist(w * sd * np.sqrt(scale), "sqeuclidean"))[i, j]
    base = u[i] - u[j]
    radii = squareform(pdist(w, "cityblock"))[i, j]
    forecast = v[i] - v[j]
    capital, R, S = [np.zeros_like(i, dtype=float) for _ in range(3)]
    done = np.zeros(len(i), bool)
    rem = 1.0
    need = np.log((n - 1) / delta)
    for t in range(N + 1):
        done |= (base + radii + GUARD + 1.0e-10 <= g) | (capital >= need + 1.0e-10)
        ready = np.flatnonzero(done.reshape(n, n - 1).all(1))
        if len(ready):
            return h, int(ready[0])
        if t == N:
            return h, -1
        b = seq[t]
        md = (g - GUARD - forecast) / max(rem, 1.0e-16)
        cap = np.maximum(worst - md, 1.0e-8)
        raw = (12.0 * np.maximum(md, 0.0) + R) / np.maximum(
            1.0e-10, 12.0 * (np.maximum(var, 0.0) / max(rem, 1.0e-16) + md**2) + S
        )
        eta = np.minimum(0.94 / cap, np.maximum(0.004 / np.maximum(cap, 1.0), raw))
        v0 = w[i, b] - w[j, b]
        s = book.read(keys[b])
        increment = md - v0 * (s - mu[b]) / q[b]
        assert np.min(eta * increment) > -0.999999
        capital += np.log1p(eta * increment)
        R += increment
        S += increment**2
        var -= (v0 * sd[b]) ** 2 / q[b]
        radii -= abs(v0)
        base += v0 * s
        rem -= q[b]
        forecast += v0 * (s - mu[b])
    raise AssertionError


def deterministic(c, w, keys, book, g):
    u = c + w @ book.s
    v = w[:, keys]
    bounds = np.subtract.outer(u, u) + squareform(pdist(v, "cityblock")) + GUARD
    np.fill_diagonal(bounds, 0.0)
    for i in np.argsort(-np.ptp(v, axis=0), kind="stable"):
        ok = np.flatnonzero(bounds.max(1) + 1.0e-10 <= g)
        if len(ok):
            return int(ok[0])
        diff = np.subtract.outer(v[:, i], v[:, i])
        bounds += diff * book.read(keys[i]) - abs(diff)
    return int(bounds.max(1).argmin())
