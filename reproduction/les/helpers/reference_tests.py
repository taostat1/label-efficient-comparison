"""Alternative orderings, common all-pairs test.
Sampling weights use only public data and labels purchased by the procedure.
"""

import numba
import numpy as np
from scipy.special import expit
from scipy.spatial.distance import pdist, squareform

GUARD = 2.5e-5


def cols(objects, r):
    return (np.asarray(objects)[:, None] * r + np.arange(r)).ravel()


def proposals(w, known, folds, r, *, common=None):
    n, L = w.shape
    u = np.zeros_like(w)
    av = np.zeros(L)
    for tr, te in folds:
        ix = cols(te, r)
        u[:, ix] = -2.0 * len(ix) * len(folds) * w[:, ix]
        av[ix] = np.tile(
            known[cols(tr, r)].reshape(len(tr), r).sum(0) / (len(tr) + 1.0), len(te)
        )
    soft = np.logaddexp(0.0, u)
    p = expit(u)
    if common is not None:
        av = common.copy()
        p[:] = 0.5 * (1 + common)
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


def baseline(s, g, delta, read, rng, kind, update=None):
    H, N = s.D.shape
    i, j = np.where(~np.eye(H, dtype=bool))
    known = s.paid.copy()
    y = np.zeros(N)
    mu = s.mu.copy()
    alpha = delta / (H - 1)
    goal = -np.log(alpha) + 1e-10
    left = np.arange(N)
    base = s.c[i] - s.c[j]
    radius = squareform(pdist(s.D, "cityblock"))[i, j]
    logE = np.zeros(len(i))
    R = logE.copy()
    S = logE.copy()
    done = np.zeros(len(i), bool)
    refresh_at = s.opening
    rem = 1.0
    first = True
    while len(left):
        if not first:
            mu[s.ix] = update(y)
            mu[known != 0] = known[known != 0]
            scores, _ = proposals(s.W, known, s.folds, 1, common=mu)
            refresh_at = 2 * refresh_at + s.opening
        else:
            scores = s.shared[0]
            first = False
        m = mu[s.ix[left]]
        w = s.D[:, left]
        a = w @ m
        predicted = base + a[i] - a[j]
        raw = scores[kind][s.ix[left]]
        q = rem * (raw / raw.sum())
        assert np.all(q > 0) and np.isfinite(q).all()
        order = np.argsort(rng.exponential(size=len(q)) / q, kind="stable")
        scale = 1.0 / q
        sd = np.sqrt(np.maximum(1.0 - m * m, 0.01))
        var = squareform(pdist(w * sd * np.sqrt(scale), "sqeuclidean"))[i, j]
        # Absolute range is updated only at predictor refits.
        worst = np.empty(len(i))
        for k in range(0, len(i), 32):
            sl = slice(k, k + 32)
            d = w[i[sl]] - w[j[sl]]
            worst[sl] = np.max((abs(d) - d * m) * scale, axis=1)
        batch = (
            min(len(order), 64 * ((refresh_at + 63) // 64) - (N - len(left)))
            if update is not None
            else len(order)
        )
        for z in order[:batch]:
            done |= (base + radius + GUARD + 1.0e-10 <= g) | (logE >= goal)
            ready = np.flatnonzero(done.reshape(H, H - 1).all(1))
            if len(ready):
                return int(ready[0]), [(0, int(ready[0]))], False
            md = (g - GUARD - predicted) / max(rem, 1.0e-16)
            cap = np.maximum(worst - md, 1.0e-8)
            bet = (12.0 * np.maximum(md, 0.0) + R) / np.maximum(
                1.0e-10, 12.0 * (np.maximum(var, 0.0) / max(rem, 1.0e-16) + md * md) + S
            )
            eta = np.minimum(0.94 / cap, np.maximum(0.004 / np.maximum(cap, 1.0), bet))
            d = w[i, z] - w[j, z]
            pos = left[z]
            ans = read(int(pos))
            y[pos] = ans
            known[s.ix[pos]] = ans
            inc = md - d * (ans - m[z]) / q[z]
            assert np.min(eta * inc) > -0.999999
            logE += np.log1p(eta * inc)
            R += inc
            S += inc**2
            var -= (d * sd[z]) ** 2 / q[z]
            radius -= abs(d)
            base += d * ans
            rem -= q[z]
            predicted += d * (ans - m[z])
            if rem <= 1.0e-15 and N - len(left) + batch != N:
                raise ArithmeticError("exhausted")
        left = np.delete(left, order[:batch])
    h = int(np.argmin(s.c + s.D @ y))
    return h, [(0, h)], True
