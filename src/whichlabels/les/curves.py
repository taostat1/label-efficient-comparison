"""One affine confidence curve per opponent, with feedback in the requested precision.
No oracle, test data, or realized full-table loss is an input. One paid answer
updates each comparison that was active before that draw.
"""

import numpy as np
from numba import njit
import math
from .soft import prices


@njit(cache=True, nogil=True)
def masses(D, mu, q, room, base, order):
    # Return the slope nu of the residual normalizer.
    m, n = D.shape
    L = len(order)
    plus = np.empty((L, m))
    minus = np.empty((L, m))
    sliced = np.empty((L, m))
    den = np.empty(m)
    rad = np.empty(m)
    slope = np.empty(m)
    for j in range(m):
        d = D[j]
        for t in range(L):
            sliced[t, j] = d[order[t]]
        w = np.abs(d) * 2.0
        T = w.sum() * 0.5
        rad[j] = T + base[j]
        if rad[j] <= 0.0:
            den[j] = 1.0
            slope[j] = 0.0
            for t in range(L):
                plus[t, j] = q[order[t]]
                minus[t, j] = q[order[t]]
            continue
        p = 0.5 * (np.sign(d) * mu + 1.0)
        a, u, r = prices(w, p, q, room[j])
        a = min(6.0 / max(T, 1.0e-18), 0.87 * a)
        slope[j] = 0.96 * a
        norm = -a * (T - base[j])
        for k in range(n):
            x = a * w[k]
            norm += 0.5 * (
                q[k] + x + math.sqrt((q[k] - x) ** 2 + 4.0 * q[k] * x * p[k])
            )
        den[j] = 0.04 + 0.96 * norm
        for t in range(L):
            k = order[t]
            x = a * w[k]
            M = 0.5 * (q[k] + x + math.sqrt((q[k] - x) ** 2 + 4.0 * q[k] * x * p[k]))
            plus[t, j] = 0.04 * q[k] + 0.96 * (M - max(2.0 * a * d[k], 0.0))
            minus[t, j] = 0.04 * q[k] + 0.96 * (M + min(2.0 * a * d[k], 0.0))
    return plus, minus, den, rad, sliced, slope


@njit(cache=True, nogil=True)
def advance(i, j, active, pi, val, pay, den, rad, sl, nu, A, B, U, lev, cap):
    closed = False
    for k in range(len(i)):
        if not active[k]:
            continue
        a = i[k]
        b = j[k]
        assert pi > 0.0 and den[k] > 0.0 and pay[k] > 0.0
        lam = nu[k] / den[k]
        A[a, b] += math.log(pay[k] / (pi * den[k])) - lam * cap[a]
        B[a, b] += lam
        rad[k] += sl[k] * val - abs(sl[k])
        bound = rad[k] + cap[a]
        if B[a, b] > 0:
            bound = min(bound, (lev[a, b] - A[a, b]) / B[a, b])
        U[a, b] = min(U[a, b], bound)
        den[k] -= pay[k]
        if U[a, b] <= cap[a]:
            active[k] = False
            closed = True
    return closed


def levels(rank, k, delta):
    return -np.log(delta * (0.98 * 0.78 * 0.22**rank + 0.02 / k)) + 1.0e-9
