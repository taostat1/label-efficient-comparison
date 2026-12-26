"""One-dimensional reverse KL projection.
Each observation is binary. p_i is the predicted probability of the adverse sign;
w_i = 2 |d_i| changes the gap when this sign replaces the favorable sign.
"""

import numpy as np, math, numba


@numba.njit(cache=True, nogil=True)
def prices(w, p, q, gap, iters=6):
    n = len(q)
    v = 0.0
    room = 0.0
    for i in range(n):
        v += w[i] * w[i] * p[i] * (1.0 - p[i]) / q[i]
        room += w[i] * (1.0 - p[i])
    # Solve sum w_i (v_i(t)-p_i) = gap.  v_i(t) is the minimizer in the dual game.
    goal = min(0.99999999 * room, max(0.0, gap))
    lo = 0.0
    hi = 1.0 / max(1.0e-18, room - goal)
    t = min(hi, goal / max(v, 1.0e-18))
    u = np.empty(n)
    for k in range(iters):
        total = 0.0
        slope = 0.0
        for i in range(n):
            x = t * w[i] / q[i]
            r = math.sqrt((1.0 - x) ** 2 + 4.0 * x * p[i])
            z = (
                p[i]
                if x == 0.0
                else (
                    2.0 * p[i] / (1.0 - x + r) if x < 1.0 else (x - 1.0 + r) / (2.0 * x)
                )
            )
            u[i] = z
            total += w[i] * (z - p[i])
            slope += w[i] ** 2 * (z * (1.0 - z)) / (q[i] * max(r, 1.0e-25))
        if k == iters - 1 or abs(total - goal) <= max(1.0e-14, 1.0e-7 * goal):
            break
        if total > goal:
            hi = t
        else:
            lo = t
        new = t + (goal - total) / max(slope, 1.0e-30)
        if new >= hi or new <= lo:
            t = math.sqrt(hi * lo) if lo > 0 and hi > lo * 5.0 else 0.5 * (hi + lo)
        else:
            t = new
    return t, u, total


@numba.njit(cache=True, nogil=True)
def bets(D, mu, q, gap, base, order, scale, reserve, cap):
    m, n = D.shape
    plus = np.empty((len(order), m))
    minus = np.empty_like(plus)
    sl = np.empty_like(plus)
    den = np.empty(m)
    rad = np.empty(m)
    for j in range(m):
        d = D[j]
        w = np.abs(d) * 2.0
        H = w.sum() * 0.5 - base[j]
        rad[j] = w.sum() * 0.5 + base[j]
        if rad[j] <= -1.0e-9:
            den[j] = 1.0
            for k in range(len(order)):
                plus[k, j] = q[order[k]]
                minus[k, j] = q[order[k]]
            continue
        p = 0.5 * (np.sign(d) * mu + 1.0)
        a, u, r = prices(w, p, q, gap[j])
        a = min(cap / max(w.sum() * 0.5, 1.0e-18), scale * a)
        norm = -a * H
        for i in range(n):
            x = a * w[i]
            M = 0.5 * (q[i] + x + math.sqrt((q[i] - x) ** 2 + 4.0 * q[i] * x * p[i]))
            norm += M
        den[j] = reserve + (1.0 - reserve) * norm
        for k in range(len(order)):
            i = order[k]
            x = a * w[i]
            M = 0.5 * (q[i] + x + math.sqrt((q[i] - x) ** 2 + 4.0 * q[i] * x * p[i]))
            plus[k, j] = reserve * q[i] + (1.0 - reserve) * (
                M - max(2.0 * a * d[i], 0.0)
            )
            minus[k, j] = reserve * q[i] + (1.0 - reserve) * (
                M + min(2.0 * a * d[i], 0.0)
            )

    return plus, minus, den, rad, D[:, order].T.copy()
