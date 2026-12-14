"""Outward-rounded checker for one signed population loss.

Inputs are the stored binary floating point rows, interpreted exactly.
The Newton iterate and all proposed coefficients are untrusted. Arb encloses
the gradient, Gram solves, all scalar curve segments and the final quadratic.
This implementation is separate from the batched double-precision search.
"""

import math
from dataclasses import dataclass
import numpy as np
from scipy.special import expit
from scipy.linalg import solve
from flint import arb, arb_mat, ctx


def f(x):
    """Exact binary64 value or decimal string enclosed by a ball."""
    if isinstance(x, arb):
        return x
    return arb(x if isinstance(x, str) else float(x))


def sigmoid(x):
    return 1 / ((-x).exp() + 1)


def mat(x):
    return arb_mat(np.asarray(x, dtype=float).tolist())


def diag(v):
    m = arb_mat(len(v), len(v))
    for i, x in enumerate(v):
        m[i, i] = x
    return m


def sym(A):
    return (A + A.transpose()) * arb(".5")


def norm_rows(X):
    return (
        max(sum((X[i, j] ** 2 for j in range(X.ncols())), arb(0)).upper() for i in range(X.nrows()))
        .sqrt()
        .upper()
    )


def float_up(x):
    u = math.nextafter(float(f(x).upper()), math.inf)
    if not math.isfinite(u) or not (f(u) >= f(x).upper()):
        raise ArithmeticError("endpoint not outward")
    return u


def gridfit(x, y, lam):
    """An approximate dual iterate. No convergence assumption in the checker."""
    n = len(y)
    K = x @ x.T
    a = np.zeros(n)
    z = np.zeros(n)
    scale = n * float(lam)

    def obj(t, v):
        return np.logaddexp(0.0, (1.0 - 2 * y) * v).sum() + 0.5 * scale * (t @ v)

    for _ in range(54):
        p = expit(z)
        r = p - y + scale * a
        if np.max(np.abs(r)) < 2.0e-14:
            break
        d = np.maximum(p * (1.0 - p), 1.0e-15)
        change = solve(K + np.diag(scale / d), r / d, assume_a="pos")
        step = 1.0
        while step > 1.0e-8:
            b = a - step * change
            u = K @ b
            if obj(b, u) <= obj(a, z) + 1.0e-13 * n:
                break
            step /= 2.0
        a = b
        z = u
    return a


def secant(x, p, v, D):
    if v.is_zero():
        return D
    return (sigmoid(x + v) - p) / v


def hull0(u, D, m, d, L, H, bins):
    """Cover z/t and d*z/v^2 on complete intervals. No extremum search.
    For sigmoid, |S'(v)|<=1/(12 sqrt(3)), |(z/v^2)'|<=1/48.
    Intersect with global bounds before evaluating the monotone ratio.
    """
    p = sigmoid(u)
    k = 1 / (12 * arb(3).sqrt())
    ctr0 = -D * (1 - 2 * p) / 2
    one = arb(1)
    bounds = []
    for stop in (L, H):
        prev = arb(0)
        for j in range(1, bins + 1):
            v = stop * (j * j) / (bins * bins)
            mid = (v + prev) / 2
            rad = abs(v - prev) / 2
            S = secant(u, p, mid, D)
            q = (D - S) / mid if not mid.is_zero() else ctr0
            lo = (D - (S + k * rad).min(arb(".25"))).lower()
            hi = (D - (S - k * rad).max(arb(0))).upper()
            if not (1 - m * hi > 0):
                raise ArithmeticError("singular scalar ratio")
            left = (lo / (1 - m * lo)).lower()
            right = (hi / (1 - m * hi)).upper()
            upper = (d * q + abs(d) * rad / 48).min(abs(d) * k).upper()
            bounds.append((left, right, upper))
            prev = v
    return bounds


def cmin(parts, m, A, B):
    # A quadratic on the chord differs from its endpoint interpolation
    # by at most 1/4 times the negative part of the quadratic coefficient.
    def value(l, r, d):
        y = A + d * m * m
        z = B + 2 * d * m
        u = (y * l + z) * l + d
        v = (y * r + z) * r + d
        return (u.max(v) + (-y).max(arb(0)) * (r - l) ** 2 / 4).upper()

    return max(value(l, r, d) for l, r, d in parts)


def check1(u, D, m, d, b, A, B, C, p, q, L, H, bins):
    def quadratic(z, t):
        return A * z * z + B * z * t - C * t * t

    def point(v):
        z = -b + D * v - sigmoid(u + v) + sigmoid(u)
        t = v - m * z
        a = quadratic(z, t) + (d - 2 * p) * z - 2 * q * t
        grad = (2 * A * z + B * t + d - 2 * p) - m * (B * z - 2 * C * t - 2 * q)
        return z, t, a, abs(grad)

    z, t, v, w = point(L)
    rho = (H - L) ** 2 / (48 * bins * bins * arb(3).sqrt())
    curvature = quadratic(arb(1), -m).max(arb(0)) * rho**2
    high = None
    for j in range(1, bins + 1):
        Z, T, V, W = point(L + (H - L) * j / bins)
        upper = (
            v.max(V) + (-quadratic(Z - z, T - t)).max(arb(0)) / 4 + rho * w.max(W) + curvature
        ).upper()
        high = upper if high is None else max(upper, high)
        z, t, v, w = Z, T, V, W
    return high


def positive(H):
    """Sufficient check by interval congruence. Never trust floating Cholesky."""
    a = np.array([[float(x.mid()) for x in row] for row in H.tolist()])
    try:
        A = mat(np.linalg.inv(np.linalg.cholesky(0.5 * (a + a.T))))
    except np.linalg.LinAlgError:
        return None
    error = A * H * A.transpose() - diag([arb(1)] * len(a))
    bound = max(sum(abs(x) for x in r).upper() for r in error.tolist())
    if bound < 1:
        return bound
    return None


@dataclass
class Price:
    intercept: float
    weights: np.ndarray
    local: bool
    guard: float
    defect: float
    status: str

    def upper(self, errors):
        """Return a scalar rounded upwards, with the binary input prices paid once."""
        return float_up(
            f(self.intercept)
            + sum((f(x) for x, i in zip(self.weights, errors, strict=True) if i), arb(0))
        )


def check(
    x,
    b,
    w,
    y,
    penalty,
    direction=1,
    *,
    bits=128,
    unchanged=44,
    changed=192,
    cap_only=False,
    base=None,
    mask=None,
):
    """A signed loss bound c+w@e valid for every binary assignment.

    mask is True on occurrences that may change. Repeated occurrences are
    allowed. Inputs x and w contain one row per binary response.
    """
    x = np.asarray(x, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    b = np.asarray(b, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    L = len(w)
    if (
        n == 0
        or L == 0
        or x.ndim != 2
        or w.ndim != 2
        or x.shape[1] != w.shape[1]
        or not np.isfinite(x).all()
        or not np.isfinite(w).all()
        or b.shape != (n,)
        or y.shape != (L,)
        or not np.all(abs(b) == 1)
        or not np.all((y == 0) | (y == 1))
        or direction not in (-1, 1)
        or bits < 80
        or min(unchanged, changed) < 1
    ):
        raise ValueError("invalid design")
    y0 = (1 + b) / 2
    mask = np.ones(n, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    if mask.shape != (n,):
        raise ValueError("invalid occurrence mask")
    with ctx.workprec(bits):
        lam = f(penalty)
        if not (lam > 0):
            raise ValueError("positive penalty required")
        X = mat(x)
        R = (arb(".279") / lam).sqrt()
        xn = norm_rows(X)
        block = 128
        wn = max(norm_rows(mat(w[lo : lo + block])) for lo in range(0, L, block))
        cap = float_up((1 + (wn * R).exp()).log()) if direction > 0 else 0.0

        def fail(reason):
            return Price(cap, np.zeros(n), False, math.nan, math.nan, reason)

        if cap_only:
            return fail("cap requested")
        try:
            a = gridfit(x, y0, float(lam)) if base is None else np.asarray(base, dtype=float)
            if a.shape != (n,) or not np.isfinite(a).all():
                return fail("invalid iterate")
            at = mat(a[:, None])
            K = X * X.transpose()
            u = (K * at).entries()
            p = [sigmoid(t) for t in u]
            d0 = [t * (1 - t) for t in p]
            res = [abs(p[i] - f(y0[i]) + lam * n * f(a[i])) for i in range(n)]
            guard = (xn * sum(res) / (n * lam)).upper()
            H = diag([n * lam] * n) + diag(d0) * K
            J = H.inv()
            P = sym(K * J)
            # Sum exact enclosures in short blocks. No dense L-by-L diagonal.
            basis = X.transpose() * J
            theta = X.transpose() * at
            Q = arb_mat(n, n)
            loss = arb(0)
            linear = arb_mat(n, 1)
            for lo in range(0, L, block):
                W = mat(w[lo : lo + block])
                tags = y[lo : lo + block]
                U = (W * theta).entries()
                loss += sum(
                    (1 + ((1 - 2 * int(t)) * r).exp()).log() for r, t in zip(U, tags, strict=True)
                )
                grad = arb_mat(
                    [[direction * (sigmoid(r) - int(t)) / L] for r, t in zip(U, tags, strict=True)]
                )
                if direction > 0:
                    G = W * basis
                    linear += G.transpose() * grad
                    # The global 1/8 curvature covers any ball containing zero.
                    omega = [(r / 2).tanh() / (4 * r) if abs(r) > 0 else arb(".125") for r in U]
                    Q += G.transpose() * diag(omega) * G
                else:
                    linear += basis.transpose() * (W.transpose() * grad)
            a0 = (direction * loss / L + wn * guard).upper()
            Q = sym(Q) * (arb(1) / L)
            d = linear.entries()
            m = [P[i, i] for i in range(n)]
            M = P - diag(m)
            # Both the computed iterate and the true-table solution with the
            # same gradient residual lie in the enlarged ball.
            radius = (xn * (R + guard)).upper()
            low = [(-radius - r).lower() for r in u]
            high = [(radius - r).upper() for r in u]
            parts = [hull0(u[i], d0[i], m[i], d[i], low[i], high[i], unchanged) for i in range(n)]
            limbs = [(min(h[0] for h in row), max(h[1] for h in row)) for row in parts]
            A0 = [1 / (r - l + arb("1e-8")) for l, r in limbs]
            # The trial values are suggestions only. H and the scalar bounds
            # are rebuilt with interval operations for every accepted value.
            gain = max(
                1.0e-8, float(max([abs(d[i]).upper() + Q[i, i].abs_upper() for i in range(n)]))
            )
            for tune in (1.0, 4.0, 16.0, 64.0, 256.0, 0.25, 0.0625, 1024.0, 4096.0):
                A = [(f(tune * gain) * r).mid() for r in A0]
                B = [(-r * (l + h)).mid() for r, (l, h) in zip(A, limbs)]
                C = [cmin(s, v, a, t) for s, v, a, t in zip(parts, m, A, B)]
                Hx = diag(A) + sym(diag(B) * M) - M.transpose() * diag(C) * M - Q
                defect = positive(Hx)
                if defect is not None:
                    break
            else:
                return fail("no verified positive matrix")
            pp = [(-int(b[i]) * A[i] + d[i] / 2).mid() for i in range(n)]
            qq = [(-int(b[i]) * B[i] / 2).mid() for i in range(n)]
            Rx = diag(pp) + diag(qq) * M
            price = sym(Rx * Hx.inv() * Rx.transpose())
            val = []
            for i in range(n):
                if not mask[i]:
                    val.append(0.0)
                    continue
                h = check1(
                    u[i],
                    d0[i],
                    m[i],
                    d[i],
                    int(b[i]),
                    A[i],
                    B[i],
                    C[i],
                    pp[i],
                    qq[i],
                    low[i],
                    high[i],
                    changed,
                )
                total = (
                    h
                    + price[i, i]
                    + sum(price[i, j].max(arb(0)) for j in range(n) if j != i and mask[j])
                )
                val.append(float_up(total.max(arb(0))))
            return Price(
                float_up(a0), np.array(val), True, float_up(guard), float_up(defect), "local"
            )
        except (
            ArithmeticError,
            ValueError,
            ZeroDivisionError,
            OverflowError,
            np.linalg.LinAlgError,
        ) as e:
            return fail(type(e).__name__)
