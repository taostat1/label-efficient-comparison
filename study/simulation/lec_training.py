"""Logistic training response and common-label bounds for the study.
The multidimensional checks require only this file, NumPy, SciPy and PyTorch.
Run check_equations.py for exhaustive examples with CPU arrays.
"""

from types import SimpleNamespace as NS
import math
import sys
import torch as th
import numpy as np

GRID = np.array([1.0e-5, 3.0e-5, 1.0e-4, 3.0e-4, 0.001, 0.003, 0.01, 0.1, 0.5, 1.0, 2.0])
COMPL = False
engine = sys.modules[__name__]


def ar(a, like):
    return th.as_tensor(a, device=like.device, dtype=like.dtype)


def diag(t):
    return t.diagonal(dim1=-2, dim2=-1)


def Diag(t):
    return th.diag_embed(t)


def sym(t):
    return 0.5 * (t + t.mT)


def row(t):
    return t.unsqueeze(-2)


def col(t):
    return t.unsqueeze(-1)


def mul(m, t):
    return (m @ col(t)).squeeze(-1)


def bs(t, e):
    return t.gather(-1, col(e)).squeeze(-1)


def span(B, n, dev):
    return th.eye(n, device=dev, dtype=th.float64)[None].expand(B, n, n)


def thin(M):
    return M.double() if COMPL else M.float()


def factor(K):
    j, inf = th.linalg.cholesky_ex(th.nan_to_num(thin(K)))
    return j, inf


def inv(K, fac=None, safe=False):
    B, n, _ = K.shape
    if fac is None:
        fac, info = factor(K)
    I = span(B, n, K.device)
    q = th.cholesky_solve(thin(I), fac).double()
    q = sym(q)
    rem = I - K @ q
    q = sym(q + q @ rem)
    if safe:
        rem = I - K @ q
        q = sym(q + q @ rem)
    return q


def inverse_gram(gram, d, safe=False):
    # G is PSD. Woodbury and residual correction on the unsymmetrized system.
    s = th.sqrt(d.clamp_min(0.0))
    C = col(s) * gram * row(s)
    diag(C).add_(1.0)
    ref = inv(C, safe=False)
    p = gram - gram @ (col(s) * ref * row(s)) @ gram
    p = sym(p)
    if safe:
        rem = gram - p - (gram * row(d)) @ p
        p = sym(p + rem - p @ (col(d) * rem))
    return p


def sec(x, v):
    exact = (th.sigmoid(x + v) - th.sigmoid(x)) / th.where(v == 0.0, 1.0, v)
    m = th.sigmoid(x + 0.5 * v)
    return th.where(v.abs() < 1.0e-5, m * (1.0 - m), exact)


def angle(u):
    a = th.zeros_like(u)
    b = abs(u)
    s = th.sigmoid(-b)
    c = b
    for _ in range(26):
        x = 0.5 * (a + b)
        z = th.sigmoid(x)
        ll = (z - s) < (x + c) * z * (1.0 - z)
        a = th.where(ll, x, a)
        b = th.where(ll, b, x)
    return -th.sign(u) * (0.5 * (a + b)) - u


class Lift:
    def __init__(self, d, f, enc, device="cuda"):
        self.d = d
        self.enc = enc
        self.dev = device
        self.x = th.as_tensor(d.raw[enc], device=device, dtype=th.float64)
        self.v = self.x[d.q].flatten(0, 1)
        self.s = ar(f.filled, self.x)
        self.yv = (1.0 + self.s[d.keys]) * 0.5
        self.unknown = th.as_tensor(f.a.s == 0, device=device)
        self.vleft = th.as_tensor(f.valid - d.P * d.r, device=device)
        self.sv = self.s[d.keys][self.vleft]
        self.indices = th.arange(d.r, device=device)
        self.f = f


def bracket(a, k, iters=2, discount=0.0, eps=1.0e-7, steps=16):
    radius = math.sqrt(0.279 / a.lam) + col(a.guard) + eps
    L = -radius - a.u
    H = radius - a.u
    L1, H1 = L, H
    grid = ar(np.linspace(0.0, 1.0, 49), a.u)
    for _ in range(iters):
        c = (th.minimum(sec(a.u, L), sec(a.u, H)) - 1.0e-8).clamp_min(0.0)
        c = th.where(a.left, c * discount, c)
        r = th.where(a.base < 0, H1, -L1)
        # v in the direction of the flip. With c>0 also allow the
        # opposite direction, where c <= secant whenever L<=v<=H.
        un = -a.base * a.u
        z = col(r) * grid
        dh = z[..., 1:]
        s = th.sigmoid(-col(un) - z)
        sl = th.minimum(s[..., :-1], s[..., 1:] + 0.25 * (dh - z[..., :-1]))
        fee = (dh * (sl + col(un.sigmoid()) + col(c) * dh)).amax(-1) + eps
        fee = th.where(a.left, fee, 0.0)
        fees = fee.topk(k + 1).values
        high = fees[..., :k].sum(-1, True) + eps
        alt = high - th.relu(fee - fees[:, k : k + 1])
        T = inverse_gram(a.G, c)
        u0 = diag(T) + eps
        A = (1.0 / u0 - c - eps).clamp_min(0.0)
        R = th.sqrt(u0 * high) + eps
        L = th.maximum(L, -R)
        H = th.minimum(H, R)
        L1 = th.maximum(L1, -R)
        H1 = th.minimum(H1, R)
        if steps:
            bound = th.stack([high.expand_as(L), high.expand_as(L), alt, alt])
            direction = ar([-1.0, 1.0, -1.0, 1.0], L)[:, None, None]
            flip = ar([0.0, 0.0, 1.0, 1.0], L)[:, None, None]
            h = th.stack([-L, H, -L1, H1])
            l = 0.0 * h
            for j in range(steps):
                z = 0.5 * (l + h)
                lhs = z * (
                    A * z + direction * ((a.u + direction * z).sigmoid() - a.p + flip * a.base)
                )
                v = lhs <= bound
                l = th.where(v, z, l)
                h = th.where(v, h, z)
            L, H, L1, H1 = direction * (h + eps)
    return L, H, L1, H1


def unchanged(a, L, H, bins=58):
    ax = ar(np.geomspace(4.0e-5, 1.0, bins), L)
    v = th.cat([col(L) * ax.flip(-1), col(0.0 * L), col(H) * ax], -1)
    x = col(a.u)
    dd = col(a.D)
    m = col(a.m)
    left = v[..., :-1]
    right = v[..., 1:]
    s = sec(x, v)
    point = col(angle(a.u)).clamp(left, right)
    lo = dd - sec(x, point) - 1.0e-8
    hi = dd - th.minimum(s[..., :-1], s[..., 1:]) + 1.0e-8
    # r/t where t=v-m*r, and sign(g)*scalar r/v^2
    low = lo / (1.0 - m * lo)
    high = hi / (1.0 - m * hi)
    mid = (left + right) * 0.5
    ok = mid.abs() > 1.0e-4
    q = th.where(ok, (dd - sec(x, mid)) / mid, -0.5 * dd * col(1.0 - 2.0 * a.p))
    eps = 3.0e-7 + th.where(ok, (right - left) / 96.0, th.maximum(-left, right) / 48.0)
    zero = (left == 0.0) | (right == 0.0)
    v0 = th.minimum(lo / left, lo / right)
    v1 = th.minimum(hi / left, hi / right)
    u0 = th.maximum(lo / left, lo / right)
    u1 = th.maximum(hi / left, hi / right)
    qa = th.where(zero, q - eps, th.maximum(q - eps, th.minimum(v0, v1)))
    qb = th.where(zero, q + eps, th.minimum(q + eps, th.maximum(u0, u1)))
    gp = col(a.g) * th.where(col(a.g) >= 0, qb, qa)
    return NS(lo=low, hi=high, gp=gp, m=m, a=a, mingap=(1.0 - m * hi).amin(), qerr=(qa - qb).amax())


def radius(n, A, B):
    # r^2 A + r t B + r g <= t^2 c; maximize a quadratic over a bin.
    d = col(B) + 2.0 * n.gp * n.m
    t = col(A) + n.gp * n.m**2
    v = th.where(
        t < 0, (-0.5 * d / t).clamp(n.lo, n.hi), th.where(d + t * (n.lo + n.hi) >= 0, n.hi, n.lo)
    )
    return ((t * v + d) * v + n.gp).amax(-1) + 1.0e-11


def flipped(a, L, H, count=193):
    axis = ar(np.linspace(-16.0, 16.0, count), L)
    v = (axis - col(a.u)).clamp(col(L), col(H))
    v = th.cat([col(L), v, col(H)], -1)
    m = col(a.m)
    s = th.sigmoid(col(a.u) + v)
    r = col(-a.base) + col(a.D) * v - s + col(a.p)
    t = v - m * r
    inc = v[..., 1:] - v[..., :-1]
    second = th.minimum(s[..., 1:], 1.0 - s[..., :-1]).clamp_max(1.0 / (6.0 * math.sqrt(3.0)))
    rho = th.minimum(inc.square() * second / 8.0, s[..., 1:] - s[..., :-1]) + 1.0e-12
    h = H
    l = L
    for i in range(20):
        w = 0.5 * (l + h)
        pos = (1.0 - a.m * a.D) * w + a.m * ((a.u + w).sigmoid() - a.p + a.base) < 0.0
        l = th.where(pos, w, l)
        h = th.where(pos, h, w)
    j = (h + l) * 0.5 / a.m
    return NS(r=r, t=t, rho=rho, j=j, a=a)


def optimize(z, H, w, steps=16):
    a = z.a
    M = a.off
    u = M @ w
    k11 = diag(w)
    k12 = diag(u)
    k22 = (M * u).sum(-1)
    det = (k11 * k22 - k12 * k12).clamp_min(1.0e-18)
    d1 = k22 / det
    d2 = k11 / det
    d12 = -k12 / det
    r = z.r
    t = z.t
    x = r * (col(a.g) + col(H.A) * r + col(H.B) * t) - col(H.C) * t**2
    v1 = z.j
    v2 = th.zeros_like(v1)
    y = v1 * (a.g + H.A * v1)
    best = th.full_like(v1, th.inf)
    p = v1
    q = v2
    for j in range(steps):
        l = d1 * v1 + d12 * v2
        m = d2 * v2 + d12 * v1
        scores = x - 2.0 * col(l) * r - 2.0 * col(m) * t
        high, arg = scores.max(-1)
        val = high + l * v1 + m * v2
        p = th.where(val < best, l, p)
        q = th.where(val < best, m, q)
        best = th.minimum(best, val)
        a1 = bs(r, arg) - v1
        a2 = bs(t, arg) - v2
        d = bs(x, arg) - y
        gain = d - 2.0 * (l * a1 + m * a2)
        ss = 2.0 * (a1 * a1 * d1 + 2.0 * a1 * a2 * d12 + a2 * a2 * d2)
        frac = (gain / ss.clamp_min(1.0e-18)).clamp(0.0, 1.0)
        v1 = v1 + frac * a1
        v2 = v2 + frac * a2
        y = y + frac * d
    return p, q


def verify(z, H, P, T):
    a = z.a
    r = z.r
    t = z.t
    rho = z.rho
    A = col(H.A)
    B = col(H.B)
    C = col(H.C)
    m = col(a.m)
    g = col(a.g)
    P = col(P)
    T = col(T)
    base = r * (A * r + B * t + g - 2.0 * P) - t * (C * t + 2.0 * T)
    dr = th.diff(r)
    dt = th.diff(t)
    inter = th.relu(-0.25 * (dr * (A * dr + B * dt) - C * dt * dt))
    grad = th.abs(2.0 * A * r + B * t + g - 2.0 * P - m * (B * r - 2.0 * C * t - 2.0 * T))
    add = rho * th.maximum(grad[..., 1:], grad[..., :-1]) + rho**2 * th.relu(A - B * m - C * m * m)
    return (th.maximum(base[..., 1:], base[..., :-1]) + inter + add).amax(-1) + 1.0e-10


def mat(A, B, kind=0):
    if kind == 2:
        return A @ B
    if kind == 0:
        return (A.float() @ B.float()).double()
    x = A.float()
    y = B.float()
    z = (x @ y).double()
    return z + (x @ (B - y.double()).float() + (A - x.double()).float() @ y).double()


def choinv(H, polish=1):
    L, info = factor(H)
    I = span(len(H), H.size(1), H.device)
    q = sym(th.cholesky_solve(I.float(), L).double())
    for i in range(polish):
        w = I - H @ q
        q = sym(q + mat(q, w))
    return q


def refit(x, K, y, g, iterations=15):
    y = col(y)
    u = 0.0 * y
    a = 0.0 * y
    KF = K.float()
    gam = float(g)
    for i in range(iterations):
        p = u.sigmoid()
        R = p - y + gam * a
        m = (p * (1.0 - p)).clamp_min(1.0e-19)
        inv = 1.0 / m
        H = KF.clone()
        diag(H).add_(gam * inv.squeeze(-1).float())
        l, flag = th.linalg.cholesky_ex(H)
        d = th.cholesky_solve((R * inv).float(), l).double()
        dz = K @ d
        # Select first decreasing step among 1,1/2,... Every iterate is a permitted expansion.
        if i < 10:

            def f(b, z):
                return (th.logaddexp(0.0 * z, z) - y * z + 0.5 * gam * z * b).sum(-2, True)

            cost = f(a, u)
            step = th.ones_like(cost)
            for _ in range(4):
                bad = f(a - step * d, u - step * dz) > cost + 1.0e-11
                step = th.where(bad, 0.5 * step, step)
            a = a - step * d
            u = u - step * dz
        else:
            a = a - d
            u = u - dz
    return mul(x.mT, a.squeeze(-1))


def invg(G, d, quality=0):
    s = d.clamp_min(0.0).sqrt()
    A = col(s) * G * row(s)
    diag(A).add_(1.0)
    L, inf = factor(A)
    W = th.cholesky_solve((col(s) * G).float(), L).double()
    if quality == 0:
        return sym(G - mat(G * row(s), W))
    # Refine C^{-1} sqrt(D) G before forming P. High quality mode checks residual.
    R = col(s) * G - A @ W
    W += th.cholesky_solve(R.float(), L).double()
    P = sym(G - (G * row(s)) @ W)
    if quality >= 2:
        R = G - P - (G * row(d)) @ P
        P = sym(P + R - P @ (col(d) * R))
    return P


class Fast(Lift):
    def data(self, t, lis, external=None):
        self.t = t = th.as_tensor(t, device=self.dev)
        self.keys = (t[..., None] * self.d.r + self.indices).flatten(1)
        self.base = self.s[self.keys]
        self.left = self.unknown[self.keys]
        self.y = (1.0 + self.base) * 0.5
        self.X = self.x[t].flatten(1, 2)
        self.B, self.N = self.y.shape
        self.I = span(self.B, self.N, self.dev)
        self.K = self.X @ self.X.mT
        self.L = len(self.yv)
        self.lis = list(lis)
        self.betas = external
        return self

    def work(self, li, sign=1, precision=1):
        N = self.N
        gam = GRID[li] * N
        self.li = li
        self.lam = GRID[li]
        self.sign = sign
        beta = (
            self.betas[:, self.lis.index(li)]
            if self.betas is not None
            else refit(self.X, self.K, self.y, gam)
        )
        self.beta = beta
        self.u = u = mul(self.X, beta)
        self.p = p = u.sigmoid()
        self.D = D = p * (1.0 - p)
        self.z = z = beta @ self.v.mT
        self.loss = (th.logaddexp(z, th.zeros_like(z)) - z * self.yv).mean(-1)
        self.guard = (mul(self.X.mT, p - self.y) / gam + beta).norm(dim=-1) + 1.0e-9
        self.G = self.K / gam
        self.P = P = invg(self.G, D, precision)
        self.m = m = diag(P)
        self.off = P - Diag(m)
        self.fast_err = (P + (self.G * row(D)) @ P - self.G).abs().amax((1, 2))
        self.IW = self.I - col(D) * P
        grad = sign * ((z.sigmoid() - self.yv) @ self.v / self.L)
        self.g = mul(self.IW.mT, mul(self.X, grad)) / gam
        self.VC = None
        if sign > 0:
            if precision >= 2:
                C = self.v @ (self.X.mT @ self.IW) / gam
            else:
                C = mat(self.v, mat(self.X.mT, self.IW)) / gam
            w = th.where(z.abs() < 1.0e-6, 0.125, th.tanh(0.5 * z) / z * 0.25)
            self.Q = sym(mat(C.mT * row(w), C, 2 * int(precision > 1))) / self.L
        else:
            self.Q = 0.0
        return self


def Fchoose(
    a,
    k=16,
    weight=1.0,
    slope=1.0,
    mult=1.2,
    trials=6,
    steps=18,
    precision=1,
    iterations=2,
    bins=44,
    count=193,
    debug=False,
    refine=None,
):
    # The public envelope is calculated using the same equations as the reference version.
    old = engine.inverse_gram
    engine.inverse_gram = lambda G, d: invg(G, d, 0 if precision <= 1 else 2)
    try:
        L, H, L1, H1 = bracket(a, k, iters=iterations, eps=2.0e-4 if precision <= 1 else 1.0e-7)
    finally:
        engine.inverse_gram = old
    n = unchanged(a, L, H, bins)
    z = flipped(a, L1, H1, count)
    up = n.hi.amax(-1)
    low = n.lo.amin(-1)
    raw = 1.0 / (up - low).clamp_min(1.0e-6)
    w = (raw / raw.median(-1, True).values).pow(weight)
    bo = -w * (up + low) * slope
    off = a.off
    scale = (0.15 if a.sign > 0 else 0.03) * (0.0003 / a.lam) ** (1.3 if a.sign > 0 else 0.63)
    lo = th.full((a.B,), scale * 0.05, dtype=th.float64, device=a.dev)
    hi = lo * 200.0

    def trial(alpha, exact=False):
        A = col(alpha) * w
        B = col(alpha) * bo
        C = radius(n, A, B)
        H = Diag(A - 1.0e-9) + sym(col(B) * off) - mat(off * row(C), off, 2 if exact else 0) - a.Q
        H = sym(H)
        LL, info = factor(H)
        return NS(A=A, B=B, C=C, H=H, L=LL, info=info)

    for i in range(trials):
        mid = th.sqrt(lo * hi)
        q = trial(mid)
        hi = th.where(q.info == 0, mid, hi)
        lo = th.where(q.info == 0, lo, mid)
    alpha = hi * mult
    ob = trial(alpha, precision > 0)
    if not (ob.info == 0).all():
        for _ in range(5):
            alpha = th.where(ob.info == 0, alpha, alpha * 4.0)
            ob = trial(alpha, precision > 0)
            if (ob.info == 0).all():
                break
    if refine is not None:
        ob = refine(a, n, z, ob, precision)
    q = choinv(ob.H, polish=int(precision > 0))
    P, T = optimize(z, ob, q, steps)
    h = verify(z, ob, P, T)
    R = Diag(P) + col(T) * off
    # One inactive placeholder keeps the matrix checks well defined when
    # the entire batch is already in the cache. Its response row is zero.
    key = a.left.int().topk(max(1, a.left.sum(-1).max().item()))
    pick = key.indices
    active = key.values
    small = R.gather(1, col(pick).expand(-1, -1, a.N)) * col(active)
    tt = a.keys.gather(-1, pick)
    if precision:
        C = small @ q
        # Check the factorized inverse action. Use a final residual correction.
        E = small - C @ ob.H
        C = C + mat(E, q, 0)
        F = sym(C @ small.mT)
        res = E.abs().amax((1, 2))
        if precision > 1:
            Btest = th.linalg.cholesky_ex(ob.H, check_errors=False)[1]
            test = (a.I - ob.H @ q).abs().sum(-1).amax(-1)
            RR = small - C @ ob.H
            err = RR.abs().amax((1, 2))
            # Complete the square for the computed inverse action. A separate
            # Neumann bound controls the PSD remainder on <=k changed entries.
            invnorm = q.abs().sum(-1).amax(-1) / (1.0 - test).clamp_min(0.01)
            F = sym(F + RR @ C.mT)
            diag(F).add_(k * col(invnorm) * (RR.abs() + 1.0e-13).square().sum(-1))
            valid = (Btest == 0) & (test < 0.05) & (err < 2.0e-9) & (a.fast_err < 1.0e-7)
        else:
            valid = res < 1.0e-4
    else:
        F = sym(mat(mat(small, q), small.mT))
        valid = ob.info == 0
        res = valid
    h = h.gather(-1, pick) * active
    same = col(tt) == row(tt)
    # A padded row is already paid. Keep the inverse residual cushion only
    # on the active rows where a flip is possible.
    p = (h + (F * same).sum(-1)) * active
    F = F.masked_fill(same, 0.0)
    valid = (
        valid
        & (n.mingap > 0)
        & (n.qerr < 1.0e-7)
        & (a.guard < 2.0e-6)
        & (th.isfinite(p).all(-1))
        & (a.fast_err < 0.0001 if precision else a.fast_err < 1.0)
    )
    v = NS(
        key=tt,
        active=active,
        p=p,
        F=F,
        loss=a.loss.clone(),
        check=valid,
        z=a.z,
        guard=a.guard.clone(),
        f=a.f,
        sign=a.sign,
        alpha=alpha,
        res=res,
        gap=n.mingap,
        qerr=n.qerr,
    )
    v.pick = pick
    if debug:
        v.co = ob
        v.dual = q
        v.R = R
        v.dP = P
        v.dT = T
        v.phi = h
    return v


def improve(loops=8, inner=8, initial=0.11, momentum=0.10, price_power=0.0, crit=0.0):
    """Propose better row multipliers. Only the verified final constraints are used."""

    def evolve(a, n, z, H, precision):
        dtype = th.float32
        M = a.off.float()
        L = n.lo.float()
        U = n.hi.float()
        gm = n.gp.float()
        m = n.m.float()
        amp = H.A.float()
        width = U.amax(-1) - L.amin(-1)
        sa = amp
        sb = amp * width.clamp_min(0.00001)
        r = z.r.float()
        t = z.t.float()
        j = z.j.float()
        g = a.g.float()

        def slopes(A, B):
            b = col(B) + 2.0 * m * gm
            c = col(A) + m * m * gm
            v = th.where(c < 0.0, (-0.5 * b / c).clamp(L, U), th.where(b + c * (L + U) > 0, U, L))
            C, idx = ((v * c + b) * v + gm).max(-1)
            return C, bs(v, idx)

        def trial(A, B):
            C, w = slopes(A, B)
            Q = Diag(A - 1.0e-8) + sym(col(B) * M) - (M * row(C)) @ M
            if a.sign > 0:
                Q = Q - a.Q.float()
            h, check = th.linalg.cholesky_ex(sym(Q))
            Y = th.cholesky_solve(a.I.float(), h)
            V = M @ Y
            v0 = diag(Y)
            v1 = diag(V)
            v2 = (M * V).sum(-1)
            det = (v0 * v2 - v1 * v1).clamp_min(1.0e-16)
            d0 = v2 / det
            d1 = -v1 / det
            d2 = v0 / det
            x = r * (col(g) + col(A) * r + col(B) * t) - col(C) * t * t
            u = j
            v = th.zeros_like(j)
            h0 = j * j
            h1 = v
            h2 = v
            avg = j * (g + A * j)
            best = th.full_like(j, 1e10)
            p0 = u
            p1 = v
            for _ in range(inner):
                p = d0 * u + d1 * v
                q = d1 * u + d2 * v
                score, idx = (x - 2 * col(p) * r - 2 * col(q) * t).max(-1)
                val = score + p * u + q * v
                p0 = th.where(val < best, p, p0)
                p1 = th.where(val < best, q, p1)
                best = th.minimum(best, val)
                xx = bs(r, idx)
                yy = bs(t, idx)
                du = xx - u
                dv = yy - v
                diff = bs(x, idx) - avg
                gain = diff - 2 * (p * du + q * dv)
                step = (
                    0.5 * gain / (d0 * du**2 + 2 * d1 * du * dv + d2 * dv**2).clamp_min(1.0e-16)
                ).clamp(0.0, 1.0)
                u = u + step * du
                v = v + step * dv
                avg = avg + step * diff
                h0 = h0 + step * (xx * xx - h0)
                h1 = h1 + step * (xx * yy - h1)
                h2 = h2 + step * (yy * yy - h2)
            wt = a.left.float()
            if price_power:
                wt = wt * (th.relu(best) + 0.0003) ** price_power
            obj = (best * wt).sum(-1)
            W = Y * row(p0) + V.mT * row(p1)
            Z = M @ W
            ua = h0 * wt - (W**2 * row(wt)).sum(-1) - crit * v0
            ub = h1 * wt - (W * Z * row(wt)).sum(-1) - crit * v1
            uc = -h2 * wt + (Z**2 * row(wt)).sum(-1) + crit * v2
            da = sa * (ua + uc * w * w)
            db = sb * (ub + uc * w)
            size = th.maximum(da.abs(), db.abs()).amax(-1, True).clamp_min(1e-14)
            # Componentwise normalization, damped at high-gradient boundary.
            f1 = th.tanh(3 * da / size)
            f2 = th.tanh(3 * db / size)
            return obj, check == 0, f1, f2

        opta = H.A.float()
        optb = H.B.float()
        cost, _, da, db = trial(opta, optb)
        lr = th.full_like(col(cost), initial)
        for _ in range(loops):
            A = opta - lr * da * sa
            B = optb - lr * db * sb
            risk, good, dd, ee = trial(A, B)
            ok = good & (risk < cost)
            cost = th.where(ok, risk, cost)
            ok = col(ok)
            opta = th.where(ok, A, opta)
            optb = th.where(ok, B, optb)
            da = th.where(ok, dd + momentum * da, da)
            db = th.where(ok, ee + momentum * db, db)
            lr = lr * th.where(ok, 1.6, 0.50)
        A = opta.double()
        B = optb.double()
        C = radius(n, A, B)
        H1 = sym(
            Diag(A - 1.0e-9)
            + sym(col(B) * a.off)
            - mat(a.off * row(C), a.off, 2 if precision else 0)
            - a.Q
        )
        ch, info = factor(H1)
        ok = col(info == 0)
        return NS(
            A=th.where(ok, A, H.A),
            B=th.where(ok, B, H.B),
            C=th.where(ok, C, H.C),
            H=th.where(col(ok), H1, H.H),
        )

    return evolve


def decide_plane(a, rho=0.18, mode="train", outer=3, inner=6, report=False):
    assert a.sign == -1
    if rho <= 0.0:
        return th.zeros_like(a.loss)
    # Low-precision search only. Its output is a free parameter in Fenchel's inequality.
    Y = a.yv.float()
    z = a.z.float()
    X = a.X.float()
    P = a.IW.float()
    D = a.D.float()
    V = a.v.float()

    def R(t):
        return mul(P.mT, mul(X, t))

    def M(t):
        b = R(t)
        if mode in ("variable", "half"):
            b = b * a.left if mode == "variable" else b
            return mul(X.mT, mul(P, b))
        elif mode == "train":
            return t - mul(X.mT, D * b) / (a.N * a.lam)
        elif mode == "identity":
            return t
        else:
            raise KeyError(mode)

    def dot(p, q):
        return (p * q).sum(-1, True)

    s0 = z.sigmoid()
    b = (Y - s0) @ V / a.L
    v = M(b)
    dd = v @ V.mT
    sd = th.sqrt((s0 * (1.0 - s0) * dd.square()).mean(-1, True)).clamp_min(1.0e-12)
    C = rho / sd
    w = th.zeros_like(b)
    step = th.zeros_like(b)
    for j in range(outer):
        pred = z + w @ V.mT
        s = pred.sigmoid()
        d = s * (1.0 - s)
        r = ((Y - s) @ V) * (C / a.L) - step
        t = M(r)
        pp = r
        qq = t
        inn = dot(r, t)
        delta = th.zeros_like(r)
        for _ in range(inner):
            grad = pp + (C / a.L) * ((d * (qq @ V.mT)) @ V)
            eta = (inn / dot(grad, qq).clamp_min(1.0e-24)).clamp(0.0, 1.0)
            delta = delta + eta * pp
            r = r - eta * grad
            t = M(r)
            new = dot(r, t).clamp_min(0.0)
            ratio = (new / inn.clamp_min(1.0e-24)).clamp(0.0, 100.0)
            pp = r + ratio * pp
            qq = t + ratio * qq
            inn = new
        step = step + delta * (0.76 if j == 0 else 1.0)
        w = M(step)
    w = th.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0).double()
    new = a.z + w @ a.v.mT
    q = new.sigmoid()
    # For y in {0,1}, -loss(z') <= (y-q)*z' + q log q + (1-q) log(1-q).
    gd = (a.yv - q) @ a.v / a.L

    def f(x):
        return th.logaddexp(x, th.zeros_like(x))

    cost = (q * (new - a.z) + f(a.z) - f(new)).mean(-1).clamp_min(0.0)
    use = (cost < 0.045) & (new.abs().amax(-1) < 150.0)
    a.g = th.where(col(use), mul(a.IW.mT, mul(a.X, gd)) / (a.N * a.lam), a.g)
    amount = th.where(use, cost, 0.0)
    a.loss = a.loss - amount
    return amount


def empirical_max(f, enc, li, s):
    d = f.d
    if s < 0:
        return 0.0
    x = d.raw[enc][d.q].reshape(len(d.keys), -1)
    gram = x.T @ x / len(x)
    # Bound mean positive and negative scores by the second moment of the logits.
    vmax = math.sqrt(float(np.linalg.eigvalsh(gram)[-1]) + 2.0e-11)
    return np.logaddexp(0.0, vmax * math.sqrt(0.279 / GRID[li])) + 1.0e-8


def usage(t, terms):
    # cost per error is a convex and increasing function of the number of errors
    # in all slots *other* than the focal training slot.
    # normalize derivative at t=3
    return terms[:, 0, None] * 3.0 * (t[None, :] / 3.0) ** terms[:, 1, None]


def ladders(a, v, k, sm, kprev=0):
    d = a.d
    p = v.p + v.active * (1.0e-9 + 1.0e-10 * k)
    F = th.relu(v.F)
    u = v.pick // d.r
    same = col(u) == row(u)
    # Only coordinates still unknown in each slot are considered here.
    count = (same & row(v.active.bool())).sum(-1).clamp_min(1)
    # S_j pads a row by zeros. A design with few missing positions
    # legitimately has fewer available interactions than the error limit.
    w = min(k - 1, d.r - 1, F.shape[-1])
    within = (F * same).topk(w, -1).values
    within = th.nn.functional.pad(within.cumsum(-1), (1, 0))
    take = min(k - 1, F.shape[-1])
    cross = (F * (~same)).topk(take, -1).values
    if take < k - 1:
        cross = th.nn.functional.pad(cross, (0, k - 1 - take))
    cross = th.nn.functional.pad(cross.cumsum(-1), (1, 0))
    # At most k errors total, l in other slots, up to k-l errors
    # in the focal slot, >=1. Levels are shared by all errors in the design.
    lt = th.arange(k, device=p.device)
    withinmax = (k - 1 - lt).clamp_max(w)
    price = col(p) + within[..., withinmax] + cross
    eligible = lt + col(count) > kprev
    price = th.where(eligible, price, -th.inf)
    return price


class Penalize:
    def __init__(self, f, op, ks, terms, head=None):
        self.f = f
        self.op = op
        self.ks = ks
        self.terms = terms
        self.cap = empirical_max(f, *op)
        self.head = head or (0.32 if op[2] > 0 else 0.65)
        self.K = self.cap + self.head
        q = usage(np.arange(max(ks)), terms)
        self.charge = th.as_tensor(q, device=getattr(f, "device", "cuda"), dtype=th.float64)
        self.tot = th.zeros(
            (len(q), f.d.P * f.d.r), device=getattr(f, "device", "cuda"), dtype=th.float64
        )
        self.missed = 0
        self.count = 0
        self.drift = 0.0
        self.mingap = 1.0
        self.log = 0.0
        self.loss = 0.0
        self.offer = None

    def add(self, a, v, k, prev=0):
        d = self.f.d
        t = ladders(a, v, k, None, prev)
        if not prev:
            self.cover = th.ones_like(v.check)
            self.offer = t
        else:
            self.offer = th.maximum(
                th.nn.functional.pad(self.offer, (0, k - prev), value=-th.inf), t
            )
        self.cover &= v.check
        self.drift = max(self.drift, float(v.guard.max()))
        self.mingap = min(self.mingap, float(v.gap))
        if k != max(self.ks):
            return
        self.cover &= (
            th.isfinite(self.offer).all((1, 2)) & th.isfinite(v.loss) & th.isfinite(v.guard)
        )
        anchor = th.where(
            self.cover,
            (v.sign * v.loss + v.guard + 1.0e-7).clamp(-1.0, self.cap),
            th.full_like(v.loss, self.cap),
        )
        self.missed += int((~self.cover).sum())
        self.count += len(anchor)
        self.log += float(th.log(self.K - anchor).sum())
        self.loss += float(anchor.sum())
        for i in range(0, len(self.terms), 4):
            cost = self.charge[i : i + 4, None, None, :]
            deltas = th.relu((self.offer[None] - cost).amax(-1))
            upper = th.minimum(
                deltas.topk(min(k, deltas.shape[-1]), -1).values.sum(-1), (self.cap - anchor)[None]
            )
            den = (self.K - anchor)[None]
            slope = th.where(upper < 1.0e-10, 1.0 / (den - upper), -th.log1p(-upper / den) / upper)
            fee = th.where(self.cover[None, :, None], deltas * col(slope), 0.0)
            self.tot[i : i + 4].scatter_add_(
                1, v.key.flatten()[None].expand(len(cost), -1), fee.flatten(1)
            )

    def data(self):
        return NS(
            cap=self.cap,
            k=max(self.ks),
            K=self.K,
            terms=self.terms,
            fees=self.tot[:, self.f.train].cpu().numpy(),
            n=self.count,
            base=self.log,
            loss=self.loss / self.count,
            failed=self.missed,
            drift=self.drift,
            mingap=self.mingap,
            arm=np.array(self.op),
        )


def ladder_merge(vs, d, k_grid):
    prev = 0
    for k, v in zip(k_grid, vs):
        q = ladders(NS(d=d), v, k, None, kprev=prev)
        if not prev:
            offer = q
        else:
            offer = th.maximum(th.nn.functional.pad(offer, (0, k - prev), value=-th.inf), q)
        prev = k
    return offer


def shared(vs, d, k_grid, tau, top=24, anchor=-1):
    v = vs[anchor]
    slot = v.pick // d.r
    others = (col(slot) != row(slot)) & col(v.active.bool()) & row(v.active.bool())
    # Subtract exactly these ordered cross-slot interactions from the proof at every level.
    # The positive table is restored after accumulating the common likelihood.
    T = th.relu(v.F.masked_fill(~others, 0.0) - tau)
    size = min(top, v.F.size(-1))
    val, ix = T.topk(size, -1)
    right = row(v.key).expand_as(v.F).gather(-1, ix)
    for g in vs:
        g.F.scatter_add_(2, ix, -val)
    D = ladder_merge(vs, d, k_grid)
    for g in vs:
        g.F.scatter_add_(2, ix, val)
    return D, val, right


class Link(Penalize):
    def __init__(self, f, op, ks, terms, head=None, top=96, anchor=-1, max_m=75, tau=0.0):
        super().__init__(f, op, ks, terms, head)
        self.top = top
        self.anchor = anchor
        self.tau = tau
        self.max_m = max_m
        self.graph = th.zeros((f.n, f.n), device=getattr(f, "device", "cuda"), dtype=th.float64)
        self.back = th.zeros_like(self.tot, dtype=th.long)[0]
        self.back[f.train] = th.arange(f.n, device=getattr(f, "device", "cuda"))
        self.old = self.tot.clone()
        self.events = 0

    def feed(self, a, vs):
        f = self.f
        d = f.d
        v = vs[-1]
        k = self.ks[-1]
        guard = th.stack([q.check for q in vs], -1).all(-1)
        self.drift = max(self.drift, float(v.guard.max()))
        self.mingap = min(self.mingap, min(float(q.gap) for q in vs))
        prev = ladder_merge(vs, d, self.ks)
        new, C, right = shared(vs, d, self.ks, self.tau, self.top, self.anchor)
        guard &= (
            th.isfinite(prev).all((1, 2))
            & th.isfinite(new).all((1, 2))
            & th.isfinite(C).all((1, 2))
        )
        guard &= th.isfinite(v.loss) & th.isfinite(v.guard)
        # A global fallback has no interactions. Mask before multiplying by
        # the chord slope, since zero times a discarded NaN is still NaN.
        prev = th.where(guard[:, None, None], prev, 0.0)
        new = th.where(guard[:, None, None], new, 0.0)
        C = th.where(guard[:, None, None], C, 0.0)
        anchor = th.where(
            guard,
            (v.sign * v.loss + v.guard + 1.0e-7).clamp(-1.0, self.cap),
            th.full_like(v.loss, self.cap),
        )
        self.missed += int((~guard).sum())
        self.count += len(anchor)
        self.log += float(th.log(self.K - anchor).sum())
        self.loss += float(anchor.sum())
        flat = self.back[v.key.flatten()]
        J = self.back[right]
        I = col(self.back[v.key])
        both = I * self.f.n + J
        for i in range(0, len(self.terms), 4):
            q = self.charge[i : i + 4, None, None, :]
            gross = th.relu((prev[None] - q).amax(-1)) * v.active[None]
            net = th.relu((new[None] - q).amax(-1)) * v.active[None]
            limit = th.minimum(
                gross.topk(min(k, gross.shape[-1]), -1).values.sum(-1), (self.cap - anchor)[None]
            )
            den = (self.K - anchor)[None]
            slope = th.where(limit < 1.0e-10, 1.0 / (den - limit), -th.log1p(-limit / den) / limit)
            scale = th.where(guard[None], slope, 0.0)
            self.tot[i : i + 4].scatter_add_(
                1, v.key.flatten()[None].expand(len(q), -1), (net * col(scale)).flatten(1)
            )
            self.old[i : i + 4].scatter_add_(
                1, v.key.flatten()[None].expand(len(q), -1), (gross * col(scale)).flatten(1)
            )
            if i == 0:
                # For a menu of trial charges the base slope is for the first entry only.
                # Final evidence uses one prechosen charge schedule.
                val = scale[0, :, None, None] * C
                self.graph.view(-1).scatter_add_(0, both.flatten(), val.flatten())

    def data(self):
        x = super().data()
        x.before = self.old[:, self.f.train].cpu().numpy()
        x.linear = x.fees
        # Each row can be multiplied by at most m active columns on the *entire pool*.
        # Keep both sets of charges. For the same chord and the same tier
        # schedule, either bound applies to the whole contribution of one
        # focal label after pooling (Appendix C).
        x.use_m = self.max_m
        x.pairs = (
            th.cat(
                [
                    self.graph[i : i + 768].topk(self.max_m, -1).values
                    for i in range(0, self.f.n, 768)
                ],
                0,
            )
            .cpu()
            .numpy()
        )
        x.fees = x.linear + x.pairs.sum(1)[None]
        x.edge = self.top
        return x
