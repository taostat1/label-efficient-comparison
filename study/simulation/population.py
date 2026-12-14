"""Finite-pool population benchmark with *exact* risk, including random refitting.

The two facts exploited here are scalar logistic score sufficiency and an exact
binomial law for agreement counts. The common audit and sampling law are the
same as in the general finite-plan and random-design benchmarks.
"""

from support import *
from scipy.special import comb
from math import comb as choose
from time import perf_counter

N = 8
P = 2048
TEST = 256
T = np.arange(N + 1)
CHOOSE = comb(N, T)
ROW, COL = np.indices((N + 1, N + 1))
TRI = comb(ROW, COL)


def coefficients(t):
    lo = np.full((N + 1, M), -20.0)
    hi = -lo
    for _ in range(58):
        theta = 0.5 * (lo + hi)
        low = expit(theta) + GRID * theta < T[:, None] / N
        lo = np.where(low, theta, lo)
        hi = np.where(low, hi, theta)
    theta = 0.5 * (lo + hi)
    assert np.max(abs(expit(theta) + GRID * theta - T[:, None] / N)) < 1.0e-12
    return np.logaddexp(0.0, theta)[None] - np.asarray(t)[:, None, None] * theta


def risk(F, p):
    p = p[:, None]
    mass = CHOOSE * p**T * (1.0 - p) ** (N - T)
    return np.einsum("kl,klj->kj", mass, F)


def restrict(F, L, U):
    # De Casteljau subdivision by upper and then lower endpoint.
    # First [0,U] then [L,U]. The case L=U=0 is constant.
    def left(t):
        x = t[:, None, None]
        return TRI * x**COL * (1.0 - x) ** np.maximum(0, ROW - COL)

    first = left(U) @ F
    new = 1.0 - np.divide(L, U, where=U > 0, out=np.zeros_like(U))
    return (left(new) @ first[:, ::-1])[:, ::-1]


def gap(F, leader, L, U):
    # Sum before bounding for two penalties of the same encoder.
    j, h = divmod(leader, M)
    B = restrict(F, L, U)
    top = B[j, :, h].max()
    out = top - B.min(axis=1)
    out[j] = (B[j, :, h, None] - B[j]).max(0)
    return out


def safe_region(F, center, leader, tol):
    k = len(center)
    j = leader // M
    low = 0.0
    high = 1.0
    for _ in range(28):
        r = 0.5 * (low + high)
        Z = gap(F, leader, np.maximum(center - r, 0.0), np.minimum(center + r, 1.0))
        if Z.max() <= tol - 1.0e-8:
            low = r
        else:
            high = r
    # With the nominee's interval frozen, enlarge each other encoder separately.
    lo = np.zeros(k) + low
    hi = np.ones(k)
    hi[j] = low
    for _ in range(27):
        r = 0.5 * (lo + hi)
        Z = gap(F, leader, np.maximum(center - r, 0.0), np.minimum(center + r, 1.0))
        ok = Z.max(1) <= tol - 1.0e-8
        lo = np.where(ok, r, lo)
        hi = np.where(ok, hi, r)
    L = np.maximum(0.0, center - lo)
    U = np.minimum(1.0, center + lo)
    assert gap(F, leader, L, U).max() <= tol - 9.0e-9
    return L, U


def model(index, level):
    r = seed(81, index)
    A = r.choice([-1, 1], size=P + TEST)
    V = r.random((3, P + TEST))
    Z = np.stack((A, A * np.where(V[1] < 0.25, -1, 1), A * np.where(V[2] < 0.10, -1, 1)))
    signs = A * np.where(V[0] < level, 1, -1)
    return Z, signs


def uniform(c, D, m, buy, rng, alpha, g):
    def prepare(cols, offset, weal, pending):
        v = D[np.ix_(pending, cols)]
        f = m[cols]
        q = np.full(len(cols), 1.0 / len(cols))
        bet = np.zeros(len(c))
        bet[pending] = policy.tilt(
            2.0 * np.abs(v), 0.5 * (1.0 + np.sign(v) * f), q, g - offset[pending] - v @ f
        )[0]
        return q, bet

    return policy.audit(c, D, m, buy, prepare, rng, alpha, g=g)


def one_pool(index, level, quick=False, once=False):
    Z, signs = model(index, level)
    paid = np.r_[np.arange(N), P + np.arange(TEST)]
    free = np.arange(N, P)
    acct = lambda: Book(signs, paid)
    ref = acct()
    out = []
    audit = []
    for k in (2, 3):
        # The test pool and final training sample are fully paid.
        # The remaining training answers enter only through a purchase.
        z = Z[:k].astype(float)
        test = (1.0 + z[:, P:] @ ref.s[P:] / TEST) / 2.0
        F = coefficients(test)
        pred = risk(F, test)
        a = int(pred.argmin())
        pred_s = (z[a // M, free] * (2.0 * test[a // M] - 1.0)).clip(-0.995, 0.995)
        u = 0.5 + z[:, :P] @ ref.s[:P] / (2.0 * P)
        W = z[:, free] / (2.0 * P)
        D = np.concatenate((W, -W))
        intervals = {}
        for g, delta in PROTOCOLS[:1] if quick else PROTOCOLS:
            if g not in intervals:
                intervals[g] = safe_region(F, test, a, g)
            L, U = intervals[g]
            c = g + np.r_[u - U, L - u]
            par = dict(target="pop", k=k, pool=index, agreement=level, g=g, delta=delta, pilot=N)

            def append(method, res, t, ok):
                h = a
                if not ok:
                    res.buy(free)
                    actual = 0.5 + z[:, :P] @ res.s[:P] / (2.0 * P)
                    h = int(risk(F, actual).argmin())
                record = res.close(np.arange(N))
                p = 0.5 + z[:, :P] @ signs[:P] / (2.0 * P)
                truth = risk(F, p).ravel()
                safe = (p >= L) & (p <= U)
                if safe.all():
                    assert truth[a] - truth.min() <= g
                out.append(
                    summarized(
                        par,
                        method,
                        record,
                        len(paid),
                        t,
                        a,
                        h,
                        truth,
                        not ok,
                        true_inside=int(safe.all()),
                        extra_test=TEST,
                        training=record["total"] - TEST,
                        radius=float(min(test[a // M] - L[a // M], U[a // M] - test[a // M])),
                    )
                )

            schedules = []
            if g == delta == 0.05:
                schedules += [("uniform", uniform)]
            if once:
                from budget_order import inspect
                from functools import partial

                schedules = [("once", partial(inspect, rule="quadratic"))]
            for method, call in schedules:
                account = acct()
                ok, spent, cut = check_affine(
                    c, D, pred_s, free, account, g, delta, seed(22, index, k), engine=call
                )
                assert account.count() == len(paid) + spent
                append(method, account, spent, ok)
            if g == delta == 0.05 and not once:
                account = acct()
                order = seed(22, index, k).exponential(size=len(free)).argsort(kind="stable")
                high = c + np.abs(D).sum(1)
                count = 0
                for i in order:
                    if high.max() + 1.0e-9 <= g:
                        break
                    high += D[:, i] * account.read(free[i]) - abs(D[:, i])
                    count += 1
                append("completion", account, count, bool(high.max() + 1.0e-9 <= g))
            if delta == 0.05:
                # Ex-post check with the actual frequencies, never used in constructing the region.
                p = 0.5 + z[:, :P] @ signs[:P] / (2.0 * P)
                gold = risk(F, p).ravel()
                for j in range(k):
                    audit.append(
                        dict(
                            **par,
                            encoder=j,
                            nomination=name(a),
                            test=test[j],
                            population=p[j],
                            lower=L[j],
                            upper=U[j],
                            eligible=int((gold <= gold.min() + g).sum()),
                            worst_bound=gap(F, a, L, U).max(),
                            best=name(gold.argmin()),
                            pre_loss=gold[a],
                            best_loss=gold.min(),
                            **{f"loss_{q}": w for q, w in enumerate(gold)},
                        )
                    )
    return out, audit
