"""Population audit following nomination, with one optional revision.

All missing signs are oriented by their predictions, so +1 means correct.
Paid signs at entry and the final sample are handled by the calling design.
The only new labels this module can read are provided by buy(i).
"""

import numpy as np
from types import SimpleNamespace as NS
from math import sqrt
from .auto_limit import forecast_limit, count_level, choose_limit
from .joint import probabilities, stakes


def prepare(prob, idx, price, *, delta=0.05):
    """Create the population audit from unpaid forecasts and fixed design summaries.

    price(j) evaluates all loss margins g-a_b(j) and weights w_bi(j).
    The same set of public designs must be used throughout. No purchase
    callback or unknown signs enter this step. idx holds the rival ids.
    """
    if not 0 < delta < 1:
        raise ValueError("delta must lie in (0,1)")
    prob = np.asarray(prob, dtype=float)
    idx = np.asarray(idx, dtype=int)
    if (
        idx.ndim != 1
        or not len(idx)
        or np.any(idx < 0)
        or len(np.unique(idx)) != len(idx)
    ):
        raise ValueError("Expected distinct nonnegative rival ids.")
    if prob.ndim != 1 or not np.all((prob >= 0) & (prob <= 1)):
        raise ValueError("Expected probabilities of errors at the unpaid positions.")

    def values(j):
        h, w = price(j)
        h, w = np.asarray(h, dtype=float), np.asarray(w, dtype=float)
        if h.shape != idx.shape or w.shape != (len(idx), len(prob)):
            raise ValueError(
                "The loss rows must match the rivals and unpaid positions."
            )
        return h, w

    m, ceiling, scores = choose_limit(prob, values, delta)
    h, w = values(m)
    return NS(
        prob=prob, idx=idx, h=h, w=w, m=m, ceiling=ceiling, scores=scores, delta=delta
    )


def plan(x):
    """Use just the initial cost rows. h is the available loss margin."""
    N = len(x.prob)
    if np.any(x.h <= 0):
        raise ValueError("Nonpositive initial margin: use the independent fallback.")
    demand = x.w @ x.prob
    flag = demand - x.h > x.w.max(1) + 1.0e-12
    ranking = np.argsort(-x.prob, kind="stable")
    a = x.w * x.prob

    def cut(A):
        # Equal row order for the proposal, separately optimal for the lower bound.
        tail = np.column_stack((A[:, ::-1].cumsum(1)[:, ::-1], np.zeros(len(x.h))))
        burden = (tail / x.h[:, None]).max(0)
        return int(np.argmax(burden <= 1)), burden

    hit, load = cut(a[:, ranking])
    minimum, _ = cut(np.sort(a, axis=1)[:, ::-1])
    u = min(N, 8 * ((hit + 7) // 8)) if flag.any() else 0
    J = ranking[:u]
    b = int(np.argmax(np.where(flag, demand / x.h, -np.inf))) if u else -1
    weight = a[b, J]
    if u and weight.min() <= 0:
        weight = np.maximum(weight, max(1e-15, weight.max() * 1e-8))
    assert u == 0 or (u >= minimum and load[u] <= 1)
    return NS(J=J, u=u, b=b, weight=weight, lb=minimum, load=load[0], end=load[u])


def equations(c, d, mu, g, op, levels):
    live = c + abs(d).sum(axis=1) + 1.0e-9 > g
    if not live.any():
        return None
    c, d, op, levels = c[live], d[live], op[live], levels[live]
    q = probabilities(c, d, mu, g)
    eta = stakes(c, d, mu, g, q)
    z = eta[:, None] * d
    beta = (q + np.hypot(q + 2 * z * mu, 2 * z * np.sqrt(1 - mu * mu))) / 2
    den = beta.sum(1) + eta * (c - g)
    if not (np.all(beta > np.abs(z)) and np.all(den > 0) and np.all(q > 0)):
        raise ArithmeticError("Invalid audit probabilities, stakes or denominators.")
    return NS(
        c=c,
        d=d,
        mu=mu,
        op=op,
        q=q,
        beta=beta,
        z=z,
        eta=eta,
        den=den,
        upper=c + np.abs(d).sum(axis=1),
        bar=-np.log(levels) + 1.0e-9,
        g=g,
    )


def rows(h, w, prob, m, idx, revise, g=0.05, delta=0.05, neutral=False, *, count_alpha):
    """One count and one inequality per rival not settled by the count."""
    if m < 0 or np.any(h <= 0):
        raise ValueError("invalid count or margin")
    live = (
        (np.sort(w, axis=1)[:, -m:].sum(1) >= h - 1e-12)
        if m
        else np.zeros(len(h), bool)
    )
    W = np.vstack([np.ones(len(prob)) / (m + 1), w[live] / h[live, None]])
    v = np.sqrt(np.maximum(prob, 1.0e-10))
    mu = 1.0 - 2.0 * np.clip(v / (4.0 * (W @ v).max()), 1.0e-5, 0.4)
    if neutral:
        mu = np.zeros_like(mu)
    levels = np.r_[count_alpha, np.full(live.sum(), delta * (0.50 if revise else 0.74))]
    return equations(
        g / 2 * W.sum(axis=1), -g / 2 * W, mu, g, np.r_[-1, idx[live]], levels
    )


def priority_order(a, p, seed):
    """Race two independent exponential orders. Neither sees a label."""
    used = np.zeros(len(a.q), bool)
    rank = iter(
        np.argsort(
            np.random.default_rng(seed).exponential(size=len(a.q)) / a.q, kind="stable"
        )
    )
    coins = np.random.default_rng([*seed, 57262])
    prio = iter(
        p.J[
            np.argsort(
                np.random.default_rng([*seed, 57264]).exponential(size=p.u) / p.weight,
                kind="stable",
            )
        ]
    )
    weights = np.zeros(len(a.q))
    weights[p.J] = p.weight
    j = p.u
    den = p.weight.sum()
    while j:
        s = sqrt(j)
        i = next(
            k for k in (rank if coins.random() < 1 / (1 + s) else prio) if not used[k]
        )
        if j <= 4:
            den = weights[p.J[~used[p.J]]].sum()
        yield i, s * weights[i] / den
        if weights[i] > 0:
            j -= 1
            den -= weights[i]
        used[i] = True


def race(q, seed, retain, known):
    """Remove answers outside the list that were already bought."""
    values = np.random.default_rng(seed).exponential(size=len(known))
    return (
        i for i in np.argsort(values[retain] / q, kind="stable") if not known[retain[i]]
    )


def start(r, known, bank):
    active = np.array([bank.get(int(k), 0.0) != np.inf for k in r.op], dtype=bool)
    logE = np.array(
        [bank.get(int(k), 0.0) if v else np.inf for k, v in zip(r.op, active)]
    )
    ids = np.flatnonzero(known)
    val = r.d[:, ids] * known[ids]
    den = r.den - r.beta[:, ids].sum(1) + r.eta * val.sum(1)
    hi = r.upper + (val - abs(r.d[:, ids])).sum(1)
    return NS(live=active, E=logE, upper=hi, den=den, mass=r.q[known == 0].sum())


def audit(
    x,
    buy,
    make_bound,
    seed,
    *,
    g=0.05,
    delta=0.05,
    reserve=0.2,
    trace=None,
    neutral=False,
    limit=None,
):
    """One proposal, at most one change. All costs after the opening.
    If False, the caller buys the remaining labels and uses a fresh fallback.
    make_bound receives only the ordered list and its verified answers.
    Return fresh margins h and weights w in the original rival order and
    retained indices in ascending order. The count allowance is reduced
    by the number of mistakes in the list. For simulated bounds reserve
    at most .24*delta for each construction for any one rival. A separate
    .02*delta remains for completion. Exact bounds cost no error level.
    """
    if isinstance(seed, (int, np.integer)):
        seed = [int(seed)]
    if not (0 < reserve < 1 and 0 < delta < 1 and g > 0):
        raise ValueError("invalid inputs")
    if getattr(x, "delta", delta) != delta:
        raise ValueError("Use the same level as in preparation.")
    y = np.zeros(len(x.prob), dtype=np.int8)
    reads = []

    def reveal(i):
        if y[i]:
            raise RuntimeError("repeated question")
        ans = buy(int(i))
        if ans not in (-1, 1):
            raise ValueError("invalid sign")
        y[i] = ans
        reads.append(int(i))
        return y[i]

    fail = lambda: (False, reads)
    if limit is not None and limit <= 0:
        return fail()
    if not len(y):
        return fail()
    if np.any(x.h <= 0):
        return fail()
    # x is the output of the opening calculation, including the selected loss rows.
    m0 = int(x.m)
    alpha = count_level(m0, forecast_limit(x.prob, 0.98 * delta), delta)
    p = plan(x)
    old = rows(
        x.h, x.w, x.prob, m0, x.idx, bool(p.u), g, delta, neutral, count_alpha=alpha
    )
    if old is None:
        return True, reads
    r = old
    state = start(r, y, {})
    bar = np.log((np.exp(r.bar) - reserve) / (1.0 - reserve)) if p.u else r.bar
    errors = 0

    def check():
        state.live &= (state.E < bar) & (state.upper + 1e-9 > g)
        return not state.live.any()

    def one(i, glob, extra):
        nonlocal errors
        if (state.den[state.live] <= 0).any():
            raise ArithmeticError("nonpositive normalizer")
        ans = reveal(glob)
        errors += int(ans < 0)
        num = r.beta[:, i] - r.z[:, i] * ans
        q = r.q[i] / state.mass
        live = state.live
        # (q F + sqrt(j) r_i)/(q + sqrt(j) r_i)
        state.E[live] += np.log((num[live] / state.den[live] + extra) / (q + extra))
        state.upper += ans * r.d[:, i] - abs(r.d[:, i])
        state.den -= num
        state.mass -= r.q[i]
        if trace is not None:
            trace(len(reads), int(glob), int(ans), state.E.copy(), state.upper.copy())
        return check()

    if check():
        return True, reads
    if p.u:
        for i, extra in priority_order(r, p, seed):
            done = one(i, i, extra)
            if errors > m0:
                return fail()
            if done:
                return True, reads
            if limit is not None and len(reads) >= limit:
                return fail()
        if len(reads) == len(y):
            return fail()
        if not np.all(y[p.J]):
            raise ValueError("Missing a listed answer.")
        rr = make_bound(p.J, y[p.J].copy())
        if rr is None:
            return fail()
        paid_list = np.count_nonzero(y[p.J] < 0)
        retained = np.setdiff1d(np.arange(len(y)), p.J)
        if not np.array_equal(retained, rr.retained):
            raise ValueError(
                "The revision must retain every position outside the list."
            )
        if (
            rr.h.shape != x.h.shape
            or rr.w.shape != (len(x.h), len(retained))
            or not np.isfinite(rr.h).all()
            or not np.isfinite(rr.w).all()
            or (rr.w < 0).any()
        ):
            raise ValueError("Invalid revised margins or weights.")
        if (rr.h <= 0).any():
            return fail()
        bank = {int(j): np.inf for j in x.idx}
        bank.update(
            {
                int(j): np.logaddexp(np.log(reserve), np.log1p(-reserve) + z)
                if live
                else np.inf
                for j, z, live in zip(r.op, state.E, state.live)
            }
        )
        r = rows(
            rr.h,
            rr.w,
            x.prob[retained],
            m0 - paid_list,
            x.idx,
            True,
            g,
            delta,
            neutral,
            count_alpha=alpha,
        )
        if r is None:
            return True, reads
        state = start(r, y[retained], bank)
        bar = r.bar
        seed = [*seed, 57263]
    else:
        retained = np.arange(len(y))
    if check():
        return True, reads
    for i in race(r.q, seed, retained, y):
        done = one(i, retained[i], 0.0)
        if errors > m0:
            return fail()
        if done:
            return True, reads
        if limit is not None and len(reads) >= limit:
            return fail()
    return fail()
