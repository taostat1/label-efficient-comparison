"""Test the population audit against exactly computable risks.

Use two finite differences per training design in the scalar model. Conditional
on <=2 error occurrences the resulting quadratic equals the change in loss.
Every other design is covered by the binomial tail. Known signs and forecasts
are separated from the scoring table by the Book query interface.
"""

from population import *
from scipy.stats import binom
import itertools

COUNT = 32
J = 4096
TOL = 0.05
alpha = 0.049
mistakes = (0.002, 0.010, 0.030)
cases = (0.75, 0.9)


def generate(index, level, rate):
    R = seed(111, index)
    A = R.choice([-1, 1], size=P + TEST)
    rnd = R.random((4, P + TEST))
    Z = np.stack([A, A * np.where(rnd[1] < 0.25, -1, 1), A * np.where(rnd[2] < 0.1, -1, 1)])
    H = A * np.where(rnd[0] < level, 1, -1)
    answer = H * np.where(rnd[3] < rate, -1, 1)
    final = R.integers(P, size=N)
    return Z, H, answer, final


def groupindex(ix):
    # One sorting per draw bank. Maps ordered pairs to distinct label identities.
    i, j = np.triu_indices(N, 1)
    a = ix[:, i]
    b = ix[:, j]
    ok = (a != b) & (a >= 0) & (b >= 0)
    x = a[ok]
    y = b[ok]
    u = np.minimum(x, y)
    v = np.maximum(x, y)
    raw = u * P + v
    order = np.argsort(raw, kind="stable")
    first = np.r_[0, np.flatnonzero(np.diff(raw[order])) + 1]
    un = raw[order[first]]
    pair = (un // P, un % P)
    directed = np.r_[pair[0], pair[1]]
    idx = np.argsort(directed, kind="stable")
    bins = np.bincount(directed, minlength=P)
    row = directed[idx]
    col = np.arange(len(row)) - np.repeat(bins.cumsum() - bins, bins)
    return NS(
        ok=ok,
        i=i,
        j=j,
        order=order,
        first=first,
        idx=idx,
        row=row,
        col=col,
        unused=ix >= 0,
        repeated=ix[:, :, None] == ix[:, None, :],
        one=ix[ix >= 0],
        width=int(bins.max()),
        ix=ix,
    )


def combine(cost, bank):
    val = np.add.reduceat(cost[bank.order], bank.first)
    M = np.zeros((P, bank.width))
    M[bank.row, bank.col] = np.r_[val, val][bank.idx]
    return np.partition(M, -COUNT, axis=1)[:, -COUNT:].sum(1)


def records(ix, lead, grid, n, signed, bank):
    # The synthetic fits depend on the count of agreements only.
    seq = lead[ix]
    count = ((seq + 1) // 2).sum(1)
    a = grid[count]
    single = grid[count[:, None] - seq] - a[:, None]
    j2 = count[:, None, None] - seq[:, :, None] - seq[:, None, :]
    # Entries outside [0,N] have i=j and are discarded.
    pair = 0.5 * (grid[j2.clip(0, N)] - a[:, None, None] - single[:, :, None] - single[:, None, :])
    pair[:, T[:-1], T[:-1]] = 0.0
    same = bank.repeated
    single += (pair * same).sum(2)
    cross = pair.clip(min=0.0)
    cross[same] = 0.0
    cross *= bank.unused[:, None, :]
    linear = single.clip(min=0.0) * bank.unused
    gross = (single + cross.max(2)).clip(min=0.0) * bank.unused
    cap = max(0.0, float(max(grid)))
    K = cap + (0.32 if signed > 0 else 0.65)
    a = np.clip(a, -1.0, cap)
    limit = np.minimum(cap - a, np.partition(gross, -2, axis=1)[:, -2:].sum(1))
    d = np.divide(-np.log1p(-limit / (K - a)), limit, out=1.0 / (K - a), where=limit > 1.0e-12)

    def charge(fee):
        return np.bincount(bank.one, (d[:, None] * fee)[bank.unused], minlength=P)

    raw = charge(gross)
    pairs = combine((cross[:, bank.i, bank.j] * d[:, None])[bank.ok], bank)
    net = charge(linear) + pairs
    geom = np.exp((np.log(0.006) + np.log(K - a).sum()) / n)
    intercept = K - geom + (cap + 1.0) * binom.sf(2, N, COUNT / P) + 1.0e-10
    return intercept, np.vstack([net, raw, np.minimum(net, raw)]) * geom / n


def exact_check():
    # One direction, every forecast count and every pattern with at most two
    # changes, including mixed signs. Repeats impose equality constraints only.
    count = 0
    worst = 0.0
    for y in [0.03, 0.33, 0.5, 0.77, 0.99]:
        for mult in [1.0, -1.0]:
            F = coefficients([y])[0] * mult
            for i in range(N + 1):
                x = np.r_[np.ones(i, int), -np.ones(N - i, int)]
                one = F[i - x] - F[i]
                for a, b in itertools.combinations(range(N), 2):
                    l = i - x[a] - x[b]
                    both = F[l] - F[i] - one[a] - one[b]
                    assert 0 <= l <= N
                    pred = F[i] + one[a] + one[b] + both
                    worst = max(worst, float(abs(pred - F[l]).max()))
                    count += M
    assert worst < 1.0e-12
    return count, worst


def run(i, level, rate, detail=False, once=False):
    options = {}
    if once:
        from budget_order import inspect
        from functools import partial

        options["engine"] = partial(inspect, rule="quadratic")
    Z, H, answer, final = generate(i, level, rate)
    paid = np.unique(np.r_[final, P + np.arange(TEST)])
    free = np.setdiff1d(np.arange(P), paid)
    billing = lambda: Book(answer, paid)
    read = billing()
    forecast = np.where(read.s != 0, read.s, H)
    test = 0.5 + Z[:, P:] @ read.s[P:] / (2.0 * TEST)
    F = coefficients(test)
    pf = 0.5 + Z[:, :P] @ forecast[:P] / (2.0 * P)
    pred = risk(F, pf)

    def choose(k):
        j = int(pred[:k].min(1).argmin())
        return j * M + np.flatnonzero(pred[j] - pred[j].min() <= TOL / 3.0)[-1]

    nominees = [choose(k) for k in (2, 3)]
    # Design draws are independent of all data and of the candidate proposal.
    designs = seed(112, i).integers(0, P, size=(J, N))
    bank = groupindex(np.where(np.isin(designs, final), -1, designs))
    table = {}
    for key in sorted(list(zip(nominees, [1, 1])) + [(h, -1) for h in range(3 * M)]):
        if key in table:
            continue
        h, sgn = key
        enc, j = divmod(h, M)
        grid = sgn * F[enc, :, j]
        table[key] = records(designs, Z[enc, :P] * forecast[:P], grid, J, sgn, bank)
    rows = []
    proof = []
    for k, leader in zip((2, 3), nominees):
        opp = [j for j in range(k * M) if j != leader]
        results = []
        # All query decisions use the forecast, paid signs and the design tape only.
        for r, method in enumerate(
            ("pooled", "within", "minimum") if once else ("pooled", "within")
        ):
            u, e = table[leader, 1]
            expenses = np.stack([(e + table[h, -1][1])[r, free] for h in opp])
            aim = np.array([TOL - u - table[h, -1][0] - 1.0e-7 for h in opp])
            live = np.partition(expenses, -COUNT, axis=1)[:, -COUNT:].sum(1) >= aim
            price = np.vstack([np.ones(len(free)), expenses[live]])
            safe = np.r_[COUNT + 1, aim[live]]
            acc = billing()
            mu = forecast[free] * (1.0 - 0.01)
            if safe.min() <= 0:
                flag = False
                t = 0
            else:
                coef = TOL * price / safe[:, None]
                c = 0.5 * coef.sum(1)
                w = -0.5 * coef * forecast[free]
                flag, t, cut = check_affine(
                    c,
                    w,
                    mu,
                    free,
                    acc,
                    TOL,
                    np.r_[alpha, np.full(int(live.sum()), 0.037)],
                    seed(113, i, k),
                    **options,
                )
            results.append((method, acc, flag, t, int(live.sum()), float(safe.min())))
        # Same nomination, tighter rows available because the scalar risk is known analytically.
        L, U = safe_region(F[:k], pf[:k], leader, TOL)
        u = 0.5 + Z[:k, :P] @ read.s[:P] / (2.0 * P)
        D = Z[:k, free] / (2.0 * P)
        acc = billing()
        flag, t, cut = check_affine(
            TOL + np.r_[u - U, L - u],
            np.vstack((D, -D)),
            mu,
            free,
            acc,
            TOL,
            0.05,
            seed(113, i, k),
            **options,
        )
        results.append(("scalar", acc, flag, t, 2 * k, float(np.min(U - L))))
        p = 0.5 + Z[:k, :P] @ answer[:P] / (2.0 * P)
        truth = risk(F[:k], p).ravel()
        bad = (forecast[free] != answer[free]).astype(float)
        m = int(bad.sum())
        for method, acc, flag, t, nrows, margin in results:
            h = leader
            if not flag:
                acc.buy(free)
                ph = 0.5 + Z[:k, :P] @ acc.s[:P] / (2.0 * P)
                h = int(risk(F[:k], ph).argmin())
            bill = acc.close(final)
            info = dict(
                target="population_pairs",
                k=k,
                pool=i,
                g=TOL,
                delta=0.05,
                agreement=level,
                flip=rate,
            )
            rows.append(
                summarized(
                    info,
                    method,
                    bill,
                    len(paid),
                    t,
                    leader,
                    h,
                    truth,
                    not flag,
                    active=nrows,
                    min_margin=margin,
                    errors=m,
                    limit=COUNT,
                    inside=int(m <= COUNT),
                )
            )
        for b, sgn in [(leader, 1)] + [(h, -1) for h in opp]:
            v, w = table[b, sgn]
            hi = v + w[:, free] @ bad
            proof.append(
                dict(
                    pool=i,
                    agreement=level,
                    flip=rate,
                    k=k,
                    arm=name(b),
                    sign=sgn,
                    true=sgn * truth[b],
                    pooled=hi[0],
                    within=hi[1],
                    errors=m,
                    limit=COUNT,
                    inside=int(m <= COUNT),
                    **({"minimum": hi[2]} if once else {}),
                    base=v,
                    max_coefficient=w.max(),
                    miss=int(hi[0] < sgn * truth[b] - 1.0e-10),
                )
            )
    return rows, proof
