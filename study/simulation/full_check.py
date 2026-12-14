"""Exact training-design average, all completions and all purchase orders.

Uses the same joint grid and training-equation bound as the real-data study.
The training and test pools are small enough to replace the Monte Carlo
approximation with a direct average and verify the full selection event.
"""

from itertools import product, permutations
import argparse, time
import numpy as np
import torch
from check_equations import NS, softmin, ary
from lec_training import Fast, Fchoose, GRID, improve, empirical_max
from support import OUT, save
from budget_order import plan
from joint_audit import audit
from scipy.special import expit

P, V, r = 8, 16, 3
designs = np.array(list(product(range(P), repeat=2)))
orders = np.array(list(permutations(range(6))))
E = np.array(list(product((0.0, 1.0), repeat=6)))
pen = len(GRID)


def environment(rep):
    rng = np.random.default_rng([42, 1214, 6801, rep])
    base = rng.normal(size=(P + V, r, 5))
    X = [
        base.copy(),
        np.concatenate([0.6 * base, rng.normal(size=(P + V, r, 3))], axis=2),
        np.concatenate([0.4 * base, rng.normal(size=(P + V, r, 6))], axis=2),
    ]
    X = [x / np.maximum(1.0, np.linalg.norm(x, axis=-1, keepdims=True)) for x in X]
    a = base[..., 0] + 0.5 * base[..., 1]
    y = np.where(a + 0.7 * rng.normal(size=a.shape) > 0.0, 1.0, -1.0).ravel()
    final = np.unique(rng.integers(P, size=2))
    unpaid = np.setdiff1d(np.arange(P), final)[-6:] * r + 2
    y[unpaid] = 0.0
    shat = y.copy()
    shat[unpaid] = np.where(a.ravel()[unpaid] > 0.0, 1.0, -1.0)
    means = shat[unpaid] * (0.4 + 0.55 * np.tanh(np.abs(a.ravel()[unpaid])))
    d = NS(r=r, P=P, n=2, raw=X, q=np.arange(P, P + V), keys=np.arange(r * P, r * (P + V)))
    f = NS(d=d, filled=shat, valid=np.zeros(0, dtype=int), a=NS(s=y))
    return d, f, unpaid, means


def scored(d, f, enc, index, sign, keys):
    a = Fast(d, f, enc, device="cpu")
    a.data(designs, [index]).work(index, sign, precision=2)
    z = Fchoose(a, 2, precision=2, refine=improve(4))
    cap = empirical_max(f, enc, index, sign)
    if sign < 0:
        W = d.raw[enc][d.q].reshape(len(d.keys), -1)
        low = (
            np.log(2.0)
            - np.sqrt(0.279 / GRID[index]) * np.linalg.norm(f.filled[d.keys] @ W) / (2 * len(W))
            - 1.0e-7
        )
        cap = min(0.0, -low)
    c = np.minimum(cap, sign * ary(z.loss) + ary(z.guard) + 1.0e-7)
    # At most two missing occurrences. For the second one we pay for all
    # positive interactions after merging repeated occurrences. A global
    # signed loss cap handles a failed scalar check.
    w = ary(z.p) + np.maximum(ary(z.F), 0.0).sum(-1)
    for_use = ary(z.check) & np.isfinite(w).all(axis=1)
    charge = np.minimum(
        np.where(for_use[:, None], np.maximum(w, 0.0) + 2.0e-9, np.inf), cap - c[:, None]
    )
    assert np.all(np.isfinite(charge))
    price = np.zeros((len(designs), len(keys)))
    indices = ary(z.key)
    for j, u in enumerate(keys):
        price[:, j] = np.sum(np.where((indices == u) & (ary(z.active) > 0), charge, 0.0), axis=1)
    return c, price, int((~for_use).sum())


def imputed(d, f):
    means = []
    for enc in range(3):
        a = Fast(d, f, enc, device="cpu")
        for li in range(pen):
            a.data(designs, [li]).work(li, -1, precision=2)
            means.append(ary(a.loss).mean())
    return np.array(means)


def oracle(d, f, keys):
    # Use all responses for scoring only, after freezing the certificates.
    answers = np.tile(f.filled, (len(E), 1))
    answers[:, keys] *= 1.0 - 2.0 * E
    all_loss = []
    for enc, X in enumerate(d.raw):
        W = X[d.q].reshape(len(d.keys), -1)
        ground = np.empty((pen, len(designs), len(E)))
        for j, t in enumerate(designs):
            Z = X[t].reshape(2 * r, -1)
            ind = (t[:, None] * r + np.arange(r)).ravel()
            patterns, ix = np.unique(answers[:, ind], axis=0, return_inverse=True)
            for i, lam in enumerate(GRID):
                params, err = softmin(Z, patterns, lam)
                l = np.logaddexp(0.0, -f.filled[d.keys] * (params @ W.T)).mean(1)
                ground[i, j] = l[ix.ravel()]
        all_loss.extend(ground)
    return np.array(all_loss), answers[:, keys]


def all_orders(c, D, m, s, g):
    n = len(m)
    delta = 0.05
    open_ = c + abs(D).sum(1) + 1.0e-9 > g
    if not open_.any():
        return np.ones(len(s)), np.zeros(len(s)), np.ones(len(s)), 0
    chosen = plan(c, D, m, g, "quadratic")
    if chosen is None:
        return np.zeros(len(s)), np.full(len(s), n), np.zeros(len(s)), 0
    q, eta = chosen
    w = eta[:, None] * D
    beta = 0.5 * (q + np.sqrt((q + 2 * w * m) ** 2 + 4 * w * w * (1.0 - m * m)))
    b = beta.sum(1) + eta * (c - g)
    B = c + abs(D).sum(1)
    passed = np.zeros(len(s))
    early = np.zeros(len(s))
    cost = np.zeros(len(s))
    mass = 0.0
    trials = 0
    for t in range(0, len(orders), 48):
        perm = orders[t : t + 48]
        dim = (len(s), len(perm), len(c))
        active = np.broadcast_to(open_, dim).copy()
        total = np.zeros(dim)
        limit = np.broadcast_to(B, dim).copy()
        cum = np.zeros(dim)
        cost_prefix = np.zeros(dim[:2])
        prob = np.ones(len(perm))
        for l in range(n):
            i = perm[:, l]
            p = q[i] / q[perm[:, l:]].sum(1)
            prob *= p
            cost_prefix += active.any(axis=2)
            z = s[:, i, None]
            num = beta[:, i].T - w[:, i].T * z
            denom = b - cum
            assert np.all(denom[active] > 0.0)
            total += np.log(num / (p[:, None] * np.where(active, denom, 1.0)))
            cum += num
            limit += D[:, i].T * z - np.abs(D[:, i]).T
            active &= (total < np.log(1.0 / delta) + 1.0e-9) & (limit + 1.0e-9 > g)
        done = ~active.any(axis=2)
        passed += done @ prob
        early += (done & (cost_prefix < n)) @ prob
        cost += cost_prefix @ prob
        mass += prob.sum()
        for j in (0, 13, 63):
            jj = j % len(perm)

            class Clocks:
                def exponential(self, size):
                    return q * (1 + np.argsort(perm[jj]))

            success, seq, _ = audit(
                c, D, m, lambda i: s[j, i], lambda *args: chosen, Clocks(), delta, g=g, batch=n
            )
            assert success == done[j, jj] and len(seq) == cost_prefix[j, jj]
            trials += 1
    assert abs(mass - 1) < 1.0e-10
    return passed, cost, early, trials


def exercise(rep):
    d, f, keys, m = environment(rep)
    L = imputed(d, f)
    selected = [int(L[: k * pen].argmin()) for k in (2, 3)]
    signed = {}
    for i in range(3 * pen):
        for t in (1, -1):
            if t > 0 and i not in selected:
                continue
            if t < 0 and i == selected[0] == selected[1]:
                continue
            signed[i, t] = scored(d, f, i // pen, i % pen, t, keys)
    ref, s = oracle(d, f, keys)
    risks = ref.mean(axis=1)
    assert np.max(abs(risks[:, 0] - L)) < 1.0e-6
    checks = []
    for (i, t), (base, price, miss) in signed.items():
        diff = base[:, None] + price @ E.T - t * ref[i]
        assert np.min(diff) >= -1.0e-8, (i, t, diff.min())
        checks.append(
            dict(pool=rep, rule=i, sign=t, checks=diff.size, global_cap=miss, min_slack=diff.min())
        )
    rows = []
    for k, h in zip((2, 3), selected):
        rivals = [i for i in range(k * pen) if i != h]
        ca, wa, _ = signed[h, 1]
        c = np.array([ca.mean() + signed[i, -1][0].mean() for i in rivals])
        w = np.array([wa.mean(0) + signed[i, -1][1].mean(0) for i in rivals])
        c += w.sum(1) / 2 + 1.0e-7
        D = -0.5 * f.filled[keys] * w
        gap = risks[h] - np.min(risks[: k * pen], axis=0)
        upper = c + s @ D.T
        assert np.all(upper >= risks[h, :, None] - risks[rivals].T - 1.0e-9)
        for g in [0.01, 0.05, 0.10]:
            yes, paid, early, n = all_orders(c, D, m, s, g)
            adverse = (upper > g).any(axis=1)
            bad = gap > g
            assert np.all(adverse[bad])
            assert np.max(yes * adverse) <= 0.05 + 1.0e-9
            for l in range(len(E)):
                rows.append(
                    dict(
                        pool=rep,
                        k=k,
                        g=g,
                        position=l,
                        proposal=h,
                        excess=gap[l],
                        outside=int(bad[l]),
                        adverse=int(adverse[l]),
                        max_upper=upper[l].max(),
                        probability=yes[l],
                        wrong=yes[l] * bad[l],
                        early=early[l],
                        mean_total=66.0 + paid[l],
                        checked_orders=n if l == 0 else 0,
                    )
                )
    return checks, rows


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--worlds", type=int, default=10)
    args = parser.parse_args()
    checks = []
    paths = []
    begin = time.perf_counter()
    for j in range(1, args.worlds + 1):
        vals, rows = exercise(j)
        paths += rows
        checks += vals
        print(
            j,
            "elapsed",
            round(time.perf_counter() - begin, 2),
            "adverse",
            sum(r["adverse"] for r in rows),
            "outside",
            sum(r["outside"] for r in rows),
            "max error",
            max(r["wrong"] for r in rows),
            flush=True,
        )
    tag = "verification" if args.worlds == 10 else "smoke"
    save(OUT / tag / "toy_bound.csv", checks)
    save(OUT / tag / "toy_decisions.csv", paths)
