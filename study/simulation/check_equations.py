"""Exhaustive multidimensional checks of the training and pooling lemmas.
Use the certified fit engine on CPU. The reference solver uses the primal
equations in NumPy and never calls the Gram-matrix fitting routine.
"""

from pathlib import Path
import sys, argparse, csv
from types import SimpleNamespace as NS
from itertools import product
import numpy as np
from scipy.special import expit
import torch as pt
from lec_training import Fast, Fchoose, ladder_merge, shared, GRID, improve

ROOT = Path(__file__).resolve().parents[2]
OUT = Path("build") / "multidimensional" / "verification"
P, R, V = 6, 3, 11
SIGNS = np.array(list(product([0, 1], repeat=P)))


def softmin(X, signs, reg):
    # Simultaneous primal fits for a batch of training label vectors.
    n, d = X.shape
    z = signs.reshape(-1, n)
    y = (1 + z) / 2
    beta = np.zeros((len(y), d))

    def cost(b):
        return np.logaddexp(0.0, -z * (b @ X.T)).mean(1) + 0.5 * reg * (b * b).sum(1)

    for i in range(65):
        p = expit(beta @ X.T)
        g = (p - y) @ X / n + reg * beta
        err = np.linalg.norm(g, axis=1) / reg
        if err.max() < 2.0e-9:
            break
        H = (X.T * (p * (1 - p))[:, None, :]) @ X / n + reg * np.eye(d)
        step = np.linalg.solve(H, g[..., None])[..., 0]
        a = np.ones(len(y))
        u = cost(beta)
        for _ in range(36):
            trial = beta - a[:, None] * step
            bad = cost(trial) > u + 2.0e-14
            if not bad.any():
                break
            a[bad] *= 0.5
        beta = trial
    assert err.max() < 5.0e-9, err.max()
    return beta, err


def world(idx):
    rng = np.random.default_rng([42, 1214, 561, idx])
    s = rng.choice([-1.0, 1.0], (P + V) * R)
    missing = R * np.arange(P) + rng.integers(R, size=P)
    ledger = s.copy()
    ledger[missing] = 0.0
    X = []
    for d in (5, 12):
        a = rng.normal(size=(P + V, R, d))
        if idx % 2:
            a[..., 2] = a[..., 0] + 1.0e-6 * a[..., 1]
        a /= np.maximum(1.0, np.linalg.norm(a, axis=2, keepdims=True))
        X.append(a)
    d = NS(r=R, P=P, raw=X, q=np.arange(P, P + V), keys=np.arange(R * P, R * (P + V)))
    f = NS(filled=s, a=NS(s=ledger), valid=np.zeros(0, dtype=int), d=d)
    T = rng.integers(P, size=(9, 4))
    T[:3] = np.array([[0, 0, 0, 0], [0, 1, 0, 2], [1, 2, 4, 5]])
    e = np.zeros((len(SIGNS), len(s)), dtype=int)
    e[:, missing] = SIGNS
    return d, f, T, e


def ary(x):
    return x.detach().cpu().numpy()


def certify(idx, enc, index, first=False):
    d, f, T, e = world(idx)
    a = Fast(d, f, enc, device="cpu")
    kmax = T.shape[1]
    levels = (1, 2, kmax)
    X = d.raw[enc]
    W = X[d.q].reshape(-1, X.shape[-1])
    sv = f.filled[d.keys]
    ans = f.filled[None, :] * (1.0 - 2.0 * e)
    truths = []
    ref_errors = []
    betas = []
    for j, t in enumerate(T):
        Xj = X[t].reshape(-1, X.shape[-1])
        key = (t[:, None] * R + np.arange(R)).ravel()
        coef, err = softmin(Xj, ans[:, key], GRID[index])
        loss = np.logaddexp(0.0, -sv * (coef @ W.T)).mean(1)
        truths.append(loss)
        ref_errors.append(err.max())
        betas.append(coef)
    truth = np.array(truths)
    log = []
    for sign in (1, -1):
        a.data(T, [index]).work(index, sign, precision=2)
        vs = [Fchoose(a, k, precision=2, refine=improve(4), debug=True) for k in levels]
        v = vs[-1]
        checked = ary(pt.stack([q.check for q in vs])).all(0)
        guard = ary(v.guard)
        # For every successful certificate use the untruncated derivation.
        # Do not silently count the global fallback as a local certificate.
        base = sign * ary(v.loss) + guard + 1.0e-7
        key = ary(v.key)
        active = ary(v.active)
        assert active.all() and key.shape == (len(T), kmax)
        flip = e[:, key].transpose(1, 0, 2)
        nerr = flip.sum(2)
        gap = []
        scalar = []
        minimum = []
        exercised = 0
        bound = 0
        Xb = ary(a.X)
        eta = ary(a.beta)
        zlogits = np.matmul(np.asarray(betas) - eta[:, None, :], Xb.transpose(0, 2, 1))
        u = ary(a.u)[:, None, :]
        full_errors = e[:, ary(a.keys)].transpose(1, 0, 2)
        y = (
            -full_errors * ary(a.base)[:, None, :]
            + ary(a.D)[:, None, :] * zlogits
            - (expit(u + zlogits) - expit(u))
        )
        t = y @ ary(a.off).transpose(0, 2, 1)
        for k, m in zip(levels, vs):
            mask = (nerr <= k) & checked[:, None]
            h = np.zeros_like(ary(a.u))
            np.put_along_axis(h, ary(m.pick), ary(m.phi), axis=-1)
            H = m.co
            lhs = (
                ary(H.A)[:, None, :] * y**2
                + ary(H.B)[:, None, :] * y * t
                - ary(H.C)[:, None, :] * t**2
                + ary(a.g)[:, None, :] * y
            )
            rhs = full_errors * (
                h[:, None, :] + 2.0 * ary(m.dP)[:, None, :] * y + 2.0 * ary(m.dT)[:, None, :] * t
            )
            up = (
                base[:, None]
                + (flip * ary(m.p)[:, None, :]).sum(2)
                + (flip * (flip @ ary(m.F))).sum(2)
            )
            if mask.any():
                gap.append(float((up - sign * truth)[mask].min()))
                scalar.append(float((rhs - lhs)[mask].min()))
                minimum.append(float(np.linalg.eigvalsh(ary(H.H)[checked])[:, 0].min()))
                exercised += int(mask.sum())
                bound += int(mask.sum()) * Xb.shape[1]
        # Common index averaging. The exhaustive check uses all capacities and
        # a zero correction. Larger edge sets than the stored ones are harmless.
        if checked.any():
            old = ary(ladder_merge(vs, d, levels))
            D, C, right = shared(vs, d, levels, 0.0, top=kmax, anchor=1)
            # The global bound replaces *every* contribution on a failed design.
            # Mask the raw arrays before taking products so a discarded NaN cannot propagate.
            a0 = np.where(checked[:, None], np.maximum(0.0, old.max(2)), 0.0)
            a1 = np.where(checked[:, None], np.maximum(0.0, ary(D).max(2)), 0.0)
            b = np.where(checked[:, None, None], ary(C), 0.0)
            q = ary(right)
            width = np.sqrt(0.279 / GRID[index])
            B = np.logaddexp(0.0, width) if sign > 0 else 0.0
            K = B + 0.65
            off = np.where(checked, np.clip(base, -1.0, B), B)
            u = np.minimum(B - off, a0.sum(1))
            slope = (
                np.where(
                    u < 1.0e-12,
                    1 / (K - off),
                    np.log((K - off) / (K - off - u)) / np.maximum(u, 1.0e-12),
                )
                * checked
            )
            p0 = np.zeros(ans.shape[1])
            p1 = np.zeros_like(p0)
            np.add.at(p0, key, slope[:, None] * a0)
            np.add.at(p1, key, slope[:, None] * a1)
            mat = np.zeros((len(p0), len(p0)))
            np.add.at(mat, (np.broadcast_to(key[:, :, None], q.shape), q), b * slope[:, None, None])
            gaps = []
            for m0 in (1, 2, 4, 6):
                dist = np.minimum(p0, p1 + np.sort(mat, axis=1)[:, -m0:].sum(1))
                lower = np.log(K - off).sum() - e @ dist
                exact = np.log(K - sign * truth).sum(0)
                gaps.append((exact - lower)[SIGNS.sum(1) <= m0].min())
            assert min(gaps) > -2.0e-8, (idx, enc, index, sign, gaps)
            assert min(scalar) > -5.0e-8 and min(gap) > -2.0e-8 and min(minimum) > 0.0, (
                idx,
                enc,
                index,
                sign,
                scalar,
                gap,
                minimum,
            )
        log.append(
            dict(
                pool=idx,
                encoder=enc,
                d=X.shape[-1],
                penalty=float(GRID[index]),
                direction=sign,
                designs=len(T),
                local=int(checked.sum()),
                global_only=int((~checked).sum()),
                reference_residual=max(ref_errors),
                fit_guard=guard.max(),
                expanded_comparisons=exercised,
                scalar_checks=bound,
                full_flips=len(SIGNS),
                loss_slack=min(gap, default=""),
                scalar_slack=min(scalar, default=""),
                eigen_min=min(minimum, default=""),
                logarithmic_slack=min(gaps) if checked.any() else "",
            )
        )
    return log


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pools", type=int, default=5)
    p.add_argument("--spot", action="store_true")
    a = p.parse_args()
    pt.set_num_threads(1)
    rows = []
    for idx in range(1, a.pools + 1):
        for enc in (0, 1):
            for li in [0, 4, 10] if a.spot else range(len(GRID)):
                rows.extend(certify(idx, enc, li))
            print(
                idx,
                enc,
                "local",
                sum(x["local"] for x in rows),
                "fallback",
                sum(x["global_only"] for x in rows),
                flush=True,
            )
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / ("equations_spot.csv" if a.spot else "equations.csv")).open("w", newline="") as h:
        writer = csv.DictWriter(h, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(
        "loss and scalar tests",
        sum(x["expanded_comparisons"] for x in rows),
        sum(x["scalar_checks"] for x in rows),
    )


if __name__ == "__main__":
    main()
