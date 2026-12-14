"""Independent comparison against primal refits and real-design checks."""

from pathlib import Path
import argparse, csv, itertools, sys, time
import numpy as np
from scipy.special import expit
from scipy.linalg import solve
from whichlabels.interval_certificate import (
    check,
    arb,
    arb_mat,
    f,
    ctx,
    sigmoid,
    mat,
    norm_rows,
    diag,
)

ROOT = Path(__file__).resolve().parents[2]
OUT = Path("build") / "intervals"
OUT.mkdir(parents=True, exist_ok=True)
LAM = (0.00001, 0.00003, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.1, 0.5, 1.0, 2.0)


def primal(X, sign, W, y, lam):
    a = np.zeros(X.shape[1])
    E = lam * np.eye(X.shape[1])

    def obj(b):
        return np.logaddexp(0.0, -sign * (X @ b)).mean() + lam * (b @ b) * 0.5

    for j in range(80):
        p = expit(X @ a)
        g = X.T @ (p - (1 + sign) / 2) / len(X) + lam * a
        if np.linalg.norm(g) < 2.0e-14:
            break
        h = E + (X.T * (p * (1 - p))) @ X / len(X)
        d = solve(h, g, assume_a="pos")
        step = 1.0
        while step > 1.0e-11 and obj(a - step * d) > obj(a) + 1.0e-14:
            step *= 0.5
        a -= step * d
    assert np.linalg.norm(g) / lam < 1.0e-7
    # Polish an independent primal solution at high precision. A bound on
    # its gradient divided by lambda controls the error in either direction.
    with ctx.workprec(192):
        MX, MW = mat(X), mat(W)
        t = mat(a[:, None])
        B = diag([f(lam)] * len(a))
        for _ in range(6):
            z = (MX * t).entries()
            sig = [sigmoid(u) for u in z]
            grad = (
                MX.transpose()
                * arb_mat([[r - int(tag > 0)] for r, tag in zip(sig, sign)])
                * (arb(1) / len(X))
                + B * t
            )
            error = (sum(x * x for x in grad.entries()).abs_upper().sqrt() / f(lam)).upper()
            if error < arb("1e-34"):
                break
            H = MX.transpose() * diag([r * (1 - r) for r in sig]) * MX * (arb(1) / len(X)) + B
            t = (t - H.solve(grad)).mid()
        assert error < arb("1e-33")
        upper = (MW * t).entries()
        loss = sum((1 + ((1 - 2 * int(tag)) * x).exp()).log() for tag, x in zip(y, upper)) / len(y)
        return loss + arb(0, (norm_rows(MW) * error).upper())


def report(outname, gen):
    path = OUT / outname
    path.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with open(path, "w", encoding="utf-8", newline="") as stream:
        for k, row in enumerate(gen):
            if not k:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            if k % 20 == 0 or outname.startswith("native"):
                print(k, row, "sec", round(time.perf_counter() - start, 1), flush=True)


def small(groups=8):
    for group in range(groups):
        rng = np.random.default_rng([42, 1215, 7890, group])
        dim = (5, 13)[group % 2]
        x = rng.normal(size=(6, 3, dim))
        x /= np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1)
        w = rng.normal(size=(33, dim))
        w /= np.maximum(np.linalg.norm(w, axis=-1, keepdims=True), 1)
        y = rng.integers(2, size=33)
        b = rng.choice([-1, 1], size=(6, 3))
        m = np.eye(3, dtype=bool)[rng.integers(3, size=6)]
        for trial, ii in enumerate([[0, 1, 2, 3], [4, 1, 4, 5], [2, 2, 2, 2]]):
            idx = np.array(ii)
            x0 = x[idx].reshape(-1, dim)
            b0 = b[idx].ravel()
            mask = m[idx].ravel()
            cases = [
                np.repeat(np.array(z)[idx], 3) * mask for z in itertools.product([0, 1], repeat=6)
            ]
            for t, lam in enumerate(LAM):
                losses = {}
                for e in cases:
                    if e.tobytes() not in losses:
                        losses[e.tobytes()] = primal(x0, b0 * (1 - 2 * e), w, y, lam)
                for s in (-1, 1):
                    price = check(x0, b0, w, y, lam, s, mask=mask)
                    with ctx.workprec(192):
                        gap = min(
                            (
                                f(price.intercept)
                                + sum(f(t) for t, g in zip(price.weights, e) if g)
                                - s * losses[e.tobytes()]
                            ).lower()
                            for e in cases
                        )
                        assert gap >= 0, (group, trial, lam, s, gap)
                        worst = float(gap)
                    yield dict(
                        group=group,
                        design=trial,
                        lam=lam,
                        sign=s,
                        local=int(price.local),
                        status=price.status,
                        guard=price.guard,
                        defect=price.defect,
                        cases=len(cases),
                        distinct=len(losses),
                        minimum_slack=worst,
                    )


if __name__ == "__main__":
    report("outward_checked.csv", small())
