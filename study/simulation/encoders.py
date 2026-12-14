"""Fit the complete encoder grid on prepared local inputs.

Fixed plans use purchased training signs. Proposal draws use only purchased
answers and auxiliary predictions. Reference evaluation reads a separate
binary table once the audits have been run. No labels are downloaded.
"""

import argparse
from pathlib import Path
import numpy as np
from scipy.special import expit
from scipy.linalg import solve
from whichlabels import PENALTIES, propose_population
from whichlabels.fixed_grid import fixed_rows
from feature_map import transform, ENC


def fits(X, V, s):
    n = len(X)
    eig, axes = np.linalg.eigh(X @ X.T)
    keep = eig > n * np.finfo(float).eps * eig[-1]
    scale = np.sqrt(eig[keep])
    U = axes[:, keep]
    B = X.T @ U / scale
    F = X @ B
    target = (1.0 + s) * 0.5
    z = np.zeros(len(scale))
    out = np.empty((len(PENALTIES), len(V)))
    residual = []
    for i in reversed(range(len(PENALTIES))):
        lam = PENALTIES[i] * n

        def obj(x):
            return np.logaddexp(0.0, -s * (F @ x)).sum() + 0.5 * lam * (x @ x)

        for _ in range(80):
            p = expit(F @ z)
            slope = F.T @ (p - target) + lam * z
            if np.linalg.norm(slope) <= lam * 1.0e-10:
                break
            H = F.T @ ((p * (1.0 - p))[:, None] * F) + lam * np.eye(len(z))
            step = solve(H, slope, assume_a="pos")
            weight = 1.0
            val = obj(z)
            while obj(z - weight * step) > val - 0.001 * weight * (slope @ step) + 2.0e-12:
                weight *= 0.5
                assert weight >= 1.0e-10
            z -= weight * step
        theta = B @ z
        residual.append(np.linalg.norm(X.T @ (expit(X @ theta) - target) / lam + theta))
        out[i] = V @ theta
    return out, max(residual)


def positions(objects, r):
    return (objects[:, None] * r + np.arange(r)).ravel()


def observed(data, r, n):
    signs = np.asarray(data["paid"], dtype=float)
    if signs.shape != (n * r,) or not np.isin(signs, [-1, 0, 1]).all():
        raise ValueError("expected one signed or zero entry per position")
    return signs


def grid(data, domain, k):
    r = 6 if domain == "image" else 8
    signs = observed(data, r, 1024)
    tests, scores = [], []
    for b in range(5):
        train = data[f"train{b}"]
        valid = data[f"test{b}"]
        for ids in (train, valid):
            if (
                ids.ndim != 1
                or not np.issubdtype(ids.dtype, np.integer)
                or not len(ids)
                or np.min(ids) < 0
                or np.max(ids) >= 1024
            ):
                raise ValueError("invalid split indices")
        if np.intersect1d(train, valid).size:
            raise ValueError("an object occurs on both sides of one split")
        train_signs = signs[positions(train, r)]
        if not np.all(abs(train_signs) == 1):
            raise ValueError("the training union must be paid first")
        tests.append(positions(valid, r))
        scores.append([])
    peak = 0.0
    for key in ENC[:k]:
        x = transform(data, domain, key)
        for b in range(5):
            train, valid = data[f"train{b}"], data[f"test{b}"]
            score, err = fits(
                x[train].reshape(len(train) * r, -1),
                x[valid].reshape(len(valid) * r, -1),
                signs[positions(train, r)],
            )
            scores[b].append(score)
            peak = max(peak, err)
    a = fixed_rows([(test, np.vstack(v)) for test, v in zip(tests, scores, strict=True)], signs)
    mu = np.asarray(data["aux"], dtype=float)
    if (
        peak >= 1.0e-7
        or not np.isfinite(peak)
        or mu.shape != a.positions.shape
        or not np.all(abs(mu) < 1.0)
        or not np.array_equal(a.positions, np.flatnonzero(signs == 0))
    ):
        raise ValueError("check the fit tolerance, validation coverage and auxiliary means")
    return dict(
        c=a.intercepts, d=a.coefficients, keys=a.positions, observed=signs, aux=mu, peak=peak
    )


def draws(mode, domain, pool):
    if mode == "proposal":
        return np.random.default_rng([42, 177 + 103 * pool]).integers(2048, size=(128, 64))
    if mode != "reference":
        raise ValueError("unknown design mode")
    if pool:
        return np.random.default_rng([42, 1215, 987, pool, int(domain == "image"), 0]).integers(
            2048, size=(1024, 64)
        )
    n = 64 if domain == "text" else 128
    return np.random.default_rng([42, 8192, 1212, 91]).choice(2048, (1024, n))[:, :64]


def population(data, mode, domain, pool, *, labels=None, limit=None):
    design = draws(mode, domain, pool)
    n = len(design)
    r = 6 if domain == "image" else 8
    if limit is not None:
        if not 1 <= limit <= n:
            raise ValueError("invalid check length")
        design = design[:limit]
    if mode == "proposal":
        if labels is not None:
            raise ValueError("no evaluation labels for a proposal")
        signs = observed(data, r, 2560).copy()
        missing = np.flatnonzero(signs == 0)
        predictions = data["pred"]
        if (
            np.any(missing >= 2048 * r)
            or predictions.shape != missing.shape
            or not np.all(abs(predictions.astype(float)) == 1)
        ):
            raise ValueError("check the paid test panel and the predicted training signs")
        signs[missing] = predictions
    else:
        if labels is None:
            raise ValueError("a reference needs the binary evaluation array")
        y = np.load(labels, allow_pickle=False)
        if y.shape != (2560, r) or not np.isin(y, [0, 1]).all():
            raise ValueError("invalid evaluation answers")
        signs = 2 * y.astype(float).ravel() - 1
    result = np.empty((len(design), 3, len(PENALTIES)))
    peak = 0.0
    for j, key in enumerate(ENC):
        x = transform(data, domain, key)
        test = x[2048:].reshape(512 * r, -1)
        for t, train in enumerate(design):
            score, err = fits(x[train].reshape(64 * r, -1), test, signs[positions(train, r)])
            peak = max(peak, err)
            result[t, j] = np.logaddexp(0.0, -signs[2048 * r :] * score).mean(axis=1)
        print("Checked", len(design), "designs for", key, flush=True)
        del x, test
    if not np.isfinite(result).all() or not peak < 1.0e-7:
        raise ArithmeticError("inaccurate fit")
    out = dict(loss=result, peak=peak)
    if mode == "proposal" and len(design) == n:
        out["winners"] = np.array(
            [propose_population(result[:, :k].mean(0), g=0.05) for k in (2, 3)]
        )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["fixed", "proposal", "reference"])
    p.add_argument("inputs", type=Path)
    p.add_argument("target", type=Path)
    p.add_argument("--domain", choices=["image", "text"], required=True)
    p.add_argument("--pool", type=int, choices=range(4), default=0)
    p.add_argument("--k", type=int, choices=(2, 3), default=3)
    p.add_argument("--limit", type=int)
    p.add_argument("--labels", type=Path)
    opt = p.parse_args()
    if opt.mode != "reference" and opt.labels is not None:
        p.error("evaluation answers are only used in reference mode")
    with np.load(opt.inputs, allow_pickle=False) as data:
        out = (
            grid(data, opt.domain, opt.k)
            if opt.mode == "fixed"
            else population(
                data, opt.mode, opt.domain, opt.pool, labels=opt.labels, limit=opt.limit
            )
        )
    opt.target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(opt.target, **out)
    print("Largest gradient allowance", out["peak"])
    if "winners" in out:
        print("Proposals in grid order", out["winners"])


if __name__ == "__main__":
    main()
