"""A small, outward-rounded reference for the simulated-design step.

This is the untruncated version of the design average. Each call bounds
one signed loss. The large experiments also retain cross-design interactions
and price rare configurations separately.
"""

import numpy as np
from .interval_certificate import f, arb, ctx, check, float_up


def mean_prices(prices, positions, count, cap, gamma, *, bits=128):
    """Return (intercept, per-error prices) with design failure level gamma.

    prices: one interval_certificate.Price for each independent training draw.
    positions[t][i]: distinct missing-label index of occurrence i in draw t,
        or -1 for a known answer. Repeated positions use one common error.
    cap: deterministic upper bound on every signed loss, fixed before drawing.
    """
    if not (0 < gamma < 1 and len(prices) == len(positions) and len(prices)):
        raise ValueError("need independent draws and a level in (0,1)")
    if not isinstance(count, (int, np.integer)) or count < 0 or bits < 80:
        raise ValueError("invalid number of signs or precision")
    with ctx.workprec(bits):
        B = f(cap)
        K = B + arb(".25")
        linear = [arb(0) for _ in range(count)]
        avg = f(gamma).log()
        for row, keys in zip(prices, positions, strict=True):
            a = B.min(f(row.intercept)).upper()
            if a > B:
                a = B
            avg += (K - a).log()
            weights = {}
            for i, w in zip(keys, row.weights, strict=True):
                if not isinstance(i, (int, np.integer)) or i < -1 or i >= count:
                    raise ValueError("an occurrence must map to one valid index")
                if w < 0 or not np.isfinite(w):
                    raise ValueError("invalid price")
                if i >= 0:
                    weights[i] = weights.get(i, arb(0)) + f(w)
            if not weights or a >= B:
                continue
            # Use the chord on [0, min(sum w, B-a)].
            width = sum(weights.values(), arb(0)).min(B - a).upper()
            if width.is_zero():
                continue
            if not width > 0:
                raise ArithmeticError("indeterminate interval width")
            slope = (-(-width / (K - a)).log1p() / width).upper()
            for i, w in weights.items():
                linear[i] += slope * w
        A = (avg / len(prices)).exp()
        return float_up(K - A), np.array([float_up(v * A / len(prices)) for v in linear])


def signed_design_bound(X, filled, index, W, y, lam, direction, *, n, draws, gamma, rng, bits=128):
    """Simulate one direction on a finite pool using a frozen forecast.

    X has shape (P,r,d), filled and index have shape (P,r). W has one row per
    paid test label. Training indices are IID with replacement. No truth
    vector is accepted for the imputed training entries.
    """
    X, filled, index, W, y = map(np.asarray, (X, filled, index, W, y))
    if (
        X.ndim != 3
        or X.shape[:2] != filled.shape
        or filled.shape != index.shape
        or not np.all(abs(filled) == 1)
        or not np.issubdtype(index.dtype, np.integer)
        or n < 1
        or draws < 1
        or direction not in (-1, 1)
        or bits < 80
    ):
        raise ValueError("invalid design")
    mask = index >= 0
    count = int(mask.sum())
    if not np.array_equal(np.sort(index[mask]), np.arange(count)) or np.any(index < -1):
        raise ValueError("number the unpaid entries from zero; use -1 elsewhere")
    with ctx.workprec(bits):
        cap = check(X[0], filled[0], W, y, lam, direction, cap_only=True, bits=bits).intercept
    rows, ids = [], []
    for _ in range(draws):
        ix = rng.integers(len(X), size=n)
        keys = index[ix].ravel()
        out = check(
            X[ix].reshape(-1, X.shape[2]),
            filled[ix].ravel(),
            W,
            y,
            lam,
            direction,
            mask=keys >= 0,
            bits=bits,
        )
        rows.append(out)
        ids.append(keys)
    return mean_prices(rows, ids, count, cap, gamma, bits=bits)


def pair_rows(positive, negatives):
    """Combine the one positive direction with each negative direction."""
    a, w = positive
    rows = list(negatives)
    if not rows:
        raise ValueError("need at least one challenger")
    with ctx.workprec(128):
        return (
            np.array([float_up(f(a) + f(b)) for b, _ in rows]),
            np.array([[float_up(f(x) + f(y)) for x, y in zip(w, v, strict=True)] for _, v in rows]),
        )
