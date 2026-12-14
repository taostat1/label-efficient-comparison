"""Convert out-of-fold logit predictions into exact signed loss rows.

An object may occur on either side of several splits. Only occurrences of
the same object AND attribute share a position. Different encoders can have
different widths. The user-supplied logits must use only paid training rows.
"""

from dataclasses import dataclass
import numpy as np
from scipy.special import expit


@dataclass(frozen=True)
class FixedGrid:
    intercepts: np.ndarray
    coefficients: np.ndarray
    positions: np.ndarray

    def predictions(self, means):
        return self.intercepts + self.coefficients @ np.asarray(means)


def fixed_rows(splits, observed):
    """Build c,D so losses equal c + D @ s on the returned positions.

    splits is a sequence of (position_ids, logits) with flattened attribute
    indices and one row of validation logits per combination. Each split
    gets equal weight and each occurrence in that split gets equal weight.
    observed contains paid signs and zero for unpaid entries.
    """
    known = np.asarray(observed)
    parts = list(splits)
    if known.ndim != 1 or not np.isin(known, [-1, 0, 1]).all() or not parts or not len(known):
        raise ValueError("need a nonempty plan and signed observations")
    c = D = None
    used = np.zeros(len(known), dtype=bool)
    for idx, row in parts:
        idx = np.asarray(idx)
        z = np.asarray(row, dtype=float)
        if (
            idx.ndim != 1
            or not np.issubdtype(idx.dtype, np.integer)
            or not idx.size
            or np.any(idx < 0)
            or np.any(idx >= len(known))
            or z.ndim != 2
            or not len(z)
            or z.shape[1] != len(idx)
            or not np.isfinite(z).all()
        ):
            raise ValueError("check the validation indices and logit matrix")
        if c is None:
            c = np.zeros(len(z))
            D = np.zeros((len(z), len(known)))
        if len(z) != len(c):
            raise ValueError("every split must score the same grid")
        used[idx] = True
        c += np.logaddexp(z * 0.5, -z * 0.5).mean(1) / len(parts)
        for scale, vec in zip(D, z, strict=True):
            np.add.at(scale, idx, -vec / (2 * len(parts) * len(idx)))
    unknown = np.flatnonzero(used & (known == 0))
    return FixedGrid(c + D @ known, D[:, unknown], unknown)


def fit_ridge(x, signs, penalty, *, accuracy=1.0e-8):
    """Small dense reference solver. The mean is over attribute rows.

    Returns coefficients and the gradient norm divided by the penalty.
    Multiplying this ratio by the largest evaluation row norm bounds the
    log-loss error in exact arithmetic.
    """
    X = np.asarray(x, dtype=float)
    y = np.asarray(signs)
    if (
        X.ndim != 2
        or not len(X)
        or not X.shape[1]
        or not np.isfinite(X).all()
        or y.shape != (len(X),)
        or not np.all(np.abs(y) == 1)
        or not np.isfinite(penalty)
        or penalty <= 0
        or not np.isfinite(accuracy)
        or accuracy <= 0
    ):
        raise ValueError("invalid ridge fit inputs")

    def objective(v):
        return np.logaddexp(0, -y * (X @ v)).mean() + penalty * (v @ v) / 2

    v = np.zeros(X.shape[1])
    for _ in range(100):
        p = expit(X @ v)
        grad = X.T @ (p - (1 + y) / 2) / len(X) + penalty * v
        error = np.linalg.norm(grad) / penalty
        if error <= accuracy:
            return v, error
        curvature = X.T @ ((p * (1 - p))[:, None] * X) / len(X)
        curvature.flat[:: X.shape[1] + 1] += penalty
        step = np.linalg.solve(curvature, grad)
        scale = 1.0
        initial = objective(v)
        while objective(v - scale * step) > initial - 0.25 * scale * (grad @ step) + 1.0e-15:
            scale *= 0.5
            if scale < 1.0e-12:
                raise ArithmeticError("could not decrease the loss")
        v -= scale * step
    raise ArithmeticError("the requested fit accuracy was not reached")
