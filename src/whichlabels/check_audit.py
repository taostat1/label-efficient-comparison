"""Outward rounding for the terminal evidence in a recorded affine audit.

The weights, forecasts and stakes are taken as fixed before drawing the
order. An input float is interpreted as its exact dyadic value. The check
covers only this conditional layer. It does not check logistic optimization,
the generation of the random clocks, or the validity of a population bound.
"""

import numpy as np
from flint import arb, ctx
from .interval_certificate import f


class AffineReplay:
    """One immutable set of rows can be checked against several audit paths."""

    def __init__(self, c, d, means, q, eta, thresholds, *, bits=128, prices=None):
        self.bits = bits
        with ctx.workprec(bits):
            if bits < 80:
                raise ValueError("use at least 80 bits")
            self.q = tuple(map(f, q))
            self.mass = sum(self.q, arb(0))
            self.size = len(self.q)
            mu = tuple(map(f, means))
            if not all(u > 0 and u.is_finite() for u in self.q):
                raise ValueError("weights must be positive and finite")
            if len(mu) != self.size or not all(abs(u) < 1 for u in mu):
                raise ValueError("means must be strictly interior")
            self.rows = []
            for j, (c0, ds, eta0, t0) in enumerate(zip(c, d, eta, thresholds, strict=True)):
                t = f(t0)
                e = f(eta0)
                if not e >= 0:
                    raise ValueError("invalid stake")
                if prices is None:
                    base = f(c0)
                    D = [f(u) for u in ds]
                else:
                    # Convert the prices algebraically here to avoid using
                    # a pre-rounded intercept for the strict integer count.
                    costs, limits, signs = prices
                    if not f(limits[j]) > 0 or not np.isin(signs, [-1, 1]).all():
                        raise ValueError("invalid error-count row")
                    wt = [t * f(v) / (2 * f(limits[j])) for v in costs[j]]
                    if not all(u >= 0 for u in wt):
                        raise ValueError("invalid cost")
                    base = sum(wt, arb(0))
                    D = [-int(s) * w for s, w in zip(signs, wt, strict=True)]
                if len(D) != self.size:
                    raise ValueError("coefficient count differs from order length")
                worst = base + sum(map(abs, D), arb(0))
                if worst < t:
                    self.rows.append((worst, t, None, None, D, None))
                    continue
                a = [e * val for val in D]
                beta = [
                    (u + ((u + 2 * v * w) ** 2 + 4 * v * v * (1 - w * w)).sqrt()) / 2
                    for u, v, w in zip(self.q, a, mu, strict=True)
                ]
                if not all(p >= abs(z) for p, z in zip(beta, a, strict=True)):
                    raise ArithmeticError("factor positivity is uncertain")
                norm = sum(beta, arb(0)) + e * (base - t)
                self.rows.append((worst, t, beta, a, D, norm))

    def check(self, positions, answers, closed, levels):
        """Return one sufficient reason at each recorded closing time."""
        with ctx.workprec(self.bits):
            if (
                len(positions) != len(answers)
                or len(set(positions)) != len(positions)
                or any(s not in (-1, 1) for s in answers)
                or any(
                    not isinstance(i, (int, np.integer)) or i < 0 or i >= self.size
                    for i in positions
                )
            ):
                raise ValueError("invalid purchased prefix")
            reasons = []
            for row, cut, level in zip(self.rows, closed, levels, strict=True):
                if not isinstance(cut, (int, np.integer)) or not 0 <= cut <= len(positions):
                    raise ValueError("invalid closing times")
                upper, t, beta, a, D, norm = row
                wealth = arb(1)
                mass = self.mass
                alpha = f(level)
                if not (alpha > 0 and alpha < 1):
                    raise ValueError("invalid level")
                if upper < t:
                    reasons.append("range")
                    continue
                for k in range(cut):
                    i = int(positions[k])
                    s = int(answers[k])
                    if not (mass > 0 and norm > 0):
                        raise ArithmeticError("nonpositive normalizer")
                    numerator = beta[i] - a[i] * s
                    wealth *= (numerator * mass) / (norm * self.q[i])
                    upper += D[i] * s - abs(D[i])
                    mass -= self.q[i]
                    norm -= numerator
                if upper < t:
                    reasons.append("range")
                elif alpha * wealth >= 1:
                    reasons.append("evidence")
                else:
                    raise ArithmeticError(f"row {len(reasons)} at {cut} has no verified crossing")
            return reasons
