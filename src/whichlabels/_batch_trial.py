"""Fixed-plan batch inference used by the package and by study drivers."""

import time
import numpy as np
from ._batch_buy import cp_reveal
from ._intervals import mapping_guard


def batch_trial(poly, plan, cache, rng, checks, g, delta, refine_bound, working):
    mass = float(np.abs(poly["coef"]).sum())
    c = float(poly["constant"])
    eps = poly["epsilon"]
    drift = mapping_guard(poly["coef"], plan["cdf"], mass)
    guard = 2e-9
    if drift >= guard:
        raise ArithmeticError("proposal rounding exceeds its bound")
    p = (0, 1)
    pars = {p: (c, mass, eps, guard)}
    start = time.perf_counter()
    upper = np.array([[0.0, c + mass + eps + guard], [-c + mass + eps + guard, 0.0]])
    prior = 0
    prev = 0
    history = []
    choice = "unresolved"
    for n in checks:
        ix = np.searchsorted(plan["cdf"], rng.random(n - prev), side="right")
        stream = np.column_stack((poly["left"][ix], poly["right"][ix], np.sign(poly["coef"][ix])))
        pick, raw, counts, unknown, matrix = cp_reveal(
            {p: stream},
            pars,
            upper,
            {p: eps},
            {p: prior},
            {p: n},
            delta / len(checks),
            cache,
            working,
            (0, 1),
            g,
        )
        sl, su = raw[p]
        refined = False
        if pick is None and not unknown and refine_bound is not None and (su <= g or sl >= -g):
            new = float(refine_bound())
            if not np.isfinite(new) or new < 0:
                raise ArithmeticError("invalid cached bound")
            eps = min(eps, new)
            refined = True
            matrix[0, 1] = min(matrix[0, 1], su + eps)
            matrix[1, 0] = min(matrix[1, 0], -sl + eps)
            pick = 0 if matrix[0, 1] <= g else 1 if matrix[1, 0] <= g else None
        lo, hi = -matrix[1, 0], matrix[0, 1]
        if lo > hi:
            # An empty intersection supports no decision; use the latest outer interval.
            lo, hi = sl - eps, su + eps
            matrix[0, 1] = hi
            matrix[1, 0] = -lo
            pick = 0 if hi <= g else 1 if lo >= -g else None
        choice = "unresolved" if pick is None else "AB"[pick]
        if pick is None and unknown:
            raise ArithmeticError("a continuing batch has outstanding draws")
        prior = counts[p]
        prev = n
        upper = matrix
        est = c + mass * (2 * (prior + unknown / 2) / n - 1)
        history.append(
            dict(
                draws=int(n),
                successes=prior,
                unrevealed_draws=unknown,
                estimate=est,
                statistical_radius=max(est - sl, su - est),
                statistical_lower=sl,
                statistical_upper=su,
                approximation_radius=eps,
                lower=lo,
                upper=hi,
                labels=cache.count,
                choice=choice,
                interval="CP",
                alpha=delta / len(checks),
                refined=refined,
            )
        )
        if pick is not None:
            break
    return dict(
        choice=choice,
        lower=lo,
        upper=hi,
        estimate=est,
        draws=n,
        seconds=time.perf_counter() - start,
        history=history,
        mapping_error_bound=drift,
        epsilon=eps,
    )
