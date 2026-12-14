"""Check an entire small population choice using interval arithmetic.

The public inputs are dyadic. The sample size is one and there are 64
possible training objects. Four signed design bounds, the simulated
means and the audit factors are computed or checked with Arb. The
integer lottery has the stated draw probabilities under uniform bits.
"""

from random import Random

import numpy as np
from flint import arb, ctx

from whichlabels import probabilities, stakes
from whichlabels.check_audit import AffineReplay
from whichlabels.interval_certificate import check, f, float_up
from whichlabels.population import mean_prices, pair_rows

SIZE = 64
GRID = ((1, 1), (1, 2), (-1, 1), (-1, 2))
SIGNED_LEVEL = 1 / 128
ALPHA = 1 / 32
TOTAL = 3 / 64
G = 1 / 16
LIMIT = 16
DRAWS = 4096
PRECISION = 128


def designs(generator):
    result = []
    for a, (x, penalty) in enumerate(GRID):
        sign = 1 if a == 0 else -1
        # Predicted sign +1 throughout. The 64 public feature rows
        # are identical within a rule, so one calculation serves all draws.
        args = ([[x]], [1], [[1]], [1], penalty, sign)
        cap = check(*args, bits=PRECISION, cap_only=True).intercept
        bound = check(*args, bits=PRECISION)
        if not bound.local:
            raise ArithmeticError("Local certificate did not pass")
        # The direction, cap and sample size are fixed before these draws.
        keys = [[generator.randrange(SIZE)] for _ in range(DRAWS)]
        result.append(mean_prices([bound] * DRAWS, keys, SIZE, cap, SIGNED_LEVEL, bits=PRECISION))
    return pair_rows(result[0], result[1:])


def lottery(q):
    # Positive integer masses summing to a power of two. Their binary64
    # normalized values are exact and sum to one in real arithmetic.
    size = 2**20
    raw = q * (size - len(q))
    counts = 1 + np.floor(raw).astype(int)
    residual = size - int(sum(counts))
    if not 0 <= residual < len(q):
        raise ArithmeticError("Invalid allocation")
    counts[np.argsort(np.floor(raw) - raw, kind="stable")[:residual]] += 1
    if sum(counts) != size or np.any(counts < 1):
        raise ArithmeticError("Invalid weights")
    return list(map(int, counts)), counts / size


def audit(intercepts, weights, generator, buy):
    # In each loss row use a downward-rounded version of g - intercept.
    costs = np.vstack([np.ones(SIZE), weights])
    limits = np.r_[LIMIT + 1, [-float_up(f(c) - f(G)) for c in intercepts]]
    if limits.min() <= 0:
        raise ArithmeticError("No usable slack")
    m = np.full(SIZE, 0.95)
    pred = np.ones(SIZE, dtype=int)
    approximate = 0.5 * costs / limits[:, None]
    c = approximate.sum(1)
    d = -approximate
    threshold = np.ones(len(c))
    mass, q = lottery(probabilities(c, d, m, threshold))
    eta = stakes(c, d, m, threshold, q)
    levels = [TOTAL] + [ALPHA] * (len(c) - 1)
    # Only q and eta depend on the approximate calculation. Each accepted
    # factor is reconstructed from the original weights and limits.
    tests = [
        AffineReplay([0], [[]], m, q, [rate], [1], bits=PRECISION, prices=([a], [b], pred))
        for rate, a, b in zip(eta, costs, limits, strict=True)
    ]
    closed = [-1] * len(tests)
    passed = [None] * len(tests)
    keys = []
    signs = []
    for t in range(SIZE + 1):
        for j, checker in enumerate(tests):
            if closed[j] >= 0:
                continue
            try:
                reason = checker.check(keys, signs, [t], [levels[j]])[0]
            except ArithmeticError:
                continue
            closed[j] = t
            passed[j] = reason
        if min(closed) >= 0:
            return keys, closed, passed
        if t == SIZE:
            break
        value = generator.randrange(sum(mass))
        for i, w in enumerate(mass):
            if value < w:
                break
            value -= w
        if mass[i] <= 0 or not 0 <= value < mass[i]:
            raise ArithmeticError("Bad draw")
        mass[i] = 0
        keys.append(i)
        signs.append(buy(i))
    raise ArithmeticError("No choice certified")


def full_loss(x, lam, s):
    # Independent primal root enclosure for a design with one training
    # item. Its signed training logit is u and its test logit is s*x*u.
    lo, hi = arb(0), arb(1)
    for _ in range(88):
        mid = (lo + hi) / 2
        y = lam * mid * (1 + mid.exp())
        if y < 1:
            lo = mid
        elif y > 1:
            hi = mid
        else:
            break
    if not (lam * lo * (1 + lo.exp()) < 1 and lam * hi * (1 + hi.exp()) > 1):
        raise ArithmeticError("Indeterminate endpoint")
    return (1 + (-int(s) * x * lo.union(hi)).exp()).log()


def run():
    if ALPHA + 2 * SIGNED_LEVEL > TOTAL:
        raise ArithmeticError("Error budget")
    # The hidden table is fixed before design simulation. Only buy sees
    # it during selection. The input test sign is known to be positive.
    truth = tuple(-1 if i in (3, 40) else 1 for i in range(SIZE))
    bought = set()

    def buy(i):
        if i in bought:
            raise ValueError("Duplicate payment")
        bought.add(i)
        return truth[i]

    with ctx.workprec(PRECISION):
        intercepts, weights = designs(Random(42))
        keys, closed, passed = audit(intercepts, weights, Random(43), buy)
        if set(keys) != bought:
            raise ArithmeticError("Payment mismatch")
    # Only now evaluate the true risk, summing over all possible draws.
    with ctx.workprec(192):
        losses = [sum(full_loss(x, lam, s) for s in truth) / SIZE for x, lam in GRID]
        if not all(losses[0] - loss < G for loss in losses):
            raise ArithmeticError("Decision error")
        print("Independent risk means:", [round(float(t), 8) for t in losses])
    print("Verified row crossings:", list(zip(closed, passed, strict=True)))
    print("Distinct training answers used to choose:", len(keys), "of", SIZE)
    return len(keys)


if __name__ == "__main__":
    run()
