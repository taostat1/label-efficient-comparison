"""Small finite checks of the conditional audit and the cost proofs.
Run with the Python standard library. All probability calculations are exact.
"""

from fractions import Fraction as F
from itertools import product
import json, math
from pathlib import Path


def audit_tree(N=5):
    """Adapt the query probabilities and the proposal to the paid history.
    The first two answers can trigger a replacement and erase all evidence.
    The potential-table distribution is never supplied to the policy.
    """
    raw = ((5, -2, 4, -2, 3), (-4, 3, 1, 4, -2), (1, -3, -4, -2, 1), (3, 2, 2, 2, -5))
    A = tuple(tuple(F(x, 10) for x in v) for v in raw)
    public = (F(1, 8), F(1, 16), F(1, 12), F(-1, 16))
    guess = (F(-4, 5), F(2, 5), F(-1, 2), F(1, 5), F(2, 3))
    g = F(1, 10)
    budgets = (F(1, 8), F(1, 16))

    def scores(s):
        return [c + sum(a * b for a, b in zip(v, s)) for c, v in zip(public, A)]

    def propose(s):
        yy = scores(s)
        return min(range(4), key=yy.__getitem__)

    a0 = propose(guess)
    counter = dict(nodes=0, conditional=0, renewals=0, early=0, updates=0)

    def walk(h, U, a, bet, rev):
        counter["nodes"] += 1
        pre = [s if i not in U else 0 for i, s in enumerate(truth)]
        c = scores(pre)
        active = {}
        for b, w in bet.items():
            if w < 1 / budgets[rev] and c[a] - c[b] + sum(abs(A[a][i] - A[b][i]) for i in U) > g:
                active[b] = w
        if not active:
            counter["early"] += int(bool(U))
            return F(loss[a] > min(loss) + g)
        if not rev and len(h) == 2:
            pred = [v if i in U else truth[i] for i, v in enumerate(guess)]
            other = propose(pred)
            if scores(pred)[a] - scores(pred)[other] > g / 2:
                counter["renewals"] += 1
                return walk(h, U, other, {i: F(1) for i in range(4) if i != other}, 1)
        if not U:
            return F(0)
        u = {
            i: 1 + sum(abs(A[a][i] - A[b][i]) * (1 + abs(w - 1)) for b, w in active.items())
            for i in U
        }
        p = {i: t / sum(u.values()) for i, t in u.items()}
        updates = {i: {} for i in U}
        for b, w in active.items():
            eta = F(2 + len(h), 3)
            d = {i: A[a][i] - A[b][i] for i in U}
            beta = {i: eta * abs(d[i]) + p[i] / 3 for i in U}
            den = sum(beta.values()) + eta * (c[a] - c[b] - g)
            assert den > 0
            fac = {i: (beta[i] - eta * d[i] * truth[i]) / (p[i] * den) for i in U}
            mean = sum(p[i] * fac[i] for i in U)
            assert mean == 1 - eta * (loss[a] - loss[b] - g) / den
            if loss[a] - loss[b] >= g:
                counter["conditional"] += 1
                assert mean <= 1
            for i in U:
                updates[i][b] = w * fac[i]
            counter["updates"] += 1
        return sum(p[i] * walk(h + (i,), U - {i}, a, updates[i], rev) for i in U)

    bad = []
    for truth in product([-1, 1], repeat=N):
        loss = scores(truth)
        e = walk((), set(range(N)), a0, {i: F(1) for i in range(4) if i != a0}, 0)
        assert 0 <= e <= sum(budgets)
        bad.append(e)
    return dict(tables=len(bad), worst=str(max(bad)), level=str(sum(budgets)), **counter)


def count_tree(n=6):
    """Equality belongs to the null for the strict count check."""
    k = 2
    alpha = F(1, 10)

    def walk(U, m, w):
        if m + len(U) < k + 1 or w >= 1 / alpha:
            return F(1)
        if not U:
            return F(0)
        den = F(len(U), 8) + len(U) + m - k - 1
        assert den > 0
        mass = sum(1 + i for i in U)
        z = F(0)
        for i in U:
            p = F(i + 1, mass)
            factor = (F(9, 8) - truth[i]) / (p * den)
            z += p * walk(U - {i}, m + truth[i], w * factor)
        return z

    val = []
    for truth in product([0, 1], repeat=n):
        if sum(truth) >= k + 1:
            prob = walk(set(range(n)), 0, F(1))
            assert prob <= alpha
            val.append(prob)
    return dict(nulls=len(val), worst=str(max(val)), level=str(alpha))


def random_design():
    """Enumerate a two-point distribution of random design bounds."""
    alpha = F(1, 20)
    K = F(1)
    draws = 5
    # Starting from two intercepts, compare the exact Markov event behind
    # the affine bound to its allowed probability.
    a = (F(-1, 2), F(1, 4))
    prices = ((F(1, 4), F(1, 4)), (F(1, 2), F(1, 8)))
    worst = F(0)
    for errors in product([0, 1], repeat=2):
        y = [a[j] + sum(s * w for s, w in zip(errors, prices[j])) for j in (0, 1)]
        E = sum(y) / 2
        mass = F(0)
        mean = F(0)
        for draws_i in product([0, 1], repeat=draws):
            val = math.prod((K - y[j]) / (K - E) for j in draws_i)
            mass += F(val >= 1 / alpha, 2**draws)
            mean += val / 2**draws
        assert mean == 1 and mass <= alpha
        worst = max(worst, mass)
    return dict(paths=4 * 2**draws, worst=str(worst), level=str(alpha))


if __name__ == "__main__":
    print(
        json.dumps(dict(choice=audit_tree(), count=count_tree(), design=random_design()), indent=2)
    )
