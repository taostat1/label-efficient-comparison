"""End-to-end label ceilings for the two score definitions.

The bounds count distinct label purchases.
Labels in the final sample are read before the limit on other purchases.
Compare the label limit with the table size before generating any draws.
"""

from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class Limit:
    groups: int
    q: int
    budget: int
    active: bool
    outside_final: int
    final: int
    delta_f: float

    @property
    def early_limit(self):
        return self.budget if self.active else self.outside_final

    @property
    def total_bound(self):
        return self.final + min(self.outside_final, 2 * self.budget)


def purchase_limit(k, r, lower, g, delta, positions, final):
    """Explicit common bound. Input sizes count individual answers."""
    if not (
        k >= 2
        and r >= 1
        and lower > 0
        and g > 0
        and 0 < delta < 1
        and 0 <= final <= positions
    ):
        raise ValueError("Invalid design")
    T = 1.0 / lower
    df = 0.02 * delta
    a = 16.0 * T * T * (9.0 + T)
    b = 12.0 * (1.0 + 1.5 * T + 0.25 * T * T)
    C = T + 2.0 * a + 2.0 * math.sqrt(T * a * b) / math.expm1(math.log(2.0) / 8)
    # Conservative roundoff pad. q can be much larger than the finite table.
    q = math.ceil((8 * C / g) ** 2 * (1.0 + 1e-12))
    h = math.ceil(8.0 * math.log(k / df) + 1e-12)
    if h % 2 == 0:
        h += 1
    B = 10 * q * h
    return Limit(h, q, B, 2 * B < positions - final, positions - final, final, df)


def fixed_tail(coeff, g, df, fit_error=0.0):
    """Upper cost for the tail only, after acquiring the training union."""
    if not 0 < df < 1 or not 0 <= fit_error < g:
        raise ValueError("invalid tolerance")
    n = len(coeff)
    w = np.ptp(coeff, axis=0)
    rank = np.argsort(-w, kind="stable")
    D = np.r_[np.cumsum(w[rank[::-1]])[::-1], 0.0]
    room = g - fit_error
    m = np.ceil(2 * (D / room) ** 2 * math.log((n - 1) / df) * (1.0 + 1.0e-12)) * (
        D > room
    )
    j = int(np.argmin(np.arange(len(D)) + m))
    return j, int(m[j]), rank, w


def finish_fixed(c, d, buy, g, df, rng, fit_error=0.0):
    """All signs use a shared cache, including early audit purchases."""
    j, m, rank, w = fixed_tail(d, g, df, fit_error)
    b = c.copy()
    for i in rank[:j]:
        b += d[:, i] * buy(int(i))
    if m:
        rem = rank[j:]
        p = w[rem] / w[rem].sum()
        ids, cnt = np.unique(
            rng.choice(len(p), m, replace=True, p=p), return_counts=True
        )
        for t, n in zip(ids, cnt):
            i = int(rem[t])
            # Estimate differences to rule 0 to remove a common fluctuation.
            b += (d[:, i] - d[0, i]) * buy(i) * (n / (m * p[t]))
    return int(b.argmin())


def size_at_level(q, j):
    """Exact floor(q 2^(-5j/4)); integer arithmetic avoids rounding at boundaries."""
    return math.isqrt(math.isqrt((q**4) >> (5 * j)))


def correction(indices, j, test, loss, rng):
    """One coupled correction at level j in Appendix A.4.

    'indices' lists individual attribute occurrences without reading labels. 'loss'
    obtains missing answers only for its own training and test arguments
    and returns the whole grid's loss vector on the SAME one test attribute.
    """
    n = len(indices)
    L = (n - 1).bit_length()
    if j < 0 or not n:
        raise ValueError("invalid training size or level")
    if j > L:
        return None
    size = n
    for _ in range(L - j):
        if size == 1:
            break
        k = size // 2
        size = k if rng.integers(size) < k else size - k
    if j and size == 1:
        return None
    # Equivalent to traversing a uniform random permutation. Draw positions,
    # not distinct object IDs, if the original training sample has duplicates.
    sub = rng.choice(indices, size, replace=False)
    val = loss(sub, test)
    if not j:
        return val
    k = size // 2
    return val - (k * loss(sub[:k], test) + (size - k) * loss(sub[k:], test)) / size


def group(q, draw, loss, rng):
    """Independent estimates of the terms of the telescoping sum."""
    acc = 0.0
    j = 0
    while n := size_at_level(q, j):
        term = 0.0
        for _ in range(n):
            ids, v = draw(rng)
            val = correction(ids, j, v, loss, rng)
            if val is not None:
                term = term + val
        acc = acc + term / n
        j += 1
    return acc


def complete(limit, draw, loss, rng):
    """Run only when the common limit is smaller than half the unpaid table.
    Otherwise read the whole table and compare as in Appendix C.4.
    """
    if not limit.active:
        raise ValueError("Use full-table completion at this table size.")
    samples = [group(limit.q, draw, loss, rng) for _ in range(limit.groups)]
    return int(np.median(samples, axis=0).argmin())


def row_indices(objects, r):
    """Flatten training occurrences, keeping repeated object indices."""
    if r < 1:
        raise ValueError("need one or more attributes")
    return (
        np.asarray(objects, dtype=np.int64).reshape(-1, 1) * r + np.arange(r)
    ).ravel()


def fixed_draw(plan, r=1):
    def draw(rng):
        train, valid = plan[rng.integers(len(plan))]
        return row_indices(train, r), int(rng.choice(valid)) * r + int(rng.integers(r))

    return draw


def population_draw(train, test, n, r=1):
    def draw(rng):
        return row_indices(rng.choice(train, n, replace=True), r), int(
            rng.choice(test)
        ) * r + int(rng.integers(r))

    return draw


def all_paid_loss_comparison(fresh, caps, g, df, first=4096):
    """Full-table decision with exact loss oracles. fresh must generate iid
    losses, one vector for the full grid with a fresh training sample.
    """
    h = len(caps)
    if max(caps) <= g:
        return 0
    caps = np.maximum(np.asarray(caps), g + 0.01)
    log = np.zeros((h, h))
    passed = np.eye(h, dtype=bool)
    for _ in range(first):
        v = fresh()
        log += np.log((caps[:, None] - v[:, None] + v[None, :]) / (caps[:, None] - g))
        passed |= log >= math.log(2 * (h - 1) / df) + 1e-9
        if passed.all(1).any():
            return int(passed.all(1).argmax())
    count = math.ceil(2 * (max(caps) / g) ** 2 * math.log(4 * h / df))
    v = np.zeros(h)
    for _ in range(count):
        v += fresh()
    return int(v.argmin())


class LimitReached(Exception):
    """The next query would exceed the allowance for the early procedure."""


@dataclass
class Result:
    choice: int
    final: int
    early: int
    more: int
    route: str
    answers: dict

    @property
    def total(self):
        return len(self.answers)


def select(limit, final_ids, oracle, early, whole, draw, loss, rng):
    """Complete common wrapper with one cache, for either target.

    final_ids gives the required final answer positions, with duplicates
    allowed. early(read) does all preparation and auditing and returns a
    grid index or None. Allocate at most delta-delta_f to this procedure
    if it is allowed to reach the independent comparison. whole(read,df,rng)
    is a full-data comparison at level df. loss(train,test,read) returns
    the vector of all rules' losses on one test attribute
    and must read only the training and test positions of this draw.
    draw and the loss function obey the hypotheses of Theorem 5. The
    completion generator rng must be independent of all early randomness.
    """
    answers = {}

    def read(i):
        if i not in answers:
            if len(answers) >= limit.final + limit.outside_final:
                raise ValueError("label position outside declared table")
            ans = oracle(i)
            if ans not in (-1, 1):
                raise ValueError("answers must be signs")
            answers[i] = int(ans)
        return answers[i]

    for i in final_ids:
        read(i)
    if len(answers) != limit.final:
        raise ValueError("wrong distinct final count")

    def first(i):
        if i not in answers and len(answers) - limit.final >= limit.early_limit:
            raise LimitReached
        return read(i)

    try:
        choice = early(first)
    except LimitReached:
        choice = None
    n = len(answers)
    route = "audit"
    if choice is None:
        if limit.active:
            choice = complete(limit, draw, lambda a, b: loss(a, b, read), rng)
            route = "coupled"
        else:
            choice = whole(read, limit.delta_f, rng)
            route = "full"
    if choice is None or len(answers) > limit.total_bound:
        raise ValueError("incomplete choice or invalid purchase count")
    return Result(
        int(choice), limit.final, n - limit.final, len(answers) - n, route, answers
    )
