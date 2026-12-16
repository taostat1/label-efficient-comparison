"""An audit of one proposed encoder and penalty over the whole grid.

All inputs must be available before sampling. Only buy(i) may read the
unknown answer at i. The fixed and population interfaces both use audit().
"""

from dataclasses import dataclass
from collections.abc import Callable
import numpy as np

Buy = Callable[[int], int]


@dataclass(frozen=True)
class Audit:
    passed: bool
    positions: tuple[int, ...]
    signs: tuple[int, ...]
    closed_at: tuple[int, ...]
    status: str


@dataclass(frozen=True)
class Selection:
    choice: int | None
    nominees: tuple[int, ...]
    purchases: tuple[tuple[int, int], ...]
    attempts: tuple[Audit, ...]
    completed: bool  # all remaining labels were read as a fallback


def _array(x, ndim):
    z = np.array(x, dtype=float, copy=True)
    if z.ndim != ndim or not np.isfinite(z).all():
        raise ValueError("expected a finite array of the specified rank")
    return z


def _setup(c, D, m):
    c, D, m = _array(c, 1), _array(D, 2), _array(m, 1)
    if not len(c) or D.shape != (len(c), len(m)) or np.any(abs(m) >= 1):
        raise ValueError("need one coefficient per row and sign; forecasts must be interior")
    return c, D, m


def _vector(x, size):
    return _array(np.broadcast_to(np.asarray(x, dtype=float), (size,)), 1)


def _sign(buy, i):
    s = buy(int(i))
    if isinstance(s, (bool, np.bool_)) or s not in (-1, 1):
        raise ValueError("buy(i) must return -1 or +1")
    return int(s)


def _limits(g, delta):
    if not (np.isfinite(g) and g > 0 and 0 < delta < 1):
        raise ValueError("require g > 0 and 0 < delta < 1")


def probabilities(c, D, m, threshold):
    """Joint exposure and predicted second-moment allocation on OPEN rows."""
    c, D, m = _setup(c, D, m)
    if not len(m):
        raise ValueError("no remaining positions")
    w = abs(D)
    sd = np.sqrt(1 - m * m)
    tiny = np.full(len(c), 1e-14)
    h = np.maximum.reduce([_vector(threshold, len(c)) - c - D @ m, (w * sd).max(1), tiny])
    z = (w / h[:, None]) * (1 + ((w @ sd) / h)[:, None] * sd)
    q = np.linalg.norm(z, axis=0)
    if not q.any():
        return np.ones(len(q)) / len(q)
    q = np.maximum(q, q.mean() * 1e-12)
    if not np.isfinite(q.sum()):
        raise ArithmeticError("rescale the rows and thresholds")
    return q / q.sum()


def stakes(c, D, m, threshold, q):
    """Solve the one-draw information projection by a bounded bisection."""
    c, D, m = _setup(c, D, m)
    q = _array(q, 1)
    if q.shape != m.shape or np.any(q <= 0) or abs(q.sum() - 1) > 1e-10:
        raise ValueError("expected a positive distribution")
    w = 2 * abs(D)
    tau = _vector(threshold, len(c)) - c + w.sum(1) / 2
    p = (1 + np.sign(D) * m) / 2
    lo = np.zeros(len(c))
    hi = 5 / np.maximum(w.sum(1), 1e-14)
    for _ in range(33):
        eta = (lo + hi) / 2
        x = eta[:, None] * (w / q)
        d = np.hypot(x - 1, 2 * np.sqrt(x * p))
        u = np.where(
            x > 1, (x - 1 + d) / np.maximum(2 * x, 1e-15), 2 * p / np.maximum(1 - x + d, 1e-15)
        )
        below = (w * u).sum(1) < tau
        lo, hi = np.where(below, eta, lo), np.where(below, hi, eta)
    eta = (lo + hi) / 2
    # Closed form of the same projection for an equal-weight row.
    if q.size and np.ptp(q) == 0:
        W = w.sum(axis=1)
        keep = ((np.ptp(w, axis=1) == 0) & (np.ptp(p, axis=1) == 0)
                & (W > 0) & (tau > 0) & (tau < W))
        if keep.any():
            v = tau[keep] / W[keep]
            eta[keep] = np.clip((v - p[keep, 0]) / (v * (1 - v)), 0., 5.) / W[keep]
    return eta


def audit(
    c, D, m, buy: Buy, *, threshold, level, rng, review=None, sampling=None, limit=None, guard=1e-9
):
    """Check all affine rows c + D @ s <= threshold in one purchase order.

    A count check using the strict threshold m0+1 is represented by the
    population adapter. guard makes deterministic and log crossings conservative.
    review receives only the revealed prefix and can end an attempt. A False
    result does not authorize a choice. A new attempt needs its own level.
    """
    c, D, m = _setup(c, D, m)
    if not np.isfinite(guard) or guard <= 0:
        raise ValueError("guard must be positive")
    H, n = D.shape
    level, threshold = _vector(level, H), _vector(threshold, H)
    if not np.all((level > 0) & (level < 1)):
        raise ValueError("each row needs an error level in (0, 1)")
    if limit is None:
        limit = n
    if not isinstance(limit, (int, np.integer)) or limit < 0:
        raise ValueError("limit must be a nonnegative integer")
    radius = abs(D).sum(1)
    upper = c + radius
    close = np.where(upper + guard <= threshold, 0, -1)
    positions, signs = [], []

    def result(status):
        return Audit(
            bool((close >= 0).all()), tuple(positions), tuple(signs), tuple(map(int, close)), status
        )

    live = close < 0
    if not live.any():
        return result("range")
    if not n or np.any((threshold - c + radius)[live] <= 1e-13):
        return result("no open range")
    q = (
        probabilities(c[live], D[live], m, threshold[live])
        if sampling is None
        else _array(sampling, 1)
    )
    if q.shape != m.shape or (q <= 0).any() or not np.isfinite(q.sum()):
        raise ValueError("sampling weights must be finite and strictly positive")
    q = q / q.sum()
    eta = stakes(c, D, m, threshold, q)
    eta[~live] = 0.0
    v = eta[:, None] * D
    beta = 0.5 * (q + np.hypot(q + 2 * v * m, 2 * v * np.sqrt(1 - m * m)))
    normalizer = beta.sum(1) + eta * (c - threshold)
    log_e = np.zeros(H)
    # Independent exponential clocks implement sampling without replacement.
    order = np.argsort(rng.exponential(size=n) / q, kind="stable")
    mass = np.cumsum(q[order][::-1])[::-1]
    for t, i in enumerate(order[:limit]):
        if review is not None and review(tuple(positions), tuple(signs)):
            return result("review")
        live = close < 0
        if np.any(normalizer[live] <= 0):
            return result("degenerate denominator")
        s = _sign(buy, i)
        positions.append(int(i))
        signs.append(s)
        num = beta[:, i] - v[:, i] * s
        if (num[live] < 0).any():
            return result("rounding")
        with np.errstate(divide="ignore"):
            log_e[live] += np.log(num[live]) - np.log(q[i] / mass[t]) - np.log(normalizer[live])
        upper += D[:, i] * s - abs(D[:, i])
        normalizer -= num
        passed = (upper + guard <= threshold) | (log_e >= -np.log(level) + guard)
        close[live & passed] = t + 1
        if np.all(close >= 0):
            return result("passed")
    return result("limit")


def _schedule(n, review_at):
    if review_at is None:
        times = ()
    elif isinstance(review_at, (int, np.integer)):
        times = (review_at,)
    else:
        times = tuple(review_at)
    if (
        len(times) > 2
        or any(not isinstance(t, (int, np.integer)) or not 0 < t < n for t in times)
        or tuple(sorted(set(times))) != times
    ):
        raise ValueError("give up to two increasing interior review counts")
    shares = ((1.0,), (0.8, 0.2), (0.8, 0.15, 0.05))[len(times)]
    pending = set(times)
    return shares, pending


def choose_fixed(
    c, D, m, buy: Buy, *, g, delta, rng, review_at=None, update=None, fit_error=0.0, complete=True
):
    """Select one row of a fixed-plan grid.

    c[a] + D[a] @ s is the mean loss of fit a. Already-bought contributions
    belong in c. fit_error bounds numerical error in a pairwise difference.
    review_at can specify one or two purchase counts on the original order.
    A single review reserves .2*delta, two reserve .15*delta and .05*delta
    for successive replacements. At a review, update(indices, signs) can give
    new means for all positions, using only the complete purchased prefix.
    Retaining a nominee preserves the original audit and does not spend a level.
    """
    _limits(g, delta)
    c, D, m = _setup(c, D, m)
    if not np.isfinite(fit_error) or not 0 <= fit_error <= g:
        raise ValueError("fit_error must be a valid pairwise bound in [0,g]")
    shares, pending = _schedule(len(m), review_at)
    a = int(np.argmin(c + D @ m))
    observed = np.zeros(len(m), dtype=np.int8)
    record, history, proposals = [], [], []

    def read(i):
        if observed[i]:
            raise RuntimeError("attempted double purchase")
        observed[i] = _sign(buy, i)
        record.append((int(i), int(observed[i])))
        return int(observed[i])

    def done(choice, filled=False):
        return Selection(choice, tuple(proposals), tuple(record), tuple(history), filled)

    if len(c) == 1:
        proposals.append(a)
        return done(a)
    for share in shares:
        proposals.append(a)
        keys = np.flatnonzero(observed == 0)
        opponents = np.arange(len(c)) != a
        start = c + D @ observed
        diff = D[a, keys] - D[opponents][:, keys]
        gap = start[a] - start[opponents] + fit_error
        replacement = None

        def review(indices, signs):
            nonlocal replacement
            if len(record) not in pending:
                return False
            pending.remove(len(record))
            paid, answers = zip(*record)
            pred = m if update is None else _array(update(paid, answers), 1)
            if pred.shape != m.shape or np.any(abs(pred) >= 1):
                raise ValueError("invalid updated forecasts")
            scores = c + D @ np.where(observed, observed, pred)
            b = int(np.argmin(scores))
            if scores[a] - scores[b] > g / 2:
                replacement = b, pred
                return True
            return False

        result = audit(
            gap,
            diff,
            m[keys],
            lambda i: read(keys[i]),
            threshold=g,
            level=delta * share,
            rng=rng,
            review=review if pending else None,
        )
        history.append(result)
        if result.passed:
            return done(a)
        if replacement is None:
            break
        a, m = replacement
    if not complete:
        return done(None)
    for i in np.flatnonzero(observed == 0):
        read(i)
    return done(int(np.argmin(c + D @ observed)), True)


def audit_population(
    predicted,
    error_prob,
    margins,
    costs,
    m0,
    buy: Buy,
    *,
    g,
    delta,
    design_levels,
    fallback_level,
    rng,
    review=None,
):
    """Audit a proposal fixed before the design calculations.

    Whenever there are at most m0 mistakes, require the certified row
    gap_b <= margins[b] + costs[b] @ errors, with errors=(1-predicted*s)/2.
    design_levels contains the two one-sided failure allowances for each row.
    The fallback is external and must use independent, correctly leveled data.
    """
    _limits(g, delta)
    b, c = _array(predicted, 1), _array(margins, 1)
    if not len(c):
        raise ValueError("at least one challenger is required")
    W, forecast = _array(costs, 2), _array(error_prob, 1)
    allowance = _array(design_levels, 1)
    if (
        not np.all(abs(b) == 1)
        or W.shape != (len(c), len(b))
        or forecast.shape != b.shape
        or np.any(W < 0)
        or (forecast < 0).any()
        or (forecast > 1).any()
        or allowance.shape != (2,)
        or np.any(allowance < 0)
        or not 0 <= fallback_level < delta
        or allowance.sum() >= delta - fallback_level
        or not isinstance(m0, (int, np.integer))
        or not 0 <= m0 <= len(b)
    ):
        raise ValueError("invalid error envelope or allowances")
    slack = g - c
    if np.any(slack <= 0):
        return Audit(False, (), (), (), "nonpositive margin")
    active = (
        np.sort(W, axis=1)[:, -m0:].sum(1) >= slack - 1e-12 if m0 else np.zeros(len(c), dtype=bool)
    )
    price = np.vstack([np.ones(len(b)), W[active]])
    norm = price / np.r_[m0 + 1, slack[active]][:, None]
    levels = np.full(len(norm), delta - fallback_level - allowance.sum())
    levels[0] = delta - fallback_level
    if not len(b):
        return Audit(True, (), (), (0,), "range")
    t = np.sqrt(np.maximum(forecast, 1e-10))
    m = b * (1 - 2 * np.clip(0.25 * t / (norm @ t).max(), 1e-5, 0.4))
    return audit(
        0.5 * g * norm.sum(1),
        -0.5 * g * norm * b,
        m,
        buy,
        threshold=g,
        level=levels,
        rng=rng,
        review=review,
    )


def population_fallback(losses, caps, *, g, level, fit_error=0.0, guard=1.0e-9):
    """Select after complete purchase using independent full refits.

    losses (draws by rules) contains losses on the full test pool.
    caps[a] is fixed before simulation and strictly bounds the true loss of
    a on every design, with enough room for the pairwise fit error. Each
    empirical difference is increased by fit_error. Return None if unresolved.
    """
    _limits(g, level)
    L = _array(losses, 2)
    n, h = L.shape
    B = _vector(caps, h)
    if (
        not n
        or h < 2
        or not np.isfinite(fit_error)
        or fit_error < 0
        or not np.isfinite(guard)
        or guard <= 0
        or np.any(L < 0)
    ):
        raise ValueError("invalid losses or numerical allowances")
    cost = np.log(level) - np.log(2 * (h - 1))
    for a in np.argsort(L.mean(0), kind="stable"):
        diff = L[:, a, None] - L + fit_error
        if np.any(B[a] <= diff):
            raise ValueError("the prespecified cap must dominate every difference")
        # B - exp(mean(log(B-X)) + log(gamma)/n), in stable form
        bound = -B[a] * np.expm1(np.log1p(-diff / B[a]).mean(0) + cost / n)
        if np.all(np.delete(bound, a) + guard <= g):
            return int(a)
    return None


def choose_population(
    n_positions,
    scores,
    build,
    buy: Buy,
    *,
    g,
    delta,
    rng,
    review_at=None,
    initial=None,
    fallback_level=0.0,
    fallback=None,
):
    """Run a population audit with optional replacement and independent completion.

    scores(paid) returns one forecast loss per combination in a fixed order.
    paid has one entry per initially missing training sign and zero for unknowns.
    initial can override the first nomination (e.g. a pilot tie-breaking rule).

    build(paid, nominee, allowance, generator) first predicts the remaining signs,
    then uses fresh independent design draws. It returns exactly the named
    audit_population inputs predicted, error_prob, margins, costs, m0 and
    design_levels. Omit the nominee from the comparison rows. Columns are the
    still-unpaid positions in increasing order. The two design levels must fit
    inside the current attempt's allowance. A replacement reruns build.

    fallback(paid, generator) is optional. It returns the losses, caps and
    pairwise fit_error for population_fallback using fresh training designs.
    Only that independent check uses fallback_level. The caller supplies valid
    bounds and prior information. Only buy has access to unpaid answers.
    """
    _limits(g, delta)
    if not isinstance(n_positions, (int, np.integer)) or n_positions < 0:
        raise ValueError("the number of missing positions must be a nonnegative integer")
    if not 0 <= fallback_level < delta or (fallback is None) != (fallback_level == 0):
        raise ValueError("reserve a positive level exactly when a fallback is provided")
    shares, pending = _schedule(n_positions, review_at)
    observed = np.zeros(n_positions, dtype=np.int8)
    record, proposals, history = [], [], []
    first = _array(scores(observed.copy()), 1)
    if len(first) < 2:
        raise ValueError("the population grid needs at least two entries")
    a = int(np.argmin(first)) if initial is None else initial
    if not isinstance(a, (int, np.integer)) or not 0 <= a < len(first):
        raise ValueError("invalid initial proposal")
    a = int(a)

    def read(i):
        if observed[i]:
            raise RuntimeError("attempted double purchase")
        observed[i] = _sign(buy, i)
        record.append((int(i), int(observed[i])))
        return int(observed[i])

    def done(choice, completed=False):
        return Selection(choice, tuple(proposals), tuple(record), tuple(history), completed)

    def fresh():
        return np.random.default_rng(rng.integers(0, 2**32, size=4, dtype=np.uint32))

    for share in shares:
        proposals.append(a)
        keys = np.flatnonzero(observed == 0)
        level = share * (delta - fallback_level)
        args = dict(build(observed.copy(), a, level, fresh()))
        if set(args) != {"predicted", "error_prob", "margins", "costs", "m0", "design_levels"}:
            raise ValueError("incomplete population comparison")
        if np.shape(args["costs"]) != (len(first) - 1, len(keys)):
            raise ValueError("compare with every rival on exactly the remaining positions")
        replacement = None

        def review(indices, signs):
            nonlocal replacement
            if len(record) not in pending:
                return False
            pending.remove(len(record))
            new = _array(scores(observed.copy()), 1)
            if new.shape != first.shape:
                raise ValueError("the comparison grid must stay fixed")
            b = int(np.argmin(new))
            if new[a] - new[b] > g / 2:
                replacement = b
                return True
            return False

        result = audit_population(
            **args,
            buy=lambda i: read(keys[i]),
            g=g,
            delta=level,
            fallback_level=0.0,
            rng=rng,
            review=review if pending else None,
        )
        history.append(result)
        if result.passed:
            return done(a)
        if replacement is None:
            break
        a = replacement

    if fallback is None:
        return done(None)
    for i in np.flatnonzero(observed == 0):
        read(i)
    losses, caps, error = fallback(observed.copy(), fresh())
    if np.ndim(losses) != 2 or np.shape(losses)[1] != len(first):
        raise ValueError("fallback must use the original grid")
    return done(population_fallback(losses, caps, g=g, level=fallback_level, fit_error=error), True)
