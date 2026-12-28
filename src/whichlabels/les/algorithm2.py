"""LES for the validation of the fitted models themselves.

This module takes no test records or historical outcomes. All label access goes through
read(i). The confidence calculation uses A, B, U.
The Gaussian working draws are used to choose tolerances.
"""

from numbers import Real

from scipy.special import ndtri
from scipy.spatial.distance import cdist
import numpy as np
from .curves import levels, masses, advance
from .algorithm1 import allocation


def root(cov):
    eig, vec = np.linalg.eigh(0.5 * (cov + cov.T))
    return vec * np.sqrt(np.maximum(0.0, eig))


def affordable(V, ok, full_ok, r, cap):
    """Largest initial interval of nonnegative paired surplus, capped at cap.

    V and ok are M x B arrays for M candidates and B paired working draws.
    The full-validation winner is satisfactory on draws indexed by full_ok.
    At a tie we must include all draws with the same excess simultaneously.
    """
    k, _ = V.shape
    excess = V - V.min(axis=0)
    order = np.argsort(excess, axis=1, kind="stable")
    ordered = np.take_along_axis(excess, order, axis=1)
    X = np.take_along_axis(ok, order, axis=1).astype(np.int32).cumsum(1)
    Y = full_ok[order].astype(np.int32).cumsum(1)
    last = np.column_stack([ordered[:, :-1] < ordered[:, 1:], np.ones(k, bool)])
    bad = (X < r * Y - 1.0e-10) & last
    idx = np.arange(k)
    cutoff = np.nextafter(ordered[idx, bad.argmax(axis=1)], -np.inf)
    v = np.where(bad.any(1), np.clip(cutoff, 0.0, cap), cap)
    # Use a zero tolerance if no included scenario has a successful reference.
    count = (ordered <= v[:, None]).sum(1)
    reference = Y[idx, np.maximum(count - 1, 0)]
    return np.where((count == 0) | (reference == 0), 0.0, v)


class Planner:
    def __init__(
        self,
        W,
        seed,
        g,
        r=0.95,
        width="quantile",
        mc=1024,
        future_size=1024,
        per_row_constant=None,
    ):
        k, n = W.shape
        if not (
            0 < g
            and 0.5 < r < 1
            and width in ("unit", "quantile")
            and mc > 0
            and mc % 2 == 0
            and future_size > 0
        ):
            raise ValueError("Invalid planning parameters.")
        self.factor = 1.0 if width == "unit" else ndtri(r)
        self.g, self.r = g, r
        self.future_size, self.n = future_size, n
        self.mc = mc
        self.cap_only = False
        self.tasks = None
        # Loss on row i for candidate a = C[a,i]+D[a,i]*sign[i].
        # Default: equal-weight log loss, D = -logit/2. The last candidate
        # is a common origin. Pairwise differences do not depend on it.
        self.D = W * n
        self.C = (
            np.logaddexp(self.D, -self.D)
            if per_row_constant is None
            else np.array(per_row_constant, dtype=float, copy=True)
        )
        self.C -= self.C[[-1]]
        self.D -= self.D[[-1]]
        self.Z = np.empty((n, k))
        self.t = 0
        self.rng = np.random.default_rng([42, 317, seed])

    def add(self, w, working, order, probs, signs, mu):
        """Residual correction using the current draw probability each time."""
        m = len(signs)
        z = order[:m]
        dif = w[:, z] * (np.asarray(signs) - mu[z])
        before = np.empty_like(dif)
        before[:, 0] = working
        before[:, 1:] = working[:, None] + np.cumsum(dif[:, :-1], axis=1)
        scores = before + dif / np.array(probs)
        scores -= scores[[-1]]
        self.Z[self.t : self.t + m] = scores.T
        self.t += m

    def propose(self, paid, ids, mu):
        """Return the tolerances to use in the next block, without buying labels."""
        n, k = self.Z.shape
        if self.t == 0:
            self.debug = None
            return np.full(k, self.g)
        assert self.t == np.count_nonzero(paid)
        z = self.Z[: self.t]
        weight = (n / (n - np.arange(self.t))) ** 2
        weight /= weight.sum()
        center = weight @ z
        residuals = (z - center) * weight[:, None]
        uncertainty = residuals.T @ residuals
        mean_sign = paid.copy()
        mean_sign[ids] = mu
        L = self.C + self.D * mean_sign
        L -= L.mean(1)[:, None]
        if self.tasks is None:
            E = self.D[:, ids] * np.sqrt(1.0 - mu * mu)
            row = (L @ L.T + E @ E.T) / n
            scale = 1.0 / n + 1.0 / self.future_size
        else:
            row = self.tasks.covariance(L, self.D[:, ids], ids, mu, self.future_size)
            scale = 1.0
        u = self.rng.standard_normal((k, self.mc // 2))
        q = self.rng.standard_normal((k, self.mc // 2))
        V = center[:, None] + root(uncertainty) @ np.column_stack([u, -u])
        # Only the simulated *future* center is discounted. The validation
        # winner, proposal, review probabilities and confidence curves retain
        # their complete validation corrections.
        predicted = V if self.tasks is None else self.tasks.center(V)
        T = predicted + root(row * scale) @ np.column_stack([q, -q])
        ok = (T - T.min(0)) <= self.g
        full_ok = ok[V.argmin(0), np.arange(self.mc)]
        i, j = np.argsort(center, kind="stable")[:2]
        se = np.sqrt(max(0.0, row[i, i] + row[j, j] - 2.0 * row[i, j]) * scale)
        maximum = self.g + self.factor * se
        v = (
            np.full(k, maximum)
            if self.cap_only
            else affordable(V, ok, full_ok, self.r, maximum)
        )
        inside = V - V.min(0) <= v[:, None]
        X = (inside & ok).sum(1)
        Y = (inside & full_ok).sum(1)
        assert self.cap_only or np.all(
            (v == 0.0) | ((Y > 0) & (X >= self.r * Y - 1.0e-10))
        )
        self.debug = (float(se), float(maximum), inside.sum(1), X, Y)
        return v


class TaskPlan:
    """Opening correction weight and task-level working covariance, Appendix C.1."""

    def __init__(self, train, validation, W, initial, prior, rule):
        n = W.shape[1]
        groups, inv, counts = np.unique(
            validation, return_inverse=True, return_counts=True
        )
        self.k = len(groups)
        if self.k < 2:
            raise ValueError("Task covariance requires at least two validation tasks.")
        self.order = np.argsort(inv, kind="stable")
        self.starts = np.r_[0, counts.cumsum()[:-1]]
        shares = counts / n
        # Sum_j (1{task(i) == j} - share_j)^2 for each validation trial i.
        self.mult = 1.0 - 2 * shares[inv] + shares @ shares
        self.initial = initial
        seen = np.isin(validation, train)
        self.omega = 1.0 - seen.mean()
        if rule == "V":
            # Sum of squared pairwise slopes is M^2 times the variance
            # across the M fits. The common factor cancels in the ratio.
            w = (1.0 - prior**2) * np.var(W, axis=0)
            if w.sum() > 0:
                self.omega = w[~seen].sum() / w.sum()
        elif isinstance(rule, Real) and 0 <= rule <= 1:
            self.omega = float(rule)
        elif rule not in ("A", None):
            raise ValueError('task_weight must be "A", "V" or a number in [0, 1].')

    def center(self, validation):
        return self.omega * validation + (1 - self.omega) * self.initial[:, None]

    def covariance(self, centered, slopes, ids, mu, m):
        """Cluster centered losses, retaining trial weights for unequal tasks."""
        n = centered.shape[1]
        totals = np.add.reduceat(centered[:, self.order], self.starts, axis=1)
        residual = slopes * np.sqrt((1 - mu**2) * self.mult[ids])
        var = totals @ totals.T + residual @ residual.T
        k = self.k
        return var * k**2 / ((k - 1) * n**2) * (1 / k + 1 / m)


def select(
    d,
    forecast,
    read,
    g,
    width="quantile",
    *,
    r=0.95,
    delta=0.05,
    mc=1024,
    block=128,
    future_size=None,
    margin=2.5001e-5,
    cap_only=False,
    training_tasks=None,
    validation_tasks=None,
    task_weight=None,
    fixed_tolerance=None,
    proposal=None,
):
    """One nominee at a time. The first forecast uses the training answers.

    d['c']+d['W']@sign gives validation losses. read(i) returns the sign
    +/-1 of one paid diagnosis. forecast(paid,ids) uses only already known
    information. d['opening'] is the number of distinct training labels.
    For task planning supply both vectors of development task IDs.
    future_size counts planned tasks (default 20) or trials (default 1,024).
    The first forecast, or d['m'] when supplied, fixes the opening center.
    For matched controls, fixed_tolerance holds the precision constant and
    proposal(paid, ids, mu) supplies positive sampling probabilities on ids.
    Both controls retain the same sequential evidence and nomination rule.
    """
    c, W = d["c"], d["W"]
    k, n = W.shape
    assert 0 < delta < 1 and margin > 0 and k >= 2
    by_task = validation_tasks is not None
    if by_task != (training_tasks is not None) or (
        not by_task and task_weight is not None
    ):
        raise ValueError(
            "Supply both training_tasks and validation_tasks to plan by task."
        )
    if by_task:
        train = np.asarray(training_tasks)
        validation = np.asarray(validation_tasks)
        if train.shape != (d["opening"],) or validation.shape != (n,):
            raise ValueError(
                "Supply one task ID for each training and validation record."
            )
    if future_size is None:
        future_size = 20 if by_task else 1024
    if fixed_tolerance is not None and not (
        np.isfinite(fixed_tolerance) and fixed_tolerance >= 0
    ):
        raise ValueError("fixed_tolerance must be finite and nonnegative.")
    seed = int(d["seed"])
    rng = np.random.default_rng([42, 1213, seed, 1, 17])
    model = Planner(W, seed, g, r, width, mc, future_size, d.get("row_constant"))
    model.cap_only = cap_only
    seen = np.zeros(k, bool)
    A = np.zeros((k, k))
    B, lev = A.copy(), A.copy()
    U = np.full_like(A, np.inf)
    np.fill_diagonal(U, -np.inf)
    base, paid, hist = c.copy(), np.zeros(n), []
    diagnostic = []

    def finish(a, census=False):
        if census:
            a = int(np.argmin(base))
        else:
            assert U[a].max() <= v[a] - margin + 1.0e-10
        return dict(
            choice=a,
            v=0.0 if census else float(v[a]),
            census=int(census),
            total=int(d["opening"] + np.count_nonzero(paid)),
            upper=None if census else float(U[a].max()),
            trace=hist,
            diagnostic=diagnostic,
        )

    while True:
        ids = np.flatnonzero(paid == 0)
        w = W[:, ids]
        mu = forecast(paid, ids).clip(-0.99999, 0.99999)
        if by_task and model.t == 0:
            prior = np.asarray(d.get("m", mu))
            if prior.shape != (n,) or not np.all(np.abs(prior) <= 1):
                raise ValueError(
                    "Expected one opening sign forecast per validation record."
                )
            initial = model.C.mean(1) + model.D @ prior / n
            model.tasks = TaskPlan(train, validation, W, initial, prior, task_weight)
        sd = np.sqrt(np.maximum(0.01, 1.0 - mu**2))
        working = base + w @ mu
        if fixed_tolerance is None:
            v = model.propose(paid, ids, mu)
        else:
            model.debug = None
            v = np.full(k, fixed_tolerance, dtype=float)
        cap = v - margin
        lev[~seen] = levels(seen.sum() - seen.astype(int), k, delta)
        closed = U <= cap[:, None]
        debt = np.maximum(0.0, lev - A - B * cap[:, None])
        debt[closed] = 0.0
        gaps = cap[:, None] - working[:, None] + working[None, :]
        scale = cdist(w * sd, w * sd, metric="cityblock")
        cost = debt * (scale / np.maximum(1.0e-15, gaps)) ** 2
        cost[(gaps <= 0) & (~closed)] = np.inf
        passed = np.flatnonzero(closed.all(1))
        if len(passed):
            a = int(passed[np.argmin(working[passed])])
        else:
            a = int(np.lexsort((np.arange(k), working, cost.max(1)))[0])
        hist.append([n - len(ids), a, float(v[a])])
        if model.debug is None:
            diagnostic.append(None)
        else:
            se, maximum, number, X, Y = model.debug
            diagnostic.append([se, maximum, int(number[a]), int(X[a]), int(Y[a])])
        if closed[a].all():
            return finish(a)
        if not seen[a]:
            lev[a] = levels(seen.sum(), k, delta)
            seen[a] = True
        j = np.flatnonzero(~closed[a])
        i = np.full_like(j, a)
        contrasts = np.ascontiguousarray(w[a] - w[j])
        if proposal is None:
            q = allocation(contrasts, sd, gaps[a, j], debt[a, j])
        else:
            q = np.asarray(proposal(paid.copy(), ids.copy(), mu.copy()), dtype=float)
            if q.shape != ids.shape or not (
                np.all(q > 0) and abs(q.sum() - 1.0) < 1.0e-9
            ):
                raise ValueError(
                    "Expected positive probabilities summing to one on ids."
                )
        assert q.min() > 0 and abs(q.sum() - 1.0) < 1.0e-9
        order = np.argsort(rng.exponential(size=len(ids)) / q, kind="stable")[:block]
        bound = base[a] - base[j] - cap[a]
        pivot = np.maximum(0.0, cap[a] - working[a] + working[j])
        plus, minus, den, rad, sl, nu = masses(contrasts, mu, q, pivot, bound, order)
        U[i, j] = np.minimum(U[i, j], rad + cap[i])
        active = rad > 0.0
        if np.all(U[a] <= cap[a]):
            return finish(a)
        mass, probs, signs = 1.0, [], []
        for t, idx in enumerate(order):
            x = int(ids[idx])
            p = q[idx] / mass
            s = read(x)
            assert not paid[x] and abs(s) == 1 and 0 < p <= 1.0 + 1.0e-8
            paid[x] = s
            probs.append(p)
            signs.append(s)
            pay = plus[t] if s > 0 else minus[t]
            changed = advance(
                i, j, active, p, s, pay, den, rad, sl[t], nu, A, B, U, lev, cap
            )
            mass -= q[idx]
            base += W[:, x] * s
            if t + 1 == len(ids):
                return finish(a, True)
            if changed and np.all(U[a] <= cap[a]):
                return finish(a)
        model.add(w, working, order, probs, signs, mu)
