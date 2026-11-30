"""Predictably rank terms of a presampled batch and enclose every completion."""

import numpy as np
from ._batch_math import Terms, fit_working, cp_partial, bet_interval, edge_priority
from scipy.special import expit


class Working:
    def __init__(self, designs, training, penalty):
        self.designs = designs
        self.r = designs[0].shape[1]
        self.eligible = np.zeros(designs[0].shape[0], bool)
        self.eligible[np.asarray(training, int)] = True
        self.penalty = penalty
        self.theta = [np.zeros(z.shape[-1]) for z in designs]

    def update(self, values):
        keys = np.flatnonzero(np.isfinite(values))
        sel = keys[self.eligible[keys // self.r]]
        if not len(sel):
            return
        self.theta = [
            fit_working(z[sel // self.r, sel % self.r], values[sel], self.penalty, t)
            for z, t in zip(self.designs, self.theta)
        ]

    def expected_signs(self, keys, edge):
        return sum(
            2 * expit(self.designs[i][keys // self.r, keys % self.r] @ self.theta[i]) - 1 for i in edge
        ) / len(edge)


def signs_of(cache):
    return np.nan_to_num(2 * cache._values - 1, nan=0.0).astype(np.int8)


def buy(cache, signs, keys):
    if len(keys):
        signs[keys] = 2 * cache.query_keys(keys, "comparison").astype(np.int8) - 1


def term_list(stream):
    # Preserve first occurrence for tied request priorities.
    values, first, mult = np.unique(stream, axis=0, return_index=True, return_counts=True)
    order = np.argsort(first)
    l, r, w = values[order].T
    return Terms(l, r, w, multiplicity=mult[order])


def cert(upper, live, g):
    return next((i for i in sorted(live) if all(upper[i, j] <= g for j in live if j != i)), None)


def cp_reveal(streams, params, upper, eps, prior, ends, alpha, cache, pilot, live, g, full=False):
    jobs = {e: term_list(draws) for e, draws in streams.items()}
    signs = signs_of(cache)
    if not full:
        pilot.update(cache._values)
    for e, v in jobs.items():
        if not full:
            v.predict(pilot, e)
    if full:
        keys = np.unique(np.concatenate([v.keys for v in jobs.values()]))
        buy(cache, signs, keys[signs[keys] == 0])
    while True:
        now = upper.copy()
        inners = {}
        waiting = {}
        pos = {}
        for e, v in jobs.items():
            i, j = e
            c, s, _, guard = params[e]
            iv, k, t, state = cp_partial(c, s, guard, v, signs, prior[e], ends[e], alpha)
            inners[e] = iv
            pos[e] = k
            if t:
                waiting[e] = (state, t)
            now[i, j] = min(now[i, j], iv[1] + eps[e])
            now[j, i] = min(now[j, i], -iv[0] + eps[e])
            if -now[j, i] > now[i, j]:
                # Start from this inspection's valid outer interval on incompatible histories.
                now[i, j], now[j, i] = iv[1] + eps[e], -iv[0] + eps[e]
        chosen = cert(now, live, g)
        if chosen is not None or not waiting:
            return chosen, inners, pos, sum(t for _, t in waiting.values()), now
        next_keys = []
        nominee = min(live, key=lambda i: (max(now[i, j] for j in live), i))
        for e, (state, _) in waiting.items():
            direction = (
                -1
                if e[0] == nominee
                else 1
                if e[1] == nominee
                else (-1 if np.mean(inners[e]) <= 0 else 1)
            )
            next_keys.append(edge_priority(jobs[e], state, signs, direction))
        buy(cache, signs, np.unique(np.concatenate(next_keys)))


def bet_pass(values, mean, M, alpha, fractions):
    # Lower confidence endpoint exceeds mean precisely when positive wealth crosses.
    from scipy.special import logsumexp

    if mean >= M:
        return False
    if mean <= -M:
        return True
    bet = 1 - fractions + (values[:, None] + M) * (fractions / (mean + M))
    return logsumexp(np.log(bet).sum(0)) - np.log(len(fractions)) > np.log(2 / alpha) + 1e-9


def bet_reveal(jobs, history, limits, eps, prior, upper, alpha, cache, pilot, live, g, frac, full=False):
    signs = signs_of(cache)
    if not full:
        pilot.update(cache._values)
    for e, v in jobs.items():
        if not full:
            v.predict(pilot, e)
    if full:
        keys = np.unique(np.concatenate([v.keys for v in jobs.values()]))
        buy(cache, signs, keys[signs[keys] == 0])
    while True:
        trial = upper.copy()
        pending = {}
        arrays = {}
        guess = np.zeros_like(upper)
        for e, v in jobs.items():
            i, j = e
            low, high = v.completions(signs)
            h = history[e]
            low = np.r_[h, low]
            high = np.r_[h, high]
            arrays[e] = low, high
            state = v.state(signs)
            if state[2].any():
                pending[e] = state
            mu = float((low.mean() + high.mean()) / 2)
            guess[i, j] = mu
            guess[j, i] = -mu
            m = limits[e] + 2e-12 * (1 + limits[e])
            if bet_pass(-high, eps[e] - g, m, alpha, frac):
                trial[i, j] = min(trial[i, j], g)
            if bet_pass(low, eps[e] - g, m, alpha, frac):
                trial[j, i] = min(trial[j, i], g)
        chosen = cert(trial, live, g)
        if chosen is not None or not pending:
            bounds = {}
            exact = upper.copy()
            for e, (l, u) in arrays.items():
                i, j = e
                lo, hi = bet_interval(l, u, limits[e], alpha, frac)
                lo = max(lo, prior[e][0])
                hi = min(hi, prior[e][1])
                bounds[e] = lo, hi
                if lo <= hi:
                    exact[i, j], exact[j, i] = hi + eps[e], -lo + eps[e]
                else:
                    exact[i, j] = exact[j, i] = np.inf
            choice = cert(exact, live, g)
            if choice is not None or not pending:
                return choice, bounds, arrays, sum(int(v[2].sum()) for v in pending.values()), exact
        nominee = min(live, key=lambda i: (max(guess[i, j] for j in live), i))
        keys = []
        for e, state in pending.items():
            direction = -1 if e[0] == nominee else 1 if e[1] == nominee else (-1 if guess[e] <= 0 else 1)
            keys.append(edge_priority(jobs[e], state, signs, direction))
        buy(cache, signs, np.unique(np.concatenate(keys)))
