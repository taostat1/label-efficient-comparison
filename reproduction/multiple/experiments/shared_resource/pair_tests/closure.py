"""Sequential certificates for the statement that a selected rule is g-acceptable."""
from itertools import combinations, permutations

import numpy as np
from scipy.special import logsumexp
from scipy.stats import binom


def cp_pvalue(positive, n, center, mass, allowance, tolerance, looks):
    """One prescribed look, adjusted for all looks, against loss_i-loss_b > g."""
    if center + mass + allowance <= tolerance:
        return 0.
    if mass == 0 or n == 0:
        return 1.
    # Round the binomial boundary down, making the lower-tail test conservative.
    boundary = (1 + (tolerance - allowance - center) / mass) / 2 - 2e-12
    if boundary <= 0:
        return 1.
    tail = binom.cdf(positive, n, min(boundary, 1.))
    return min(1., looks * float(tail) + 1e-15)


def betting_log_e(observations, bound, allowance, tolerance, fractions):
    """Evidence against a gap above tolerance. Reprice the entire path at one mean."""
    boundary = tolerance - allowance
    if bound <= boundary:
        return np.inf
    if len(observations) == 0:
        return 0.
    if boundary <= -bound:
        # In an average, even a neutral unit can exceed the present true-mean
        # account. A zero component is a valid pathwise lower bound.
        return -np.inf
    if np.any(np.abs(observations) > bound):
        raise ValueError("A block exceeded its public range")
    relative = (boundary - observations[:, None]) / (bound - boundary)
    accounts = np.log1p(relative * fractions).sum(axis=0)
    return float(logsumexp(accounts) - np.log(len(fractions)))


def joint_upper_crossings(log_account, k, z, scale, alpha):
    """Certify simultaneous numeric upper bounds at threshold z by a joint e-test.

    For each intermediate rule l, d_ib > z implies d_il > v or d_lb > z-v.
    The chosen directed-edge slots are disjoint for a given (i,b). Each score
    is therefore bounded by the sum of all true-mean accounts on that null.
    """
    offsets = scale * np.array([-1/4,-1/8,-1/16,-1/32,0.,1/32,1/16,1/8,1/4])
    cut = np.log(k*(k-1)/alpha)
    passed = np.eye(k,dtype=bool)
    for i in range(k):
        for b in range(k):
            if i==b:
                continue
            lower = [log_account(i,b,z)]
            for j in range(k):
                if j in (i,b):
                    continue
                # x = z/2 + offset and z-x = z/2 - offset. Every point
                # gives a lower bound. Their maximum retains this property.
                lower.append(max(min(log_account(i,j,z/2+w), log_account(j,b,z/2-w))
                                 for w in offsets))
            passed[i,b] = logsumexp(lower) >= cut
    return passed


class SelectionTests:
    """All competitors remain possible witnesses, including any unused competitor."""

    def __init__(self, k, alpha):
        self.k = k
        self.alpha = alpha
        self.best_p = np.ones((k, k))
        np.fill_diagonal(self.best_p, 0.)
        self.directed = [(i,j) for i in range(k) for j in range(k) if i!=j]
        self.family_e = {}
        self.orders = None
        self.subsets = []
        self.witness_passed = {}
        for size in range(1, k):
            for group in combinations(range(k), size):
                witnesses = tuple(i for i in range(k) if i not in group)
                self.subsets.append((group, witnesses))
                self.witness_passed[group] = np.zeros(k, dtype=bool)

    def step_down(self, costs, use_ranks):
        """Directional Holm or the logically restricted number of possible true nulls."""
        indexed = np.argsort(costs, kind="stable")
        remaining = np.ones(len(costs), dtype=bool)
        if use_ranks and self.orders is None:
            self.orders = np.array([[rank[i]>rank[j] for i,j in self.directed]
                                    for rank in permutations(range(self.k))], dtype=bool)
        for index in indexed:
            divisor = (int(self.orders[:,remaining].sum(axis=1).max())
                       if use_ranks else int(remaining.sum()))
            if costs[index] > self.alpha / max(1, divisor):
                break
            remaining[index] = False
        return self.supported(~remaining)

    def supported(self, rejected):
        good = np.ones(self.k, dtype=bool)
        for (i,_), passed in zip(self.directed, rejected):
            if not passed:
                good[i] = False
        return np.flatnonzero(good)

    def pair_e_closure(self, log_e):
        """Closed arithmetic-mean e-tests of all directed threshold assertions."""
        values = np.asarray([log_e[i,j] for i,j in self.directed])
        n = len(values)
        if not self.family_e:
            self.family_e = {s:False for size in range(1,n+1)
                             for s in combinations(range(n),size)}
        passed = np.ones(n,dtype=bool)
        for subset, done in self.family_e.items():
            if done:
                continue
            ix = list(subset)
            local = logsumexp(values[ix]) - np.log(len(ix))
            if local >= -np.log(self.alpha):
                self.family_e[subset] = True
            else:
                passed[ix] = False
        return self.supported(passed)

    def inspect(self, p, log_e=None, additional=None):
        self.best_p = np.minimum(self.best_p, p)
        H = self.k * (self.k - 1) // 2
        candidates = np.arange(self.k)
        worst = self.best_p.max(axis=1)
        out = {"all_pairs": candidates[worst <= self.alpha / (2 * H)],
               "one_step": candidates[worst <= self.alpha / (self.k - 1)]}
        closed_p = np.ones(self.k, dtype=bool)
        closed_e = np.ones(self.k, dtype=bool)
        for group, witnesses in self.subsets:
            ix = np.ix_(group, witnesses)
            p_passed = self.best_p[ix].min(axis=0) <= self.alpha / len(group)
            if not p_passed.all():
                closed_p[list(group)] = False
            if log_e is not None:
                # Average the simultaneous accounts first. Remember each crossing
                # across time only after averaging. Each witness has its own test.
                local = logsumexp(log_e[ix], axis=0) - np.log(len(group))
                self.witness_passed[group][list(witnesses)] |= local >= -np.log(self.alpha)
                if not self.witness_passed[group][list(witnesses)].all():
                    closed_e[list(group)] = False
        out["closed_p"] = candidates[closed_p]
        if log_e is not None:
            out["closed_e"] = candidates[closed_e]
        assert set(out["one_step"]) <= set(out["closed_p"])
        if "closed_e" in out:
            assert set(out["closed_p"]) <= set(out["closed_e"])
        if additional in ("holm","rank_step"):
            directional_p = np.array([self.best_p[i,j] for i,j in self.directed])
            out[additional] = self.step_down(directional_p, additional=="rank_step")
        if additional == "pair_e":
            out["pair_e"] = self.pair_e_closure(log_e)
        return out
