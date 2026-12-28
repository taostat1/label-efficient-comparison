"""Finite-cut inversion for Table 14. The unit is a paired study at g=.005."""
import csv
from collections import defaultdict
import gzip
import math
from pathlib import Path

import numpy as np

R = .95
CUTOFF = 6 / .05  # two endpoints on each design, including both looks at A
B = np.array([1 / 8, 1 / 4, 1 / 2, 3 / 4])


def score_ranks(x, y):
    """Distinct cuts in score order. Larger x and smaller y enter first."""
    cuts = np.unique(np.r_[0, x, y, 1025])[:, None]
    t = (x >= cuts) + R * (y < cuts)
    i = np.searchsorted(np.unique(-x), -x)
    j = np.searchsorted(np.unique(y), y)
    return t, i, j


def shortfall_log(t, i, j, X, Y, e):
    """Minimum log product over a threshold and every pair of tail cuts.

    Each log factor is a constant plus increments when i enters the LES
    tail, when j enters the reference tail, and when both enter. Prefix
    sums count all four terms, including complete exclusion of either tail.
    All three cuts are fixed within a product.
    """
    center = (8 + np.r_[0, (X + Y).cumsum()[:-1]]) / (16 + 2 * np.arange(len(X)))
    a = (X - center + e / 4) / 3
    b = R * (center - Y + e / 4) / 3
    shape = (i.max() + 2, j.max() + 2)
    offsets = (i + 1) * shape[1] + j + 1
    best = math.inf
    for profile in t:
        base = 1 + e * profile / 6
        none = np.log(base)
        u, v = np.log(base + a), np.log(base + b)
        both = np.log(base + a + b) - u - v + none
        grid = np.bincount(offsets, weights=both, minlength=math.prod(shape)).reshape(shape)
        grid[0, 0] = none.sum()
        grid[1:, 0] = np.bincount(i, weights=u - none)
        grid[0, 1:] = np.bincount(j, weights=v - none)
        grid.cumsum(axis=0, out=grid)
        grid.cumsum(axis=1, out=grid)
        best = min(best, grid.min())
    return best


def allowance_log(t, agree, e):
    """Minimum log mixture for the allowance, including successful agreements."""
    by_cut = np.stack([np.log1p(v * ((1 - e) * t - R) / R).sum(axis=1)
                       + agree * np.log1p(v * (1 - R) / R) for v in B])
    return np.logaddexp.reduce(by_cut, axis=0).min() - math.log(len(B))


def check_profile():
    """Cross-check the two-dimensional prefix algorithm on ties and empty cuts."""
    x, y = np.array([2, 2, 0, 3]), np.array([1, 2, 0, 2])
    X, Y = np.array([0, 1, 1, 1]), np.array([1, 1, 0, 0])
    t, i, j = score_ranks(x, y)
    c = np.array([8 / 16, 9 / 18, 11 / 20, 12 / 22])
    e = .2
    brute = min(np.log1p(((i < a) * (X - c + e / 4)
                         + R * (j < b) * (c - Y + e / 4) + e * w / 2) / 3).sum()
                for a in range(i.max() + 2) for b in range(j.max() + 2) for w in t)
    if abs(brute - shortfall_log(t, i, j, X, Y, e)) > 1e-10:
        raise ValueError("Inconsistent profile for tied scores")


def check_matches():
    check_profile()
    designs = defaultdict(list)
    with gzip.open(Path(__file__).with_name("scores_1228.csv.gz"), "rt") as f:
        for name, *values in list(csv.reader(f))[1:]:
            designs[name].append(tuple(map(int, values)))
    # Verify each printed endpoint and the adjacent grid point in the
    # unfavorable direction. Monotonicity makes these checks sufficient.
    endpoints = (
        ("trial", 4000, 415, .2039, .2388),
        ("task", 4000, 341, .1765, .0265),
        ("A", 4000, 2050, .0349, .0134),
        ("A", 16384, 8200, .0056, .0176),
    )
    for name, n, count, upper, lower in endpoints:
        rows = np.array(designs[name][:n])
        diff, X, Y, x, y = rows.T
        mask = diff.astype(bool)
        agree = X[~mask].sum()
        if len(rows) != n or mask.sum() != count or np.any(X[~mask] != Y[~mask]):
            raise ValueError(f"Invalid agreement counts for {name}")
        if np.any(20 * x < 19 * y) or np.any((rows[:, 3:] < 0) | (rows[:, 3:] > 1024)):
            raise ValueError(f"Invalid stopping scores for {name}")
        t, i, j = score_ranks(x[mask], y[mask])
        critical = math.log(CUTOFF)
        if not (allowance_log(t, agree, lower + .0001) < critical
                <= allowance_log(t, agree, lower)):
            raise ValueError(f"Allowance check failed on {name} {n}")
        args = t, i, j, X[mask], Y[mask]
        if not (shortfall_log(*args, upper - .0001) < critical
                <= shortfall_log(*args, upper)):
            raise ValueError(f"Shortfall check failed on {name} {n}")
        print(f"14  {name:6} {n:5}   upper {upper:.4f}   lower {lower:.4f}   "
              + ("met" if upper <= lower else "unresolved"), flush=True)


if __name__ == "__main__":
    check_matches()
