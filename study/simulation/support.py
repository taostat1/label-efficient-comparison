"""Shared simulation inputs, per-method caches and summary statistics."""

import argparse, csv, sys, os, hashlib
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
from scipy.special import expit
from scipy.spatial.distance import pdist, squareform
import allocation as policy

OUT = Path("build") / "multidimensional"
GRID = np.array([1.0e-5, 3.0e-5, 1.0e-4, 3.0e-4, 0.001, 0.003, 0.01, 0.1, 0.5, 1.0, 2.0])
M = len(GRID)
GUARD = 2.5e-5
PROTOCOLS = [(0.05, 0.05), (0.01, 0.05), (0.1, 0.05), (0.05, 0.01), (0.05, 0.1)]


def save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.with_suffix(".writing").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    path.with_suffix(".writing").replace(path)


def load(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def name(h):
    return "ABC"[int(h) // M] + "@" + format(GRID[int(h) % M], "g")


def cols(objects, r=4):
    return (np.asarray(objects, dtype=int)[:, None] * r + np.arange(r)).ravel()


def seed(*parts):
    return np.random.default_rng([42, 1214, *parts])


def digest(indices):
    return hashlib.sha256(np.sort(indices).astype("<i8").tobytes()).hexdigest()


class Book:
    def __init__(self, signs, prepaid=()):
        self.__hidden = np.asarray(signs, dtype=np.int8).ravel()
        self.s = np.zeros_like(self.__hidden)
        self.order = []
        self.buy(prepaid)

    def buy(self, keys):
        ix = np.asarray(keys, dtype=int).ravel()
        assert (
            all(0 <= j < len(self.s) for j in ix)
            if len(ix) <= 5
            else np.all((0 <= ix) & (ix < len(self.s)))
        )
        unseen = ix[self.s[ix] == 0]
        if unseen.size:
            if unseen.size > 1:
                unseen = np.unique(unseen)
            self.order.extend(unseen.tolist())
            self.s[unseen] = self.__hidden[unseen]
        return self.s[ix]

    def read(self, i):
        assert self.s[i] == 0
        self.order.append(int(i))
        self.s[i] = self.__hidden[i]
        return int(self.s[i])

    def count(self):
        return len(self.order)

    def close(self, final):
        before = self.count()
        self.buy(final)
        assert self.count() == np.count_nonzero(self.s)
        return dict(
            total=self.count(),
            before_final=before,
            extra_final=self.count() - before,
            receipt=digest(self.order),
        )


def summarized(info, method, ledger, initial, paid, nominee, chosen, truth, fallback, **other):
    n = len(truth)
    g = info["g"]
    assert n == M * info["k"] and 0 <= chosen < n and 0 <= nominee < n
    best = int(np.argmin(truth))
    err = float(truth[chosen] - truth[best])
    return dict(
        **info,
        method=method,
        **ledger,
        opening=initial,
        audit=paid,
        extra_fill=ledger["total"] - initial - paid,
        choice=name(chosen),
        nomination=name(nominee),
        correct=int(err <= g),
        excess=err,
        best=name(best),
        runner_up=float(np.partition(truth, 1)[1] - truth[best]),
        eligible=int(((truth - truth[best]) <= g).sum()),
        nominee_ok=int(truth[nominee] - truth[best] <= g),
        fallback=int(fallback),
        **other,
    )


def check_affine(c, D, m, keys, book, g, alpha, random, **opts):
    call = opts.pop("engine", policy.compare)
    result, sequence, cut = call(c, D, m, lambda j: book.read(keys[j]), random, alpha, g=g, **opts)
    assert result == bool(np.all(cut >= 0))
    return result, len(sequence), cut


def propose(c, D, m, g, guard=GUARD, trial=6):
    # First screen: predicted slack / one-draw standard deviation.
    center = c + D @ m
    scale = squareform(pdist(D * np.sqrt(1.0 - m * m), "cityblock"))
    margin = (g - guard - np.subtract.outer(center, center)) / np.maximum(scale, 1.0e-12)
    np.fill_diagonal(margin, np.inf)
    ratings = margin.min(1)
    stats = []
    for h in np.argsort(-ratings)[:trial]:
        opp = np.arange(len(c)) != h
        cost = c[h] - c[opp] + guard
        v = D[h] - D[opp]
        sl = g - cost - v @ m
        q = policy.design(v, m, sl)
        q = np.maximum(q, 1.0e-22)
        q /= q.sum()
        p = 0.5 * (1.0 + np.sign(v) * m)
        _, u = policy.tilt(2.0 * np.abs(v), p, q, sl, 6)
        gain = (p * np.log(p / u) + (1.0 - p) * np.log((1.0 - p) / (1.0 - u))) @ q
        gain[sl <= 0.0] = 0.0
        gain[cost + np.abs(v).sum(1) <= g - 1.0e-8] = 1.0e4
        stats.append((gain.min(), ratings[h], h))
    return int(max(stats, key=lambda t: t[:2])[2])
