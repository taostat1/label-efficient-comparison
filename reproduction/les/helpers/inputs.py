import os, sys
from pathlib import Path
from contextlib import contextmanager
from functools import lru_cache
from hashlib import sha256
from types import SimpleNamespace
import numpy as np
from scipy.stats import rankdata
from robot import groups
import views as v
from replay_helpers import tree, build_forecaster
import replay_helpers as rh
import replay as rp
import reference_tests as rt

P = Path(__file__).resolve().parent.parent
OUT = v.ROBOT
RELEASE = P
NFIT = 128


@lru_cache(1)
def motions():
    with np.load(OUT / "contact.npz") as f:
        return f["features"], np.load(OUT / "task.npy"), f["keys"].tolist()


def contact_features(ids, mode):
    xx, alltasks, keys = motions()
    x = xx[ids]
    tasks = alltasks[ids]
    if mode == "contact":
        return x
    # Within-pool, within-task reference. Never pool labels between episodes.
    cols = [
        "low",
        "span",
        "high",
        "end",
        "rel_low",
        "relative",
        "holding_len",
        "length",
        "until_end",
        "rel_end",
        "rise",
        "rel_open",
        "duty",
        "qmean",
        "trace_prior",
        "after_close",
        "path_after",
        "post_motion",
        "gripper_speed",
        "range_total",
        "both_closed",
        "first_dist",
        "when",
    ]
    a = x[:, [keys.index(c) for c in cols if c in keys]]
    rank = np.empty_like(a)
    diff = np.empty_like(a)
    for task in np.unique(tasks):
        rows = tasks == task
        rank[rows] = (rankdata(a[rows], axis=0) - 0.5) / rows.sum()
        diff[rows] = a[rows] - np.median(a[rows], axis=0)
    return np.column_stack((x, rank, diff))


def digest(a):
    return sha256(np.ascontiguousarray(a, dtype="<i8").tobytes()).hexdigest()


def indices(series, n):
    if series == "screen":
        return [j for h in range(5) for j in range(h, 500, 5)][:n]
    if series == "new":
        # One independent outer fifth per randomization of the fixed archive.
        return [
            5 * (970000 + k) + int(np.random.default_rng([42, 241225, k]).integers(5))
            for k in range(n)
        ]
    raise KeyError(series)


def design(rep, task_holdout=False):
    r, h = divmod(rep, 5)
    gp, blocks = groups()
    rng = np.random.default_rng([42, 1223800 + int(task_holdout), r])
    tasks = np.unique(v.TASK)
    # One representative of each cluster, chosen without using any label.
    rows = [
        np.array([rng.choice(b) if len(b) > 1 else b[0] for b in blocks[k]])
        for k in tasks
    ]
    if task_holdout:
        parts = [
            np.concatenate([rows[j] for j in u])
            for u in np.split(rng.permutation(len(rows)), 5)
        ]
    else:
        parts = np.array_split(rng.permutation(np.concatenate(rows)), 5)
    test = parts[h]
    rng = np.random.default_rng([42, 1223802 + int(task_holdout), rep])
    dev = rng.permutation(np.concatenate(parts[:h] + parts[h + 1 :]))
    assert len(dev) + len(test) == 5119 and len(np.unique(gp[np.r_[dev, test]])) == 5119
    if task_holdout:
        assert set(v.TASK[dev]).isdisjoint(v.TASK[test])
    if not task_holdout:
        assert len(test) in (1023, 1024)
    return dev, test


def ysign(ids):
    return np.load(OUT / "oracle.npy", mmap_mode="r")[ids].astype(np.int32)


def deployment(ids, paid):
    """Only final training measurements determine centering and scaling."""
    assert len(ids) == NFIT and set(np.unique(paid)) <= set((-1, 1))
    return v.training(ids, (1 + paid) / 2)


class Ledger:
    def __init__(self, ids):
        self.ids = ids
        self.receipt = []
        self.paid = set()
        self._oracle = np.load(OUT / "oracle.npy", mmap_mode="r")

    def read(self, k):
        j = int(self.ids[k])
        if j in self.paid:
            raise ValueError("duplicate purchase")
        self.receipt.append(j)
        self.paid.add(j)
        return int(self._oracle[j])


@contextmanager
def cache_in_one_design():
    tree0, boost0 = rh.tree, rh.boost
    lookup = {}
    mats = {}
    keys = {}

    def tree(x, paid, n):
        key = (n, sha256(x.tobytes()).digest(), paid.tobytes())
        if key not in lookup:
            lookup[key] = tree0(x, paid, n)
        return lookup[key]

    def boost(B, groups, initial, ids, target, rounds, lr, pen, group_pen):
        if id(B) not in keys or keys[id(B)][0] is not B:
            keys[id(B)] = (
                B,
                sha256(B.tobytes() + groups.tobytes() + initial.tobytes()).digest(),
            )
        key = (
            keys[id(B)][1],
            ids.tobytes(),
            target.tobytes(),
            rounds,
            lr,
            pen,
            group_pen,
        )
        if key not in mats:
            mats[key] = boost0(
                B, groups, initial, ids, target, rounds, lr, pen, group_pen
            )
        return mats[key]

    rh.tree = tree
    rh.boost = boost
    try:
        yield
    finally:
        rh.tree = tree0
        rh.boost = boost0


class RestrictedLabels:
    """The data interface disallows even one index outside the declared set."""

    def __init__(self, ids):
        self.ids = np.zeros(len(v.TASK), bool)
        self.ids[ids] = True
        self.values = np.load(OUT / "oracle.npy", mmap_mode="r")
        self.access = []

    def __getitem__(self, key):
        k = np.asarray(key)
        if k.ndim == 0:
            i = int(k)
            if not self.ids[i]:
                raise PermissionError("held-out label")
            self.access.append(i)
        else:
            if not self.ids[k].all():
                raise PermissionError("held-out labels")
            self.access.extend(map(int, k))
        return self.values[key]


@contextmanager
def guarded(ids):
    guard = RestrictedLabels(ids)
    load = np.load

    def reader(path, *a, **kw):
        if isinstance(path, (str, Path)) and Path(path).name == "oracle.npy":
            return guard
        return load(path, *a, **kw)

    np.load = reader
    try:
        yield guard
    finally:
        np.load = load


def prepare(dev, rep):
    fin = np.arange(NFIT)
    paid = np.zeros(len(dev), dtype=np.int32)
    paid[fin] = ysign(dev[fin])
    fit = deployment(dev[fin], paid[fin])
    ix = np.arange(NFIT, len(dev))
    ids = dev[ix]
    un = fin
    z = np.zeros((33, len(dev)))
    z[:, ix] = v.logits(ids, fit).T
    wt = np.zeros(len(dev))
    wt[ix] = 1.0 / len(ix)
    folds = [(fin, ix)]
    W = -0.5 * z * wt
    raw = np.logaddexp(0.5 * z, -0.5 * z) @ wt
    c = raw + W[:, un] @ paid[un]
    F = contact_features(dev, "task").astype(np.float32)
    mu = tree(F, paid, 120)
    m = mu[ix]
    mu[un] = paid[un]
    X = np.column_stack((contact_features(ids, "task"), W[:, ix].T, m))
    bins = np.minimum(31, ((rankdata(X, axis=0) - 0.5) * 32 / len(ids)).astype("int32"))
    data = dict(
        m=m,
        orient=np.ones(len(ix)),
        offset=2 * np.arctanh(m),
        feat=F,
        ix=ix,
        X=bins,
        start=paid,
        groups=np.unique(v.TASK[ids], return_inverse=True)[1],
        c=c,
        W=np.ascontiguousarray(W[:, ix]),
        weight=wt[ix],
        ids=ids,
        seed=12238000 + rep,
        opening=len(un),
    )
    data_ctl = SimpleNamespace(
        orig=raw,
        c=c,
        W=W,
        paid=paid,
        folds=folds,
        D=data["W"],
        mu=mu,
        ix=ix,
        opening=len(un),
        feat=F,
    )
    return data, data_ctl, fit


def ext(s, d, name, g, reader):
    if not hasattr(s, "shared"):
        s.shared = rt.proposals(s.W, s.paid, s.folds, 1, common=s.mu)

    def update(buf):
        y = s.paid.copy()
        y[s.ix] = buf
        return rh.tree(s.feat, y, 64)[s.ix]

    rng = np.random.default_rng([42, 1213, d["seed"], 1, 17])
    a, _, _ = rt.baseline(s, g, 0.05, reader, rng, name, update)
    return a, g
