"""Synthetic binary log-loss selection with the exact LES code used in fixed plans.
Independent tables, paired orders and preannounced tolerance and error grids.
"""

import numpy as np
from scipy.special import expit
from .algorithm1 import fixed

PEN = np.array([1.0e-5, 3.0e-5, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.1, 0.5, 1.0, 2.0])
GAPS = np.array([0.001, 0.005, 0.010])
DELTAS = np.array([0.01, 0.05, 0.10])


def fit(x, y, lam):
    beta = np.zeros(x.shape[1])
    for k in range(40):
        z = x @ beta
        p = expit(z)
        grad = x.T @ (p - y) / len(x) + lam * beta
        if np.linalg.norm(grad) < 1.0e-12:
            break
        H = (x.T * (p * (1.0 - p))) @ x / len(x) + lam * np.eye(x.shape[1])
        beta -= np.linalg.solve(H, grad)
    assert np.linalg.norm(grad) < 1.0e-11
    return beta


def synthetic(rep, N=1536, m=128):
    rng = np.random.default_rng([42, 1220, 199, rep])
    X = rng.normal(size=(N + m, 5))
    v = X @ np.array([1.0, 0.32, -0.36, 0.34, 1.8])
    Y = (rng.random(len(v)) < expit(v)).astype(float)
    X = np.c_[np.ones(len(X)), X]
    tr = X[:m]
    te = X[m:]
    truth = 2 * Y[m:] - 1.0
    prior = np.tanh(0.5 * (te @ fit(tr, Y[:m], 0.01)))
    Z = []
    for j in (2, 3, 4):
        h = [0, 1, j]
        Z.extend(te[:, h] @ fit(tr[:, h], Y[:m], penalty) for penalty in PEN)
    z = np.array(Z)
    return np.logaddexp(0.5 * z, -0.5 * z).mean(1), -z / (2 * N), prior, truth, m


def run1(kind, rep, table, g, delta, mode):
    c, W, m, y, b = table
    rng = np.random.default_rng([42, 1220, 222, rep])
    ledger = []

    def read(t):
        ledger.append(t)
        return y[t]

    def predict(paid, left):
        return m[left]

    kw = {"les": dict(), "flat": dict(rule="uniform"), "neutral": dict()}
    if mode == "neutral":
        m = np.zeros_like(m)
    a, history = fixed(c, W, m, read, rng, g, predict, delta, **kw[mode])
    assert len(set(ledger)) == len(ledger)
    l = c + W @ y
    u = l - l.min()
    return dict(
        kind=kind,
        rep=rep,
        g=g,
        delta=delta,
        method=mode,
        initial=b,
        choice=a,
        acceptable=int(sum(u <= g)),
        qualified=int(u[a] <= g),
        excess=u[a],
        total=b + len(ledger),
        full=int(len(ledger) == len(y)),
        census=b + len(y),
        changes=len(history) - 1,
        disagree=(y * m < 0).mean(),
        first=history[0][1],
    )
