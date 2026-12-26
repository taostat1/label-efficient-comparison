"""Fixed model library and label-blind diagnostic features. No target outcomes in representations."""

from pathlib import Path
import os, sys

for k in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[k] = "1"
import numpy as np
from scipy.special import expit, logit
from scipy.stats import rankdata
from scipy.linalg import solve
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier


from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor

ROOT = Path(__file__).resolve().parent
ROBOT = Path(os.environ.get("LES_ROBOT_DATA", ROOT.parent / "data"))
TASK = np.load(ROBOT / "task.npy")
assert len(TASK) == 5202 and np.unique(TASK).size == 100
GAPS = np.array([0.001, 0.005, 0.01])
LAM = np.array([1.0e-5, 3.0e-5, 1.0e-4, 0.0003, 0.001, 0.003, 0.01, 0.1, 0.5, 1.0, 2.0])


def norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.0e-12)


def view(ids, stats):
    v = norm(np.load(ROBOT / "vision.npy", mmap_mode="r")[ids].astype(float))
    state = (states(ids) - stats[0]) / stats[1]
    xs = [v[:, 0]]
    for j in range(2):
        xs.append(
            np.c_[
                v[:, j + 1], norm(state[:, :, 7 * j : 7 * j + 7].reshape(len(ids), -1))
            ]
        )
    return [norm(np.c_[norm(x), np.full(len(ids), 0.25)]) for x in xs]


def states(ids):
    return (
        np.load(ROBOT / "state.npy", mmap_mode="r")[ids]
        .reshape(len(ids), 16, 14)
        .astype(float)
    )


def fit_once(x, y):
    # Ridge penalizes the intercept too.
    n = len(y)
    d, u = np.linalg.eigh(x @ x.T)
    keep = d > 1.0e-13
    basis = x.T @ (u[:, keep] / np.sqrt(d[keep]))
    X = x @ basis
    t = np.zeros(len(d[keep]))
    out = []
    for lam in LAM[::-1]:

        def val(b):
            v = X @ b
            return (np.logaddexp(0, v) - y * v).mean() + 0.5 * lam * b @ b

        for i in range(75):
            p = expit(X @ t)
            grad = X.T @ (p - y) / n + lam * t
            if np.linalg.norm(grad) < lam * 1.0e-8:
                break
            H = (X.T * (p * (1 - p))) @ X / n + lam * np.eye(len(t))
            step = solve(H, grad, assume_a="pos")
            lr = 1.0
            while (
                val(t - lr * step) > val(t) - 0.1 * lr * step @ grad + 1.0e-15
                and lr > 1.0e-8
            ):
                lr *= 0.5
            t -= lr * step
        b = basis @ t
        assert np.linalg.norm(x.T @ (expit(x @ b) - y) / n + lam * b) / lam < 1e-7
        out.append(b)
    return np.vstack(out[::-1])


def training(tr, y):
    z = states(tr)
    stats = (z.mean((0, 1)), np.maximum(z.std((0, 1)), 1.0e-8))
    pars = [fit_once(x, y) for x in view(tr, stats)]
    return stats, pars


def logits(ids, fit):
    stats, pars = fit
    return np.column_stack([x @ b.T for x, b in zip(view(ids, stats), pars)])


def labels_loss(z, y):
    return np.logaddexp(0.0, (1.0 - 2 * y[:, None]) * z)
