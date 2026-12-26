"""Run LES on prepared, distinct-answer loss tables, including mechanism controls."""

import os

for v in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[v] = "1"
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import sys, time, hashlib
import numpy as np
from whichlabels.les.algorithm1 import fixed
from replay_helpers import build_forecaster
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent.parent
GS = (0.001, 0.005, 0.01)
ALPHA = (0.01, 0.05, 0.1)
CONTROL = ("uniform", "no_mu", "initial", "ams", "at")


def order_control(v, method):
    W = v["W"]
    nd = len(W)
    weight = v["weight"]
    # Loss arrays on the two possible signs in the coding of this table.
    logit = -2.0 * W / weight[None, :]
    plus = np.logaddexp(0.0, -logit) * weight[None, :]
    minus = plus + weight[None, :] * logit
    if method == "at":
        u = plus.mean(axis=0)
        l = minus.mean(axis=0)
    else:
        k = 2 * np.arange(nd) + 1 - nd
        u = k @ np.sort(plus, axis=0)
        l = k @ np.sort(minus, axis=0)

    def choose(ids, m):
        q = np.maximum(0.0, (1.0 + m) * u[ids] + (1.0 - m) * l[ids])
        return (
            (0.99 * q / q.sum() + 0.01 / len(ids))
            if q.sum()
            else np.ones(len(ids)) / len(ids)
        )

    return choose


def run(v, p, o, g, delta, method, pay, log=None):
    options = {
        "uniform": dict(rule="uniform"),
        "no_mu": dict(),
        "single": dict(top=1),
        "initial": dict(),
        "les": dict(),
    }
    if method in ("ams", "at"):
        options[method] = dict(rule=order_control(v, method))
    m = v["m"]
    pred = build_forecaster(v)
    if method == "no_mu":
        m = np.zeros_like(m)
    if method in ("no_mu", "initial"):
        pred = lambda paid, left: m[left]
    rng = np.random.default_rng([42, 1213, int(v["seed"]), o, 17])
    return fixed(
        v["c"], v["W"], m, pay, rng, g, pred, delta, observe=log, **options[method]
    )
