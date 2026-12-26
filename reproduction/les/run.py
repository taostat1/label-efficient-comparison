"""Repeat a paired study from the stored covariates.

Python run.py select  --design trials --take 1 --out demo
Python run.py evaluate --out demo
The two phases are deliberately separate. No scores are used by select.
"""

import os, sys

for key in (
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[key] = "1"
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / "helpers"))
from collections import defaultdict
from hashlib import sha256
from concurrent.futures import ProcessPoolExecutor
from threadpoolctl import threadpool_limits
from types import SimpleNamespace
import json, time, argparse
import numpy as np
from records import write
from whichlabels.les import algorithm2 as adaptive, simulation
import population

from task_radii import task_radii

G = (0.001, 0.005, 0.010)
TRIAL = ("fixed", "fwork", "fzw", "active_cv", "at", "ams")
EXTRA = ("twice", "capz", "uniform", "ams_order")


def plan(design, k):
    if design == "trials" or design == "orders":
        return 5 * (970000 + k) + int(
            np.random.default_rng([42, 241225, k]).integers(5)
        )
    if design == "tasks":
        return 5 * (1060000 + k) + int(
            np.random.default_rng([42, 251225, k]).integers(5)
        )
    return k


def choose_model(name, d, s, g, read_label):
    import inputs as p, replay

    if name in ("fixed", "twice"):
        v = g if name == "fixed" else 2 * g
        j, trace = replay.run(d, "study", 1, v, 0.05, "les", read_label)
        return dict(choice=int(j), trace=trace, v=v)
    if name in ("active_cv", "at", "ams"):
        j, v = p.ext(s, d, name, g, read_label)
        return dict(choice=int(j), trace=[], v=v)
    forecast = p.build_forecaster(d)
    if name == "capz":
        # Diagnostic: take the cap without the paired surplus requirement.
        return adaptive.select(d, forecast, read_label, g, "quantile", cap_only=True)
    if name in ("uniform", "ams_order"):
        order = replay.order_control(d, "ams")

        class Other:
            def forecast(self, paid, ix):
                self.ix = ix
                self.mu = forecast(paid, ix).clip(-0.99999, 0.99999)
                return self.mu

            def allocate(self, D, sd, gaps, debt):
                return (
                    np.full(len(sd), 1.0 / len(sd))
                    if name == "uniform"
                    else order(self.ix, self.mu)
                )

        prev = adaptive.allocation
        try:
            alt = Other()
            adaptive.allocation = alt.allocate
            return adaptive.select(d, alt.forecast, read_label, g, "quantile")
        finally:
            adaptive.allocation = prev
    return adaptive.select(
        d, forecast, read_label, g, "unit" if name == "fwork" else "quantile"
    )


def robot(design, j, methods):
    import inputs as p

    dev, ev = p.design(j, task_holdout=design == "tasks")
    assert len(set(dev).union(ev)) == 5119 and set(dev).isdisjoint(ev)
    if design == "tasks":
        assert not set(p.v.TASK[dev]) & set(p.v.TASK[ev])
    bag = dict(dev=dev.astype("<i2"), test=ev.astype("<i2"))
    picks = []
    with p.guarded(dev) as record, p.cache_in_one_design():
        d, ctrl, fit = p.prepare(dev, j)
        assert np.array_equal(record.access, dev[:128])
        signature = sha256(
            b"".join(x.tobytes() for x in list(fit[0]) + fit[1])
        ).hexdigest()
        for g in G:
            for method in methods:
                ledger = p.Ledger(dev[128:])
                record.access.clear()
                z = choose_model(method, d, ctrl, g, ledger.read)
                seq = ledger.receipt
                assert np.array_equal(seq, record.access)
                assert len(seq) == len(set(seq)) and set(seq) <= set(dev[128:])
                assert not set(seq) & set(ev)
                assert z.get("total", 128 + len(seq)) == 128 + len(seq)
                key = method + "_" + str(round(g * 1000))
                bag[key] = np.asarray(seq, dtype="<i2")
                picks.append(
                    dict(
                        rep=j,
                        method=method,
                        g=g,
                        delta=0.05,
                        receipt=p.digest(seq),
                        choice=z["choice"],
                        total=128 + len(seq),
                        opening=128,
                        full=len(dev),
                        key=key,
                        fit_hash=signature,
                        v=z["v"],
                        trace=z["trace"],
                        diagnostic=z.get("diagnostic", []),
                        heldout=len(ev),
                    )
                )
    return picks, bag


def normal(j):
    c, W, m, y, n = simulation.synthetic(j)
    bag = {}
    picks = []
    for g in G:
        for delta in (0.01, 0.05, 0.10) if j < 512 else (0.05,):
            seq = []

            def get(i):
                seq.append(i)
                return int(y[i])

            d = dict(c=c, W=W, m=m, opening=n, seed=j)
            z = adaptive.select(
                d,
                lambda paid, ids: m[ids],
                get,
                g,
                "quantile",
                delta=delta,
                future_size=np.inf,
            )
            assert len(seq) == len(set(seq)) == z["total"] - n
            key = "norm_" + str(round(1000 * g)) + "_" + str(round(100 * delta))
            bag[key] = np.array(seq, dtype="<i2")
            picks.append(
                dict(
                    rep=j,
                    method="fzw",
                    g=g,
                    delta=delta,
                    receipt=sha256(
                        np.ascontiguousarray(seq, dtype="<i8").tobytes()
                    ).hexdigest(),
                    choice=z["choice"],
                    total=n + len(seq),
                    opening=n,
                    full=n + len(y),
                    key=key,
                    v=z["v"],
                    trace=z["trace"],
                    heldout=-1,
                )
            )
    return picks, bag


def job(input_args):
    fn, design, pathnum, methods = input_args
    j = plan(design, pathnum)
    out = Path(fn) / f"{j}.npz"
    with threadpool_limits(1):
        picks, bag = normal(j) if design == "normal" else robot(design, j, methods)
        bag["choices"] = np.array(json.dumps(picks, allow_nan=False))
        np.savez_compressed(out, **bag)
    return j, sha256(out.read_bytes()).hexdigest()


def evaluate(job_args):
    fn, design, j, hsh = job_args
    out = Path(fn) / f"{j}.npz"
    assert sha256(out.read_bytes()).hexdigest() == hsh
    with threadpool_limits(1), np.load(out) as z:
        choices = json.loads(z["choices"].item())
        if design == "normal":
            V, T, error = population.grades(j)
            assert error < 2e-10
        else:
            dev, t = z["dev"].astype(int), z["test"].astype(int)
            import inputs as p

            with p.guarded(dev[:128]) as guard:
                fit = p.deployment(dev[:128], p.ysign(dev[:128]))
                assert np.array_equal(guard.access, dev[:128])
            sig = sha256(
                b"".join(x.tobytes() for x in list(fit[0]) + fit[1])
            ).hexdigest()
            assert all(x["fit_hash"] == sig for x in choices)

            def losses(ix):
                return np.logaddexp(0.0, -p.v.logits(ix, fit) * p.ysign(ix)[:, None])

            V = losses(dev[128:]).mean(0)
            trials = losses(t)
            T = trials.mean(0)
        F = int(np.argmin(V))
        rows = []
        for row in choices:
            paid = z[row["key"]].astype(int)
            assert (
                row["receipt"]
                == sha256(np.ascontiguousarray(paid, dtype="<i8").tobytes()).hexdigest()
            )
            assert len(set(paid)) == len(paid) == row["total"] - 128
            if design != "normal":
                assert set(paid) <= set(dev[128:]) and set(paid).isdisjoint(t)
            g = row["g"]
            S = row["choice"]
            test = T[S] - T.min()
            ref = T[F] - T.min()
            rs, rf = (
                task_radii(t, trials, S, F, g, p.v.TASK)
                if design != "normal"
                else ("", "")
            )
            rows.append(
                dict(
                    rep=j,
                    g=g,
                    delta=row["delta"],
                    method=row["method"],
                    selection=S,
                    full_selection=F,
                    opening=128,
                    total=row["total"],
                    full=row["full"],
                    additional=len(paid),
                    final_v=row["v"],
                    dev_excess=V[S] - V[F],
                    test_excess=test,
                    full_test_excess=ref,
                    les_good=int(test <= g),
                    full_good=int(ref <= g),
                    dev_error=int(V[S] - V[F] > row["v"] + 1e-10),
                    test_eligible=int(sum(T - T.min() <= g)),
                    radius_s=rs,
                    radius_f=rf,
                    receipt=row["receipt"],
                )
            )
    return rows


def process(a):
    directory = Path(a.out).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "commit.json"
    if a.action == "select":
        if (
            a.design != "normal"
            and not (
                Path(os.environ.get("LES_ROBOT_DATA", BASE / "data")) / "task.npy"
            ).is_file()
        ):
            raise SystemExit(
                "Set LES_ROBOT_DATA to the prepared robot data folder, or use --design normal."
            )
        if manifest.exists():
            raise SystemExit(
                "Use a fresh output directory. This directory already contains a selection record."
            )
        assert 1 <= a.take <= 2000
        if a.design == "orders":
            assert a.take <= 250
        methods = (
            TRIAL
            if a.design == "trials"
            else EXTRA if a.design == "orders" else ("fzw",)
        )
        if a.core_only:
            methods = ("fixed", "fzw") if a.design == "trials" else ("fzw",)
        args = [(directory, a.design, k, methods) for k in range(a.take)]
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            receipt = dict(pool.map(job, args))
        manifest.write_text(
            json.dumps(
                dict(design=a.design, methods=methods, receipt=receipt), indent=2
            )
        )
        print(
            "Closed",
            len(receipt),
            "studies. Run evaluate separately to access assessment labels.",
        )
    elif a.action == "evaluate":
        obj = json.loads(manifest.read_text())
        jobs = [
            (directory, obj["design"], int(k), hsh) for k, hsh in obj["receipt"].items()
        ]
        raw = []
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            for rows in pool.map(evaluate, jobs, chunksize=2):
                raw.extend(rows)
        write(directory / "scores.csv", raw)
        for b in sorted(set(x["method"] for x in raw)):
            for g in G:
                rows = [
                    x
                    for x in raw
                    if x["g"] == g and x["method"] == b and x["delta"] == 0.05
                ]
                print(
                    b,
                    g,
                    len(rows),
                    "mean total",
                    np.mean([x["total"] for x in rows]),
                    "successes",
                    sum(x["les_good"] for x in rows),
                    "full",
                    sum(x["full_good"] for x in rows),
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("select", "evaluate"))
    parser.add_argument(
        "--design", choices=("trials", "normal", "tasks", "orders"), default="trials"
    )
    parser.add_argument("--take", type=int, default=1)
    parser.add_argument("--core-only", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", required=True)
    process(parser.parse_args())
