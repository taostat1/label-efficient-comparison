"""Recompute the fixed-table simulation in Section 5.1.
Supply the output directory explicitly. One row per table and procedure.
"""

import os

for key in (
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[key] = "1"
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import argparse, sys
import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent / "helpers"))
from whichlabels.les import simulation as s
from records import write


def sample(j):
    with threadpool_limits(1):
        data = s.synthetic(j)
        return [
            s.run1("fixed", j, data, float(g), float(delta), mode)
            for g in s.GAPS
            for delta in s.DELTAS
            for mode in ("neutral", "flat", "les")
        ]


def summary(rows):
    groups = defaultdict(list)
    for x in rows:
        groups[x["g"], x["delta"], x["method"]].append(x)
    for k, r in groups.items():
        z = [x["total"] for x in r]
        yield dict(
            g=k[0],
            delta=k[1],
            method=k[2],
            n=len(r),
            cost=np.mean(z),
            sd=np.std(z, ddof=1) if len(r) > 1 else 0,
            errors=sum(1 - x["qualified"] for x in r),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--take", type=int, default=512)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    assert 0 < a.take <= 512
    a.out.mkdir(exist_ok=True, parents=True)
    ans = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for i, rows in enumerate(pool.map(sample, range(a.take))):
            ans += rows
            if (i + 1) % 64 == 0:
                print("Simulated", i + 1, "tables", flush=True)
    for x in ans:
        x["full"], x["census"] = x["census"], x["full"]
    write(a.out / "fixed_simulation.csv", ans)
    write(a.out / "fixed_summary.csv", list(summary(ans)))
