"""Recompute the two-rule simulations directly from the study's master seed."""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"
import numpy as np
from scipy.special import expit, ndtr

from whichlabels import prepare_comparison
from whichlabels._study_seed import study_seed
from fixed_study import full_scores, run_fixed


def design(pool, alpha, weak):
    rng = np.random.default_rng(study_seed("two-rule.simulation.design", int(weak), pool))
    u, v = [(2*rng.integers(0, 2, (2048, 4))-1)/2 for _ in range(2)]
    h = np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]])
    intercept = np.broadcast_to(np.eye(4), (2048,4,4))
    def features(x):
        return np.concatenate((x[:,None,:]*h, intercept), axis=2)/np.sqrt(2)
    uniforms = ndtr(np.sqrt(.3)*rng.normal(size=(2048,1)) + np.sqrt(.7)*rng.normal(size=(2048,4)))
    orders = [rng.permutation(2048) for _ in range(16)]
    splits = [(o[:64],o[64:128]) for o in orders]
    return features(u), features((1-alpha)*u+alpha*v), uniforms, splits, rng.choice(2048,64,replace=False)


def run(job):
    directory, pool, alpha, penalty = job
    dest = directory / f"pool-{pool:02d}-alpha-{alpha}-lambda-{penalty}.json"
    if dest.exists():
        return
    a, b, uniforms, splits, final = design(pool, alpha, penalty==.125)
    complete = len(np.unique(np.concatenate([final, *[part for pair in splits for part in pair]])))*4
    rows = []
    widths = (8,7,6) if pool<20 and (alpha,penalty)==(.1,.25) else (8,)
    for width in widths:
        features = b if width==8 else np.ascontiguousarray(b[:,:,[*range(width-4),4,5,6,7]])
        prep = prepare_comparison(a, features, splits, penalty)
        for signal in ((0,4) if width==8 else (4,)):
            indices = (pool, int(10*alpha), int(1000*penalty), signal)
            query = study_seed("two-rule.simulation.products", *indices)
            order = study_seed("two-rule.simulation.baselines", *indices)
            y = (uniforms<=expit(a@(signal*np.array([1,.5,-.5,.25,0,0,0,0])))).astype(float)
            outcome = run_fixed(prep,y,final,.01,query,order,comparators=width==8)
            scores, radius = full_scores(prep,y)
            rows.append(dict(pool=pool,width=width,alpha=alpha,lam=penalty,signal=signal,seed=query,
                             target=scores[0]-scores[1], numerical_radius=radius, initial=prep.epsilon,
                             complete=complete, **outcome))
    tmp = dest.with_suffix(".partial")
    tmp.write_text(json.dumps(rows), encoding="utf-8")
    tmp.replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--pools", type=int, default=100)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = [(args.output,p,a,lam) for p in range(args.pools) for a in (.1,.6) for lam in (.125,.25,.5,2.)]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for i,_ in enumerate(executor.map(run,jobs),1):
            if i%8==0:
                print(f"{i}/{len(jobs)} designs", flush=True)
