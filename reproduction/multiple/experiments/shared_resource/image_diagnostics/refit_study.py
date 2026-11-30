"""Four ADE20K rules on the Table 6 plans. One evaluation label updates every loss gap.

Run with the workspace validation Python: refit_study.py --start 0 --stop 12.
Pools 0--5 reproduce Table 6. Pools 6--11 are held out from this comparison.
"""
from whichlabels._study_seed import protocol_rng as _study_rng
import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
SHARED = HERE.parent
for directory in ("fixed_candidates", "joint_draws", "population_rules"):
    sys.path.insert(0, str(SHARED / directory))
from real_ade import DELTA, PENALTY, RULES, audit, read_pool
from kcompare import DEFAULT_CHECKS
from kpopulation import _decide, bet_interval
from table6_fixed import active_run, refit_design
from whichlabels import ArrayLabelProvider, LabelCache
from whichlabels.solver import fit, risk

EDGES = list(combinations(range(len(RULES)), 2))
TOLS = (.0025, .005)
GUARD = 2.e-8
GRID = 2**52


class SamplingLaw:
    """An explicit integer CDF. Each reported probability is its actual draw probability."""
    def __init__(self, weights):
        active = np.flatnonzero(weights > 0)
        self.keys = active[np.argsort(weights[active], kind="stable")]
        ordered = weights[self.keys]
        if not len(ordered) or len(ordered) >= GRID:
            raise ValueError("need between one and 2^52-1 positive weights")
        cumul = np.cumsum(ordered)
        cuts = np.rint(cumul / cumul[-1] * (GRID - len(ordered))).astype(np.int64)
        self.cuts = cuts + np.arange(1, len(ordered)+1, dtype=np.int64)
        self.prob = np.zeros(len(weights))
        self.prob[self.keys] = np.diff(self.cuts, prepend=np.int64(0)) / GRID
        assert self.cuts[-1] == GRID and np.all(self.prob[self.keys] > 0)

    def sample(self, rng, n):
        return self.keys[np.searchsorted(self.cuts, rng.integers(GRID, size=n), side="right")]


def exact_fallback(designs, splits, cache, remaining, g):
    losses, errors = [], []
    for i in remaining:
        scores, radii = [], []
        for tr,te in splits:
            yt = cache.query_objects(tr,"completion")
            ye = cache.query_objects(te,"completion")
            theta, info = fit(designs[i][tr],yt,PENALTY)
            scores.append(risk(designs[i][te],ye,theta))
            radii.append(np.linalg.norm(designs[i][te],axis=2).mean()*info["parameter_error_bound"])
        losses.append(np.mean(scores))
        errors.append(np.mean(radii)+GUARD)
    choice=int(np.argmin(losses))
    if losses[choice]+errors[choice]-np.min(np.subtract(losses,errors))>g:
        raise ArithmeticError("refit numerical error exceeds tolerance")
    return remaining[choice]


def shared_evaluation(full, designs, labels, final, seed, g, prequeries=None,
                      allowances=None, splits=None, independent=False):
    training, centers, weights, scores, pred = full
    cache = LabelCache(*labels.shape, ArrayLabelProvider(labels))
    if prequeries is not None:
        cache.query_keys(prequeries, "products")
    cache.query_objects(training, "training")
    edges = list(combinations(range(len(designs)), 2))
    train_charge = cache.stage_counts["training"]
    # Conditional on purchased labels, exact logistic evaluation is affine in the rest.
    keys_seen = np.flatnonzero(cache.seen)
    centers = centers + weights[:, keys_seen] @ (2*cache.query_keys(keys_seen, "reuse")-1)
    weights = weights.copy()
    weights[:, keys_seen] = 0.
    w = np.stack([weights[i] - weights[j] for i, j in edges], axis=1)
    proposals = np.zeros_like(w)
    for j, edge in enumerate(edges):
        mass = abs(w[:, j])
        valid = mass > 0
        if not valid.any():
            continue
        s = scores["active_cv"][edge][valid]
        base = mass[valid] / mass.sum()
        proposals[valid, j] = .9*s/s.sum() + .1*base if s.sum() else base
    all_keys = np.flatnonzero(np.any(w != 0, axis=1))
    law = SamplingLaw(proposals.max(axis=1)) if len(all_keys) else None
    rng = _study_rng([seed, 139, 44])
    pair_rng = [_study_rng([seed,139,44,i,j]) for i,j in edges] if independent else []
    ratios = np.zeros_like(w)
    if law:
        ratios[all_keys] = w[all_keys] / law.prob[all_keys,None]
    bounds = (abs(ratios) * (1+abs(pred[:,None]))).max(axis=0)
    gaps = np.array([centers[i] - centers[j] for i,j in edges])
    eps = np.zeros(len(edges)) if allowances is None else np.asarray(allowances)
    cv = pred @ w
    upper = np.zeros((len(designs),len(designs)))
    for j,(a,b) in enumerate(edges):
        radius = abs(w[:,j]).sum()+eps[j]+GUARD
        upper[a,b], upper[b,a] = gaps[j]+radius, -gaps[j]+radius
    active = list(range(len(designs)))
    chosen = None
    observations = []
    previous = 0
    stop = "conditional public"
    for n in (0,*DEFAULT_CHECKS):
        if n and law:
            if independent:
                vals = np.zeros((n-previous,len(edges)))
                for j,(a,b) in enumerate(edges):
                    if a in active and b in active:
                        ids = law.sample(pair_rng[j], n-previous)
                        signs = 2*cache.query_keys(ids, "validation")-1
                        vals[:,j] = ratios[ids,j]*(signs-pred[ids])
            else:
                ids = law.sample(rng, n-previous)
                signs = 2*cache.query_keys(ids, "validation")-1
                vals = ratios[ids] * (signs-pred[ids])[:,None]
            observations.append(vals)
            data = np.concatenate(observations)
            seen = all_keys[cache.seen[all_keys]]
            missing = all_keys[~cache.seen[all_keys]]
            fixed = (2*cache.query_keys(seen, "reuse")-1) @ w[seen]
            rem = abs(w[missing]).sum(axis=0)
            for j,(a,b) in enumerate(edges):
                if a not in active or b not in active:
                    continue
                lo,hi = bet_interval(data[:,j], bounds[j], DELTA/len(edges))
                lo = gaps[j] + max(fixed[j]-rem[j], cv[j]+lo) - eps[j] - GUARD
                hi = gaps[j] + min(fixed[j]+rem[j], cv[j]+hi) + eps[j] + GUARD
                if lo <= hi:
                    upper[a,b] = min(upper[a,b],hi)
                    upper[b,a] = min(upper[b,a],-lo)
            previous = n
            stop = "validation"
        active,good,_ = _decide(active,upper,g)
        if good:
            chosen = min(good)
            break
        if not active or not law:
            break
    if chosen is None:
        remaining = active or list(range(len(designs)))
        if allowances is not None:
            chosen = exact_fallback(designs,splits,cache,remaining,g)
        else:
            signed = 2*cache.query_keys(all_keys,"completion")-1
            losses = centers[remaining] + weights[remaining][:,all_keys] @ signed
            chosen = remaining[int(np.argmin(losses))]
        stop = "exact"
    before_final = cache.count
    yf = cache.query_objects(final,"final")
    fit(designs[chosen][final],yf,PENALTY)
    return dict(choice=chosen,total=cache.count,last_look=previous,branch=stop,
                training_new=train_charge,validation_new=cache.stage_counts.get("validation",0),
                final_new=cache.count-before_final)


def save_csv(path, rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def one_pool(pool):
    z,y,splits,finals = read_pool(pool)
    losses,errors = audit(z,y,splits)
    full = refit_design(z,y,splits)
    print("Pool",pool,"training labels",len(full[0])*y.shape[1],flush=True)
    all_cv = np.unique(np.concatenate([idx for split in splits for idx in split]))
    entries=[]
    for path,final in enumerate(finals):
        seed = 202612313103 + pool*10000 + path
        total = len(np.union1d(all_cv,final))*y.shape[1]
        floor = len(np.union1d(full[0],final))*y.shape[1]
        for g in TOLS:
            # Same baseline query generator, refits, pool, labels, and final sample as Table 6.
            choice,acost = active_run(full,z,y,final,seed,g,"active_cv")
            stats = {"active_cv":dict(choice=int(choice),total=int(acost)),
                     "shared_validation":shared_evaluation(full,z,y,final,seed,g)}
            for method,rec in stats.items():
                if rec["total"] > total: raise AssertionError((method,rec,total))
                if method=="active_cv" and pool<6:
                    with (SHARED/"fixed_candidates/table6_fixed.csv").open() as f:
                        old=next(r for r in csv.DictReader(f) if r["method"]==method and int(r["pool"])==pool
                                 and int(r["path"])==path and float(r["g"])==g)
                    assert int(old["total"])==acost and int(old["choice"])==choice
                c=rec["choice"]
                excess=float(losses[c]-losses.min())
                assert (losses[c]+errors[c]-min(losses-errors)<=g)==(excess<=g)
                entries.append(dict(pool=pool,path=path,seed=seed,g=g,method=method,
                        exact=total,training_union=len(full[0])*y.shape[1],training_final_union=floor,
                        eligible=int(sum(losses-losses.min()<=g)),losses=json.dumps(losses.tolist()),
                        accepted=int(excess<=g),excess=excess,**rec))
    print("Finished refit pool",pool,flush=True)
    return entries


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--start",type=int,default=0)
    parser.add_argument("--stop",type=int,default=12)
    parser.add_argument("--workers",type=int,default=2)
    args=parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        data=[row for batch in executor.map(one_pool,range(args.start,args.stop)) for row in batch]
    save_csv(HERE/f"refit_{args.start}_{args.stop}.csv",data)
