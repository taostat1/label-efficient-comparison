"""Matched four-rule refit baselines and single-component billing controls for Table 6."""
import csv
import os
from itertools import combinations
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
from scipy.special import expit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lec_k_image_joint"))
sys.path.insert(0, str(HERE.parent / "lec_k_population"))
from replay import JointProducts, decide, replay_inputs
from real_ade import RULES, PENALTY, DELTA
from kcompare import DEFAULT_CHECKS, prepare_many
from kpopulation import _decide, bet_interval
from whichlabels import ArrayLabelProvider, LabelCache
from whichlabels.solver import fit


def refit_design(z, y, splits):
    """Combine repeated validation entries by their actual object-attribute key."""
    training = np.unique(np.concatenate([ids for ids, _ in splits]))
    cache = LabelCache(*y.shape, ArrayLabelProvider(y))
    cache.query_objects(training, "training")
    k, r = len(z), y.shape[1]
    weights = np.zeros((k, y.size))
    center = np.zeros(k)
    signed_means = np.zeros(y.size)
    occurrences = np.zeros(y.size)
    methods = ("active_cv", "at", "ams")
    edges = list(combinations(range(k), 2))
    scores = {m: {e: np.zeros(y.size) for e in edges} for m in methods}
    for tr, te in splits:
        yt = cache.query_objects(tr, "training")
        keys = (te[:, None]*r + np.arange(r)).ravel()
        logits = []
        for j, design in enumerate(z):
            theta, info = fit(design[tr], yt, PENALTY)
            assert info["parameter_error_bound"]*np.linalg.norm(design[te], axis=-1).mean() < 1.e-9
            v = (design[te] @ theta).ravel()
            logits.append(v)
            center[j] += (np.logaddexp(0., v)-v/2).mean()/len(splits)
            np.add.at(weights[j], keys, -v/(2*len(splits)*len(keys)))
        prevalence = np.tile((yt.sum(axis=0)+.5)/(len(tr)+1), len(te))
        np.add.at(signed_means, keys, 2*prevalence-1)
        np.add.at(occurrences, keys, 1)
        for i, j in edges:
            u, v = logits[i], logits[j]
            pred = (expit(u)+expit(v))/2
            su, sv = np.logaddexp(0., u), np.logaddexp(0., v)
            d0, d1 = su-sv, su-sv-u+v
            measures = (abs(u-v)*np.sqrt(np.maximum(4*prevalence*(1-prevalence), .01)),
                        (su+sv-pred*(u+v))/2, (1-pred)*abs(d0)+pred*abs(d1))
            for m, measure in zip(methods, measures):
                np.add.at(scores[m][i,j], keys, measure/(len(splits)*len(keys)))
    signed = 2*cache.query_objects(training,"training").ravel()-1
    train_keys = (training[:,None]*r+np.arange(r)).ravel()
    center += weights[:,train_keys] @ signed
    weights[:,train_keys] = 0.
    signed_means /= np.maximum(occurrences,1)
    return training, center, weights, scores, signed_means


def active_run(prepared, designs, y, final, seed, g, method):
    training, center, weights, scores, predictors = prepared
    cache = LabelCache(*y.shape, ArrayLabelProvider(y))
    cache.query_objects(training, "training")
    edges = list(scores[method])
    k = len(designs)
    active = list(range(k))
    upper = np.zeros((k,k))
    streams, traces = {}, {}
    guard = 2.e-9
    for i,j in edges:
        w = weights[i]-weights[j]
        keys = np.flatnonzero(w)
        base = center[i]-center[j]
        mass = abs(w[keys]).sum()
        upper[i,j], upper[j,i] = base+mass+guard, -base+mass+guard
        if not len(keys):
            continue
        score = scores[method][i,j][keys]
        q = .9*score/score.sum()+.1*abs(w[keys])/mass if score.sum() else abs(w[keys])/mass
        rng = np.random.default_rng([seed, 139, i, j])
        streams[i,j] = (keys, w[keys], q, rng)
        traces[i,j] = []
    previous = 0
    for count in (*DEFAULT_CHECKS, None):
        active, good, _ = _decide(active, upper, g)
        if good:
            choice = min(good)
            break
        if count is None or not active:
            remaining = active or list(range(k))
            all_keys = np.flatnonzero(np.any(weights[remaining]!=0,axis=0))
            signed = 2*cache.query_keys(all_keys,"validation")-1
            losses = center[remaining]+weights[remaining][:,all_keys]@signed
            assert 2*guard < g
            choice = remaining[np.argmin(losses)]
            break
        live = [e for e in combinations(active,2) if e in streams]
        for i,j in live:
            keys,w,q,rng = streams[i,j]
            take = rng.choice(len(keys),count-previous,p=q)
            signed = 2*cache.query_keys(keys[take],"validation")-1
            traces[i,j].append(w[take]/q[take]*(signed-predictors[keys[take]]))
        for i,j in live:
            keys,w,q,_ = streams[i,j]
            pred=predictors[keys]
            residual_bound=max(abs(w/q)*(1+abs(pred)))
            lo,hi = bet_interval(np.concatenate(traces[i,j]),residual_bound,DELTA/len(edges))
            lo,hi = lo+w@pred, hi+w@pred
            seen = cache.seen[keys]
            known = w[seen]@(2*cache.query_keys(keys[seen],"validation")-1)
            radius = abs(w[~seen]).sum()
            base = center[i]-center[j]
            lo,hi = base+max(lo,known-radius)-guard, base+min(hi,known+radius)+guard
            if lo <= hi:
                upper[i,j], upper[j,i] = min(upper[i,j],hi), min(upper[j,i],-lo)
        previous = count
    yf = cache.query_objects(final,"final")
    fit(designs[choice][final],yf,PENALTY)
    return choice, cache.count


def run_pool(pool):
    z,y,splits,finals = replay_inputs(pool)
    archived = list(csv.DictReader((HERE.parent/"lec_k_image_joint/paths.csv").open()))
    prep = prepare_many(z,splits,PENALTY)
    sampler = JointProducts.from_prepared(prep)
    full = refit_design(z,y,splits)
    output = []
    for path, final in enumerate(finals):
        for g in (.0025,.005):
            old = next(row for row in archived if int(row["pool"])==pool and int(row["path"])==path
                       and float(row["g"])==g and row["method"]=="shared")
            seed = int(old["seed"])
            if g==.0025:
                streams = sampler.draw(seed,DEFAULT_CHECKS[-1])
            full_run = decide(prep,y,final,streams,g,billing_controls=True)
            assert (full_run["total"],full_run["choice"])==(int(old["total"]),old["choice"])
            frozen = decide(prep,y,final,streams,g,refine=False)
            results = {"whole":(RULES.index(full_run["choice"]),full_run["whole"]),
                       "fixed_bound":(RULES.index(frozen["choice"]),frozen["total"]),
                       "cap":(RULES.index(full_run["choice"]),full_run["cap"])}
            results.update({m:active_run(full,z,y,final,seed,g,m) for m in ("active_cv","at","ams")})
            import json
            losses=np.array(json.loads(old["losses"]))
            for method,(choice,total) in results.items():
                assert int(total)<=int(old["exact"])
                output.append(dict(domain="image",pool=pool,path=path,seed=seed,g=g,method=method,
                                   choice=choice,total=int(total),accepted=int(losses[choice]-losses.min()<=g)))
    print("ADE20K pool",pool,"complete",flush=True)
    return output


if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=2) as workers, (HERE/"table6_fixed.csv").open("w",newline="") as f:
        writer=None
        for rows in workers.map(run_pool,range(6)):
            if writer is None:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader()
            writer.writerows(rows)
            f.flush()
