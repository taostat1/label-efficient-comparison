"""Matched betting certificates on the manuscript's three GoEmotions rules."""
import argparse
import csv
import json
import os
import sys
from functools import lru_cache
from itertools import combinations
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "lec_k_population"
sys.path.insert(0, str(SOURCE))
from closure import SelectionTests, betting_log_e, joint_upper_crossings
from experiment import G_VALUES, LAM, LOOKS, N, REFITS, data, pair_matrices
from kpopulation import (FRACTIONS, GUARD, ArrayLabelProvider, LabelCache, _draw_edge,
                         _substitution, fit, prepare_bank, prepare_population, risk, run_population)

QUERY_ALPHA, REFIT_ALPHA = .025, .025
MODES = ("paper","all_pairs","holm","rank_step","pair_e","joint_e","one_step_native","one_step","closed_p","closed_e")


def refit_all(prep, cache, g, seed, survivors=None):
    """Independent paired fallback; keep the original pair budget after eliminations."""
    k = len(prep.designs)
    active = tuple(range(k)) if not survivors else tuple(survivors)
    if len(active)==1:
        return active[0], 0
    edges = list(combinations(active, 2))
    rng_t, rng_q = [np.random.default_rng([seed,j]) for j in (81,82)]
    losses = [[] for _ in range(k)]
    err = np.zeros(k)
    previous = 0
    a = REFIT_ALPHA / ((k*(k-1)//2) * len(REFITS))
    for end in REFITS:
        for _ in range(end-previous):
            tr = rng_t.choice(prep.train, prep.n)
            te = rng_q.choice(prep.test, 1)
            yt = cache.query_objects(tr, "refit")
            ye = cache.query_objects(te, "refit")
            for i in active:
                design = prep.designs[i]
                th, info = fit(design[tr], yt, prep.penalty)
                losses[i].append(risk(design[te],ye,th))
                err[i] = max(err[i], info["parameter_error_bound"] + GUARD)
        upper = np.zeros((k,k))
        logterm = np.log(4/a)
        for i,j in edges:
            z = np.asarray(losses[i])-losses[j]
            half = z.std(ddof=1)*np.sqrt(2*logterm/end)
            half += 14*prep.refit_ranges[i,j]*logterm/(3*(end-1))
            half += (err[i]+err[j])*(1+np.sqrt(2*logterm/(end-1)))
            upper[i,j],upper[j,i] = z.mean()+half,-z.mean()+half
        good = [i for i in active if all(upper[i,j]<=g for j in active)]
        if len(good):
            return int(good[0]), end
        previous = end
    return None, previous


def run_control(bank, labels, g, checks, mode, allow_fallback):
    prep,seed = bank.prepared,bank.seed
    k = len(prep.designs)
    edges = list(combinations(range(k),2))
    cache = LabelCache(*labels.shape,ArrayLabelProvider(labels))
    common = np.random.default_rng([seed,53])
    edge_rng = {e:np.random.default_rng([seed,47,*e]) for e in edges}
    tests = SelectionTests(k,QUERY_ALPHA)
    traces = {e:[] for e in edges}
    previous = 0
    stage = "public"
    choice = None
    joint_passed = np.eye(k,dtype=bool)
    for end in (0,*checks):
        if end:
            stage = "queries"
            entry = cache._values.copy()
            for start in range(previous,end,64):
                s = slice(start,min(end,start+64))
                mapping = _substitution(bank.keys[s],entry)
                clocks = common.exponential(size=(s.stop-s.start,mapping[2]-1))
                for e in edges:
                    obs,norm = _draw_edge(e,bank,s,mapping,clocks,cache,edge_rng[e])
                    assert norm.max() <= prep.ranges[e]+GUARD
                    traces[e].append(obs)
        directed = {}
        for i,j in edges:
            obs = np.concatenate(traces[i,j]) if end else np.empty(0)
            M = prep.ranges[i,j]+GUARD
            eps = prep.eps[i,j]+GUARD
            # Reproduce the outward numerical margin of the paper's root finder.
            eps += 1.1e-10*(1+M)
            for a,b,z in ((i,j,obs),(j,i,-obs)):
                directed[a,b] = (z,M,eps)
        @lru_cache(maxsize=None)
        def account(i,b,threshold):
            z,M,eps = directed[i,b]
            return betting_log_e(z,M,eps,threshold,FRACTIONS)
        if mode=="joint_e":
            joint_passed |= joint_upper_crossings(account,k,g,prep.ranges.max(),QUERY_ALPHA)
            good = np.flatnonzero(joint_passed.all(axis=1))
        else:
            log_e = np.zeros((k,k))
            for i,b in directed:
                log_e[i,b] = account(i,b,g)
            p = np.exp(-np.maximum(0.,log_e))
            good = tests.inspect(p,log_e,additional=mode)[mode]
        previous = end
        if len(good):
            choice = int(good[0])
            break
    refits = 0
    if choice is None and allow_fallback:
        choice,refits = refit_all(prep,cache,g,seed)
        stage = "refits" if choice is not None else "unresolved"
    if choice is None and not allow_fallback:
        return None
    comparison = cache.count
    if choice is not None:
        final = np.random.default_rng([seed,97]).choice(prep.train,prep.n)
        yf = cache.query_objects(final,"final")
        fit(prep.designs[choice][final],yf,prep.penalty)
    return dict(choice=choice,total=cache.count,comparison=comparison,final_new=cache.count-comparison,
                look=previous,refits=refits,branch=stage)


def replay(pool, path, prep, y, archives):
    seed = 202611284901+100*pool+path
    k = len(prep.designs)
    H = k*(k-1)//2
    rows = []
    # Bet intervals do not spend error per look. Generate a short prefix first,
    # and regenerate the identical prefix of the full bank only if necessary.
    for cap in (128,LOOKS[-1]):
        bank = prepare_bank(prep,seed,cap)
        rows = []
        finished = True
        for grid,looks in (("main",LOOKS),("early",(8,16,32)+LOOKS)):
            checks = tuple(n for n in looks if n<=cap)
            for g in G_VALUES:
                for mode in MODES:
                    if mode in ("paper","one_step_native"):
                        engine_alpha = QUERY_ALPHA if mode=="paper" else 2*H*QUERY_ALPHA/(k-1)
                        result = run_population(prep,y,g,seed=seed,query_looks=checks,
                                                refit_looks=REFITS if cap==LOOKS[-1] else (),
                                                delta_s=engine_alpha,delta_r=REFIT_ALPHA,
                                                mode="coupled",block_bank=bank)
                        if result["choice"] is None and cap!=LOOKS[-1]:
                            rec = None
                        else:
                            rec = dict(choice=result["choice"],total=result["total_labels"],
                                       comparison=result["comparison_labels"],final_new=result["final_new"],
                                       look=result["query_blocks"],refits=result["refit_blocks"],branch=result["branch"])
                    else:
                        rec = run_control(bank,y,g,checks,mode,cap==LOOKS[-1])
                    if rec is None:
                        finished = False
                        continue
                    if mode=="paper":
                        ref = archives[grid,pool,path,g]
                        assert (rec["choice"],rec["total"],rec["look"],rec["final_new"]) == (
                            int(ref["choice"]),int(ref["total_labels"]),int(ref["query_blocks"]),int(ref["final_new"]))
                    rows.append(dict(grid=grid,pool=pool,path=path,g=g,method=mode,**rec))
        if finished:
            return rows
    raise AssertionError("full-cap replay failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    archives = {}
    for grid,file in (("main","experiment_paths.csv"),("early","experiment_early_paths.csv")):
        with (SOURCE/file).open() as handle:
            for r in csv.DictReader(handle):
                if r["method"]=="coupled":
                    archives[grid,int(r["pool"]),int(r["path"]),float(r["g"])] = r
    rows = []
    for pool in range(3):
        ds,y,tr,te = data(pool)
        eps,M,R = pair_matrices(ds,tr,te)
        prep = prepare_population(ds,tr,te,N,LAM,epsilon=eps,ranges=M,refit_ranges=R)
        for path in range(4):
            rows.extend(replay(pool,path,prep,y,archives))
        print("population pool",pool,"verified against archive",flush=True)
    # The independent risk audit is consulted only after every decision is fixed.
    audits = json.loads((SOURCE/"experiment_audits.json").read_text(encoding="utf-8"))
    for row in rows:
        i = row["choice"]
        row["audit_upper_excess"] = float(max(audits[row["pool"]]["high"][i])) if i is not None else ""
        row["accepted"] = int(row["audit_upper_excess"]<=row["g"]) if i is not None else ""
    with (HERE/"population.csv").open("w",newline="",encoding="utf-8") as handle:
        writer = csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
