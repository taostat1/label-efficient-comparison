"""Predictable scheduling of pair bets on the manuscript's GoEmotions blocks."""
import argparse
import json
import os
import sys
from itertools import combinations
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
SHARED = HERE.parent
sys.path.insert(0,str(SHARED/"pair_tests"))
from population_replay import (QUERY_ALPHA, G_VALUES, LAM, LOOKS, N,
                               data, pair_matrices, prepare_population, prepare_bank,
                               _substitution, _draw_edge, fit, LabelCache, ArrayLabelProvider,
                               refit_all)
from kpopulation import GUARD, bet_interval, FRACTIONS
from whichlabels._batch_buy import Working,bet_reveal,Terms
from fixed_replay import read_csv, write_csv
from policies import MODES, Policy


def run(bank, y, g, grid, mode, complete, *, prepaid=(), prepaid_keys=(), independent=False):
    prep,seed = bank.prepared,bank.seed
    k = len(prep.designs)
    edges = tuple(combinations(range(k),2))
    upper = prep.ranges.copy()+prep.eps+GUARD
    np.fill_diagonal(upper,0.)
    policy = Policy(mode,upper,g,QUERY_ALPHA)
    guess = np.zeros_like(upper)
    trace = {e:[] for e in edges}
    counts = dict.fromkeys(edges,0)
    cache = LabelCache(*y.shape,ArrayLabelProvider(y))
    if len(prepaid):
        cache.query_objects(np.asarray(prepaid),"initial purchases")
    if len(prepaid_keys):
        cache.query_keys(np.asarray(prepaid_keys),"initial purchases")
    working=Working(prep.designs,prep.train,prep.penalty)
    common = np.random.default_rng([seed,53])
    edge_rng = {e:np.random.default_rng([seed,47,*e]) for e in edges}
    prior = {e:(-prep.ranges[e],prep.ranges[e]) for e in edges}
    previous = earlier = terminal = batches = 0
    first = None
    branch = "public"
    for end in (*grid,None):
        before = len(policy.gone)
        available = set(edges) if end is not None else set()
        ask = policy.next(upper,guess,available)
        removed = len(policy.gone)-before
        if removed and first is None:
            first = cache.count,sum(counts.values()),batches
        if ask.choice is not None or ask.fallback:
            terminal += removed
            choice = ask.choice
            break
        earlier += removed
        if end is None:
            raise AssertionError("a block was requested beyond the grid")
        batches += 1
        # Edges and cached substitution values are fixed before the next block.
        entry = cache._values.copy()
        requests={e:[] for e in ask.pairs}
        for start in range(previous,end,64):
            s = slice(start,min(end,start+64))
            mapping = _substitution(bank.keys[s],entry)
            clocks = None if independent else common.exponential(size=(s.stop-s.start,mapping[2]-1))
            for e in ask.pairs:
                obs,norm = _draw_edge(e,bank,s,mapping,clocks,cache,edge_rng[e],deferred=True)
                assert norm.max()<=prep.ranges[e]+GUARD
                requests[e].append(obs)
                counts[e] += len(obs)
        jobs={}
        for e,parts in requests.items():
            c,w,l,r=np.concatenate(parts).T
            jobs[e]=Terms(l,r,w,c)
        hist={e:np.concatenate(trace[e]) if trace[e] else np.empty(0) for e in jobs}
        early,raw,completed,unknown,outer=bet_reveal(jobs,hist,prep.ranges,prep.eps+GUARD,prior,upper,
                 policy.alpha2,cache,working,policy.active,g,FRACTIONS)
        if early is not None:
            choice=early;branch="queries";previous=end
            break
        for e in jobs:
            assert unknown==0
            trace[e].append(completed[e][0][len(hist[e]):])
        for i,j in ask.pairs:
            e = i,j
            z = np.concatenate(trace[e])
            lo,hi = bet_interval(z,prep.ranges[e],policy.alpha2)
            a,b = prior[e]
            lo,hi = max(a,lo),min(b,hi)
            prior[e] = lo,hi
            if lo>hi:
                upper[i,j] = upper[j,i] = np.inf
            else:
                eps = prep.eps[e]+GUARD
                upper[i,j],upper[j,i] = hi+eps, -lo+eps
            guess[i,j],guess[j,i] = np.mean(z),-np.mean(z)
        previous = end
        branch = "queries"
    products = cache.count
    refits = 0
    if choice is None:
        if not complete:
            return None
        choice,refits = refit_all(prep,cache,g,seed,policy.active)
        branch = "refits" if choice is not None else "unresolved"
    comparison = cache.count
    if choice is not None:
        final = np.random.default_rng([seed,97]).choice(prep.train,prep.n)
        fit(prep.designs[choice][final],cache.query_objects(final,"final"),prep.penalty)
    touched = np.count_nonzero(np.any(cache.seen.reshape(y.shape),axis=1))
    return dict(mode=mode,choice=choice,branch=branch,total=cache.count,comparison=comparison,
                whole_object_bill=int(y.shape[1]*touched),
                final_new=cache.count-comparison,product_labels=products,pure_validation="",
                draws=sum(counts.values()),batches=batches,edges_used=sum(n>0 for n in counts.values()),
                removed=len(policy.gone),earlier_removed=earlier,terminal_removed=terminal,
                first_removal_cost=first[0] if first else "",first_removal_draws=first[1] if first else "",
                first_removal_batch=first[2] if first else "",nominee=policy.reference,
                query_blocks=previous,refit_blocks=refits)


def main(first=False):
    source = SHARED/"population_rules"
    archived = {}
    for kind,file in (("main","experiment_paths.csv"),("early","experiment_early_paths.csv")):
        for r in read_csv(source/file):
            if r["method"]=="coupled":
                archived[int(r["pool"]),int(r["path"]),float(r["g"]),kind] = r
    rows = []
    for pool in range(3):
        ds,y,tr,te = data(pool)
        eps,M,R = pair_matrices(ds,tr,te)
        prep = prepare_population(ds,tr,te,N,LAM,epsilon=eps,ranges=M,refit_ranges=R)
        for path in range(4):
            seed = 202611284901+100*pool+path
            cap = 128
            bank = prepare_bank(prep,seed,cap)
            for kind,grid in (("main",LOOKS),("early",(8,16,32)+LOOKS)):
                for g in G_VALUES:
                    for mode in (("first_batch",) if first else MODES):
                        r = run(bank,y,g,tuple(n for n in grid if n<=cap),mode,cap==LOOKS[-1])
                        if r is None:
                            cap = LOOKS[-1]
                            bank = prepare_bank(prep,seed,cap)
                            r = run(bank,y,g,grid,mode,True)
                        if mode=="original":
                            ref = archived[pool,path,g,kind]
                            assert (r["choice"],r["total"],r["query_blocks"],r["final_new"]) == (
                                int(ref["choice"]),int(ref["total_labels"]),
                                int(ref["query_blocks"]),int(ref["final_new"]))
                            if "pair_draws" in ref:
                                assert r["draws"]==int(ref["pair_draws"])
                        rows.append(dict(setting=kind,pool=pool,path=path,K=len(ds),g=g,**r))
        print("population",pool,"verified",flush=True)
    audits = json.loads((source/"experiment_audits.json").read_text(encoding="utf-8"))
    for row in rows:
        upper_excess = np.max(audits[row["pool"]]["high"],axis=1)
        i = row["choice"]
        row.update(qualified=int(sum(upper_excess<=row["g"])),excess=upper_excess[i] if i is not None else "",
                   accepted=int(upper_excess[i]<=row["g"]) if i is not None else "",
                   nominee_qualified=int(upper_excess[row["nominee"]]<=row["g"]))
    write_csv(HERE/("population_paths_first.csv" if first else "population_paths.csv"),rows)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--first-batch",action="store_true")
    main(cli.parse_args().first_batch)
