"""Matched, metered fixed-CV replay for the manuscript's Table 10 and images."""
import argparse
import hashlib
import json
import os
import sys
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
SHARED = HERE.parent
sys.path.insert(0, str(SHARED / "pair_tests"))
from fixed_replay import (ROOT, DEFAULT_CHECKS, ArrayLabelProvider, LabelCache,
                          _exact_loss_intervals, _facts, cp_limits, fit, read_csv,
                          read_pool, split_allowances, synthetic_problem, write_csv)
from simulation import LOOKS, MIXTURES, SETTINGS, prepare_many
from policies import MODES, Policy
from whichlabels._batch_buy import Working,cp_reveal


def replay(params, streams, designs, y, splits, final, checks, penalty, g, mode, refinements,
           *, prepaid=(), prepaid_keys=(), refine=True, planned_cap=True):
    k = len(designs)
    eps = {e: par[2] for e,par in params.items()}
    cache = LabelCache(*y.shape, ArrayLabelProvider(y))
    if len(prepaid):
        cache.query_objects(np.asarray(prepaid), "initial purchases")
    if len(prepaid_keys):
        cache.query_keys(np.asarray(prepaid_keys), "initial purchases")
    upper = np.zeros((k,k))
    guess = np.zeros_like(upper)
    for (i,j),(c,s,h,v) in params.items():
        upper[i,j],upper[j,i] = c+s+h+v, -c+s+h+v
        guess[i,j],guess[j,i] = c,-c
    working=Working(designs,np.unique(np.concatenate([t for t,v in splits])),penalty)
    policy = Policy(mode, upper, g, .05)
    # Keep the full error-spending grid when an earlier public draw cap suffices.
    cap = checks[-1]
    if planned_cap and mode in ("first_batch","focus_g","all_g"):
        protected_directions = max(2, k - 1)
        target_half_width = g if k == 2 else g / 2
        tail = np.log(protected_directions * len(checks) / .05)
        for n in checks:
            if all(h + v + s * np.sqrt(2 * tail / n) <= target_half_width for c, s, h, v in params.values()):
                cap = n
                break
    looks = dict.fromkeys(params,0)
    counts = dict.fromkeys(params,0)
    plus = dict.fromkeys(params,0)
    first = None
    lost_before_next = terminal_lost = batches = 0
    branch = "public"
    while True:
        remaining = {e for e in params if counts[e]<cap and params[e][1]>0}
        previo = len(policy.gone)
        instruction = policy.next(upper,guess,remaining)
        lost = len(policy.gone)-previo
        if lost and first is None:
            first = cache.count, sum(counts.values()), batches
        if instruction.choice is not None or instruction.fallback:
            terminal_lost += lost
            choice = instruction.choice
            break
        lost_before_next += lost
        branch = "queries"
        batches += 1
        ends={e:checks[looks[e]] for e in instruction.pairs}
        requests={e:streams[e][counts[e]:ends[e]] for e in instruction.pairs}
        early,raw,observed,unknown,outer=cp_reveal(requests,params,upper,eps,plus,ends,
            policy.alpha2/len(checks),cache,working,policy.active,g)
        for e in instruction.pairs:
            plus[e]=observed[e];looks[e]+=1;counts[e]=ends[e]
        if early is not None:
            choice=early
            break
        for i,j in instruction.pairs:
            e = i,j
            c,s,_,guard = params[e]
            pl,pu = cp_limits(plus[e],counts[e],policy.alpha2/len(checks))
            lo,hi = c+s*(2*pl-1)-guard, c+s*(2*pu-1)+guard
            h = eps[e]
            needs = _facts(lo,hi,g,policy.margin)!=_facts(lo-h,hi+h,g,policy.margin)
            if mode=="bracket" and not needs:
                radii = dict(policy.round)
                cap = g*policy.level/policy.depth
                needs = ((hi+radii[j] <= cap < hi+h+radii[j])
                         or (-lo+radii[i] <= cap < -lo+h+radii[i]))
            if needs and refine:
                key = e,hashlib.sha256(cache.seen.tobytes()).digest()
                if key not in refinements:
                    refinements[key] = float(np.mean(split_allowances(
                        designs[i],designs[j],splits,penalty,cache._values)))
                eps[e] = min(h,refinements[key])
            upper[i,j],upper[j,i] = hi+eps[e],-lo+eps[e]
            guess[i,j] = c+s*(2*plus[e]/counts[e]-1)
            guess[j,i] = -guess[i,j]
    products = cache.count
    if choice is None:
        branch = "exact"
        rules = policy.active or list(range(k))
        prep = SimpleNamespace(designs=designs,splits=splits,penalty=penalty)
        values = _exact_loss_intervals(prep,cache,rules)
        choice = min(rules,key=lambda i:(values[i][0],i))
        assert all(values[choice][0]+values[choice][1]-a+b<=g for a,b in values.values())
    comparison = cache.count
    fit(designs[choice][final], cache.query_objects(final,"final"), penalty)
    train = np.zeros(len(y),dtype=bool)
    valid = np.zeros_like(train)
    for tr,ev in splits:
        train[tr] = True
        valid[ev] = True
    train[final] = True
    pure = int(cache.seen.reshape(y.shape)[valid & ~train].sum())
    touched = np.count_nonzero(np.any(cache.seen.reshape(y.shape),axis=1))
    return dict(mode=mode,choice=choice,branch=branch,total=cache.count,comparison=comparison,
                whole_object_bill=int(y.shape[1]*touched),
                final_new=cache.count-comparison,product_labels=products,pure_validation=pure,
                draws=sum(counts.values()),batches=batches,edges_used=sum(n>0 for n in counts.values()),
                removed=len(policy.gone),earlier_removed=lost_before_next,terminal_removed=terminal_lost,
                first_removal_cost=first[0] if first else "",first_removal_draws=first[1] if first else "",
                first_removal_batch=first[2] if first else "",nominee=policy.reference,
                ledger=hashlib.sha256(cache.seen.tobytes()).hexdigest())


def audit(rows, true, radius, g):
    regrets = true - np.min(true)
    assert np.all(np.abs(regrets-g)>2*radius)
    for rec in rows:
        rec.update(qualified=int(sum(regrets<=g)),excess=regrets[rec["choice"]],
                   accepted=int(regrets[rec["choice"]]+2*radius<=g),
                   nominee_qualified=int(regrets[rec["nominee"]]+2*radius<=g))


def image(plan,modes=MODES):
    archived = {(int(r["pool"]),int(r["path"]),float(r["g"])):r for r in
                read_csv(SHARED/"label_free_start/image_plan_checks.csv")
                if r["plan"]==plan and r["method"]=="lec"}
    rows = []
    for pool in range(6):
        z,y,splits,finals = read_pool(pool,full_plan=plan=="long")
        es = list(combinations(range(len(z)),2))
        memo = {}
        with np.load(ROOT/f"tmp/lec_zero_start_blocks/draws_{plan}_{pool}.npz") as bank:
            params = {e:bank[f"params_{j}"] for j,e in enumerate(es)}
            for path,final in enumerate(finals[:3]):
                streams = {e:bank[f"shared_{path}_{j}"] for j,e in enumerate(es)}
                for g in (.0025,.005):
                    block = [dict(setting=plan,K=4,pool=pool,path=path,g=g,
                                  **replay(params,streams,z,y,splits,final,DEFAULT_CHECKS,.5,g,mode,memo))
                             for mode in modes]
                    ref = archived[pool,path,g]
                    for obs in block:
                        if obs["mode"]=="original":
                            assert (obs["choice"],obs["total"],obs["draws"],obs["ledger"]) == (
                                int(ref["choice"]),int(ref["total"]),int(ref["draw_count"]),ref["ledger_hash"])
                    audit(block,np.array(json.loads(ref["losses"])),float(ref["max_solver_err"]),g)
                    rows.extend(block)
        print(plan,pool,"validated",flush=True)
    return rows


def simulation(setting,modes=MODES,fresh=False):
    extent,lam,signal,g = SETTINGS[setting]
    archive = {(int(r["pool"]),int(r["path"]),int(r["K"]),r["mode"]):r for r in
               read_csv(SHARED/"fixed_candidates/simulation_paths.csv") if r["setting"]==setting}
    rows = []
    for pool in (range(100,108) if fresh else range(24)):
        a,b,y,splits,final = synthetic_problem(seed=2026112800+pool,objects=1024,splits=8,
                                              train_size=32,test_size=32,alpha=1.,signal=signal)
        profiles = {t:(1-t*extent)*a+t*extent*b for t in MIXTURES[5]}
        for k in (3,5):
            order = np.random.default_rng(10971+10*pool+k).permutation(MIXTURES[k])
            z = [profiles[t] for t in order]
            prep = prepare_many(z,splits,lam)
            params = {e:(d.constant,d.mass,d.epsilon,d.guard) for e,d in prep.edges.items()}
            memo = {}
            pool_rows = []
            for path in range(2):
                seed = 2026112900+100*pool+path
                streams = {}
                for e,d in prep.edges.items():
                    rng = np.random.default_rng(np.random.SeedSequence([seed,*e]))
                    off = np.searchsorted(d.cdf,rng.random(LOOKS[-1]),side="right")
                    streams[e] = np.column_stack((d.left[off],d.right[off],d.sign[off])).astype("i4")
                block = [dict(setting=f"new_{setting}" if fresh else setting,K=k,pool=pool,path=path,g=g,
                              **replay(params,streams,z,y,splits,final,LOOKS,lam,g,mode,memo))
                         for mode in modes]
                if not fresh:
                    keys = dict(original="round",no_elimination="unpruned",dominance="dominated")
                    for row in block:
                        if row["mode"] in keys:
                            ref = archive[pool,path,k,keys[row["mode"]]]
                            assert (row["choice"],row["total"],row["draws"],row["removed"]) == (
                                int(ref["choice"]),int(ref["total_labels"]),int(ref["draws"]),int(ref["eliminated"]))
                pool_rows.extend(block)
            if fresh:
                exact = _exact_loss_intervals(prep,LabelCache(*y.shape,ArrayLabelProvider(y)),range(k))
                scores,radii = np.array([exact[i] for i in range(k)]).T
                audit(pool_rows,scores,max(radii),g)
            else:
                ref = archive[pool,0,k,"round"]
                audit(pool_rows,np.array(list(map(float,ref["scores"].split("|")))),float(ref["max_audit_radius"]),g)
            rows.extend(pool_rows)
        if pool in (0,5,11,17,23):
            print(setting,pool,"validated",flush=True)
    return rows


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("setting",choices=("short","long",*SETTINGS))
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--first-batch",action="store_true")
    group.add_argument("--fresh",action="store_true")
    opts = cli.parse_args()
    arg = opts.setting
    if opts.fresh and arg in ("short","long"):
        cli.error("fresh is for simulation pools")
    modes = ("first_batch",) if opts.first_batch else MODES
    if opts.fresh:
        modes = ("original","selection_dominance","soft_selection","first_batch","bracket")
    rows = image(arg,modes) if arg in ("short","long") else simulation(arg,modes,opts.fresh)
    tag = f"new_{arg}" if opts.fresh else arg+"_first" if opts.first_batch else arg
    write_csv(HERE/f"{tag}.csv",rows)
