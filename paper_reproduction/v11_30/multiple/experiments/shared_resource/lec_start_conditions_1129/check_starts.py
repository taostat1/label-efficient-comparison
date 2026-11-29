"""Meter empty-cache and prepaid starts on the same public designs and random paths."""
import argparse
import csv
import json
import os
import sys
from pathlib import Path
from itertools import combinations

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
SHARED = HERE.parent
RESULTS = HERE / "retained_margin"
sys.path.insert(0, str(SHARED / "lec_k_early_fallback_1129"))
from run import study_data, public_draws
sys.path.insert(0, str(SHARED / "lec_k_scheduling_1129"))
from fixed import replay
from streams import DEFAULT_CHECKS, PENALTY, path_seed, polynomial
from compare import refit_design, shared_evaluation
from population import (run as population_run, data, pair_matrices, N, LAM, LOOKS,
                        prepare_population, prepare_bank)

def save(name, rows):
    RESULTS.mkdir(exist_ok=True)
    target = RESULTS / (name + ".csv")
    temp = target.with_suffix(".partial")
    with temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(target)

def fixed_starts(plan, pool):
    z, labels, splits, finals = study_data(plan, pool)
    assert len(splits) == (8 if plan=="matched" else 32)
    assert all(len(tr)==len(te)==128 for tr,te in splits)
    assert all(len(f)==128 for f in finals)
    audit_source = (SHARED / f"lec_k_matched_splits_1129/pool_{pool}.csv" if plan=="matched" and pool<6
                    else SHARED / "lec_k_zero_start/image_plan_checks.csv")
    if pool==101:
        from compare import audit
        losses, errors = audit(z, labels, splits)
        guard = max(errors)
    else:
        with audit_source.open(newline="") as f:
            audit_row = next(r for r in csv.DictReader(f) if int(r["pool"])==pool and r.get("plan",plan)==plan)
        losses = np.asarray(json.loads(audit_row["losses"]))
        guard = float(audit_row.get("max_solver_err") or audit_row["solver_error"])
    all_edges = list(combinations(range(4),2))
    rows = []
    full2 = refit_design(z[:2], labels, splits)
    full4 = refit_design(z, labels, splits) if pool==101 else None
    with public_draws(plan,pool,z,splits) as bank:
        params = {e:bank[f"params_{n}"] for n,e in enumerate(all_edges)}
        memo = {}
        indep = {}
        for j,e in enumerate(all_edges):
            if f"independent_0_{j}" in bank:
                for t in range(3):
                    indep[t,e] = bank[f"independent_{t}_{j}"]
            else:
                poly = polynomial(z[e[0]],z[e[1]],splits,PENALTY)
                coef = poly["coef"]
                law = np.minimum(1.,np.cumsum(abs(coef)/abs(coef).sum()))
                law[-1] = 1.
                for t in range(3):
                    ix = np.searchsorted(law,np.random.default_rng([path_seed(pool,t),*e]).random(DEFAULT_CHECKS[-1]),side="right")
                    indep[t,e] = np.column_stack((poly["left"][ix],poly["right"][ix],np.sign(coef[ix]))).astype("i4")
                del poly,coef,law
        for path,final in enumerate(finals):
            for k in (2,4):
                edges = list(combinations(range(k),2))
                pars = {e:params[e] for e in edges}
                joint = {e:bank[f"shared_{path}_{all_edges.index(e)}"] for e in edges}
                independent = {e:indep[path,e] for e in edges}
                mode = "original" if k==2 else "focus_g"
                for g in (.0025,.005):
                    def record(arm, result, prepaid, bill=None):
                        i = result["choice"]
                        excess = losses[i]-losses[:k].min()
                        rows.append(dict(target="fixed",plan=plan,K=k,pool=pool,path=path,g=g,arm=arm,
                                         total=int(result["total"] if bill is None else bill),prepaid=prepaid,
                                         selected=i,eligible=sum(losses[:k]+2*guard-losses[:k].min()<=g),
                                         excess=excess,audit_pass=int(excess+2*guard<=g),branch=result["branch"]))
                    zero = replay(pars,joint,z[:k],labels,splits,final,DEFAULT_CHECKS,PENALTY,g,mode,memo)
                    record("zero",zero,0)
                    pilot = replay(pars,joint,z[:k],labels,splits,final,DEFAULT_CHECKS,PENALTY,g,mode,memo,
                                   prepaid=final[:16])
                    record("prepay16",pilot,16*labels.shape[1])
                    if k==2 or pool==101:
                        full = full2 if k==2 else full4
                        paid = shared_evaluation(full,z[:k],labels,final,path_seed(pool,path),g)
                        record("train_first",paid,len(full[0])*labels.shape[1])
                    if k==4:
                        record("whole_bill",zero,0,zero["whole_object_bill"])
                        for arm, m, stream, refine in (("all_pairs","all_g",joint,True),
                                                       ("independent",mode,independent,True),
                                                       ("fixed_bound",mode,joint,False)):
                            rec = replay(pars,stream,z,labels,splits,final,DEFAULT_CHECKS,PENALTY,g,m,memo,refine=refine)
                            record(arm,rec,0)
    save(f"{plan}_{pool}",rows)
    print(plan,pool,len(rows),"audited",flush=True)

def population_starts(pool):
    ds,y,tr,te = data(pool)
    audits = json.loads((SHARED/"lec_k_population/experiment_audits.json").read_text())[pool]
    rows = []
    for k, keep in ((2,[0,2]),(3,[0,1,2])):
        z = [ds[i] for i in keep]
        eps,M,R = pair_matrices(z,tr,te)
        prep = prepare_population(z,tr,te,N,LAM,epsilon=eps,ranges=M,refit_ranges=R)
        excesses = np.max(np.asarray(audits["high"])[np.ix_(keep,keep)],axis=1)
        for path in range(4):
            seed = 202611284901 + 100*pool+path
            bank = prepare_bank(prep,seed,128)
            for g in (.005,.02,.04):
                for grid_name,grid in (("main",LOOKS),("early",(8,16,32)+LOOKS)):
                    mode = "original" if k==2 else "focus_g"
                    arms = [("zero",mode,(),False), ("prepay16",mode,tr[:16],False)]
                    if k==3:
                        arms.extend([("independent",mode,(),True),("all_pairs","all_g",(),False)])
                    for arm,policy,pilot,independent in arms:
                        use_grid = [n for n in grid if n<=len(bank.keys)]
                        rec = population_run(bank,y,g,use_grid,policy,False,prepaid=pilot,independent=independent)
                        if rec is None:
                            bank = prepare_bank(prep,seed,LOOKS[-1])
                            rec = population_run(bank,y,g,grid,policy,True,prepaid=pilot,independent=independent)
                        i = rec["choice"]
                        row = dict(target="population",plan=grid_name,K=k,pool=pool,path=path,g=g,arm=arm,
                                   total=rec["total"],prepaid=len(pilot)*y.shape[1],selected=i,
                                   eligible=sum(excesses<=g),excess=excesses[i] if i is not None else "",
                                   audit_pass=int(i is not None and excesses[i]<=g),branch=rec["branch"])
                        rows.append(row)
                        if arm=="zero" and k==3:
                            rows.append(dict(row,arm="whole_bill",total=rec["whole_object_bill"]))
    save(f"pop_{pool}",rows)
    print("population",pool,len(rows),"audited",flush=True)

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("plan",choices=["matched","long","pop"])
    cli.add_argument("pools",nargs="+",type=int)
    args=cli.parse_args()
    for pool in args.pools:
        if args.plan=="pop":
            population_starts(pool)
        else:
            fixed_starts(args.plan,pool)
