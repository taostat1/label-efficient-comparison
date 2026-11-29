"""Paired nested pilot sizes; only the cache present at the first query varies."""
import argparse
from check_starts import (np,SHARED,HERE,RESULTS,csv,json,study_data,public_draws,combinations,
                          replay,DEFAULT_CHECKS,PENALTY,save,data,pair_matrices,N,LAM,
                          prepare_population,prepare_bank,LOOKS,population_run,polynomial)

def keys(objects,r):
    return (np.asarray(objects)[:,None]*r+np.arange(r)).ravel()

def fixed(plan,pool,ranked=False):
    z,y,splits,finals=study_data(plan,pool)
    edges=list(combinations(range(4),2))
    with (RESULTS/f"{plan}_{pool}.csv").open(newline="") as f:
        anchors={(int(r["K"]),int(r["path"]),float(r["g"]),r["arm"]):int(r["total"])
                 for r in csv.DictReader(f)}
    # Full-label audits are loaded separately and used only to score a completed choice.
    if pool==101:
        from compare import audit
        losses,err=audit(z,y,splits)
        radius=max(err)
    else:
        source= (SHARED/f"lec_k_matched_splits_1129/pool_{pool}.csv" if plan=="matched"
                 else SHARED/"lec_k_zero_start/image_plan_checks.csv")
        with source.open(newline="") as f:
            r=next(r for r in csv.DictReader(f) if int(r["pool"])==pool and r.get("plan",plan)==plan)
        losses=np.array(json.loads(r["losses"]))
        radius=float(r.get("solver_error") or r["max_solver_err"])
    rows=[]
    train=np.unique(np.concatenate([tr for tr,_ in splits]))
    trainkeys=keys(train,y.shape[1])
    priority={}
    if ranked:
        max_weight=np.zeros(y.size)
        for i,j in edges:
            poly=polynomial(z[i],z[j],splits,PENALTY)
            w=abs(poly["coef"])
            w=w/w.sum() if w.sum() else w
            hits=np.bincount(poly["left"],w,minlength=y.size)+np.bincount(poly["right"],w,minlength=y.size)
            max_weight=np.maximum(max_weight,hits)
            if (i,j)==(0,1):
                priority[2]=trainkeys[np.argsort(-hits[trainkeys],kind="stable")]
        priority[4]=trainkeys[np.argsort(-max_weight[trainkeys],kind="stable")]
    with public_draws(plan,pool,z,splits) as bank:
        ps={e:bank[f"params_{j}"] for j,e in enumerate(edges)}
        memo={}
        for h,final in enumerate(finals):
            joint={e:bank[f"shared_{h}_{j}"] for j,e in enumerate(edges)}
            obligatory=keys(final,y.shape[1])
            rest=keys(np.setdiff1d(train,final),y.shape[1])
            for k in (2,4):
                order=priority[k] if ranked else np.r_[obligatory,rest]
                es=list(combinations(range(k),2))
                for g in (.0025,.005):
                    for b in (0,1,2,8,32,96,128,384,512,768,1536,3072):
                        rec=replay({e:ps[e] for e in es},{e:joint[e] for e in es},z[:k],y,splits,
                                   final,DEFAULT_CHECKS,PENALTY,g,"original" if k==2 else "focus_g",
                                   memo,prepaid_keys=order[:b])
                        good=losses[rec["choice"]]+2*radius-losses[:k].min()<=g
                        assert rec["total"]>=b and len(set(order[:b]))==b
                        if b==0 or (b==96 and not ranked):
                            assert rec["total"]==anchors[k,h,g,"zero" if b==0 else "prepay16"]
                        rows.append(dict(plan=plan,K=k,pool=pool,path=h,g=g,b=b,total=rec["total"],
                                         later=rec["total"]-b,choice=rec["choice"],audit_pass=int(good)))
    save(f"{'ranked' if ranked else 'dose'}_{plan}_{pool}",rows)
    print("dose",plan,pool,len(rows),flush=True)

def pop(pool,ranked=False):
    ds,y,tr,te=data(pool)
    Rhigh=np.array(json.loads((SHARED/"lec_k_population/experiment_audits.json").read_text())[pool]["high"])
    rows=[]
    for keep in ([0,2],[0,1,2]):
        z=[ds[i] for i in keep]
        k=len(z)
        order=keys(tr,y.shape[1])
        if ranked:
            weight=np.maximum.reduce([np.linalg.norm(z[i][tr]-z[j][tr],axis=2).ravel()
                                      for i,j in combinations(range(k),2)])
            order=order[np.argsort(-weight,kind="stable")]
        eps,M,R=pair_matrices(z,tr,te)
        prep=prepare_population(z,tr,te,N,LAM,epsilon=eps,ranges=M,refit_ranges=R)
        hi=Rhigh[np.ix_(keep,keep)].max(axis=1)
        for h in range(4):
            seed=202611284901+100*pool+h
            bank=prepare_bank(prep,seed,128)
            for g in (.005,.02):
                for b in (0,1,2,8,32,96,128,384,512,768,1024):
                    kw=dict(prepaid_keys=order[:b])
                    mode="original" if k==2 else "focus_g"
                    rec=population_run(bank,y,g,[n for n in LOOKS if n<=len(bank.keys)],mode,False,**kw)
                    if rec is None:
                        bank=prepare_bank(prep,seed,LOOKS[-1])
                        rec=population_run(bank,y,g,LOOKS,mode,True,**kw)
                    i=rec["choice"]
                    rows.append(dict(plan="main",K=k,pool=pool,path=h,g=g,b=b,total=rec["total"],
                                     later=rec["total"]-b,choice=i,audit_pass=int(i is not None and hi[i]<=g)))
    save(f"{'ranked' if ranked else 'dose'}_pop_{pool}",rows)
    print("dose population",pool,len(rows),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("plan",choices=["matched","long","pop"])
    a.add_argument("pools",nargs="+",type=int)
    a.add_argument("--ranked",action="store_true")
    args=a.parse_args()
    for p in args.pools:
        (pop(p,args.ranked) if args.plan=="pop" else fixed(args.plan,p,args.ranked))
