"""GoEmotions population-risk comparison for three prespecified pooling rules.

Examples: python experiment.py audit; python experiment.py compare --workers 3
"""
import argparse
import csv
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
SHARED = HERE.parent
sys.path.insert(0, str(SHARED.parents[1]/"output/github/which-labels-logistic/src"))
from whichlabels.solver import fit

SOURCE = SHARED/"goemotions_comparison_20261028/prepared"
N, LAM = 64, 2.
NP, NQ = 4096, 1024
NUM_POOLS, NUM_PATHS, AUDIT_SIZE = 3, 4, 2048
G_VALUES = (.005, .02, .04)
LOOKS = (64,128,256,512,1024,2048,4096,8192)
REFITS = (32,64,128,256,512,1024,2048,4096)
MODES = ("independent","coupled","star_mean","star_mix","star_cls","direct_betting")
NAMES = ("mean", "half_mean_half_cls", "cls")


def data(pool):
    with np.load(SOURCE/"features_public.npz") as f, np.load(SOURCE/"labels_oracle.npz") as oracle:
        assert np.array_equal(f["ids"], oracle["ids"])
        roles = f["roles"]
        rng = np.random.default_rng(1128202621)
        training = rng.permutation(np.flatnonzero(roles=="training"))[pool*NP:(pool+1)*NP]
        testing = rng.permutation(np.flatnonzero(roles=="comparison"))[pool*NQ:(pool+1)*NQ]
        assert len(training)==NP and len(testing)==NQ
        subset = np.r_[training,testing]
        a,b = f["a"][subset], f["other"][subset]
        y = (oracle["y"][subset].astype(float)+1)/2
        assert np.isin(y,[0.,1.]).all()
        designs = [a, (a+b)/2, b]
        for x in designs:
            assert np.linalg.norm(x,axis=2).max() <= 1+1.e-10
    return designs,y,np.arange(NP),np.arange(NP,NP+NQ)


def pair_matrices(designs, train, test):
    """Appendix C support ranges, with common predictor coordinates."""
    d, r=len(designs),designs[0].shape[1]
    lp,lq,grams,cov=[],[],[],[]
    for z in designs:
        lp.append(np.linalg.norm(z[train],axis=2).mean(1).max()+1e-10)
        lq.append(np.linalg.norm(z[test],axis=2).mean(1).max()+1e-10)
        grams.append(z[train].transpose(0,2,1)@z[train]/(4*r))
        cov.append(np.mean(z[test].transpose(0,2,1)@z[test]/(4*r),axis=0))
    M,R,eps=(np.zeros((d,d)) for _ in range(3))
    for i,j in combinations(range(d),2):
        dp=np.linalg.norm(designs[i][train]-designs[j][train],axis=2).mean(1).max()+1e-10
        dq=np.linalg.norm(designs[i][test]-designs[j][test],axis=2).mean(1).max()+1e-10
        dh=np.abs(np.linalg.eigvalsh(grams[i]-grams[j])).max()+1e-10
        dc=np.abs(np.linalg.eigvalsh(cov[i]-cov[j])).max()+1e-10
        m=1/(16*LAM**2)+1/(2*LAM)
        radius=1/LAM
        for a,b in ((i,j),(j,i)):
            ba,bb=lp[a]/LAM,lp[b]/LAM
            db=dp/LAM+dh*lp[b]/LAM**2
            ca=np.linalg.eigvalsh(cov[a])[-1]+1e-10
            cb=np.linalg.eigvalsh(cov[b])[-1]+1e-10
            m=min(m,(db*ca*ba+bb*dc*ba+bb*cb*db)/8+(lq[a]*db+dq*bb)/4)
            radius=min(radius,lq[a]*dp*(1+bb/8)/LAM+dq*bb/2)
        # Unit feature rows bound the step norm by u. Its score residual in
        # each training row is at most u^3/48, and its quadratic evaluation
        # remainder at most u^4/192. Add both candidate allowances.
        u=1/(2*LAM)
        eps[i,j]=eps[j,i]=2*(u**3/(48*LAM)+u**4/192)+1e-9
        M[i,j]=M[j,i]=m+1e-8
        R[i,j]=R[j,i]=radius+1e-8
    return eps,M,R


def audit(pool):
    designs,y,tr,te=data(pool)
    rng=np.random.default_rng(202611282201+pool)
    sets=rng.choice(tr,(AUDIT_SIZE,N),replace=True)
    scores=np.empty((AUDIT_SIZE,len(designs)))
    influences=[]
    for j,z in enumerate(designs):
        gradients=np.mean(z[tr]*(.5-y[tr])[...,None],axis=1)
        g0=np.linalg.norm(gradients,axis=1).max()
        a=g0/LAM
        q=z[te].reshape(-1,z.shape[-1]); test_y=y[te].ravel()
        train_gradient=g0+a/4+1e-9
        test_lipschitz=np.linalg.norm(q.T@(.5-test_y)/len(q))+np.linalg.norm(q.T@q/(4*len(q)),2)*a+1e-9
        influences.append(2*train_gradient*test_lipschitz/LAM)
        for start in range(0,AUDIT_SIZE,32):
            sub=sets[start:start+32]
            thetas=[]
            for ids in sub:
                theta,info=fit(z[ids],y[ids],LAM)
                assert info["parameter_error_bound"] < 5e-10
                thetas.append(theta)
            logits=q@np.array(thetas).T
            scores[start:start+len(sub),j]=(np.logaddexp(0,logits)-test_y[:,None]*logits).mean(0)
    losses=scores.mean(0)
    low=np.zeros((3,3)); high=low.copy(); std=low.copy()
    for i,j in combinations(range(3),2):
        # Simultaneous McDiarmid bound over all 3 pairs in all 3 pools.
        radius=(influences[i]+influences[j])*math.sqrt(math.log(2*3*NUM_POOLS/.05)/(2*N*AUDIT_SIZE))+2e-9
        gap=losses[i]-losses[j]
        low[i,j],high[i,j]=gap-radius,gap+radius
        low[j,i],high[j,i]=-high[i,j],-low[i,j]
        std[i,j]=std[j,i]=np.std(scores[:,i]-scores[:,j],ddof=1)/math.sqrt(AUDIT_SIZE)
    np.save(HERE/f"experiment_audit_losses_{pool}.npy",scores)
    return dict(pool=pool,risks=losses.tolist(),low=low.tolist(),high=high.tolist(),paired_se=std.tolist(),
                influences=influences,qualified_by_g={str(g):np.flatnonzero(high.max(1)<=g).tolist() for g in G_VALUES},
                possible_by_g={str(g):np.flatnonzero(low.max(1)<=g).tolist() for g in G_VALUES})


def refit_betting(prep,y,seed,tolerances):
    """Direct full refits with the shared refit cache and simultaneous betting.

    Advance all tolerances on the same prespecified score stream. Freeze each
    result (including its cache union and final fit) at its first certificate.
    """
    from kpopulation import bet_interval
    from whichlabels import LabelCache,ArrayLabelProvider
    from whichlabels.solver import risk
    k=len(prep.designs)
    edges=list(combinations(range(k),2))
    train_rng,test_rng=[np.random.default_rng([seed,t]) for t in (81,82)]
    cache=LabelCache(*y.shape,ArrayLabelProvider(y))
    values=np.empty((REFITS[-1],k))
    upper=np.zeros((k,k)); upper[~np.eye(k,dtype=bool)]=np.inf
    final=np.random.default_rng([seed,97]).choice(prep.train,prep.n)
    done={}
    start=0
    for end in REFITS:
        for t in range(start,end):
            tr=train_rng.choice(prep.train,prep.n)
            te=test_rng.choice(prep.test,1)
            yt=cache.query_objects(tr,"refit")
            ye=cache.query_objects(te,"refit")
            for j,z in enumerate(prep.designs):
                th,info=fit(z[tr],yt,prep.penalty)
                assert info["parameter_error_bound"]<=5e-10
                values[t,j]=risk(z[te],ye,th)
        for i,j in edges:
            lo,hi=bet_interval(values[:end,i]-values[:end,j],prep.refit_ranges[i,j]+2e-9,.05/len(edges))
            upper[i,j]=min(upper[i,j],hi+2e-9)
            upper[j,i]=min(upper[j,i],-lo+2e-9)
        for g in tolerances:
            accepted=np.flatnonzero(np.max(upper,axis=1)<=g)
            if g in done or (not len(accepted) and end!=REFITS[-1]): continue
            choice=int(accepted[0]) if len(accepted) else None
            labels=cache.count
            extra=0
            if choice is not None:
                # Separate final-fit cache for this tolerance. Sharing refit
                # computations between tolerances must not reveal future labels.
                fc=LabelCache(*y.shape,ArrayLabelProvider(y))
                known=np.flatnonzero(cache.seen)
                fc.query_keys(known,"refit")
                f=fc.query_objects(final,"final")
                fit(prep.designs[choice][final],f,prep.penalty)
                extra=fc.count-labels
            done[g]=dict(choice=choice,branch="refits" if choice is not None else "unresolved",
                total_labels=labels+extra,comparison_labels=labels,query_labels=0,refit_labels=labels,
                final_new=extra,query_blocks=0,refit_blocks=end,pair_draws=0,term_requests=0,
                eliminated=[],upper=upper.copy(),lower=-upper.T.copy())
        start=end
        if len(done)==len(tolerances):break
    return done


def compare_pool(pool):
    from kpopulation import prepare_population,prepare_bank,run_population
    designs,y,tr,te=data(pool)
    eps,M,R=pair_matrices(designs,tr,te)
    prep=prepare_population(designs,tr,te,N,LAM,epsilon=eps,ranges=M,refit_ranges=R)
    rows=[]
    for path in range(NUM_PATHS):
        seed=202611284901+pool*100+path
        bank=prepare_bank(prep,seed,LOOKS[-1])
        baselines=refit_betting(prep,y,seed,G_VALUES)
        for g in G_VALUES:
            for name in MODES:
                if name=="direct_betting":
                    result=baselines[g]
                else:
                    ref={"star_mean":0,"star_mix":1,"star_cls":2}.get(name,0)
                    result=run_population(prep,y,g,seed=seed,query_looks=LOOKS,refit_looks=REFITS,
                            mode="star" if name.startswith("star_") else name,reference=ref,block_bank=bank)
                choice=result["choice"]
                rows.append(dict(pool=pool,path=path,seed=seed,method=name,g=g,
                    choice="" if choice is None else int(choice),eliminations=len(result["eliminated"]),
                    eps=json.dumps(eps.tolist()),M=json.dumps(M.tolist()),R=json.dumps(R.tolist()),
                    upper=json.dumps(result["upper"].tolist()),
                    **{key:result[key] for key in ("branch","total_labels","comparison_labels","query_labels",
                        "refit_labels","final_new","query_blocks","refit_blocks","pair_draws","term_requests")}))
        print("Completed",pool,path,flush=True)
    return rows


def compare_all(workers):
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows=[r for group in ex.map(compare_pool,range(NUM_POOLS)) for r in group]
    audits=json.loads((HERE/"experiment_audits.json").read_text(encoding="utf-8"))
    for row in rows:
        ref=audits[row["pool"]]
        low,high=(np.array(ref[key]) for key in ("low","high"))
        good=np.flatnonzero(high.max(1)<=row["g"])
        plausible=np.flatnonzero(low.max(1)<=row["g"])
        row["qualified"]=len(good)
        row["possibly_qualified"]=len(plausible)
        row["accepted"]="" if row["choice"]=="" else int(row["choice"] in good)
        row["remaining_risk"]="" if row["choice"]=="" else np.max(high[row["choice"]])
        assert row["comparison_labels"]+row["final_new"]==row["total_labels"]
        assert row["query_labels"]+row["refit_labels"]==row["comparison_labels"]
    with (HERE/"experiment_paths.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task",choices=("audit","compare"))
    parser.add_argument("--workers",type=int,default=3)
    args=parser.parse_args()
    if args.task=="audit":
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            audits=list(pool.map(audit,range(NUM_POOLS)))
        (HERE/"experiment_audits.json").write_text(json.dumps(audits,indent=2)+"\n",encoding="utf-8")
        for a in audits: print(a["pool"],a["risks"],a["qualified_by_g"],a["possible_by_g"],flush=True)
    else:
        compare_all(args.workers)


if __name__=="__main__":
    main()
