"""Fixed-CV K-rule pilot. Change only the coupling of categorical product draws.

Both arms of the ablation use exact exponential races. In the coupled arm
the clocks are indexed by the global label-product identity and synchronous
draw number. Within each edge, successive categorical draws remain iid.
"""
from collections import Counter
import csv
from itertools import combinations
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"lec_k_candidates"))
sys.path.insert(0, str(HERE.parents[2]/"output/github/which-labels-logistic/src"))
from kcompare import _prepare, _facts, _exact_loss_intervals
from whichlabels import LabelCache, ArrayLabelProvider
from whichlabels._intervals import endpoints
from whichlabels._prediction_bound import split_allowances
from whichlabels.demo import synthetic_problem
from whichlabels.solver import fit

CHECKS=(8,16,32,64,128,256,512,1024)
PENALTY=.5
DELTA=.05


def union_terms(prep):
    n=np.prod(prep.designs[0].shape[:2], dtype=np.int64)
    keys={e: np.int64(d.left)*n+d.right for e,d in prep.edges.items()}
    terms=np.unique(np.concatenate(list(keys.values())))
    indices={e:np.searchsorted(terms,arr) for e,arr in keys.items()}
    inv={e:d.mass/abs(d.coefficients) for e,d in prep.edges.items() if d.mass}
    return len(terms),indices,inv


def run(prep, geometry, y, final, seed, g, coupled):
    nterms,positions,inv=geometry
    edges=prep.edges
    m=len(edges)
    k=len(prep.designs)
    cache=LabelCache(*y.shape,ArrayLabelProvider(y))
    upper=np.zeros((k,k))
    eps={}
    pos=Counter()
    total_draws=0
    local_products=0
    unique_products=0
    for (i,j),d in edges.items():
        eps[i,j]=d.epsilon
        upper[i,j]=d.constant+d.mass+d.guard+d.epsilon
        upper[j,i]=-d.constant+d.mass+d.guard+d.epsilon
    active=list(range(k))
    stage="public"
    completed=0
    edge_number={e: idx for idx,e in enumerate(edges)}
    selected=None
    for inspect in (*CHECKS,None):
        active=[i for i in active if all(-upper[j,i]<=g for j in active)]
        valid=[i for i in active if all(upper[i,j]<=g for j in active)]
        if valid:
            selected=valid[0]
            break
        samples=[e for e in combinations(active,2) if edges[e].mass]
        if inspect is None or not samples:
            if not active:
                active=list(range(k))
            score=_exact_loss_intervals(prep,cache,active)
            selected=min(active,key=lambda i:(score[i][0],i))
            for j in active:
                if j!=selected:
                    assert score[selected][0]-score[j][0]+score[selected][1]+score[j][1]<=g
            stage="exact"
            break
        stage="query"
        # Indexed seeds make a clock independent of prior decisions; both
        # ablation arms share the first edge's clocks, where possible.
        for start in range(completed,inspect,16):
            length=min(16,inspect-start)
            def clocks(edge_id):
                rng=np.random.default_rng(np.random.SeedSequence([seed,start,edge_id]))
                return rng.standard_exponential((length,nterms))
            common=clocks(0) if coupled else None
            product_ids=[]
            for e in samples:
                field=common if coupled else clocks(edge_number[e])
                selected_idx=np.argmin(field[:,positions[e]]*inv[e],axis=1)
                d=edges[e]
                xl=2*cache.query_keys(d.left[selected_idx],"products")-1
                xr=2*cache.query_keys(d.right[selected_idx],"products")-1
                pos[e]+=int(np.count_nonzero(d.sign[selected_idx]*xl*xr>0))
                product_ids.append(positions[e][selected_idx])
            ids=np.stack(product_ids)
            local_products+=ids.size
            unique_products+=length+int(np.count_nonzero(np.diff(np.sort(ids,axis=0),axis=0)))
        for e in samples:
            i,j=e
            d=edges[e]
            pl,pu=endpoints(pos[e],inspect,DELTA/(m*len(CHECKS)))
            lo=d.constant+d.mass*(2*pl-1)-d.guard
            hi=d.constant+d.mass*(2*pu-1)+d.guard
            if _facts(lo,hi,g)!=_facts(lo-eps[e],hi+eps[e],g):
                bs=split_allowances(prep.designs[i],prep.designs[j],prep.splits,
                                    prep.penalty,cache._values)
                eps[e]=min(eps[e],float(np.mean(bs)))
            upper[i,j],upper[j,i]=hi+eps[e],-lo+eps[e]
        total_draws+=(inspect-completed)*len(samples)
        completed=inspect
    assert selected is not None
    fit(prep.designs[selected][final],cache.query_objects(final,"final"),prep.penalty)
    return dict(choice=int(selected),stage=stage,draws=total_draws,labels=cache.count,
                queried=cache.stage_counts.get("products",0),
                fallback_new=cache.stage_counts.get("exact_cv",0),
                final_new=cache.stage_counts.get("final",0),
                local_products=local_products,unique_products=unique_products)


def main():
    rows=[]
    for pool in range(12):
        a,b,y,plan,final=synthetic_problem(seed=20261128+pool,objects=512,splits=4,
                                          train_size=8,test_size=24,alpha=1.,signal=4.)
        y=y[:,:2]
        grid=np.random.default_rng(1128+pool).permutation([0.,1/3,2/3,1.])
        designs=[((1-t)*a+t*b)[:,:2] for t in grid]
        prep=_prepare(designs,plan,PENALTY,None,keep_coefficients=True)
        geometry=union_terms(prep)
        full=len(np.unique(np.concatenate([final]+[ids for p in plan for ids in p])))*2
        for path in range(2):
            matched=[]
            for g in (.01,.025):
                for mode in ("independent","coupled"):
                    out=run(prep,geometry,y,final,202611280+2*pool+path,g,mode=="coupled")
                    matched.append(dict(pool=pool,path=path,tolerance=g,mode=mode,
                                        full=full,terms=geometry[0],**out))
            truth=_exact_loss_intervals(prep,LabelCache(*y.shape,ArrayLabelProvider(y)),range(4))
            risks=np.array([truth[i][0] for i in range(4)])
            rad=max(t[1] for t in truth.values())
            for record in matched:
                g=record["tolerance"]
                gap=float(risks[record["choice"]]-risks.min())
                assert np.all(abs(risks-risks.min()-g)>2*rad)
                assert record["queried"]+record["fallback_new"]+record["final_new"]==record["labels"]<=full
                rows.append(dict(record,gap=gap,acceptable=int(gap<=g),
                                 qualified=int(sum(risks-risks.min()<=g))))
    with (HERE/"fixed_clocks_paths.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for g in (.01,.025):
        for mode in ("independent","coupled"):
            r=[x for x in rows if x["tolerance"]==g and x["mode"]==mode]
            print(g,mode,len(r),{k:round(np.mean([x[k] for x in r]),2)
              for k in ("full","labels","draws","local_products","unique_products","acceptable")},
              Counter(x["stage"] for x in r),Counter(x["qualified"] for x in r))


if __name__=="__main__":
    main()
