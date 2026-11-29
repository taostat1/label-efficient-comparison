"""Matched, four-rule ADE20K replay on the archived eight-split CV protocol."""
from pathlib import Path
from itertools import combinations
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lec_k_candidates"))
from real_ade import read_pool, audit, RULES, PENALTY, DELTA, TOLERANCES
from kcompare import prepare_many, _facts, _exact_loss_intervals, DEFAULT_CHECKS
from whichlabels import ArrayLabelProvider, LabelCache
from whichlabels._prediction_bound import split_allowances
from whichlabels._intervals import endpoints
from whichlabels.solver import fit


class JointProducts:
    """Generate the exact exponential-race joint law by a marked Poisson process.

    Product k has an independent first arrival T_k with rate q_k, giving independent
    E_k=q_k T_k ~ Exp(1). At any arrival time t an unseen product cannot improve any
    minimum below t/max_{k,e}(p_ek/q_k). Repeated arrivals for a key are always later
    than its first arrival. This avoids drawing a dense array of millions of clocks.
    """
    def __init__(self, weights, positions, union_size):
        self.edges = list(weights)
        probs = np.zeros((union_size, len(weights)))
        self.local = np.full(probs.shape, -1, dtype=np.int32)
        for j, e in enumerate(self.edges):
            probs[positions[e], j] = weights[e]
            self.local[positions[e], j] = np.arange(len(weights[e]), dtype=np.int32)
        envelope = probs.max(axis=1)
        self.order = np.flatnonzero(envelope)
        self.order = self.order[np.argsort(envelope[self.order])]
        self.cdf = np.cumsum(envelope[self.order])
        self.cdf /= self.cdf[-1]
        self.cdf[-1] = 1.
        proposal = np.diff(self.cdf, prepend=0.)
        assert np.all(proposal>0)
        self.ratios = probs[self.order] / proposal[:,None]
        self.bound = np.nextafter(self.ratios.max(),np.inf)

    @classmethod
    def from_prepared(cls, prep):
        width = int(np.prod(prep.designs[0].shape[:2]))
        ids={e:d.left.astype(np.int64)*width+d.right for e,d in prep.edges.items()}
        union=np.unique(np.concatenate(list(ids.values())))
        pos={e:np.searchsorted(union,keys) for e,keys in ids.items()}
        weights={e:np.diff(d.cdf,prepend=0.) for e,d in prep.edges.items()}
        return cls(weights,pos,len(union))

    def draw(self, seed, count):
        rng = np.random.default_rng([seed, 112811])
        size = len(self.edges)
        best = np.full((count,size),np.inf)
        winner = np.full((count,size),-1,dtype=np.int32)
        elapsed = np.zeros(count)
        active = np.arange(count)
        while len(active):
            times = elapsed[active]+rng.standard_exponential(len(active))
            marks = np.searchsorted(self.cdf,rng.random(len(active)),side="right")
            ratio = self.ratios[marks]
            score = np.divide(times[:,None],ratio,out=np.full_like(ratio,np.inf),where=ratio>0)
            improves = score < best[active]
            best[active] = np.minimum(best[active],score)
            winner[active] = np.where(improves,self.order[marks,None],winner[active])
            elapsed[active] = times
            active = active[np.max(best[active],axis=1)>times/self.bound]
        chosen = {e:self.local[winner[:,j],j] for j,e in enumerate(self.edges)}
        assert all(np.all(i>=0) for i in chosen.values())
        return chosen


def decide(prep,y,final,streams,g,*,refine=True,billing_controls=False):
    cache=LabelCache(*y.shape,ArrayLabelProvider(y))
    k=len(prep.designs)
    upper=np.zeros((k,k))
    eps={}
    counts={e:0 for e in prep.edges}
    for (i,j),d in prep.edges.items():
        eps[i,j]=d.epsilon
        width=d.mass+d.epsilon+d.guard
        upper[i,j],upper[j,i]=d.constant+width,-d.constant+width
    active=list(range(k))
    previous=0
    stage="public"
    logical_draws=0
    last_live=[]
    for end in (*DEFAULT_CHECKS,None):
        active=[i for i in active if all(-upper[j,i]<=g for j in active)]
        qualified=[i for i in active if all(upper[i,j]<=g for j in active)]
        if qualified:
            choice=min(qualified)
            break
        if end is None or not active:
            scores=_exact_loss_intervals(prep,cache,active or range(k))
            choice=min(scores,key=lambda i:(scores[i][0],i))
            assert all(scores[choice][0]-scores[j][0]+scores[choice][1]+scores[j][1]<=g
                       for j in scores if j!=choice)
            stage="exact_cv"
            break
        stage="queries"
        live=list(combinations(active,2))
        last_live=live
        for e in live:
            d=prep.edges[e]
            idx=streams[e][previous:end]
            left=2*cache.query_keys(d.left[idx],"products")-1
            right=2*cache.query_keys(d.right[idx],"products")-1
            counts[e]+=int(np.count_nonzero(d.sign[idx]*left*right>0))
            logical_draws+=len(idx)
        for i,j in live:
            e=i,j
            d=prep.edges[e]
            pl,pu=endpoints(counts[e],end,DELTA/(len(prep.edges)*len(DEFAULT_CHECKS)))
            lo=d.constant+d.mass*(2*pl-1)-d.guard
            hi=d.constant+d.mass*(2*pu-1)+d.guard
            if refine and _facts(lo,hi,g)!=_facts(lo-eps[e],hi+eps[e],g):
                bs=split_allowances(prep.designs[i],prep.designs[j],prep.splits,PENALTY,cache._values)
                eps[e]=min(eps[e],float(np.mean(bs)))
            upper[i,j],upper[j,i]=hi+eps[e],-lo+eps[e]
        previous=end
    before=cache.count
    yf=cache.query_objects(final,"final")
    fit(prep.designs[choice][final],yf,PENALTY)
    result=dict(choice=RULES[choice],total=cache.count,comparison=before,final_new=cache.count-before,
                branch=stage,draws=logical_draws,last_look=previous)
    if billing_controls:
        result["whole"]=int(cache.seen.reshape(y.shape).any(axis=1).sum()*y.shape[1])
        for e in last_live:
            d=prep.edges[e]
            idx=streams[e][previous:DEFAULT_CHECKS[-1]]
            cache.query_keys(d.left[idx],"budget")
            cache.query_keys(d.right[idx],"budget")
        result["cap"]=cache.count
    return result


def replay_inputs(pool):
    compact=HERE/"inputs"/f"pool_{pool}.npz"
    if not compact.exists():
        return read_pool(pool)
    with np.load(compact) as f:
        designs=[f["a"],f["b"]]
        for name in ("small","base"):
            content=f[name][:,None,:]*f[name+"_sign"][None,:,:]
            intercepts=np.broadcast_to(f[name+"_bias"],(*content.shape[:2],6))
            designs.append(np.concatenate((content,intercepts),axis=2))
        return designs,f["labels"],list(zip(f["train"],f["test"])),f["final"]


def run_pool(pool):
    start=perf_counter()
    designs,y,splits,finals=replay_inputs(pool)
    prep=prepare_many(designs,splits,PENALTY)
    sampler=JointProducts.from_prepared(prep)
    losses,errors=audit(designs,y,splits)
    result=[]
    for path,final in enumerate(finals):
        seed=202610313103+2000000+pool*10000+path
        streams={e:np.searchsorted(d.cdf,np.random.default_rng([seed,*e]).random(DEFAULT_CHECKS[-1]),side="right")
                 for e,d in prep.edges.items()}
        coupled=sampler.draw(seed,DEFAULT_CHECKS[-1])
        exact=len(np.unique(np.concatenate([final]+[v for split in splits for v in split])))*y.shape[1]
        for g in TOLERANCES:
            qualified=losses+errors-(losses-errors).min()<=g
            assert np.array_equal(qualified,losses-errors-(losses+errors).min()<=g)
            for method,draws in (("independent",streams),("shared",coupled)):
                row=decide(prep,y,final,draws,g)
                idx=RULES.index(row["choice"])
                assert row["total"]<=exact
                result.append(dict(pool=pool,path=path,seed=seed,method=method,g=g,exact=exact,
                                   qualified=int(qualified.sum()),accepted=int(qualified[idx]),
                                   excess=float(losses[idx]-losses.min()),losses=json.dumps(losses.tolist()),**row))
    print("pool",pool,"seconds",round(perf_counter()-start,1),flush=True)
    return result


def validate_clocks():
    # Compare the full joint selection law with independent per-term clocks,
    # including a zero-probability term. Match frequencies to Monte Carlo error.
    probs=np.array([[.1,.2,.7],[0,.7,.3],[.4,.4,.2]])
    sampler=JointProducts(dict(enumerate(probs)),{i:np.arange(3) for i in range(3)},3)
    n=120000
    a=sampler.draw(419,n)
    clock=np.random.default_rng(170).exponential(size=(n,3))
    with np.errstate(divide="ignore"):
        b=np.argmin(clock[:,None,:]/probs[None,:,:],axis=2)
    num=np.array([1,3,9])
    fa=np.bincount(np.array(list(a.values())).T@num,minlength=27)/n
    fb=np.bincount(b@num,minlength=27)/n
    assert np.max(abs(fa-fb))<.006


def main():
    validate_clocks()
    with (HERE.parent/"lec_k_candidates/real_paths.csv").open() as f:
        archive={(int(r["pool"]),int(r["path"]),float(r["g"])):r for r in csv.DictReader(f) if r["method"]=="round_robin"}
    with ProcessPoolExecutor(max_workers=3) as workers,(HERE/"paths.csv").open("w",newline="") as f:
        writer=None
        for poolrows in workers.map(run_pool,range(6)):
            for row in poolrows:
                prior=archive[row["pool"],row["path"],row["g"]]
                assert np.allclose(json.loads(row["losses"]),json.loads(prior["losses"]),rtol=0,atol=1e-10)
                if row["method"]=="independent":
                    assert (row["total"],row["choice"],row["draws"])==(int(prior["total_labels"]),prior["choice"],int(prior["draws"]))
            if writer is None:
                writer=csv.DictWriter(f,fieldnames=list(poolrows[0]));writer.writeheader()
            writer.writerows(poolrows)
            f.flush()


if __name__=="__main__":
    main()
