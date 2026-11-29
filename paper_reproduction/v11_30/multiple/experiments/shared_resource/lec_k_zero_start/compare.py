"""Compare zero-purchase policies on the same four training rules and path seeds."""
import argparse
import csv
import hashlib
import json
from itertools import combinations
from types import SimpleNamespace

from streams import DEFAULT_CHECKS, EDGES, HERE, PENALTY, SHARED, TMP, np, path_seed, read_pool
import sys
sys.path.insert(0,str(SHARED/"lec_k_image_diagnostics"))
from refit_study import (DELTA, ArrayLabelProvider, LabelCache, RULES, TOLS, _decide, audit,
                         fit, save_csv, shared_evaluation)
from table6_fixed import active_run, refit_design
from certificate import prepare_certificate, run_certificate
from kcompare import _exact_loss_intervals, _facts
from whichlabels._intervals import endpoints
from whichlabels._prediction_bound import split_allowances


class Metered:
    """Record exactly what the policy requests. The audit receives a separate copy."""
    def __init__(self, labels):
        self.read=ArrayLabelProvider(labels)
        self.r=labels.shape[1]
        self.bought=np.zeros(labels.size,dtype=bool)
        self.order=np.empty(labels.size,dtype=np.int32)
        self.spent=0

    def __call__(self, objects, attributes):
        keys=objects*self.r+attributes
        assert not self.bought[keys].any() and len(keys)==len(np.unique(keys))
        self.order[self.spent:self.spent+len(keys)]=keys
        self.spent+=len(keys)
        self.bought[keys]=True
        return self.read(objects,attributes)

    def prefix_mask(self, count):
        assert 0<=count<=self.spent
        seen=np.zeros_like(self.bought)
        seen[self.order[:count]]=True
        return seen


def implied_upper(upper):
    """Intersect direct bounds with outward-rounded sums of bounds on other gaps."""
    implied=upper.copy()
    for j in range(len(upper)):
        via=np.nextafter(implied[:,j,None]+implied[None,j,:],np.inf)
        implied=np.minimum(implied,via)
    # An inconsistent collection cannot be used to certify a selection.
    if np.any(implied.diagonal()<0):
        return None
    return implied


def public_reference(params):
    return min(range(4),key=lambda i:(
        max(params[e][1] for e in EDGES if i in e),
        sum(params[e][1] for e in EDGES if i in e),i))


def choose(designs,splits,params,draws,provider,final,g,policy,*,refine=True,billing=False):
    k=len(designs)
    cache=LabelCache(*designs[0].shape[:2],provider)
    hub=public_reference(params) if policy=="reference" else None
    edges=[e for e in EDGES if hub is None or hub in e]
    alpha=DELTA/(len(edges)*len(DEFAULT_CHECKS))
    upper=np.zeros((k,k))
    eps={}
    counts={e:0 for e in edges}
    for e,(center,mass,initial,guard) in params.items():
        i,j=e
        eps[e]=initial
        upper[i,j],upper[j,i]=center+mass+initial+guard,-center+mass+initial+guard
    active=list(range(k))
    previous=0
    branch="public"
    choice=None
    draws_used=0
    last_live=[]
    for end in (*DEFAULT_CHECKS,None):
        decision=upper if policy=="lec" else implied_upper(upper)
        if decision is None:
            active=list(range(k))
            break
        active,good,_=_decide(active,decision,g)
        if good:
            choice=min(good)
            break
        if end is None or not active:
            break
        measure=set(active)
        if hub is not None:
            measure.add(hub)
        live=[e for e in edges if e[0] in measure and e[1] in measure]
        assert live
        last_live=live
        for e in live:
            left,right,sign=draws[e][previous:end].T
            x=2*cache.query_keys(left,"products")-1
            y=2*cache.query_keys(right,"products")-1
            counts[e]+=np.count_nonzero(sign*x*y>0)
            draws_used+=len(sign)
        for e in live:
            i,j=e
            center,mass,_,guard=params[e]
            p_lo,p_hi=endpoints(counts[e],end,alpha)
            lo,hi=center+mass*(2*p_lo-1)-guard,center+mass*(2*p_hi-1)+guard
            if refine and _facts(lo,hi,g)!=_facts(lo-eps[e],hi+eps[e],g):
                bound=split_allowances(designs[i],designs[j],splits,PENALTY,cache._values)
                eps[e]=min(eps[e],float(np.mean(bound)))
            upper[i,j],upper[j,i]=hi+eps[e],-lo+eps[e]
        previous=end
        branch="queries"
    if choice is None:
        prepared=SimpleNamespace(designs=designs,splits=splits,penalty=PENALTY)
        exact=_exact_loss_intervals(prepared,cache,active or list(range(k)))
        choice=min(exact,key=lambda j:(exact[j][0],j))
        score,error=exact[choice]
        assert all(score+error-b+r<=g for j,(b,r) in exact.items() if j!=choice)
        branch="exact"
    before=cache.count
    yf=cache.query_objects(final,"final")
    fit(designs[choice][final],yf,PENALTY)
    assert np.array_equal(cache.seen,provider.bought)
    result=dict(choice=choice,total=cache.count,comparison=before,final_new=cache.count-before,
                branch=branch,draw_count=draws_used,last_look=previous,
                training_prepaid=0,reference=hub,
                ledger_hash=hashlib.sha256(cache.seen.tobytes()).hexdigest())
    if billing:
        result["whole"]=int(cache.seen.reshape(designs[0].shape[:2]).any(axis=1).sum()*cache.r)
        for e in last_live:
            cache.query_keys(draws[e][previous:,:2].ravel(),"budget")
        result["cap"]=cache.count
    return result


def run(plan,pool):
    path=TMP/f"draws_{plan}_{pool}.npz"
    z,labels,splits,finals=read_pool(pool,full_plan=plan=="long")
    assert all(not np.intersect1d(tr,ev).size for tr,ev in splits)
    tr=np.unique(np.concatenate([t for t,v in splits]))
    all_cv=np.unique(np.concatenate([ids for split in splits for ids in split]))
    r=labels.shape[1]
    local=[]
    def add(method,record,kind="shared"):
        exact=len(np.union1d(all_cv,final))*r
        local.append(dict(plan=plan,pool=pool,path=path_id,seed=seed,g=g,method=method,
                          draws=kind,exact=exact,train_union=len(tr)*r,
                          training_and_final=len(np.union1d(tr,final))*r,**record))
    # Baseline preparation bills the train union to every baseline path.
    full=refit_design(z,labels,splits)
    cert=prepare_certificate(z,splits,PENALTY,ArrayLabelProvider(labels))
    with np.load(path) as bank:
        params={e:bank[f"params_{j}"] for j,e in enumerate(EDGES)}
        for path_id,final in enumerate(finals[:3]):
            seed=path_seed(pool,path_id)
            draws={kind:{e:bank[f"{kind}_{path_id}_{j}"] for j,e in enumerate(EDGES)}
                   for kind in ("independent","shared")}
            for g in TOLS:
                for policy,kind in (("lec","independent"),("lec","shared"),
                                    ("closure","shared"),("reference","shared")):
                    new=Metered(labels)
                    result=choose(z,splits,params,draws[kind],new,final,g,policy)
                    if path_id==0 and g==.005 and kind=="shared":
                        alt=labels.copy().ravel()
                        alt[~new.bought]=1-alt[~new.bought]
                        replay=choose(z,splits,params,draws[kind],Metered(alt.reshape(labels.shape)),final,g,policy)
                        assert replay==result
                        result["flipped_unbought"]=int((~new.bought).sum())
                    add(policy,result,kind)
                for method in ("active_cv","at","ams"):
                    i,cost=active_run(full,z,labels,final,seed,g,method)
                    add(method,dict(choice=int(i),total=cost,training_prepaid=len(tr)*r),"refit")
                proxy=Metered(labels)
                c=run_certificate(cert,z,PENALTY,proxy,final,tolerance=g)
                assert c["total_labels"]==proxy.bought.sum()
                add("certificate",dict(choice=int(c["choice"]),total=c["total_labels"],
                                        training_prepaid=c["training"]),"refit")
                common=shared_evaluation(full,z,labels,final,seed,g)
                add("shared_refit",dict(choice=common["choice"],total=common["total"],
                                         training_prepaid=common["training_new"]),"refit")
    # Only now compute every exact loss used to score the recorded choices.
    losses,errors=audit(z,labels,splits)
    for row in local:
        g=row["g"]
        ok=losses+errors-min(losses-errors)<=g
        assert np.array_equal(ok,losses-errors-min(losses+errors)<=g)
        row.update(valid=int(ok[row["choice"]]),eligible=int(sum(ok)),excess=float(losses[row["choice"]]-min(losses)),
                   losses=json.dumps(losses.tolist()),max_solver_err=max(errors))
        assert 0<row["total"]<=row["exact"]
        if plan=="short":
            with (SHARED/"lec_k_image_diagnostics/all_paths.csv").open() as f:
                old={r["method"]:r for r in csv.DictReader(f) if int(r["pool"])==pool and
                     int(r["path"])==row["path"] and float(r["g"])==g}
            oldkey={"shared_refit":"shared_validation"}.get(row["method"],row["method"])
            if row["method"]=="lec" and row["draws"]=="shared": oldkey="published"
            if oldkey in old:
                prior=old[oldkey]
                assert (int(prior["choice"]),int(prior["total"]))==(row["choice"],row["total"])
        if plan=="long" and pool<3 and row["method"]=="lec" and row["draws"]=="independent":
            with (SHARED/"lec_k_candidates/real_full_paths.csv").open() as f:
                old=next(r for r in csv.DictReader(f) if int(r["pool"])==pool and int(r["path"])==row["path"]
                         and float(r["g"])==g and r["method"]=="round_robin")
            assert (RULES[row["choice"]],row["total"])==(old["choice"],int(old["total_labels"]))
    save_csv(HERE/f"{plan}_{pool}.csv",local)
    print("Audited",plan,pool,len(local),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("plan",choices=("short","long"))
    cli.add_argument("--pools",nargs="+",type=int,default=list(range(6)))
    args=cli.parse_args()
    for pool in args.pools:
        run(args.plan,pool)
