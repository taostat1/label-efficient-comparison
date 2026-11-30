"""Condition the published Newton polynomial on the billed union of CV training labels.

The conditional polynomial has only linear terms. Compare the original coupled CP
sampler with a common or independent validation stream under identical betting limits.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from refit_study import (ArrayLabelProvider, DEFAULT_CHECKS, DELTA, EDGES, GUARD, HERE,
                         LabelCache, PENALTY, RULES, SamplingLaw, TOLS, _decide,
                         active_run, audit, exact_fallback, fit, np, read_pool,
                         refit_design, save_csv, shared_evaluation)
from certificate import prepare_certificate, run_certificate
from replay import JointProducts
from whichlabels._intervals import endpoints, mapping_guard
from whichlabels._prediction_bound import split_allowances


def conditioned_design(z,y,splits):
    training = np.unique(np.concatenate([tr for tr,_ in splits]))
    cache=LabelCache(*y.shape,ArrayLabelProvider(y))
    cache.query_objects(training,"training")
    k,r=len(z),y.shape[1]
    center=np.zeros(k)
    w=np.zeros((k,y.size))
    mean=np.zeros(y.size)
    visits=np.zeros(y.size)
    scores={e:np.zeros(y.size) for e in EDGES}
    for tr,ev in splits:
        yt=cache.query_objects(tr,"reuse")
        signs=(2*yt-1).ravel()
        keys=(ev[:,None]*r+np.arange(r)).ravel()
        prevalence=np.tile((yt.sum(axis=0)+.5)/(len(tr)+1),len(ev))
        logits=[]
        for a,design in enumerate(z):
            train=design[tr].reshape(-1,design.shape[2])
            test=design[ev].reshape(-1,design.shape[2])
            n=len(train)
            # Dual form of H^{-1} Z' x/(2n). Only the CV training signs enter.
            alpha=np.linalg.solve(PENALTY*np.eye(n)+(train@train.T)/(4*n),signs)/(2*n)
            u=test@(train.T@alpha)
            logits.append(u)
            center[a]+=(np.log(2.)+np.mean(u*u)/8)/len(splits)
            np.add.at(w[a],keys,-u/(2*len(splits)*len(keys)))
        np.add.at(mean,keys,2*prevalence-1)
        np.add.at(visits,keys,1)
        for a,b in EDGES:
            score=abs(logits[a]-logits[b])*np.sqrt(np.maximum(4*prevalence*(1-prevalence),.01))
            np.add.at(scores[a,b],keys,score/(len(splits)*len(keys)))
    known=np.flatnonzero(cache.seen)
    center+=w[:,known]@(2*cache.query_keys(known,"reuse")-1)
    w[:,known]=0.
    mean/=np.maximum(visits,1)
    eps=np.array([np.mean(split_allowances(z[i],z[j],splits,PENALTY,cache._values))
                  for i,j in EDGES])
    return (training,center,w,{"active_cv":scores},mean),eps


def cp_inputs(full,eps):
    _,center,w,_,_=full
    coeff=np.stack([w[i]-w[j] for i,j in EDGES],axis=1)
    masses=abs(coeff).sum(axis=0)
    probs,keys,guards={},{},[]
    for j,e in enumerate(EDGES):
        if not masses[j]: continue
        ids=np.flatnonzero(coeff[:,j])
        law=SamplingLaw(abs(coeff[ids,j]))
        cdf=np.cumsum(law.prob)
        probs[e]=law.prob
        keys[e]=ids
        guards.append(mapping_guard(coeff[ids,j],cdf,masses[j])+GUARD)
    if len(probs)!=len(EDGES):
        raise ValueError("this comparison expects the six nonconstant ADE20K pairs")
    bank=JointProducts(probs,keys,w.shape[1])
    gaps=np.array([center[i]-center[j] for i,j in EDGES])
    return bank,keys,coeff,masses,gaps,eps+np.asarray(guards)


def coupled_cp(args,training,streams,z,y,splits,final,g):
    _,keys,coeff,mass,gaps,err=args
    cache=LabelCache(*y.shape,ArrayLabelProvider(y))
    cache.query_objects(training,"training")
    active=list(range(len(z)))
    counts=np.zeros(len(EDGES),dtype=int)
    upper=np.zeros((len(z),len(z)))
    for j,(a,b) in enumerate(EDGES):
        upper[a,b],upper[b,a]=gaps[j]+mass[j]+err[j],-gaps[j]+mass[j]+err[j]
    previous=0
    chosen=None
    for n in (0,*DEFAULT_CHECKS):
        if n:
            for j,(a,b) in enumerate(EDGES):
                if a not in active or b not in active: continue
                ids=keys[a,b][streams[a,b][previous:n]]
                x=2*cache.query_keys(ids,"validation")-1
                counts[j]+=np.count_nonzero(x*coeff[ids,j]>0)
                l,u=endpoints(counts[j],n,DELTA/(len(EDGES)*len(DEFAULT_CHECKS)))
                lo=gaps[j]+mass[j]*(2*l-1)-err[j]
                hi=gaps[j]+mass[j]*(2*u-1)+err[j]
                upper[a,b],upper[b,a]=hi,-lo
            previous=n
        active,good,_=_decide(active,upper,g)
        if good:
            chosen=min(good)
            break
        if not active: break
    stage="validation" if chosen is not None else "exact"
    if chosen is None:
        chosen=exact_fallback(z,splits,cache,active or list(range(len(z))),g)
    before_final=cache.count
    yf=cache.query_objects(final,"final")
    fit(z[chosen][final],yf,PENALTY)
    return dict(choice=chosen,total=cache.count,last_look=previous,branch=stage,
                training_new=cache.stage_counts["training"],validation_new=cache.stage_counts.get("validation",0),
                final_new=cache.count-before_final)


def one_pool(pool):
    z,y,splits,finals=read_pool(pool)
    full,eps=conditioned_design(z,y,splits)
    bank=cp_inputs(full,eps)
    actual,errors=audit(z,y,splits)
    approximate=full[1]+full[2]@(2*y.ravel()-1)  # Audit only.
    delta=np.array([(actual[i]-actual[j])-(approximate[i]-approximate[j]) for i,j in EDGES])
    assert np.all(abs(delta)<=eps+GUARD)
    external=refit_design(z,y,splits)
    cert=prepare_certificate(z,splits,PENALTY,ArrayLabelProvider(y))
    all_cv=np.unique(np.concatenate([idx for split in splits for idx in split]))
    rows=[]
    for path,final in enumerate(finals):
        seed=202612313103+pool*10000+path
        streams=bank[0].draw(seed,DEFAULT_CHECKS[-1])
        for g in TOLS:
            variants={"condition_cp":coupled_cp(bank,full[0],streams,z,y,splits,final,g)}
            for mode in ("condition_shared","condition_independent"):
                variants[mode]=shared_evaluation(full,z,y,final,seed,g,allowances=eps,splits=splits,
                                                 independent=mode.endswith("independent"))
            for mode in ("at","ams"):
                which,total=active_run(external,z,y,final,seed,g,mode)
                variants[mode]=dict(choice=int(which),total=total)
            cr=run_certificate(cert,z,PENALTY,ArrayLabelProvider(y),final,tolerance=g)
            variants["certificate"]=dict(choice=int(cr["choice"]),total=cr["total_labels"])
            for mode,rec in variants.items():
                c=rec["choice"]
                excess=float(actual[c]-actual.min())
                assert (actual[c]+errors[c]-min(actual-errors)<=g)==(excess<=g)
                exact=len(np.union1d(final,all_cv))*y.shape[1]
                assert rec["total"]<=exact
                rows.append(dict(pool=pool,path=path,seed=seed,g=g,method=mode,exact=exact,
                                 eligible=int(sum(actual-actual.min()<=g)),accepted=int(excess<=g),
                                 excess=excess,conditional_epsilon_max=float(eps.max()),
                                 exact_approximation_error_max=float(abs(delta).max()),**rec))
    print("Finished conditional pool",pool,flush=True)
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--start",type=int,default=0)
    parser.add_argument("--stop",type=int,default=12)
    parser.add_argument("--workers",type=int,default=2)
    cfg=parser.parse_args()
    with ProcessPoolExecutor(max_workers=cfg.workers) as workers:
        rows=[r for batch in workers.map(one_pool,range(cfg.start,cfg.stop)) for r in batch]
    save_csv(HERE/f"conditional_{cfg.start}_{cfg.stop}.csv",rows)
