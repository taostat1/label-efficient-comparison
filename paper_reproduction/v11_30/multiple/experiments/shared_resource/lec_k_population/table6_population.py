"""Matched population baselines for three rules, using each pair's bounded score."""
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
import numpy as np
from scipy.special import expit
from experiment import data, N, LAM, REFITS, LOOKS, pair_matrices
from kpopulation import (bet_interval, prepare_population, prepare_bank, _substitution,
                         _draw_edge, _decide, GUARD)
from whichlabels import ArrayLabelProvider, LabelCache
from whichlabels.solver import fit

HERE=Path(__file__).resolve().parent
EDGES=tuple(combinations(range(3),2))
GS=(.005,.02)


def allocation(score, floors):
    """Water filling: freeze each binding lower bound and renormalize the rest."""
    assert floors.sum() <= 1.+1e-10
    score=np.maximum(score,1e-15)
    q=np.zeros_like(score)
    free=np.ones(len(q),dtype=bool)
    while free.any():
        ids=np.flatnonzero(free)
        q[ids]=(1.-q[~free].sum())*score[ids]/score[ids].sum()
        fixed=ids[q[ids]<floors[ids]]
        if not len(fixed):
            break
        q[fixed]=floors[fixed]
        free[fixed]=False
    assert abs(q.sum()-1.)<1e-10 and np.min(q-floors)>-1.e-12
    return q/q.sum()


def refit_runs(prep,y,seed):
    train_rng,test_rng,extra_rng=[np.random.default_rng([seed,i]) for i in (81,82,183)]
    rng={e:np.random.default_rng([seed,184,*e]) for e in EDGES}
    final=np.random.default_rng([seed,97]).choice(prep.train,N)
    r=y.shape[1]
    states={}
    for m in ("direct_betting","at","ams","certificate"):
        for g in GS:
            u=np.full((3,3),np.inf)
            np.fill_diagonal(u,0.)
            states[m,g]=(LabelCache(*y.shape,ArrayLabelProvider(y)),{e:[] for e in EDGES},u)
    done={}
    for t in range(1,REFITS[-1]+1):
        tr=train_rng.choice(prep.train,N)
        panel=np.r_[test_rng.choice(prep.test,1),extra_rng.choice(prep.test,63)]
        for cache,_,_ in states.values():
            yt=cache.query_objects(tr,"training")
        logits=[]
        for z in prep.designs:
            theta,info=fit(z[tr],yt,LAM)
            assert info["parameter_error_bound"]<5.e-10
            logits.append((z[panel]@theta).ravel())
        keys=(panel[:,None]*r+np.arange(r)).ravel()
        full_keys=keys[:r]
        weights=[]; centers=[]
        for i,j in EDGES:
            v,b=logits[i],logits[j]
            si,sj=np.logaddexp(0.,v),np.logaddexp(0.,b)
            d0=si-sj
            w=-(v-b)/2
            centers.append((d0[:r]+w[:r]).mean());weights.append(w[:r]/r)
            center=(d0+w).mean()
            R=prep.refit_ranges[i,j]+2.e-9
            assert abs(center)+abs(w).mean()<=R
            floors=abs(w)/(len(keys)*(R-abs(center)))
            pred=(expit(v)+expit(b))/2
            criteria={"at":(si+sj-pred*(v+b))/2,"ams":(1-pred)*abs(d0)+pred*abs(d0+2*w)}
            uniform=rng[i,j].random(8)
            for m,score in criteria.items():
                if all((m,g) not in states for g in GS):
                    continue
                q=allocation(score,floors)
                ix=np.searchsorted(q.cumsum(),uniform)
                for g in GS:
                    if (m,g) in states:
                        cache,trace,_=states[m,g]
                        x=2*cache.query_keys(keys[ix],"test")-1
                        value=center+np.mean(w[ix]*x/(len(keys)*q[ix]))
                        assert abs(value)<=R+GUARD
                        trace[i,j].append((value,value))
        centers,weights=np.array(centers),np.array(weights)
        for (m,g),(cache,trace,_) in states.items():
            if m=="direct_betting":
                x=2*cache.query_keys(full_keys,"test")-1
                for e,v in zip(EDGES,centers+weights@x):
                    trace[e].append((v,v))
            elif m=="certificate":
                seen=cache.seen[full_keys].copy()
                while np.any(abs(weights[:,~seen]).sum(1)>g/4):
                    need=abs(weights[:,~seen]).sum(1)>g/4
                    ix=np.flatnonzero(~seen)[np.argmax(abs(weights[need][:,~seen]).max(0))]
                    cache.query_keys(full_keys[ix:ix+1],"test")
                    seen[ix]=True
                mid=centers+weights[:,seen]@(2*cache.query_keys(full_keys[seen],"test")-1)
                rad=abs(weights[:,~seen]).sum(1)
                for e,lo,hi in zip(EDGES,mid-rad,mid+rad):
                    trace[e].append((lo,hi))
        if t not in REFITS:
            continue
        for (m,g),(cache,trace,u) in list(states.items()):
            for i,j in EDGES:
                a,b=np.array(trace[i,j]).T
                R=prep.refit_ranges[i,j]+2.e-9
                lo,hi=bet_interval(a,R,.05/len(EDGES))
                if m=="certificate":
                    hi=bet_interval(b,R,.05/len(EDGES))[1]
                u[i,j]=min(u[i,j],hi+2.e-9)
                u[j,i]=min(u[j,i],-lo+2.e-9)
            # The external refits use the same all-opponents check as the archived direct baseline.
            good=np.flatnonzero(u.max(1)<=g)
            if len(good) or t==REFITS[-1]:
                choice=int(good[0]) if len(good) else None
                if choice is not None:
                    yf=cache.query_objects(final,"final")
                    fit(prep.designs[choice][final],yf,LAM)
                done[m,g]=choice,cache.count
                del states[m,g]
        if not states:
            break
    return done


def query_controls(prep,y,seed,archived):
    """Audit billing on the same coupled path. Only billing sees extra object labels."""
    bank=prepare_bank(prep,seed,LOOKS[-1])
    shared=np.random.default_rng([seed,53])
    cache=LabelCache(*y.shape,ArrayLabelProvider(y))
    final=np.random.default_rng([seed,97]).choice(prep.train,N)
    final_keys=(final[:,None]*y.shape[1]+np.arange(y.shape[1])).ravel()
    output={}
    start=0
    for end in LOOKS:
        entry=cache._values.copy()
        trace={e:[] for e in EDGES}
        for left in range(start,end,64):
            s=slice(left,min(left+64,end))
            mapping=_substitution(bank.keys[s],entry)
            clocks=shared.exponential(size=(s.stop-s.start,mapping[2]-1))
            for e in EDGES:
                vals,support=_draw_edge(e,bank,s,mapping,clocks,cache,None)
                assert np.all(support<=prep.ranges[e]+GUARD)
                trace[e].extend(vals)
        if start==0:
            upper=np.zeros((3,3))
            for i,j in EDGES:
                lo,hi=bet_interval(np.array(trace[i,j]),prep.ranges[i,j],.025/len(EDGES))
                upper[i,j]=hi+prep.eps[i,j]+GUARD
                upper[j,i]=-lo+prep.eps[i,j]+GUARD
            union=np.union1d(np.flatnonzero(cache.seen),final_keys)
            for g in GS:
                _,good,_=_decide(list(range(3)),upper,g)
                row=archived[g]
                assert end==int(row["query_blocks"]) and min(good)==int(row["choice"])
                assert len(union)==int(row["total_labels"]) and cache.count==int(row["comparison_labels"])
                output["whole",g]=(min(good),len(np.unique(union//y.shape[1]))*y.shape[1])
                output["fixed_bound",g]=(min(good),len(union))
        start=end
    final_total=len(np.union1d(np.flatnonzero(cache.seen),final_keys))
    for g in GS:
        output["cap",g]=(int(archived[g]["choice"]),final_total)
    return output


def run_pool(pool):
    z,y,tr,te=data(pool)
    eps,m,ranges=pair_matrices(z,tr,te)
    prep=prepare_population(z,tr,te,N,LAM,epsilon=eps,ranges=m,refit_ranges=ranges)
    archive=list(csv.DictReader((HERE/"experiment_paths.csv").open()))
    audit=json.loads((HERE/"experiment_audits.json").read_text())
    if isinstance(audit,dict):
        audit=audit.get("pools",audit.get("audits",audit))
    bounds=np.array(audit[pool]["high"])
    rows=[]
    for path in range(4):
        old={(r["method"],float(r["g"])):r for r in archive if int(r["pool"])==pool and int(r["path"])==path}
        seed=int(old["coupled",GS[0]]["seed"])
        results=refit_runs(prep,y,seed)
        for g in GS:
            row=old["direct_betting",g]
            assert results["direct_betting",g]==(int(row["choice"]),int(row["total_labels"]))
        results.update(query_controls(prep,y,seed,{g:old["coupled",g] for g in GS}))
        for (method,g),(choice,total) in results.items():
            ok=int(choice is not None and bounds[choice].max()<=g)
            rows.append(dict(domain="text",pool=pool,path=path,seed=seed,g=g,method=method,
                             choice=choice,total=total,accepted=ok))
        print("GoEmotions pool",pool,"path",path,"complete",flush=True)
    return rows


if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=2) as workers,(HERE/"table6_population.csv").open("w",newline="") as f:
        writer=None
        for rows in workers.map(run_pool,range(3)):
            if writer is None:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader()
            writer.writerows(rows)
            f.flush()
