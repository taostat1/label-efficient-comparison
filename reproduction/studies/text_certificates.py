"""Construct and independently check exact finite-pool label lower bounds."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse.linalg import LinearOperator, eigsh
from whichlabels._study_seed import study_seed


BITS = 10
SCALE = 10**7
G = .005
MASKS = np.arange(1 << BITS)
BITS_SET = (MASKS[:, None] >> np.arange(BITS)) & 1
CARD = BITS_SET.sum(axis=1)


def templates(plan, pool):
    """Use only public features to find two separated sign patterns."""
    def gradient(x):
        tr, ev = x[plan.tr][...,None], x[plan.ev][...,None]
        g = np.zeros(len(x))
        for sign, (_, ze, _, lin) in zip((1,-1),plan.factors):
            u = ze @ (lin @ tr)
            left = lin.transpose(0,2,1) @ (ze.transpose(0,2,1) @ (-ev/2+u/4))
            g += sign * (np.bincount(plan.tr.ravel(),left.ravel(),len(x)) -
                         np.bincount(plan.ev.ravel(),u.ravel()/2,len(x)))
        return g/plan.ev.size
    rng = np.random.default_rng(study_seed("text-certificates.spectral",pool))
    op = LinearOperator((len(plan.y),len(plan.y)),matvec=gradient,dtype=float)
    v0 = rng.standard_normal(len(plan.y))
    pats={}
    for sign in (1,-1):
        _,v = eigsh(op,k=1,which="LA" if sign==1 else "SA",v0=v0,tol=1e-5)
        x = np.where(v[:,0]>=0,1.,-1.)
        for _ in range(32):
            h=sign*x*gradient(x)
            flip=h<min(-1e-16,np.quantile(h,.12))
            if not flip.any():
                flip=h < -1e-16
            if not flip.any(): break
            x[flip]*=-1
        pats[sign]=x.astype(np.int8)
    return pats


def bins(x, pattern, final, seed):
    diff=np.setdiff1d(np.flatnonzero(x!=pattern),final)
    shuffled=np.random.default_rng(seed).permutation(diff)
    return [shuffled[j::BITS] for j in range(BITS)]


def alternative_arrays(x,groups,masks):
    arr=np.broadcast_to(x[:,None],(len(x),len(masks))).copy()
    for j,group in enumerate(groups):
        arr[np.ix_(group,(masks & (1<<j))!=0)] *= -1
    return arr


def dual(masks):
    """Maximize (1-delta)t - delta sum(w), with one constraint per hit set."""
    missed=(MASKS[:,None] & masks[None,:])==0
    constraints=np.column_stack((-missed.astype(float),np.ones(len(MASKS))))
    opt=linprog([*[.05]*len(masks),-.95],A_ub=constraints,b_ub=CARD,
                bounds=(0,None),method="highs")
    if not opt.success: raise ArithmeticError(opt.message)
    w=np.floor(SCALE*np.maximum(0,opt.x[:-1])).astype(np.int64)
    t=int((CARD*SCALE + missed.astype(np.int64) @ w).min())
    return w,t


def arm(plan,x,pattern,direction,seed):
    groups=bins(x,pattern,plan.final,seed)
    d=np.zeros((len(x),BITS+1));d[:,0]=x
    for j,grp in enumerate(groups,1): d[grp,j]=-2*x[grp]
    mat=plan.projected_polynomial(d)
    cols=np.column_stack((np.ones(len(MASKS)),BITS_SET))
    estimate=np.einsum("ij,ij->i",cols@mat,cols)
    candidates=MASKS[(MASKS>0) & (direction*estimate>G)]
    verified={}
    for _ in range(15):
        w,_=dual(candidates)
        fresh=[int(m) for m in candidates[w>0] if int(m) not in verified]
        if not fresh: break
        for j in range(0,len(fresh),12):
            selected=np.array(fresh[j:j+12])
            trials=alternative_arrays(x,groups,selected)
            np.testing.assert_array_equal(trials[plan.final],np.broadcast_to(x[plan.final,None],trials[plan.final].shape))
            gaps,radii=plan.exact_gap(trials)
            verified.update({int(m):(float(v),float(e)) for m,v,e in zip(selected,gaps,radii)})
        candidates=np.array([m for m in candidates if m not in verified or
                             direction*verified[m][0] > G+verified[m][1]],dtype=int)
    masks=np.array([m for m in candidates if m in verified],dtype=int)
    weights,height=dual(masks)
    members=[dict(mask=int(m),weight=int(w),gap=verified[m][0],radius=verified[m][1])
             for m,w in zip(masks,weights) if w]
    return dict(seed=seed,bits=BITS,t=height,members=members)


def check_numeric(plan,x,pattern,direction,data):
    groups=bins(x,pattern,plan.final,data["seed"])
    mass=np.zeros(len(MASKS),dtype=np.int64)
    for start in range(0,len(data["members"]),12):
        part=data["members"][start:start+12]
        masks=np.array([m["mask"] for m in part])
        values,radii=plan.exact_gap(alternative_arrays(x,groups,masks))
        assert np.all(direction*values-radii>G)
        for m,v,e in zip(part,values,radii):
            assert abs(m["gap"]-v)<e+m["radius"] and m["weight"]>0
            mass[m["mask"]]+=m["weight"]
    total=int(mass.sum())
    for bit in range(BITS):
        mask=(MASKS & (1<<bit))!=0
        mass[mask]+=mass[MASKS[mask]^(1<<bit)]
    valid=int((SCALE*CARD+mass[(len(MASKS)-1)^MASKS]).min())
    assert valid>=data["t"]
    return max(0,19*data["t"]-total)


def run(root,pool,verify):
    sys.path.insert(0,str(root/"output/text_extra_lower_20261121/observed"))
    from search import Plan, INPUT
    with np.load(INPUT/"features_public.npz") as f, np.load(INPUT/"labels_oracle.npz") as o:
        np.testing.assert_array_equal(f["ids"],o["ids"])
        plan=Plan(pool,f["a"],f["other"],o["y"])
    dest=root/"results/text_certificates"
    dest.mkdir(exist_ok=True,parents=True)
    path=dest/f"pool_{pool:02d}.json"
    signs=dest/f"patterns_{pool:02d}.npz"
    if verify:
        doc=json.loads(path.read_text())
        with np.load(signs) as saved:pats={d:saved[str(d)] for d in (1,-1)}
    else:
        pats=templates(plan,pool)
        np.savez_compressed(signs,**{str(k):v for k,v in pats.items()})
        doc=dict(pool=pool,scale=SCALE,denominator=20*SCALE,records={})
    for ix,name in enumerate(("observed","constructed")):
        x=plan.y.copy() if ix==0 else pats[1].copy()
        x[plan.final]=plan.y[plan.final]
        gap,radius=[float(v[0]) for v in plan.exact_gap(x[:,None])]
        direction=-1 if gap>0 else 1
        if abs(gap)-radius<=G:
            raise ArithmeticError(f"{name} pool {pool} has two admissible rules; use a two-output dual")
        if not verify:
            arms=[arm(plan,x,s*pats[direction],direction,study_seed("text-certificates.bins",pool,ix,j))
                  for j,s in enumerate((1,-1))]
            doc["records"][name]=dict(gap=gap,radius=radius,direction=direction,arms=arms)
        rec=doc["records"][name]
        assert rec["direction"]==direction and abs(rec["gap"]-gap)<=radius+rec["radius"]
        numerator=sum(check_numeric(plan,x,s*pats[direction],direction,a)
                      for s,a in zip((1,-1),rec["arms"]))
        if verify: assert numerator==rec["numerator"]
        else: rec["numerator"]=numerator
    if not verify: path.write_text(json.dumps(doc,separators=(",",":")),encoding="utf-8")
    print(pool,[v["numerator"]/doc["denominator"] for v in doc["records"].values()],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--pools",type=int,nargs="+",default=range(20))
    cli.add_argument("--verify",action="store_true")
    args=cli.parse_args()
    for pool in args.pools:run(args.root.resolve(),pool,args.verify)
