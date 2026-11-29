"""Prepare zero-label queries for the two existing ADE20K CV plans."""
import argparse
import gc
import os
import sys
import tempfile
from itertools import combinations
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
SHARED = HERE.parent
WORKSPACE = SHARED.parents[1]
TMP = WORKSPACE / "tmp" / "lec_zero_start_blocks"
sys.path.insert(0, str(SHARED / "lec_k_image_joint"))
from replay import DEFAULT_CHECKS, JointProducts, prepare_many, read_pool
from real_ade import PENALTY
from whichlabels._moments import polynomial
from whichlabels._intervals import mapping_guard
from whichlabels.api import NUMERICAL_GUARD

EDGES = list(combinations(range(4),2))
GRID = 1 << 52


def path_seed(pool, path):
    return 202612313103 + 10000*pool + path


def compact_prep(designs, splits, pool):
    prep = prepare_many(designs, splits, PENALTY)
    bank = JointProducts.from_prepared(prep)
    result = {}
    for j,e in enumerate(EDGES):
        d = prep.edges[e]
        result[f"params_{j}"] = [d.constant,d.mass,d.epsilon,d.guard]
    for path in range(3):
        seed = path_seed(pool,path)
        joint = bank.draw(seed,DEFAULT_CHECKS[-1])
        for j,e in enumerate(EDGES):
            d = prep.edges[e]
            independent = np.searchsorted(d.cdf,np.random.default_rng([seed,*e]).random(DEFAULT_CHECKS[-1]),side="right")
            for kind,ix in (("shared",joint[e]),("independent",independent)):
                result[f"{kind}_{path}_{j}"] = np.column_stack((d.left[ix],d.right[ix],d.sign[ix])).astype("i4")
    return result


def packed_edge(arrays, splits, e, width, directory, j, pool, result):
    """Build just one full-plan edge in memory. Store search keys and its integer CDF."""
    d = polynomial(arrays[e[0]], arrays[e[1]], splits, PENALTY)
    left,right,coef = (d[k] for k in ("left","right","coef"))
    mass = np.abs(coef).sum()
    cdf = np.minimum(1.,np.cumsum(np.abs(coef)/mass))
    cdf[-1] = 1.
    assert width**2 < np.iinfo(np.uint32).max
    keys = left.astype("u4")*width+right.astype("u4")
    assert np.all(keys[1:]>keys[:-1])
    sign = np.sign(coef).astype("i1")
    # Integer sampling probabilities differ from the original CDF masses by
    # at most one grid step per term. Charge that drift to the outward guard.
    guard = NUMERICAL_GUARD+mapping_guard(coef,cdf,mass)+2*len(cdf)*mass/GRID
    result[f"params_{j}"] = [d["constant"],mass,d["epsilon"],guard]
    for path in range(3):
        rng = np.random.default_rng([path_seed(pool,path),*e])
        ix = np.searchsorted(cdf,rng.random(DEFAULT_CHECKS[-1]),side="right")
        result[f"independent_{path}_{j}"] = np.column_stack((left[ix],right[ix],sign[ix])).astype("i4")
    for name, arr in (("keys",keys),("cuts",np.rint(GRID*cdf).astype("i8")),("sign",sign)):
        np.save(directory/f"{name}{j}.npy",arr)


def mixture_queries(arrays, seed, width, count):
    """Exact shared exponential clocks using the equally weighted mixture of edge laws.

    Mark a unit-rate Poisson process with q(k)=sum_e p_e(k)/H. For key k its
    first arrival time times q(k) is Exp(1), independent across keys. Edge e
    minimizes arrival time divided by p_e(k)/q(k). After time t no future
    score beats t/H, which gives a rigorous early termination of the race.
    """
    h=len(arrays)
    rng=np.random.default_rng([seed,112828,71])
    best=np.full((count,h),np.inf)
    win=np.full((count,h),-1,dtype=np.int32)
    times=np.zeros(count)
    active=np.arange(count)
    while len(active):
        t=times[active]+rng.standard_exponential(len(active))
        proposal=rng.integers(h,size=len(active))
        uniform=rng.integers(GRID,size=len(active))
        marks=np.empty(len(active),dtype="u4")
        for j,(keys,cuts,_) in enumerate(arrays):
            use=proposal==j
            marks[use]=keys[np.searchsorted(cuts,uniform[use],side="right")]
        indices=np.empty((len(active),h),dtype=np.int32)
        rates=np.zeros((len(active),h))
        for j,(keys,cuts,_) in enumerate(arrays):
            ix=np.searchsorted(keys,marks)
            safe=np.minimum(ix,len(keys)-1)
            hit=(ix<len(keys)) & (keys[safe]==marks)
            k=ix[hit]
            rates[hit,j]=cuts[k]-np.where(k>0,cuts[np.maximum(0,k-1)],0)
            indices[:,j]=safe
        den=rates.sum(axis=1)
        assert np.all(den>0)
        ratios=h*rates/den[:,None]
        score=np.divide(t[:,None],ratios,out=np.full_like(ratios,np.inf),where=ratios>0)
        win[active]=np.where(score<best[active],indices,win[active])
        best[active]=np.minimum(best[active],score)
        times[active]=t
        active=active[best[active].max(axis=1)>t/h]
    assert np.all(win>=0)
    output=[]
    for j,(keys,_,sign) in enumerate(arrays):
        k=keys[win[:,j]]
        output.append(np.column_stack((k//width,k%width,sign[win[:,j]])).astype("i4"))
    return output


def full_prep(designs, splits, pool):
    TMP.mkdir(exist_ok=True,parents=True)
    width=int(np.prod(designs[0].shape[:2]))
    result={}
    with tempfile.TemporaryDirectory(prefix=f"work_{pool}_", dir=TMP) as scratch:
        directory=Path(scratch).resolve()
        assert directory.parent==TMP.resolve() and TMP.resolve().is_relative_to(WORKSPACE.resolve())
        for j,e in enumerate(EDGES):
            packed_edge(designs,splits,e,width,directory,j,pool,result)
            gc.collect()
            print(pool,"full public edge ready",e,flush=True)
        arrays=[tuple(np.load(directory/f"{name}{j}.npy",mmap_mode="r") for name in ("keys","cuts","sign"))
                for j in range(len(EDGES))]
        try:
            for path in range(3):
                samples=mixture_queries(arrays,path_seed(pool,path),width,DEFAULT_CHECKS[-1])
                for j,take in enumerate(samples):
                    result[f"shared_{path}_{j}"]=take
        finally:
            for edge in arrays:
                for arr in edge:
                    arr._mmap.close()
    return result


def prepare(plan,pool):
    TMP.mkdir(exist_ok=True,parents=True)
    target=TMP/f"draws_{plan}_{pool}.npz"
    if target.exists():
        return target
    designs,_,splits,_=read_pool(pool,full_plan=plan=="long")
    result=(full_prep if plan=="long" else compact_prep)(designs,splits,pool)
    tmp=target.with_suffix(".partial.npz")
    np.savez_compressed(tmp,**result)
    tmp.replace(target)
    print("Public query streams ready",plan,pool,flush=True)
    return target


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("plan",choices=("short","long"))
    cli.add_argument("--pools",nargs="+",type=int,default=list(range(6)))
    args=cli.parse_args()
    for pool in args.pools:
        prepare(args.plan,pool)
