"""Multi-candidate Algorithm 2 on known finite training and test populations.

Every block averages over a fresh iid size-n training set and an independent
test object. Different rules share the block, the object-attribute table and
the final training set. The comparison target averages exact penalized refits.
"""
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp

HERE = Path(__file__).resolve().parent
from whichlabels import LabelCache, ArrayLabelProvider
from whichlabels.solver import fit, risk

FRACTIONS = np.array([1/64, 1/32, 1/16, 1/8, 1/4, 1/2, .75, .9, .99])
GUARD = 2.e-9


@dataclass
class Prepared:
    designs: tuple
    train: np.ndarray
    test: np.ndarray
    gram: tuple
    covariance: tuple
    n: int
    penalty: float
    eps: np.ndarray
    ranges: np.ndarray
    refit_ranges: np.ndarray


def _matrix(x, k):
    if np.ndim(x)==0:
        x = np.full((k,k), float(x))
    x = np.array(x, dtype=float, copy=True)
    if x.shape != (k,k) or not np.all(np.isfinite(x)) or np.any(x < 0) or not np.array_equal(x,x.T):
        raise ValueError("need symmetric finite nonnegative pair bounds")
    np.fill_diagonal(x,0.)
    return x


def prepare_population(designs, train_ids, test_ids, n, penalty, *, epsilon, ranges=None,
                       refit_ranges=None):
    """Uniform empirical training and test laws. Supplied tighter bounds must be certified."""
    ds = tuple(np.asarray(z, dtype=float) for z in designs)
    if len(ds)<2 or n<2 or int(n)!=n or not np.isfinite(penalty) or penalty<=0:
        raise ValueError("need K>=2, n>=2 and a strictly positive ridge penalty")
    for z in ds:
        if z.ndim != 3 or 0 in z.shape or z.shape[:2]!=ds[0].shape[:2]:
            raise ValueError("all rules need the same object and attribute axes")
        if not np.isfinite(z).all() or np.linalg.norm(z,axis=-1).max()>1+1e-10:
            raise ValueError("public feature rows must have norm at most one")
    p,q=(np.asarray(v) for v in (train_ids,test_ids))
    for ids in (p,q):
        if ids.ndim!=1 or not len(ids) or ids.dtype.kind not in "iu" or ids.min()<0 or ids.max()>=len(ds[0]) or len(set(ids))!=len(ids):
            raise ValueError("population support must contain distinct valid object IDs")
    k,r = len(ds),ds[0].shape[1]
    # E_D H =/= H(D): store each object's Gram to assemble each random H exactly.
    grams = tuple((z.swapaxes(1,2) @ z)/(4*r) for z in ds)
    covs = tuple(G[q].mean(axis=0) for G in grams)
    M=1/(16*penalty**2)+1/(2*penalty) if ranges is None else ranges
    R=1/penalty if refit_ranges is None else refit_ranges
    return Prepared(ds,p,q,grams,covs,int(n),float(penalty),_matrix(epsilon,k),_matrix(M,k),_matrix(R,k))


def block_polynomials(data, train, test):
    """Candidate constants and upper-triangular signed-product coefficients, omitting log 2."""
    n, r = data.n,data.designs[0].shape[1]
    rows=len(train)
    il,ir=np.triu_indices(3*r,1)
    c,w=[],[]
    for z,G,C in zip(data.designs,data.gram,data.covariance):
        H=G[train].mean(axis=1)+data.penalty*np.eye(z.shape[-1])
        first_two=z[train[:,:2]].reshape(rows,2*r,z.shape[-1])
        B=np.linalg.solve(H,first_two.swapaxes(1,2))/r
        D=B.swapaxes(1,2)@(C@B)
        A=np.zeros((rows,3*r,3*r))
        # Average the first two training positions to retain exchangeability.
        A[:,:r,r:]=-(z[test]@B)/(8*r)
        A[:,r:2*r,r:2*r]=D[:,:r,:r]/(16*n)
        A[:,2*r:,2*r:]=D[:,r:,r:]/(16*n)
        A[:,r:2*r,2*r:]=D[:,:r,r:]*(n-1)/(8*n)
        c.append(D.diagonal(axis1=1,axis2=2).sum(axis=1)/(16*n))
        w.append(A[:,il,ir]+A[:,ir,il])
    return np.stack(c,axis=1),np.stack(w,axis=1)


@dataclass
class Bank:
    prepared: Prepared
    seed: int
    keys: np.ndarray
    constants: np.ndarray
    weights: np.ndarray


def prepare_bank(data, seed, cap, chunk=64):
    """Public independent blocks, coupled across methods for a matched replay."""
    train_rng,test_rng=[np.random.default_rng([seed,i]) for i in (11,12)]
    train=train_rng.choice(data.train,(cap,data.n))
    test=test_rng.choice(data.test,cap)
    r=data.designs[0].shape[1]
    keys=(np.column_stack((test,train[:,:2]))[:,:,None]*r+np.arange(r)).reshape(cap,3*r)
    il,ir=np.triu_indices(3*r,1)
    weights=np.empty((cap,len(data.designs),len(il)))
    constants=np.empty((cap,len(data.designs)))
    for start in range(0,cap,chunk):
        s=slice(start,min(start+chunk,cap))
        constants[s],weights[s]=block_polynomials(data,train[s],test[s])
    return Bank(data,int(seed),keys,constants,weights)


def _substitution(keys, values):
    """Map original quadratic entries onto a common, simplified monomial alphabet."""
    b,D=keys.shape
    l,r=np.triu_indices(D,1)
    # A repeated training object gives repeated object-attribute keys.
    rep=(keys[:,:,None]==keys[:,None,:]).argmax(axis=-1)
    left,right=rep[:,l],rep[:,r]
    known=values[keys]
    sl,sr=known[:,l],known[:,r]
    kl,kr=np.isfinite(sl),np.isfinite(sr)
    positions=np.zeros((D,D),dtype=int)
    positions[l,r]=positions[r,l]=1+D+np.arange(len(l))
    dest=positions[left,right]
    dest=np.where(kl & ~kr,1+right,dest)
    dest=np.where(~kl & kr,1+left,dest)
    dest=np.where((kl & kr)|(left==right),0,dest)
    sign=np.where(kl,2*sl-1,1)*np.where(kr,2*sr-1,1)
    outputs=1+D+len(l)
    return dest+np.arange(b)[:,None]*outputs, sign, outputs


def _draw_edge(edge, bank, s, mapping, clocks, cache, rng, deferred=False):
    i,j=edge
    keys=bank.keys[s]
    b,D=keys.shape
    dest,sign,S=mapping
    raw=(bank.weights[s,i]-bank.weights[s,j])*sign
    folded=np.bincount(dest.ravel(),weights=raw.ravel(),minlength=b*S).reshape(b,S)
    c=bank.constants[s,i]-bank.constants[s,j]+folded[:,0]
    w=folded[:,1:]
    a=np.abs(w)
    mass=a.sum(axis=1)
    # For each edge argmin E_k/|a_k| has law |a_k|/sum_l |a_l|.
    # E_k shared across edges correlates the purchases, not the conditional means.
    if clocks is None:
        clocks=rng.exponential(size=a.shape)
    race=np.divide(clocks,a,out=np.full_like(a,np.inf),where=a>0)
    k=race.argmin(axis=1)
    if deferred:
        left=np.full(b,-1,dtype=int);right=left.copy()
        single=np.flatnonzero((mass>0)&(k<D));pair=np.flatnonzero((mass>0)&(k>=D))
        cols=np.triu_indices(D,1)
        left[single]=keys[single,k[single]]
        left[pair]=keys[pair,cols[0][k[pair]-D]]
        right[pair]=keys[pair,cols[1][k[pair]-D]]
        return np.column_stack((c,mass*np.sign(w[np.arange(b),k]),left,right)),np.abs(c)+mass
    prod=np.ones(b)
    active=mass>0
    l,r=np.triu_indices(D,1)
    for outcomes,lookup in ((active & (k<D),np.arange(D)),
                            (active & (k>=D),l),
                            (active & (k>=D),r)):
        ix=np.flatnonzero(outcomes)
        if len(ix):
            offset=D if lookup is l or lookup is r else 0
            q=keys[ix,lookup[k[ix]-offset]]
            prod[ix] *= 2*cache.query_keys(q,"query")-1
    return c+mass*np.sign(w[np.arange(b),k])*prod, np.abs(c)+mass


def bet_interval(z, M, alpha):
    if M==0: return 0.,0.
    if np.max(abs(z))>M+GUARD:
        raise ArithmeticError("declared range does not cover a recorded draw")
    # M includes an outward evaluation guard; never clamp observations.
    M=M+GUARD
    critical=np.log(2/alpha)
    def endpoint(zz):
        if np.all(zz == -M): return -M
        def f(m):
            frac=(zz[:,None]-m)*(FRACTIONS/(M+m))
            return logsumexp(np.log1p(frac).sum(axis=0))-np.log(len(FRACTIONS))-critical
        lo=np.nextafter(-M, M)
        if f(lo)<=0: return -M
        root=brentq(f,lo,M,xtol=1e-11)
        return max(-M,root-1e-10*(1+M))
    return endpoint(z),-endpoint(-z)


def _decide(active,upper,g):
    out=[i for i in active if any(-upper[j,i]>g for j in active)]
    left=[i for i in active if i not in out]
    good=[i for i in left if all(upper[i,j]<=g for j in left)]
    return left,good,out


def run_population(data, labels, tolerance, *, seed=1, query_looks=(64,256,1024),
                   refit_looks=(32,128), delta_s=.025, delta_r=.025,
                   mode="independent", reference=0, block_bank=None, refine=None):
    """Select one rule or return None after the independent paired-refit cap.

    'independent' draws terms independently on a common fresh feature block.
    'coupled' shares unit exponential races over the same monomial coordinates.
    Star variants sample only reference edges. A refine callback may return a
    simultaneous, valid epsilon matrix for this cache. Its certification error
    must be allocated separately from delta_s and delta_r.
    """
    if mode not in ("independent","coupled","star","coupled_star"):
        raise ValueError("unsupported query mode")
    if not np.isfinite(tolerance) or tolerance<=0 or not 0<delta_s<1 or not 0<delta_r<1 or delta_s+delta_r>=1:
        raise ValueError("invalid tolerance or stage error budgets")
    for checks in (query_looks,refit_looks):
        if any(not isinstance(v,(int,np.integer)) or v<2 for v in checks) or any(b<=a for a,b in zip(checks,checks[1:])):
            raise ValueError("prespecify increasing cumulative inspection counts >= 2")
    stars=mode in ("star","coupled_star")
    coupled=mode in ("coupled","coupled_star")
    K=len(data.designs)
    if reference not in range(K): raise ValueError("invalid reference rule")
    active=list(range(K))
    edges=[e for e in combinations(active,2) if not stars or reference in e]
    eps=data.eps.copy()
    upper=data.ranges+eps+GUARD
    np.fill_diagonal(upper,0.)
    def indirect():
        if stars:
            for i,j in combinations([v for v in active if v!=reference],2):
                upper[i,j]=upper[i,reference]+upper[reference,j]+GUARD
                upper[j,i]=upper[j,reference]+upper[reference,i]+GUARD
    indirect()
    active,certified,removed=_decide(active,upper,tolerance)
    provider=labels if callable(labels) else ArrayLabelProvider(labels)
    cache=LabelCache(*data.designs[0].shape[:2],provider)
    history=[]; traced={e:[] for e in edges}; visits={e:0 for e in edges}
    edge_rng={e:np.random.default_rng([seed,47,*e]) for e in edges}
    shared=np.random.default_rng([seed,53])
    prior={e:(-data.ranges[e],data.ranges[e]) for e in edges}
    branch="public"; prev=0; refits=0
    if not certified and len(query_looks):
        bank=block_bank if block_bank is not None else prepare_bank(data,seed,query_looks[-1])
        if bank.prepared is not data or len(bank.keys)<query_looks[-1] or bank.seed!=seed:
            raise ValueError("bank belongs to a different design, seed, or cap")
        for end in query_looks:
            branch="queries"
            measure=set(active)|({reference} if stars else set())
            live=[e for e in edges if set(e)<=measure]
            if not live: break
            entry=cache._values.copy()
            for start in range(prev,end,64):
                s=slice(start,min(end,start+64))
                mapping=_substitution(bank.keys[s],entry)
                clocks=shared.exponential(size=(s.stop-s.start,mapping[2]-1)) if coupled else None
                for e in live:
                    x,norm=_draw_edge(e,bank,s,mapping,clocks,cache,edge_rng[e])
                    if norm.max()>data.ranges[e]+GUARD:
                        raise ArithmeticError("block coefficient norm exceeds the public bound")
                    traced[e].append(x)
                    visits[e]+=len(x)
            prev=end
            if refine is not None:
                eps=np.minimum(eps,_matrix(refine(cache._values.copy(),end),K))
            for i,j in live:
                e=(i,j)
                lo,hi=bet_interval(np.concatenate(traced[e]),data.ranges[e],delta_s/len(edges))
                a,b=prior[e]
                lo,hi=max(a,lo),min(b,hi)
                prior[e]=lo,hi
                if lo>hi: upper[i,j]=upper[j,i]=np.inf
                else: upper[i,j],upper[j,i]=hi+eps[e]+GUARD,-lo+eps[e]+GUARD
            indirect()
            active,certified,gone=_decide(active,upper,tolerance)
            removed.extend(gone)
            history.append(dict(stage=branch,blocks=end,labels=cache.count,active=list(active)))
            if certified or not active: break
    if not certified:
        if not active: active=list(range(K))
        # Fresh shared training and test data; one paired difference per edge
        # per block, regardless of how many earlier edges were queried.
        branch="unresolved"
        train_rng,test_rng=[np.random.default_rng([seed,k]) for k in (81,82)]
        fallback=list(active)
        scores={i:[] for i in fallback}
        maxerr={i:0. for i in fallback}
        for end in refit_looks:
            for _ in range(end-refits):
                t=train_rng.choice(data.train,data.n)
                q=test_rng.choice(data.test,1)
                yt=cache.query_objects(t,"refit")
                yq=cache.query_objects(q,"refit")
                for i in active:
                    d=data.designs[i]
                    th,info=fit(d[t],yt,data.penalty)
                    scores[i].append(risk(d[q],yq,th))
                    maxerr[i]=max(maxerr[i],info["parameter_error_bound"]+GUARD)
            refits=end
            a=delta_r/((K*(K-1)//2)*len(refit_looks))
            log=np.log(4/a)
            for i,j in combinations(active,2):
                z=np.array(scores[i])-scores[j]
                err=maxerr[i]+maxerr[j]
                h=z.std(ddof=1)*np.sqrt(2*log/end)+14*data.refit_ranges[i,j]*log/(3*(end-1))
                h+=err*(1+np.sqrt(2*log/(end-1)))
                upper[i,j],upper[j,i]=z.mean()+h,-z.mean()+h
            active,certified,gone=_decide(active,upper,tolerance)
            removed.extend(gone)
            history.append(dict(stage="refits",blocks=end,labels=cache.count,active=list(active)))
            if certified: branch="refits";break
            if not active: break
    comparison=cache.count
    chosen=certified[0] if certified else None
    if chosen is not None:
        final=np.random.default_rng([seed,97]).choice(data.train,data.n)
        yf=cache.query_objects(final,"final")
        fit(data.designs[chosen][final],yf,data.penalty)
    return dict(choice=chosen, certified=list(certified), eliminated=removed, branch=branch,
                active=list(active), query_blocks=prev, refit_blocks=refits,
                pair_draws=sum(visits.values()), term_requests=cache.requests.get("query",0),
                query_labels=cache.stage_counts.get("query",0), refit_labels=cache.stage_counts.get("refit",0),
                comparison_labels=comparison, final_new=cache.count-comparison,total_labels=cache.count,
                lower=-upper.T.copy(),upper=upper.copy(),history=history)
