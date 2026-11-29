"""A feature-only lower bound on the bundle size for a direct product-range certificate."""
import argparse
from math import inf
from check_starts import (np, study_data, combinations, polynomial, PENALTY, save)

def run(plan, pool):
    designs, _, splits, _ = study_data(plan,pool)
    edges = list(combinations(range(len(designs)),2))
    public = {}
    for i,j in edges:
        poly = polynomial(designs[i],designs[j],splits,PENALTY)
        mass = abs(poly["coef"])
        # Every label product in this zero-anchor fixed-CV polynomial has two distinct factors.
        left,right = poly["left"],poly["right"]
        assert np.all(left!=right)
        n = int(np.prod(designs[i].shape[:2]))
        weights = np.bincount(left,mass,minlength=n)+np.bincount(right,mass,minlength=n)
        sums = np.r_[0.,np.cumsum(np.sort(weights)[::-1])]
        for g in (.0025,.005):
            for a,b,sign in ((i,j,1),(j,i,-1)):
                # Round in the conservative direction relative to floating-point mass sums.
                need = max(0.,(sign*poly["constant"]+mass.sum()-g-1e-8)/2)
                public[a,b,g] = int(np.searchsorted(sums,need,side="left"))
    rows = []
    for k in (2,4):
        for g in (.0025,.005):
            counts = [max(public[i,j,g] for j in range(k) if i!=j) for i in range(k)]
            rows.append(dict(plan=plan,pool=pool,K=k,g=g,minimum_labels_for_range=min(counts),
                             by_rule="|".join(map(str,counts))))
    save(f"floor_{plan}_{pool}",rows)
    print(plan,pool,rows,flush=True)

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("plan",choices=["matched","long"])
    cli.add_argument("pools",nargs="+",type=int)
    a=cli.parse_args()
    for p in a.pools:
        run(a.plan,p)
