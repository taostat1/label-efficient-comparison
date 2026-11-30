"""Check a small prepaid bundle for every possible answer, before reading any label."""
from itertools import combinations, product
from math import cosh, exp, log


def upper_bound(constant, terms, epsilon, known):
    """Merge identical remaining signed-label products after substituting known answers."""
    remainder = {}
    for coefficient, factors in terms:
        unknown = set()
        for label in factors:
            if label in known:
                coefficient *= known[label]
            elif label in unknown:
                unknown.remove(label)  # squared sign equals one
            else:
                unknown.add(label)
        key = frozenset(unknown)
        remainder[key] = remainder.get(key, 0.) + coefficient
    return constant + remainder.pop(frozenset(), 0.) + sum(map(abs, remainder.values())) + epsilon


def screen(edges, k, tolerance, bundle):
    """For each possible pilot answer find a rule certified against every rival."""
    decisions = {}
    for signs in product((-1,1), repeat=len(bundle)):
        known = dict(zip(bundle, signs))
        worst = []
        for i in range(k):
            upper = [0.]
            for j in range(k):
                if j==i:
                    continue
                pair = min(i,j), max(i,j)
                c,terms,eps = edges[pair]
                sign = 1 if i<j else -1
                upper.append(upper_bound(sign*c, [(sign*a,f) for a,f in terms], eps, known))
            worst.append(max(upper))
        chosen = min(range(k), key=worst.__getitem__)
        if worst[chosen]>tolerance:
            return None
        decisions[signs] = chosen
    return decisions


def diagnostic():
    # One observation per ridge-logistic fit. Candidates A/B use +1/-1 at
    # validation, and both use +1 for training. C has zero validation logit.
    lo,hi = .4,.41
    for _ in range(42):
        mid = (lo+hi)/2
        if mid - 1/(1+exp(mid))<0:
            lo = mid
        else:
            hi = mid
    u,t = (lo+hi)/2,.4
    fudge = 1e-11  # exceeds root-bracket and floating evaluation errors here
    for p in (.5,.6):
        # Fixed CV gives equal weight to two splits. The random-design
        # experiment draws train object 1 with probability .6, independently of validation.
        signed = [(p,(0,2)),(1-p,(1,2))]
        nonlinearity = log(cosh(u/2))
        eps = abs(nonlinearity-t*t/8)+abs(u-t)/2+fudge
        edges = {(0,1):(0.,[(-t*a,f) for a,f in signed],abs(u-t)+fudge),
                 (0,2):(t*t/8,[(-t*a/2,f) for a,f in signed],eps),
                 (1,2):(t*t/8,[(t*a/2,f) for a,f in signed],eps)}
        worlds = {}
        for answers in product((-1,1), repeat=3):
            m = (p*answers[0]+(1-p)*answers[1])*answers[2]
            scores = (log(2)+nonlinearity-u*m/2,log(2)+nonlinearity+u*m/2,log(2))
            worlds[answers] = scores
        for k in (2,3):
            for g in (.10,.20,.45):
                passing = []
                exact = []
                for size in range(4):
                    for bundle in combinations(range(3),size):
                        decisions = screen(edges,k,g,bundle)
                        groups = {}
                        for x,s in worlds.items():
                            key = tuple(x[i] for i in bundle)
                            good = {i for i in range(k) if s[i] <= min(s[:k])+g}
                            groups[key] = groups.get(key,set(range(k))) & good
                            if decisions is not None:
                                assert decisions[key] in good
                        if all(groups.values()):
                            exact.append(bundle)
                        if decisions is not None:
                            passing.append(bundle)
                assert min(map(len,passing)) == min(map(len,exact))
                print("train weight",p,"K",k,"g",g,"minimum upfront answers",len(passing[0]),
                      "first certified bundle",passing[0])

if __name__=="__main__":
    diagnostic()
