"""Exercise empty caches, discarded terms and repeated indices on CPU."""

from check_equations import *
from lec_training import Link, Penalize
from types import SimpleNamespace


def blank(f, reg, sgn):
    # Device-independent scaffolding for the same reductions as Link.feed.
    B = np.logaddexp(0.0, np.sqrt(0.279 / reg)) if sgn > 0 else 0.0
    K = B + 0.65
    X = P * R
    f.n = X
    full = pt.zeros((1, X), dtype=pt.float64)
    return SimpleNamespace(
        f=f,
        ks=(1, 2, 4),
        drift=0.0,
        mingap=1.0,
        cap=B,
        K=K,
        terms=[0.0],
        charge=pt.zeros((1, 4), dtype=pt.float64),
        log=0.0,
        loss=0.0,
        missed=0,
        count=0,
        tot=full.clone(),
        old=full.clone(),
        back=pt.arange(X),
        graph=pt.zeros((X, X), dtype=pt.float64),
        top=4,
        tau=0.0,
        anchor=1,
    )


def verify():
    pt.set_num_threads(1)
    count = 0
    discarded = 0
    for idx in [1, 2]:
        for enc, li in [(0, 0), (1, 0), (1, 4)]:
            for unknown in [0, 1, 2, 6]:
                d, f, T, e = world(idx)
                where = np.flatnonzero(f.a.s == 0)
                fixed = where[unknown:]
                f.a.s[fixed] = f.filled[fixed]
                if unknown in [1, 2]:
                    # Make one batch have fewer unknown occurrences than the largest k.
                    T[:] = [0, 1, 4, 5]
                for sign in [1, -1]:
                    a = Fast(d, f, enc, device="cpu").data(T, [li]).work(li, sign, precision=2)
                    old = blank(f, GRID[li], sign)
                    joint = blank(f, GRID[li], sign)
                    vs = [Fchoose(a, k, precision=2, refine=improve(4)) for k in old.ks]
                    if idx == 2 and enc == 1:
                        # A failed trial inverse is allowed to generate nonfinite entries.
                        # Only the range bound for this training sample survives.
                        vs[-1].check[0] = False
                        vs[-1].p[0] = float("nan")
                        vs[-1].F[0] = float("nan")
                    prev = 0
                    for v, k in zip(vs, old.ks):
                        Penalize.add(old, a, v, k, prev)
                        prev = k
                    Link.feed(joint, a, vs)
                    assert pt.isfinite(joint.graph).all() and pt.isfinite(joint.tot).all()
                    assert pt.isfinite(old.tot).all() and pt.isfinite(joint.old).all()
                    assert pt.allclose(old.tot, joint.old, atol=1.0e-10) and np.isfinite(joint.log)
                    assert old.missed == joint.missed and abs(old.log - joint.log) < 1.0e-9
                    if not unknown:
                        assert old.tot.sum() == joint.graph.sum() == joint.tot.sum() == 0, (
                            idx,
                            enc,
                            li,
                            sign,
                            old.tot.sum().item(),
                            joint.graph.sum().item(),
                            joint.tot.sum().item(),
                            int(v.active.sum()),
                            bool((f.a.s == 0).any()),
                        )
                    count += len(T)
                    discarded += old.missed
    print(count, "signed fits,", discarded, "range checks, all finite")


if __name__ == "__main__":
    verify()
