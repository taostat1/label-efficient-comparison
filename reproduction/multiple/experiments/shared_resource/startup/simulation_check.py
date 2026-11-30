"""Hold the focused schedule fixed while varying how four fixed-CV pairs share draws."""
from check_starts import np, save, SHARED
from whichlabels._study_seed import study_seed
from simulation_shared import (_prepare,CHECKS,synthetic_problem,simulation_streams,
                               replay,audit,_exact_loss_intervals,LabelCache,ArrayLabelProvider)

def main():
    rows = []
    for pool in range(12):
        a,b,y,splits,final = synthetic_problem(seed=study_seed("four-rule.design", pool),objects=512,splits=4,
            train_size=8,test_size=24,alpha=1.,signal=4.)
        y = y[:,:2]
        grid = np.random.default_rng(study_seed("four-rule.order", pool)).permutation([0.,1/3,2/3,1.])
        ds = [((1-t)*a+t*b)[:,:2] for t in grid]
        prep = _prepare(ds,splits,.5,None,keep_coefficients=True)
        params = {e:(d.constant,d.mass,d.epsilon,d.guard) for e,d in prep.edges.items()}
        oracle = _exact_loss_intervals(prep,LabelCache(*y.shape,ArrayLabelProvider(y)),range(4))
        losses,radii=np.array([oracle[i] for i in range(4)]).T
        memo={}
        for path in range(2):
            seed=study_seed("four-rule.draws", pool, path)
            shared=simulation_streams(prep,seed)
            independent={}
            for e,d in prep.edges.items():
                rng=np.random.default_rng([seed,*e])
                idx=np.searchsorted(d.cdf,rng.random(CHECKS[-1]),side="right")
                independent[e]=np.column_stack((d.left[idx],d.right[idx],d.sign[idx]))
            for g in (.01,.025):
                for arm,streams in (("zero",shared),("independent",independent)):
                    r=replay(params,streams,ds,y,splits,final,CHECKS,.5,g,"focus_g",memo)
                    audit([r],losses,max(radii),g)
                    rows.append(dict(pool=pool,path=path,g=g,arm=arm,total=r["total"],
                                choice=r["choice"],accepted=r["accepted"],excess=r["excess"]))
    save("four_rule_simulation",rows)

if __name__=="__main__":
    main()
