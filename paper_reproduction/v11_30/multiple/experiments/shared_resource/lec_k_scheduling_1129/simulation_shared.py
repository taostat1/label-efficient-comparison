"""Replay the four-rule simulation in the body of the paper on its coupled draws."""
from fixed import (HERE, SHARED, MODES, np, read_csv, write_csv, replay, audit,
                   synthetic_problem, _exact_loss_intervals, LabelCache, ArrayLabelProvider)
from fixed_replay import CHECKS, _prepare, simulation_streams


def main():
    archive = {(int(r["pool"]),int(r["path"]),float(r["tolerance"])):r
               for r in read_csv(SHARED/"lec_k_population/fixed_clocks_paths.csv")
               if r["mode"]=="coupled"}
    rows = []
    for pool in range(12):
        a,b,y,splits,final = synthetic_problem(seed=20261128+pool,objects=512,splits=4,
                                               train_size=8,test_size=24,alpha=1.,signal=4.)
        y = y[:,:2]
        grid = np.random.default_rng(1128+pool).permutation([0.,1/3,2/3,1.])
        designs = [((1-t)*a+t*b)[:,:2] for t in grid]
        prep = _prepare(designs,splits,.5,None,keep_coefficients=True)
        params = {e:(d.constant,d.mass,d.epsilon,d.guard) for e,d in prep.edges.items()}
        memo, local = {}, []
        for path in range(2):
            streams = simulation_streams(prep,202611280+2*pool+path)
            for g in (.01,.025):
                for mode in (*MODES,"first_batch"):
                    r = replay(params,streams,designs,y,splits,final,CHECKS,.5,g,mode,memo)
                    if mode=="original":
                        old = archive[pool,path,g]
                        assert (r["total"],r["choice"],r["draws"]) == (
                            int(old["labels"]),int(old["choice"]),int(old["draws"]))
                    local.append(dict(setting="shared_sim",K=4,pool=pool,path=path,g=g,**r))
        oracle = _exact_loss_intervals(prep,LabelCache(*y.shape,ArrayLabelProvider(y)),range(4))
        losses,radii = np.array([oracle[i] for i in range(4)]).T
        for g in (.01,.025):
            audit([r for r in local if r["g"]==g],losses,max(radii),g)
        rows.extend(local)
    write_csv(HERE/"shared_sim.csv",rows)
    print("Main four-rule coupled simulation verified on 12 pools, two paths per pool.")


if __name__=="__main__":
    main()
