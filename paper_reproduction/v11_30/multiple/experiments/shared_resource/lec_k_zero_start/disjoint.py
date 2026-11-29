"""One labeled-image check disjoint from the twelve four-rule schedules used in development."""
from compare import (DEFAULT_CHECKS, EDGES, HERE, Metered, PENALTY, SHARED, TOLS,
                     audit, choose, np, path_seed, refit_design, save_csv, shared_evaluation)
from streams import compact_prep, full_prep
from real_ade import PROJECTED, NATIVE, SCHEDULES


def public_schedule():
    with np.load(PROJECTED/"features_public.npz") as features:
        available = np.flatnonzero(features["roles"] == "training")
    used = []
    for pool in range(12):
        with np.load(SCHEDULES/f"schedule_image_{pool:02d}.npz") as design:
            tr, ev, fn = (design[name] for name in ("train","test","final"))
            if pool >= 6:
                tr, ev, fn = tr[:8,:32], ev[:8,:96], fn[:3,:32]
            used.append(design["pool_ids"][np.unique(np.r_[tr.ravel(),ev.ravel(),fn.ravel()])])
    ids = np.setdiff1d(available,np.concatenate(used))
    assert len(ids) == 4000 and not np.intersect1d(ids,np.concatenate(used)).size
    rng = np.random.default_rng(11280417)
    blocks = np.array([rng.choice(len(ids),256,replace=False) for _ in range(32)])
    finals = np.array([rng.choice(len(ids),128,replace=False) for _ in range(3)])
    return ids, blocks[:,:128], blocks[:,128:], finals


def main():
    ids, tr, ev, finals = public_schedule()
    with np.load(PROJECTED/"features_public.npz") as f:
        public_ids = f["ids"][ids]
        designs = [f[name][ids] for name in ("a","other")]
    designs.extend(np.load(NATIVE/f"{name}.npy",mmap_mode="r")[ids] for name in ("small","base"))
    with np.load(PROJECTED/"labels_oracle.npz") as oracle:
        assert np.array_equal(public_ids, oracle["ids"][ids])
        y = (oracle["y"][ids].astype(float)+1)/2
    rows = []
    for name, train, validation, final in (("short",tr[:8,:32],ev[:8,:96],finals[:,:32]),
                                           ("long",tr,ev,finals)):
        splits = list(zip(train,validation))
        union = np.unique(np.r_[train.ravel(),validation.ravel()])
        bank = (compact_prep if name=="short" else full_prep)(designs,splits,100)
        params = {e:bank[f"params_{j}"] for j,e in enumerate(EDGES)}
        full = refit_design(designs,y,splits)
        cases = []
        for h, sample in enumerate(final):
            stream = {e:bank[f"shared_{h}_{j}"] for j,e in enumerate(EDGES)}
            for g in TOLS:
                seed = path_seed(100,h)
                result = choose(designs,splits,params,stream,Metered(y),sample,g,"lec")
                refit = shared_evaluation(full,designs,y,sample,seed,g)
                cases.append(dict(plan=name,path=h,seed=seed,g=g,lec=result["total"],
                                  lec_i=result["choice"],refit=refit["total"],refit_i=refit["choice"],
                                  train_union=len(np.unique(train))*y.shape[1],
                                  exact=len(np.union1d(union,sample))*y.shape[1]))
        losses, errors = audit(designs,y,splits)
        for row in cases:
            ok = losses+errors-min(losses-errors)<=row["g"]
            assert np.array_equal(ok,losses-errors-min(losses+errors)<=row["g"])
            row.update(qualifying=int(ok.sum()),lec_valid=int(ok[row["lec_i"]]),
                       refit_valid=int(ok[row["refit_i"]]))
        rows.extend(cases)
        print("Additional disjoint cohort",name,"complete",flush=True)
    save_csv(HERE/"disjoint_paths.csv",rows)


if __name__=="__main__":
    main()
