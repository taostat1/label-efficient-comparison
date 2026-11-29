"""Compare one paid-cache switch with the two original fixed-CV procedures."""
import argparse
import csv
import gc
import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
SHARED = HERE.parent
sys.path.insert(0, str(SHARED / "lec_k_zero_start"))
from streams import (DEFAULT_CHECKS, EDGES, PENALTY, TMP, compact_prep, full_prep,
                     np, path_seed, read_pool)
from compare import (DELTA, LabelCache, Metered, _decide, _exact_loss_intervals, _facts,
                     audit, endpoints, fit, refit_design, shared_evaluation, split_allowances)
from disjoint import public_schedule
from real_ade import NATIVE, PROJECTED

CAPS = (2000, 4000, 8000, 12000, 16000)
TOLS = (.0025, .005)


class BudgetReached(Exception):
    pass


class ReservedCache(LabelCache):
    """A successful path has enough unused slots to buy every final label."""
    def __init__(self, shape, provider, final, cap):
        super().__init__(*shape, provider)
        self.final = np.repeat(np.isin(np.arange(self.objects), final), self.r)
        self.cap = cap

    def fits(self, proposed):
        return self.cap is None or np.count_nonzero(proposed | self.final) <= self.cap

    def query_keys(self, keys, stage="comparison"):
        if self.cap is not None:
            proposed = self.seen.copy()
            proposed[np.asarray(keys)] = True
            if not self.fits(proposed):
                raise BudgetReached
        return super().query_keys(keys, stage)


def digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def refit_from_cache(designs, splits, training, cache, survivors, final, seed, g,
                     error_limit, prepared):
    # refit_design sees only purchased training outcomes. All other entries
    # are placeholders, including the outcomes of validation-only objects.
    yt = cache.query_objects(training, "training")
    key = tuple(survivors), digest(yt)
    subset = [designs[i] for i in survivors]
    if key not in prepared:
        restricted = np.zeros((cache.objects, cache.r))
        restricted[training] = yt
        prepared[key] = refit_design(subset, restricted, splits)
    result = shared_evaluation(prepared[key], subset, None, final, seed, g,
                               cache=cache, error_limit=error_limit)
    return survivors[result["choice"]], "refit_" + result["branch"].replace(" ", "_")


def run_path(mode, cap, designs, provider, splits, final, seed, g, params, streams,
             prepared, refinement):
    cache = ReservedCache(designs[0].shape[:2], provider, final, cap)
    training = np.unique(np.concatenate([tr for tr, _ in splits]))
    train_mask = np.repeat(np.isin(np.arange(cache.objects), training), cache.r)
    train_and_final = train_mask | cache.final
    refit_entry = int(train_and_final.sum())
    val_objects = np.unique(np.concatenate([te for _, te in splits]))
    val_mask = np.repeat(np.isin(np.arange(cache.objects), val_objects), cache.r)
    train_beyond_final = int(np.count_nonzero(train_mask & ~cache.final))
    validation_only = int(np.count_nonzero(val_mask & ~train_and_final))
    switching = mode in ("switch", "reserve")
    eligible_switch = switching and (cap is None or refit_entry <= cap)
    alpha = DELTA / 2 if eligible_switch or mode == "products_half" else DELTA
    active = list(range(len(designs)))
    intervals = np.zeros((len(active), len(active)))
    eps = {}
    positives = dict.fromkeys(EDGES, 0)
    for (i, j), (c, s, h, guard) in params.items():
        intervals[i, j], intervals[j, i] = c+s+h+guard, -c+s+h+guard
        eps[i, j] = h
    choice = None
    branch = "unresolved"
    switch_reason = ""
    switch_labels = 0
    survivors = []
    look = 0
    try:
        if mode == "public_gate":
            active, good, _ = _decide(active, intervals, g)
            if good:
                choice, branch = min(good), "public"
            elif train_beyond_final < validation_only and (cap is None or refit_entry <= cap):
                mode, switch_reason = "refit", "public_cost"
            else:
                mode = "original"
        if choice is None and mode != "refit":
            for end in (*DEFAULT_CHECKS, None):
                active, good, _ = _decide(active, intervals, g)
                if good:
                    choice, branch = min(good), "products" if look else "public"
                    break
                if end is None or not active:
                    break
                live = [e for e in EDGES if e[0] in active and e[1] in active]
                proposed = cache.seen.copy()
                for e in live:
                    proposed[streams[e][look:end, :2]] = True
                if eligible_switch:
                    pure = np.count_nonzero(proposed & ~train_and_final)
                    top_up = np.count_nonzero(train_mask & ~cache.final & ~proposed)
                    required = 2*pure if mode == "reserve" else pure
                    if cap is not None and refit_entry + required > cap:
                        switch_reason = "budget_reserve"
                    elif pure and pure >= top_up:
                        switch_reason = "comparison_cost"
                    if switch_reason:
                        break
                if not cache.fits(proposed):
                    raise BudgetReached
                for e in live:
                    left, right, sign = streams[e][look:end].T
                    x = 2*cache.query_keys(left, "products")-1
                    y = 2*cache.query_keys(right, "products")-1
                    positives[e] += np.count_nonzero(sign*x*y > 0)
                for i, j in live:
                    e = i, j
                    c, s, _, guard = params[e]
                    a, b = endpoints(positives[e], end, alpha/(len(EDGES)*len(DEFAULT_CHECKS)))
                    lo, hi = c+s*(2*a-1)-guard, c+s*(2*b-1)+guard
                    h = eps[e]
                    if _facts(lo, hi, g) != _facts(lo-h, hi+h, g):
                        key = e, digest(cache._values)
                        if key not in refinement:
                            refinement[key] = np.mean(split_allowances(
                                designs[i], designs[j], splits, PENALTY, cache._values))
                        eps[e] = min(h, refinement[key])
                    intervals[i,j], intervals[j,i] = hi+eps[e], -lo+eps[e]
                look = end
        if choice is None:
            survivors = active or list(range(len(designs)))
            if mode == "refit" or eligible_switch:
                if switching:
                    switch_reason = switch_reason or "query_cap"
                    switch_labels = cache.count
                choice, branch = refit_from_cache(
                    designs, splits, training, cache, survivors, final, seed, g,
                    DELTA if mode == "refit" else DELTA/2, prepared)
            else:
                design = SimpleNamespace(designs=designs, splits=splits, penalty=PENALTY)
                losses = _exact_loss_intervals(design, cache, survivors)
                choice = min(survivors, key=lambda i: (losses[i][0], i))
                assert all(sum(losses[choice])+err-l <= g for l, err in losses.values())
                branch = "exact"
        if not branch.startswith("refit_"):
            fit(designs[choice][final], cache.query_objects(final, "final"), PENALTY)
    except BudgetReached:
        choice, branch = None, "unresolved"
    assert cache.count == sum(cache.stage_counts.values()) == provider.spent
    assert np.array_equal(cache.seen, provider.bought)
    assert cap is None or cache.count <= cap
    if choice is not None:
        assert np.all(cache.seen[cache.final])
    return dict(choice=choice, branch=branch, total=cache.count, switch_reason=switch_reason,
                switch_labels=switch_labels, refit_rules=len(survivors), product_look=look,
                products=cache.stage_counts.get("products", 0),
                train_topup=cache.stage_counts.get("training", 0),
                evaluation=cache.stage_counts.get("validation", 0),
                final_new=cache.stage_counts.get("final", 0), refit_floor=refit_entry,
                train_beyond_final=train_beyond_final, validation_only=validation_only,
                pure_validation=int(np.count_nonzero(cache.seen & ~train_and_final)),
                ledger=digest(cache.seen))


def study_data(plan, pool):
    if pool not in (100,101):
        z, y, splits, finals = read_pool(pool, full_plan=(plan != "short"))
        return z, y, (splits[:8] if plan == "matched" else splits), finals
    ids, tr, te, final = public_schedule()
    if pool == 101:
        rng = np.random.default_rng(11291407)
        blocks = np.array([rng.choice(len(ids), 256, replace=False) for _ in range(32)])
        tr, te = blocks[:, :128], blocks[:, 128:]
        final = np.array([rng.choice(len(ids), 128, replace=False) for _ in range(3)])
    with np.load(PROJECTED/"features_public.npz") as f:
        z = [f[name][ids] for name in ("a", "other")]
        image_ids = f["ids"][ids]
    with np.load(PROJECTED/"labels_oracle.npz") as f:
        assert np.array_equal(image_ids, f["ids"][ids])
        y = (f["y"][ids].astype(float)+1)/2
    z.extend(np.load(NATIVE/f"{name}.npy", mmap_mode="r")[ids] for name in ("small", "base"))
    if plan == "short":
        tr, te, final = tr[:8, :32], te[:8, :96], final[:, :32]
    elif plan == "matched":
        tr, te = tr[:8], te[:8]
    return z, y, list(zip(tr, te)), final


def public_draws(plan, pool, designs, splits):
    TMP.mkdir(parents=True, exist_ok=True)
    f = TMP / f"draws_{plan}_{pool}.npz"
    if not f.is_file():
        generator = compact_prep if plan == "short" else full_prep
        bank = generator(designs, splits, pool)
        scratch = f.with_suffix(".fallback.npz")
        np.savez_compressed(scratch, **{k:v for k,v in bank.items() if not k.startswith("independent")})
        scratch.replace(f)
    return np.load(f)


def save(file, rows):
    temp = file.with_suffix(".partial.csv")
    with temp.open("w", encoding="utf-8", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    temp.replace(file)


def run_pool(job):
    plan, pool, group = job
    z, y, splits, finals = study_data(plan, pool)
    full = {}
    refinement = {}
    rows = []
    with public_draws(plan, pool, z, splits) as bank:
        params = {e:bank[f"params_{i}"] for i,e in enumerate(EDGES)}
        for path, final in enumerate(finals):
            streams = {e:bank[f"shared_{path}_{i}"] for i,e in enumerate(EDGES)}
            seed = path_seed(pool, path)
            for g in TOLS:
                base = [("original", None), ("refit", None), ("products_half", None),
                        *(("switch", b) for b in (None, *CAPS))]
                reserve = [("reserve", b) for b in CAPS]
                public = [("public_gate", b) for b in (None, *CAPS)]
                methods = {"base":base, "reserve":reserve, "public":public,
                           "all":base+reserve+public}[group]
                for mode, cap in methods:
                    meter = Metered(y)
                    result = run_path(mode, cap, z, meter, splits, final, seed, g, params,
                                      streams, full, refinement)
                    flip_check = mode in ("switch","reserve","public_gate") and path==0 and pool in (0,100,101) and (
                        g==TOLS[0] and cap in (None,2000))
                    if flip_check:
                        alt = y.copy()
                        flat = alt.ravel()
                        flat[~meter.bought] = 1-flat[~meter.bought]
                        repeat = run_path(mode, cap, z, Metered(alt), splits, final, seed, g,
                                          params, streams, {}, {})
                        assert repeat == result
                    rows.append(dict(plan=plan, pool=pool, path=path, seed=seed, g=g, mode=mode,
                                     cap=cap, unseen_flip=int(flip_check), **result))
    # Oracle data are used outside the algorithm to score completed fits.
    losses, errors = audit(z, y, splits)
    for row in rows:
        good = losses+errors - (losses-errors).min() <= row["g"]
        possible = losses-errors - (losses+errors).min() <= row["g"]
        assert np.array_equal(good, possible)
        i = row["choice"]
        row.update(acceptable_count=int(good.sum()), completed=int(i is not None),
                   acceptable=int(i is not None and good[i]),
                   excess=(float(losses[i]-losses.min()) if i is not None else None))
    prefix = {"base":"", "reserve":"reserve_", "public":"public_", "all":"fresh_"}[group]
    output = HERE / f"{prefix}{plan}_{pool}.csv"
    save(output, rows)
    print(f"Audited {plan} pool {pool}, {len(rows)} paths.", flush=True)
    gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plans", nargs="+", choices=("short","matched","long"), required=True)
    parser.add_argument("--pools", nargs="+", type=int, required=True)
    parser.add_argument("--workers", type=int, default=1)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--reserve-only", action="store_const", dest="group", const="reserve")
    flags.add_argument("--public-only", action="store_const", dest="group", const="public")
    flags.add_argument("--all-arms", action="store_const", dest="group", const="all")
    parser.set_defaults(group="base")
    args = parser.parse_args()
    jobs = [(p,i,args.group) for p in args.plans for i in args.pools if p!="matched" or i!=100]
    if args.workers == 1:
        for job in jobs:
            run_pool(job)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            list(executor.map(run_pool, jobs))
