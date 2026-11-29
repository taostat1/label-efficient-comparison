"""Paired K-way fixed-plan trials using the 11.28 simulation design."""
from pathlib import Path
import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "output/github/which-labels-logistic/src"))
from whichlabels.demo import synthetic_problem
from whichlabels.solver import fit, risk
from kcompare import prepare_many, run_many
from star import prepare_star, run_star
from cache_range import prepare_range, run_range

# Each setting and ordering seed is fixed before running any acquisition.
SETTINGS = {
    "close": (.1, 2., 4., .01),
    "wide": (1., .5, 4., .01),
    "weak": (1., .125, 8., .005),
}
MIXTURES = {2: (0., 1.), 3: (0., .5, 1.), 5: (0., .25, .5, .75, 1.)}
MODES = {
    "round": {},
    "unpruned": {"prune": False},
    "focused": {"schedule": "focused"},
    "selection": {"protection": "selection"},
    "dominated": {"eliminate_dominated": True},
    "star": {},
    "cached_range": {},
}
LOOKS = (32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)


def audit_rule(z, y, plan, penalty):
    losses, errors = [], []
    for train, val in plan:
        theta, info = fit(z[train], y[train], penalty)
        losses.append(risk(z[val], y[val], theta))
        errors.append(np.linalg.norm(z[val], axis=-1).mean() * info["parameter_error_bound"])
    return float(np.mean(losses)), float(np.mean(errors)) + 2e-9


def trial(task):
    pool, name, ks, paths, modes = task
    extent, penalty, signal, g = SETTINGS[name]
    seed = 2026112800 + pool
    a, b, y, plan, final = synthetic_problem(seed=seed, objects=1024, splits=8,
        train_size=32, test_size=32, alpha=1., signal=signal)
    full = len(np.unique(np.concatenate([final] + [ix for split in plan for ix in split]))) * y.shape[1]
    profiles = {fraction: (1-fraction*extent)*a + fraction*extent*b for fraction in MIXTURES[5]}
    rows = []
    for k in ks:
        order = np.random.default_rng(10971 + 10*pool + k).permutation(MIXTURES[k])
        designs = [profiles[t] for t in order]
        prepared = prepare_many(designs, plan, penalty) if any(mode not in ("star","cached_range") for mode in modes) else None
        reference = prepare_star(designs, plan, penalty, reference=0) if "star" in modes else None
        cached = prepare_range(designs, plan, penalty) if "cached_range" in modes else None
        acquisitions = []
        for path in range(paths):
            for mode in modes:
                run, graph = (run_star, reference) if mode=="star" else (run_many, prepared)
                if mode=="cached_range":
                    run, graph = run_range, cached
                result = run(graph, y, final, tolerance=g, inspections=LOOKS,
                             delta=.05, seed=2026112900+100*pool+path, **MODES[mode])
                acquisitions.append((path, mode, result))
        # The acquisition engine never sees these scores.
        scores, radii = np.array([audit_rule(z,y,plan,penalty) for z in designs]).T
        best = scores.min()
        for path, mode, row in acquisitions:
            chosen = row["choice"]
            gap = float(scores[chosen] - best)
            assert np.all(np.abs(scores-best-g) > 2*max(radii)), "ambiguous audit boundary"
            assert row["total_labels"] <= full
            rows.append(dict(setting=name, pool=pool, path=path, K=k, mode=mode,
                alpha_max=extent, penalty=penalty, signal=signal, g=g,
                order="|".join(map(str,order)), scores="|".join(map(str,scores)),
                max_audit_radius=max(radii), choice=chosen, gap=gap,
                acceptable=int(gap<=g), qualified=int(np.sum(scores-best<=g)),
                branch=row["branch"], total_labels=row["total_labels"],
                comparison_labels=row["comparison_labels"], final_new=row["final_new"],
                disjoint_charge=row["disjoint_charge"], draws=row["draws"],
                product_labels=row["product_labels"], pair_charges=row["pair_local_product_charge"],
                eliminated=len(row["eliminated"]),
                best_eliminated=int(np.argmin(scores) in row["eliminated"]),
                eligible_eliminated=sum(scores[i]-best<=g for i in row["eliminated"]),
                inconsistent=int(row["inconsistent_fallback"]), exact_cv=full))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pools", type=int, default=24)
    parser.add_argument("--start-pool", type=int, default=0)
    parser.add_argument("--paths", type=int, default=2)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--settings", nargs="+", choices=SETTINGS, default=list(SETTINGS))
    parser.add_argument("--candidates", nargs="+", type=int, choices=MIXTURES, default=list(MIXTURES))
    parser.add_argument("--modes", nargs="+", choices=MODES,
                        default=[mode for mode in MODES if mode!="cached_range"])
    parser.add_argument("--output", type=Path, default=HERE/"simulation_paths.csv")
    args = parser.parse_args()
    tasks = [(pool,s,args.candidates,args.paths,args.modes)
             for pool in range(args.start_pool,args.start_pool+args.pools) for s in args.settings]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        rows = [row for batch in executor.map(trial, tasks) for row in batch]
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer=csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"paths":len(rows), "output":str(args.output)}))
