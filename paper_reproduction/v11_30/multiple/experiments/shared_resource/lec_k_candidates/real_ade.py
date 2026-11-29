"""Four DINOv2 rules on compact, fixed ADE20K CV plans.

Run with the paper's frozen feature caches in their original workspace:
    python experiments/shared_resource/lec_k_candidates/real_ade.py --workers 2
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import csv
import json
import os
from pathlib import Path
import sys

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
SHARED = HERE.parent
SRC = SHARED.parent.parent / "output/github/which-labels-logistic/src"
sys.path.insert(0, str(SRC))
from kcompare import prepare_many, run_many
from whichlabels import ArrayLabelProvider
from whichlabels.solver import fit, risk

PROJECTED = SHARED / "cross_backbone_20261028/prepared"
NATIVE = SHARED / "lec_1127_native_image/prepared"
SCHEDULES = SHARED / "logistic_cp_revision_20261106/real/attribution/results"
RULES = ["projected Small", "projected Base", "native Small", "native Base"]
PENALTY, DELTA = .5, .05
TOLERANCES = (.005, .0025)
METHODS = {
    "round_robin": {},
    "no_pruning": {"prune": False},
    "focused": {"schedule": "focused"},
    "focused_selection": {"schedule": "focused", "protection": "selection"},
    "dominance": {"eliminate_dominated": True},
    "dominance_selection": {"eliminate_dominated": True, "protection":"selection"},
    **{f"star_{i}":{"reference":i} for i in range(4)},
}


def read_pool(pool, full_plan=False):
    with np.load(SCHEDULES / f"schedule_image_{pool:02d}.npz") as schedule:
        # Use the first entries of the original, randomly ordered lists.
        if full_plan:
            train, validation, finals = (schedule[key] for key in ("train","test","final"))
        else:
            train = schedule["train"][:8, :32]
            validation = schedule["test"][:8, :96]
            finals = schedule["final"][:3, :32]
        touched = np.unique(np.r_[train.ravel(), validation.ravel(), finals.ravel()])
        ids = schedule["pool_ids"][touched]
    splits = list(zip(np.searchsorted(touched, train), np.searchsorted(touched, validation)))
    final_local = np.searchsorted(touched, finals)
    with np.load(PROJECTED / "features_public.npz") as f, np.load(PROJECTED / "labels_oracle.npz") as oracle:
        assert np.array_equal(f["ids"], oracle["ids"])
        assert (f["roles"][ids] == "training").all()
        designs = [f[name][ids] for name in ("a", "other")]
        y = (oracle["y"][ids].astype(float) + 1) / 2
    for name in ("small", "base"):
        designs.append(np.load(NATIVE / f"{name}.npy", mmap_mode="r")[ids])
    assert [z.shape[-1] for z in designs] == [22, 22, 390, 774]
    return designs, y, splits, final_local


def audit(designs, y, splits):
    losses, numerical_errors = [], []
    for z in designs:
        scores, errors = [], []
        for train, validation in splits:
            theta, info = fit(z[train], y[train], PENALTY)
            scores.append(risk(z[validation], y[validation], theta))
            errors.append(info["parameter_error_bound"] * np.linalg.norm(z[validation], axis=2).mean())
        losses.append(float(np.mean(scores)))
        numerical_errors.append(float(np.mean(errors)) + 2e-9)
    return np.array(losses), np.array(numerical_errors)


def check_original_plan(pool, losses):
    """Validate both within-representation contrasts against the 11.28 archive."""
    evidence = SHARED / "lec_1126_notation_refs/paper/evidence"
    with (evidence / "prediction/fixed_paths.csv").open() as f:
        projected = next(r for r in csv.DictReader(f) if r["plan"] == "repeated"
                         and r["domain"] == "image" and int(r["pool"]) == pool)
    with (evidence / "native/fixed_designs.csv").open() as f:
        native = next(r for r in csv.DictReader(f) if r["plan"] == "repeated"
                      and int(r["pool"]) == pool)
    np.testing.assert_allclose([losses[0] - losses[1], losses[2] - losses[3]],
                               [float(projected["exact_gap"]), float(native["exact_gap"])],
                               rtol=0, atol=1e-10)


def run_pool(pool, full_plan=False, methods=None, tolerances=TOLERANCES):
    methods = METHODS if methods is None else methods
    designs, y, splits, finals = read_pool(pool, full_plan)
    prepared = prepare_many(designs, splits, PENALTY)
    losses, errors = audit(designs, y, splits)
    if full_plan:
        check_original_plan(pool, losses)
    plan_union = set(np.concatenate([ids for pair in splits for ids in pair]).tolist())
    rows = []
    seed0 = 202610313103 + 2_000_000 + pool * 10_000
    for g in tolerances:
        # Upper and lower numerical bounds on each rule's excess loss.
        certainly_ok = losses + errors - (losses - errors).min() <= g
        possibly_ok = losses - errors - (losses + errors).min() <= g
        assert np.array_equal(certainly_ok, possibly_ok), (pool, g, losses, errors)
        for path, final in enumerate(finals):
            exact_cost = len(plan_union.union(final.tolist())) * y.shape[1]
            for name, options in methods.items():
                config = dict(options)
                reference = config.pop("reference",None)
                geometry = prepared
                if reference is not None:
                    edges = {edge: law for edge,law in prepared.edges.items() if reference in edge}
                    geometry = replace(prepared, reference=reference, edges=edges)
                result = run_many(geometry, ArrayLabelProvider(y), final, seed=seed0+path,
                                  tolerance=g, delta=DELTA, **config)
                selected = result["choice"]
                row = {
                    "pool":pool, "path":path, "seed":seed0+path, "g":g, "method":name,
                    "choice":RULES[selected], "qualifying":int(certainly_ok.sum()),
                    "acceptable":int(certainly_ok[selected]), "excess_loss":losses[selected]-losses.min(),
                    "qualifying_rules":"|".join(q for q,ok in zip(RULES,certainly_ok) if ok),
                    "losses":json.dumps(losses.tolist()), "audit_max_error":max(errors),
                    "exact_cv_final":exact_cost, "full_pool_labels":4096*6,
                    "eliminated_count":len(result["eliminated"]),
                    "eliminated":"|".join(RULES[j] for j in result["eliminated"]),
                    "pair_draws":json.dumps(result["pair_draws"]), "draws":result["draws"],
                    "branch":result["branch"], "total_labels":result["total_labels"],
                    "comparison_labels":result["comparison_labels"], "final_new":result["final_new"],
                    "fallback_labels":result["stage_labels"].get("exact_cv",0),
                    "pair_local_product_charge":result["pair_local_product_charge"],
                    "cross_pair_reuse":result["disjoint_charge"]-result["total_labels"],
                }
                assert row["total_labels"] <= exact_cost
                rows.append(row)
    print(f"pool {pool} complete, CV losses {losses.round(6).tolist()}", flush=True)
    return rows


def summarize(rows):
    summary=[]
    for g in dict.fromkeys(row["g"] for row in rows):
        for method in dict.fromkeys(row["method"] for row in rows):
            r=[row for row in rows if row["g"]==g and row["method"]==method]
            def mean(k):
                return float(np.mean([row[k] for row in r]))
            per_pool={row["pool"]:row["qualifying"] for row in r}
            summary.append(dict(g=g,method=method,paths=len(r),pools=len(per_pool),
                    qualifying_rules_per_pool=dict(Counter(per_pool.values())),
                    accepted=sum(row["acceptable"] for row in r),labels=mean("total_labels"),
                    exact=mean("exact_cv_final"),saved_vs_exact=1-mean("total_labels")/mean("exact_cv_final"),
                    cross_pair_reuse=mean("cross_pair_reuse"), draws=mean("draws"),
                    with_eliminations=sum(row["eliminated_count"]>0 for row in r),
                    branches=dict(Counter(row["branch"] for row in r)),
                    chosen=dict(Counter(row["choice"] for row in r))))
    return summary


def save(rows, name):
    with (HERE/f"{name}_paths.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (HERE/f"{name}_summary.json").write_text(json.dumps(summarize(rows),indent=2)+"\n",encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--full",action="store_true",help="Use the complete repeated-split plan on the first three pools")
    args=parser.parse_args()
    if args.full:
        rows=[]
        for pool in range(3):
            rows.extend(run_pool(pool, full_plan=True))
            save(rows, "real_full")
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            rows=[row for group in executor.map(run_pool,range(6)) for row in group]
        save(rows, "real")


if __name__=="__main__":
    main()
