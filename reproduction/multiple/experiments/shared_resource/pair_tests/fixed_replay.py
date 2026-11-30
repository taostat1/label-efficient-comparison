"""Replay each fixed-CV policy on the same paid-label streams as the manuscript."""
import argparse
import csv
import hashlib
import json
import os
import sys
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
SHARED = HERE.parent
ROOT = SHARED.parents[1]
sys.path[:0] = [str(SHARED / d) for d in ("fixed_candidates", "population_rules")]
from closure import SelectionTests, cp_pvalue
from real_ade import read_pool
from kcompare import DEFAULT_CHECKS, _exact_loss_intervals, _facts, _prepare
from kpopulation import _decide
from fixed_clocks import CHECKS, union_terms
from whichlabels import LabelCache, ArrayLabelProvider
from whichlabels._intervals import endpoints
from whichlabels._study_seed import protocol_rng
from whichlabels._prediction_bound import split_allowances
from whichlabels.demo import synthetic_problem
from whichlabels.solver import fit

ALPHA, PENALTY = .05, .5
MODES = ("paper", "all_pairs", "holm", "rank_step", "one_step_native", "one_step", "closed_p")
cp_limits = lru_cache(maxsize=32768)(endpoints)


def read_csv(file):
    with file.open(encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(file, rows):
    with file.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_policy(designs, labels, splits, final, params, streams, checks, g, mode, refinement):
    k, J = len(designs), len(checks)
    H = len(params)
    cache = LabelCache(*labels.shape, ArrayLabelProvider(labels))
    active = list(range(k))
    native = mode in ("paper", "one_step_native")
    upper = np.zeros((k, k))
    pvalues = np.ones((k, k))
    np.fill_diagonal(pvalues, 0.)
    eps = {e: float(par[2]) for e, par in params.items()}
    counts = dict.fromkeys(params, 0)
    tests = SelectionTests(k, ALPHA)
    previous = 0
    stage = "public"
    for edge, (center, mass, initial, guard) in params.items():
        i, j = edge
        for a, b, mu in ((i, j, center), (j, i, -center)):
            upper[a, b] = mu + mass + initial + guard
            pvalues[a, b] = cp_pvalue(0, 0, mu, mass, initial + guard, g, J)

    for end in (*checks, None):
        if native:
            active, good, _ = _decide(active, upper, g)
        else:
            good = tests.inspect(pvalues,additional=mode)[mode]
        if len(good):
            choice = int(min(good))
            break
        live = [e for e in combinations(active, 2) if params[e][1] > 0]
        if end is None or not live:
            survivors = (active or list(range(k))) if native else list(range(k))
            data = SimpleNamespace(designs=designs, splits=splits, penalty=PENALTY)
            scores = _exact_loss_intervals(data, cache, survivors)
            choice = min(survivors, key=lambda i: (scores[i][0], i))
            loss, radius = scores[choice]
            assert all(loss + radius - v + r <= g for v, r in scores.values())
            stage = "exact"
            break

        for e in live:
            left, right, sign = streams[e][previous:end].T
            x = 2 * cache.query_keys(left, "products") - 1
            y = 2 * cache.query_keys(right, "products") - 1
            counts[e] += int(np.count_nonzero(sign * x * y > 0))
        for e in live:
            i, j = e
            center, mass, _, guard = params[e]
            ref_alpha = ALPHA / (H * J)
            pl, pu = cp_limits(counts[e], end, ref_alpha)
            lo = center + mass * (2 * pl - 1) - guard
            hi = center + mass * (2 * pu - 1) + guard
            if _facts(lo, hi, g) != _facts(lo - eps[e], hi + eps[e], g):
                key = (e, hashlib.sha256(cache.seen.tobytes()).digest())
                if key not in refinement:
                    bounds = split_allowances(designs[i], designs[j], splits, PENALTY, cache._values)
                    refinement[key] = float(np.mean(bounds))
                eps[e] = min(eps[e], refinement[key])
            if mode == "one_step_native":
                pl, pu = cp_limits(counts[e], end, 2 * ALPHA / ((k - 1) * J))
                lo = center + mass * (2 * pl - 1) - guard
                hi = center + mass * (2 * pu - 1) + guard
            upper[i, j], upper[j, i] = hi + eps[e], -lo + eps[e]
            if not native:
                for a, b, c, s in ((i, j, center, counts[e]), (j, i, -center, end-counts[e])):
                    pvalues[a, b] = cp_pvalue(s, end, c, mass, eps[e] + guard, g, J)
        previous = end
        stage = "queries"

    comparison = cache.count
    yf = cache.query_objects(final, "final")
    fit(designs[choice][final], yf, PENALTY)
    return dict(method=mode, choice=choice, total=cache.count, comparison=comparison,
                final_new=cache.count-comparison, look=previous, branch=stage,
                ledger=hashlib.sha256(cache.seen.tobytes()).hexdigest())


def image_plan(plan, stream_kind="shared"):
    refs = {(int(r["pool"]), int(r["path"]), float(r["g"])): r
            for r in read_csv(SHARED / "label_free_start/image_plan_checks.csv")
            if r["plan"] == plan and r["method"] == ("lec" if stream_kind=="shared" else "independent")}
    rows = []
    for pool in range(6):
        designs, y, splits, finals = read_pool(pool, full_plan=plan == "long")
        edges = list(combinations(range(len(designs)), 2))
        refinement = {}
        with np.load(ROOT / f"tmp/lec_zero_start_blocks/draws_{plan}_{pool}.npz") as bank:
            params = {e: bank[f"params_{j}"] for j, e in enumerate(edges)}
            for path, final in enumerate(finals[:3]):
                streams = {e: bank[f"{stream_kind}_{path}_{j}"] for j,e in enumerate(edges)}
                for g in (.0025, .005):
                    outcomes = [run_policy(designs, y, splits, final, params, streams, DEFAULT_CHECKS,
                                           g, mode, refinement) for mode in MODES]
                    ref = refs[pool,path,g]
                    baseline = outcomes[0]
                    assert (baseline["choice"], baseline["total"], baseline["look"], baseline["ledger"]) == (
                        int(ref["choice"]), int(ref["total"]), int(ref["last_look"]), ref["ledger_hash"])
                    losses = np.array(json.loads(ref["losses"]))
                    err = float(ref["max_solver_err"])
                    for rec in outcomes:
                        gap = losses[rec["choice"]] - losses.min()
                        assert abs(gap - g) > 2 * err
                        rows.append(dict(setting=plan if stream_kind=="shared" else plan+"_independent",
                                         pool=pool, path=path, g=g, **rec,
                                         excess=gap, accepted=int(gap+2*err <= g)))
        print(plan, "pool", pool, "verified", flush=True)
    return rows


def simulation_streams(prep, seed):
    size, positions, inverse = union_terms(prep)
    parts = {e: [] for e in prep.edges}
    previous = 0
    for end in CHECKS:
        for start in range(previous, end, 16):
            rng = protocol_rng(np.random.SeedSequence([seed, start, 0]))
            clocks = rng.standard_exponential((min(16, end-start), size))
            for e, d in prep.edges.items():
                idx = np.argmin(clocks[:,positions[e]] * inverse[e], axis=1)
                parts[e].append(np.column_stack((d.left[idx],d.right[idx],d.sign[idx])))
        previous = end
    return {e: np.concatenate(p) for e, p in parts.items()}


def simulation():
    archive = {(int(r["pool"]),int(r["path"]),float(r["tolerance"])): r
               for r in read_csv(SHARED / "population_rules/fixed_clocks_paths.csv") if r["mode"]=="coupled"}
    rows = []
    for pool in range(12):
        a,b,y,splits,final = synthetic_problem(seed=20261128+pool, objects=512, splits=4,
                                               train_size=8, test_size=24, alpha=1., signal=4.)
        y = y[:,:2]
        grid = np.random.default_rng(1128+pool).permutation([0.,1/3,2/3,1.])
        ds = [((1-t)*a+t*b)[:,:2] for t in grid]
        prep = _prepare(ds,splits,PENALTY,None,keep_coefficients=True)
        params = {e:(d.constant,d.mass,d.epsilon,d.guard) for e,d in prep.edges.items()}
        refinement = {}
        local = []
        for path in range(2):
            streams = simulation_streams(prep,202611280+2*pool+path)
            for g in (.01,.025):
                for mode in MODES:
                    rec = run_policy(ds,y,splits,final,params,streams,CHECKS,g,mode,refinement)
                    if mode == "paper":
                        ref = archive[pool,path,g]
                        assert (rec["total"],rec["choice"]) == (int(ref["labels"]),int(ref["choice"]))
                    local.append(dict(setting="simulation",pool=pool,path=path,g=g,**rec))
        truth = _exact_loss_intervals(prep,LabelCache(*y.shape,ArrayLabelProvider(y)),range(4))
        best = min(value for value,rad in truth.values())
        err = max(rad for value,rad in truth.values())
        for rec in local:
            gap = truth[rec["choice"]][0] - best
            assert abs(gap - rec["g"]) > 2 * err
            rows.append(dict(**rec,excess=gap,accepted=int(gap+2*err<=rec["g"])))
        print("simulation pool",pool,"verified",flush=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("setting", choices=["short","long","simulation","short_independent"])
    setting = parser.parse_args().setting
    if setting == "simulation":
        rows = simulation()
    else:
        rows = image_plan(setting.split("_")[0],
                          "independent" if setting.endswith("_independent") else "shared")
    write_csv(HERE/f"fixed_{setting}.csv",rows)
