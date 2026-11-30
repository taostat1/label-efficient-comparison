"""Run the matched fixed-plan methods and count distinct labels through final fitting."""
import numpy as np
from unittest.mock import patch

from whichlabels import ArrayLabelProvider, LabelCache, compare
from whichlabels import _active
from whichlabels.solver import fit, risk
from baselines import Evaluation, run_path


def full_scores(prepared, y):
    losses = []
    radii = []
    for z in (prepared.a, prepared.b):
        values, errors = [], []
        for tr, va in prepared.splits:
            theta, info = fit(z[tr], y[tr], prepared.penalty)
            values.append(risk(z[va], y[va], theta))
            errors.append(np.linalg.norm(z[va], axis=-1).mean() * info["parameter_error_bound"])
        losses.append(float(np.mean(values)))
        radii.append(float(np.mean(errors)))
    return losses, sum(radii) + 2e-9


def run_fixed(prep, y, final, g, product_seed, baseline_seed, *, comparators=True):
    def cache():
        return LabelCache(*y.shape, ArrayLabelProvider(y))

    paid = cache()
    lec = compare(prep, paid, final, tolerance=g, seed=product_seed)
    frozen = compare(prep, cache(), final, tolerance=g, seed=product_seed, refine_error=False)
    whole = int(y.shape[1] * paid.seen.reshape(y.shape).any(axis=1).sum())
    capped = paid.seen.copy()
    if prep.proposal is not None:
        u = np.random.default_rng(product_seed).random(32768)
        idx = np.searchsorted(prep.proposal["cdf"], u, side="right")
        for side in ("left", "right"):
            capped[prep.polynomial[side][idx]] = True

    def record(result):
        return dict(choice=result["choice"], lower=result["interval"][0], upper=result["interval"][1],
                    draws=result["draws"], labels=result["total_labels"], fallback=result["fallback"],
                    bound=result["approximation_error_bound"], comparison=result["comparison_labels"],
                    final=result["new_final_training_labels"])

    result = dict(lec=record(lec), frozen=record(frozen), whole=whole, budget=int(capped.sum()))
    if comparators:
        ext = {}
        for method in ("active_cv", "at", "ams"):
            cfg = dict(delta=.05, acquisition=method.upper(), active_initial_draws=32,
                       active_max_draws_per_fold=4096, inner_lambdas=[.005,.01,.02,.05,.1,.2,.4,.6,.8,.95],
                       outer_betting_fractions=[.05,.1,.2,.4,.6,.8,.95])
            meter = cache()
            evaluator = _active.FoldEvaluation if method == "active_cv" else Evaluation
            with patch.object(_active, "FoldEvaluation", evaluator):
                trial = _active.active_cv(prep.a, prep.b, meter, prep.splits, prep.penalty, g, prep.bounds,
                                          cfg, baseline_seed, baseline_seed+1000000)
            z = prep.a if trial["choice"] == "A" else prep.b
            fit(z[final], meter.query_objects(final, "final"), prep.penalty)
            ext[method] = dict(choice=trial["choice"], lower=trial["lower"], upper=trial["upper"],
                               labels=meter.count)
        train, valid = zip(*prep.splits)
        order = np.random.default_rng(baseline_seed).permutation(len(train))
        trial = run_path(prep.a, prep.b, cache(), np.array(train), np.array(valid), final,
                         order, prep.penalty, g, prep.bounds)
        ext["certificate"] = dict(choice=trial["choice"], lower=trial["lower"], upper=trial["upper"],
                                  labels=trial["total"])
        result["external"] = ext
    return result
