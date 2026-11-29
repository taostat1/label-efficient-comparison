"""Fixed-plan LEC for K training rules. Use with the 11.28 whichlabels package.

The graph uses loss[i] - loss[j] for every ordered pair. Only the numeric
polynomial and sampling distribution for the unordered edge i < j are stored.
All random streams are local to edges. A run touches labels only through
LabelCache; a dense response matrix is accepted as a replay provider.
"""
from dataclasses import dataclass
from itertools import combinations
import math

import numpy as np
from whichlabels import ArrayLabelProvider, LabelCache
from whichlabels._intervals import endpoints, mapping_guard
from whichlabels._moments import polynomial
from whichlabels._prediction_bound import split_allowances
from whichlabels.api import NUMERICAL_GUARD, _ids
from whichlabels.solver import fit, risk


DEFAULT_CHECKS = tuple(2**i for i in range(7, 16))


@dataclass
class Edge:
    constant: float
    mass: float
    epsilon: float
    left: np.ndarray
    right: np.ndarray
    sign: np.ndarray
    cdf: np.ndarray
    guard: float
    coefficients: np.ndarray | None = None


@dataclass
class Prepared:
    designs: tuple
    splits: tuple
    penalty: float
    edges: dict
    reference: int | None = None


def prepare_many(designs, splits, penalty):
    """Construct all pair polynomials and public bounds without any labels."""
    return _prepare(designs, splits, penalty, reference=None)


def _prepare(designs, splits, penalty, reference, keep_coefficients=False):
    designs = tuple(np.asarray(d, dtype=float) for d in designs)
    if len(designs) < 2 or not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("need at least two rules and a positive ridge penalty")
    for d in designs:
        if d.ndim != 3 or 0 in d.shape or d.shape[:2] != designs[0].shape[:2]:
            raise ValueError("rules must share all object and attribute indices")
        if not np.all(np.isfinite(d)) or np.max(np.linalg.norm(d, axis=-1)) > 1 + 1e-10:
            raise ValueError("feature rows must be finite with norm at most one")
    n = len(designs[0])
    plan = tuple((_ids(tr, n, "train"), _ids(ev, n, "evaluation")) for tr, ev in splits)
    if not plan or len({len(tr) for tr, ev in plan}) != 1:
        raise ValueError("need a fixed, nonempty plan with constant training size")
    if any(np.intersect1d(tr, ev).size for tr, ev in plan):
        raise ValueError("training and evaluation indices overlap")
    edges = {}
    if reference is not None and (
        not isinstance(reference, (int, np.integer)) or not 0 <= reference < len(designs)
    ):
        raise ValueError("reference must be a valid candidate index")
    for i, j in combinations(range(len(designs)), 2):
        if reference is not None and reference not in (i, j):
            continue
        poly = polynomial(designs[i], designs[j], plan, penalty)
        coef = poly["coef"]
        weights = np.abs(coef)
        mass = float(weights.sum())
        guard = NUMERICAL_GUARD
        if mass:
            cdf = np.cumsum(weights / mass)
            np.minimum(cdf, 1., out=cdf)
            cdf[-1] = 1.
            guard += mapping_guard(coef, cdf, mass)
        else:
            cdf = np.empty(0)
        edges[i, j] = Edge(float(poly["constant"]), mass, float(poly["epsilon"]),
                           poly["left"], poly["right"], np.sign(coef).astype(np.int8), cdf, guard,
                           coef if keep_coefficients else None)
        del poly, coef, weights
    return Prepared(designs, plan, float(penalty), edges, reference)


def _facts(lo, hi, g, elimination_gap=None):
    """Two directions of certification, followed by two directions of elimination."""
    margin = g if elimination_gap is None else elimination_gap
    return (hi <= g, lo >= -g, lo > margin, hi < -margin)


def _exact_loss_intervals(prepared, cache, rules):
    values = {i: [] for i in rules}
    errors = {i: [] for i in rules}
    for tr, ev in prepared.splits:
        yt = cache.query_objects(tr, "exact_cv")
        ye = cache.query_objects(ev, "exact_cv")
        for i in rules:
            d = prepared.designs[i]
            theta, info = fit(d[tr], yt, prepared.penalty)
            values[i].append(risk(d[ev], ye, theta))
            errors[i].append(float(np.linalg.norm(d[ev], axis=-1).mean())
                             * info["parameter_error_bound"])
    return {i: (float(np.mean(values[i])), float(np.mean(errors[i])) + NUMERICAL_GUARD)
            for i in rules}


def _edge_schedule(eligible, active, upper, g, schedule):
    if schedule == "round_robin":
        return eligible
    # Among still-unresolved candidates with an inspectable blocking edge,
    # choose the one closest to certification, then its largest upper endpoint.
    focus = sorted(active, key=lambda i: (max(upper[i, j] for j in active), i))
    for i in focus:
        opponents = [v if i == u else u for u, v in eligible if i in (u, v)]
        if opponents:
            j = max(opponents, key=lambda j: (upper[i, j], -j))
            if upper[i, j] > g:
                return [tuple(sorted((i, j)))]
    return eligible[:1]


def run_many(prepared, labels, final_indices, *, tolerance, delta=.05,
             inspections=DEFAULT_CHECKS, seed=1, prune=True, schedule="round_robin",
             protection="simultaneous", eliminate_dominated=False, cache_range=None):
    """Select and fit one rule with a common cache. Exact CV uses surviving rules.

    disjoint_charge is a same-path billing diagnostic: pair-local comparison
    charges plus the observed incremental fallback and final charges. It does
    not rerun a policy that has lost access to other pairs' labels.
    """
    g = float(tolerance)
    elimination_gap = 0. if eliminate_dominated else g
    checks = tuple(inspections)
    if not math.isfinite(g) or g <= 1e-8 or not 0 < delta < 1:
        raise ValueError("tolerance must exceed 1e-8 and delta must be in (0, 1)")
    if (not checks or not all(isinstance(n, (int,np.integer)) for n in checks)
            or checks[0] < 2 or any(a >= b for a,b in zip(checks,checks[1:]))):
        raise ValueError("inspections must be increasing integer counts starting at 2 or above")
    if schedule not in ("round_robin","focused") or protection not in ("simultaneous","selection"):
        raise ValueError("unknown query schedule or protection mode")
    if prepared.reference is not None and (protection != "simultaneous" or schedule != "round_robin"):
        raise ValueError("the fixed-reference protocol uses simultaneous CP and round-robin sampling")
    shape = prepared.designs[0].shape[:2]
    final = _ids(final_indices, shape[0], "final_indices")
    if len(final) != len(prepared.splits[0][0]):
        raise ValueError("final subset and split training sizes must match")
    if callable(labels):
        provider = labels
    else:
        if np.shape(labels) != shape:
            raise ValueError("label matrix and feature maps must match")
        provider = ArrayLabelProvider(labels)
    cache = LabelCache(*shape, provider)
    k = len(prepared.designs)
    all_rules = tuple(range(k))
    alpha = delta / (len(prepared.edges) * len(checks))
    if protection == "selection":
        alpha = min(2 * delta / ((k - 1) * len(checks)), float(np.nextafter(1., 0.)))
    upper = np.zeros((k,k))
    streams = {}
    spent = {}
    counts = {}
    looks = {}
    positive = {}
    epsilon = {}
    for pair, e in prepared.edges.items():
        i,j = pair
        streams[pair] = np.random.default_rng(np.random.SeedSequence([int(seed), i, j]))
        spent[pair] = set()
        counts[pair] = looks[pair] = positive[pair] = 0
        epsilon[pair] = e.epsilon
        upper[i,j] = e.constant + e.mass + e.epsilon + e.guard
        upper[j,i] = -e.constant + e.mass + e.epsilon + e.guard

    active = list(all_rules)
    history = []
    removed = []
    stage = "public"
    inconsistent = False
    while True:
        if prepared.reference is not None:
            ref = prepared.reference
            for i, j in combinations((x for x in active if x != ref), 2):
                upper[i,j] = np.nextafter(upper[i,ref] + upper[ref,j], np.inf)
                upper[j,i] = np.nextafter(upper[j,ref] + upper[ref,i], np.inf)
        if inconsistent:
            # A CP interval missed even the deterministic completion range.
            # An empty active set invokes all-rule exact refitting below.
            active = []
        gone = []
        if prune:
            gone = [i for i in active if any(-upper[j,i] > elimination_gap for j in active)]
            active = [i for i in active if i not in gone]
            removed.extend(gone)
        certified = [i for i in active if all(upper[i,j] <= g for j in active)]
        history.append(dict(draws=sum(counts.values()), labels=cache.count,
                            active=list(active), eliminated=gone, certified=certified))
        if certified:
            choice = certified[0]
            break
        # A fixed reference remains a measurement pivot after losing eligibility.
        measured = set(active)
        if prepared.reference is not None:
            measured.add(prepared.reference)
        eligible = [pair for pair in combinations(sorted(measured),2) if pair in prepared.edges
                    and prepared.edges[pair].mass
                    and looks[pair] < len(checks)]
        if not eligible:
            stage = "exact_cv"
            if not active:
                inconsistent = True
                active = list(all_rules)
            loss = _exact_loss_intervals(prepared, cache, active)
            for i,j in combinations(active,2):
                li,ei = loss[i]
                lj,ej = loss[j]
                upper[i,j], upper[j,i] = li-lj+ei+ej, lj-li+ei+ej
            certified = [i for i in active if all(upper[i,j] <= g for j in active)]
            if not certified:
                raise ArithmeticError("exact-refit numerical radius exceeds tolerance")
            choice = min(certified, key=lambda i: (loss[i][0], i))
            break

        stage = "queries"
        sampled = _edge_schedule(eligible,active,upper,g,schedule)
        # All participating comparisons first purchase labels. Each certificate
        # at this look can use the union of labels bought in the entire batch.
        for pair in sampled:
            e = prepared.edges[pair]
            n = checks[looks[pair]]
            idx = np.searchsorted(e.cdf, streams[pair].random(n-counts[pair]), side="right")
            left, right = e.left[idx], e.right[idx]
            yl = cache.query_keys(left, "products")
            yr = cache.query_keys(right, "products")
            spent[pair].update(left.tolist())
            spent[pair].update(right.tolist())
            positive[pair] += int(np.count_nonzero(e.sign[idx]*(2*yl-1)*(2*yr-1) > 0))
            counts[pair] = n
            looks[pair] += 1
        for pair in sampled:
            i,j = pair
            e = prepared.edges[pair]
            pl, pu = endpoints(positive[pair], counts[pair], alpha)
            lo = e.constant + e.mass*(2*pl-1) - e.guard
            hi = e.constant + e.mass*(2*pu-1) + e.guard
            if cache_range is not None:
                clo, chi = cache_range(e, cache._values)
                lo, hi = max(lo, clo), min(hi, chi)
                if lo > hi:
                    inconsistent = True
                    break
            eps = epsilon[pair]
            if _facts(lo,hi,g,elimination_gap) != _facts(lo-eps,hi+eps,g,elimination_gap):
                split_eps = split_allowances(prepared.designs[i], prepared.designs[j],
                                             prepared.splits, prepared.penalty, cache._values)
                eps = epsilon[pair] = min(eps, float(np.mean(split_eps)))
            upper[i,j], upper[j,i] = hi + eps, -lo + eps

    before_final = cache.count
    final_y = cache.query_objects(final, "final")
    theta, _ = fit(prepared.designs[choice][final], final_y, prepared.penalty)
    product_charge = cache.stage_counts.get("products",0)
    pair_charge = sum(map(len,spent.values()))
    assert product_charge <= pair_charge and sum(cache.stage_counts.values()) == cache.count
    return dict(choice=int(choice), branch=stage, certified=certified, eliminated=removed,
                active=active, total_labels=cache.count, final_new=cache.count-before_final,
                comparison_labels=before_final, product_labels=product_charge,
                disjoint_charge=cache.count + pair_charge-product_charge,
                pair_local_product_charge=pair_charge, draws=sum(counts.values()), history=history,
                pair_draws={f"{i}-{j}":counts[i,j] for i,j in prepared.edges},
                pair_epsilon={f"{i}-{j}":epsilon[i,j] for i,j in prepared.edges},
                stage_labels=dict(cache.stage_counts), final_parameter=theta.tolist(),
                protection=protection, schedule=schedule, local_cp_alpha=alpha,
                inconsistent_fallback=inconsistent)


def compare_many(designs, labels, splits, final_indices, *, penalty, tolerance, **options):
    prepared = prepare_many(designs, splits, penalty)
    return run_many(prepared, labels, final_indices, tolerance=tolerance, **options)
