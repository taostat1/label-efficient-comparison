"""Measure K-1 pairs incident to a fixed reference and derive all other gaps.

For losses L_i define d_i = L_i-L_r. With simultaneous intervals [l_i,u_i]
for all d_i, the upper endpoint for L_i-L_j is u_i-l_j. Reference comparisons
use their direct endpoints. Once a leaf is eliminated its stream stops. The
reference continues to serve as a measurement pivot even after its elimination.
"""
from kcompare import DEFAULT_CHECKS, _prepare, run_many


def prepare_star(designs, splits, penalty, reference=0):
    """Construct only the K-1 polynomials and deterministic bounds on the star."""
    return _prepare(designs, splits, penalty, reference=reference)


def run_star(prepared, labels, final_indices, *, tolerance, inspections=DEFAULT_CHECKS,
             seed=1, delta=.05, prune=True):
    """Inspect each surviving leaf's cumulative CP interval at its own fixed looks."""
    if prepared.reference is None:
        raise ValueError("prepare a fixed-reference graph with prepare_star")
    return run_many(prepared, labels, final_indices, tolerance=tolerance,
                    delta=delta, inspections=inspections, seed=seed, prune=prune)
