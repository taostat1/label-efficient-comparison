"""Intersect fixed-pair CP intervals with their deterministic cache-completion ranges."""
import math

import numpy as np

from kcompare import _prepare, run_many


def prepare_range(designs, splits, penalty):
    return _prepare(designs, splits, penalty, reference=None, keep_coefficients=True)


def completion_range(edge, cache_values):
    """Enclose the cached polynomial for all completions of unknown binary signs.

    Known-known products enter the center. Each one-known term contributes
    to one remaining linear coefficient. Grouping by that unknown coordinate
    preserves cancellation. Two-unknown terms contribute their absolute mass.
    """
    coef = edge.coefficients
    if coef is None:
        raise ValueError("prepare with prepare_range to retain signed coefficients")
    labels = np.asarray(cache_values).ravel()
    signs = np.zeros(len(labels), dtype=np.int8)
    known = np.isfinite(labels)
    signs[known] = 2*labels[known] - 1
    x, y = signs[edge.left], signs[edge.right]
    center = edge.constant + np.dot(coef, x*y)
    mixed = (x == 0) ^ (y == 0)
    keys = np.where(x[mixed] == 0, edge.left[mixed], edge.right[mixed])
    linear = np.bincount(keys, weights=coef[mixed]*(x[mixed]+y[mixed]))
    radius = np.abs(linear).sum() + np.abs(coef[(x == 0) & (y == 0)]).sum()

    return _outward(edge, len(signs), center, radius)


def _outward(edge, dimensions, center, radius):
    # Elementary forward-error bound for binary64 addition. Sign products
    # are exact. Any summand encounters at most m additions in bincount/dot
    # and at most m+d+5 in summation and assembly of an endpoint. k also
    # covers rounding of the input mass used to scale this absolute guard.
    k = 4 * (len(edge.coefficients) + dimensions + 8)
    unit = np.finfo(float).eps / 2
    if k * unit >= .25:
        return -math.inf, math.inf
    guard = (2 * k * unit * (abs(edge.constant) + edge.mass)
             + k * np.finfo(float).tiny + edge.guard)
    return (np.nextafter(center - radius - guard, -np.inf),
            np.nextafter(center + radius + guard, np.inf))


def run_range(prepared, labels, final_indices, **options):
    return run_many(prepared, labels, final_indices, cache_range=completion_range, **options)


def make_streaming_range():
    """Optional single-pass version for full-plan polynomials with millions of terms."""
    try:
        from numba import njit
    except ImportError:
        return completion_range

    @njit
    def accumulate(coeff, left, right, signs, center):
        linear = np.zeros(len(signs))
        radius = 0.
        for k in range(len(coeff)):
            i, j = left[k], right[k]
            a, b = signs[i], signs[j]
            weight = coeff[k]
            if a and b:
                center += weight * a * b
            elif a:
                linear[j] += weight * a
            elif b:
                linear[i] += weight * b
            else:
                radius += abs(weight)
        for value in linear:
            radius += abs(value)
        return center, radius

    def streaming(edge, vals):
        signs = np.zeros(len(vals), dtype=np.int8)
        known = np.isfinite(vals)
        signs[known] = 2*vals[known] - 1
        center,radius = accumulate(edge.coefficients,edge.left,edge.right,signs,edge.constant)
        return _outward(edge,len(vals),center,radius)

    return streaming
