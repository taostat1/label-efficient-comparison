"""One decision from fixed-plan coefficients or predicted population rows.

The buy callback receives an original flattened position. The stored arrays
must omit that answer. No precomputed outcome is an input to either decision.
"""

from __future__ import annotations
import numpy as np
from whichlabels import choose_fixed, audit_population
from whichlabels.pilot import PENALTIES


def fixed(record, buy, *, rng):
    """Return a selection and the original indices of its validation purchases."""
    c, d, m, pos, seen = (record[k] for k in ("c", "d", "aux", "keys", "observed"))
    if not np.array_equal(pos, np.flatnonzero(seen == 0)) or len(pos) != len(m):
        raise ValueError("unpaid positions must index the forecast and every coefficient")
    if not np.isin(seen, [-1, 0, 1]).all():
        raise ValueError("paid entries must be signed")
    choice = choose_fixed(
        c, d, m, lambda i: buy(int(pos[i])), g=0.05, delta=0.05, rng=rng, fit_error=2.5e-5
    )
    return choice, tuple(int(pos[i]) for i, s in choice.purchases)


def population(record, buy, *, rng):
    """Return a nomination on success, or None if an independent check is needed."""
    if "margin" in record:  # output of simulation/training.py
        pos, pred, err, margin, price = (
            record[k] for k in ("indices", "pred", "err", "margin", "price")
        )
        m0 = int(record["m0"])
    else:  # reduced prices with the numerical margin already subtracted
        pos, pred, err, budget, price = (
            record[k] for k in ("keys", "predicted", "forecast", "all_thresholds", "charges")
        )
        m0 = int(record["caps"][0]) - 1
        margin = 0.05 - budget
    if (
        np.unique(pos).size != len(pos)
        or min(pos, default=0) < 0
        or not np.issubdtype(pos.dtype, np.integer)
    ):
        raise ValueError("each missing answer needs one distinct index")
    a = int(record["nominee"])
    if not 0 <= a <= len(margin) or (len(margin) + 1) % len(PENALTIES):
        raise ValueError("check all other combinations on the eleven-penalty grid")
    result = audit_population(
        pred,
        err,
        margin,
        price,
        m0,
        lambda i: buy(int(pos[i])),
        g=0.05,
        delta=0.05,
        design_levels=(0.006, 0.006),
        fallback_level=0.001,
        rng=rng,
    )
    return a if result.passed else None, result, tuple(int(pos[i]) for i in result.positions)
