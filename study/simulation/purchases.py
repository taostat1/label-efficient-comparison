"""Run the common audit on a prepared plan or population bound.

The answer table stays in a local oracle. Only paid signs reach a comparison.
Run the script from the repository root as shown in docs/REPRODUCING.md.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

import samples
from feature_map import transform, ENC
from whichlabels.joint import population_fallback
from whichlabels.pilot import PENALTIES

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import decision


def order_seed(target, domain, pool, panel, order):
    if target == "fixed":
        if pool or not 1 <= order <= 12:
            raise ValueError("Fixed plans use pool 0 and orders 1 to 12")
        return [42, 1213, panel, order, 17]
    if pool == 0:
        if not 1 <= order <= 3:
            raise ValueError("The initial population panel has three orders")
        return [42, 1213, 7703, panel, order, 17]
    if not 1 <= order <= 2:
        raise ValueError("A replication panel has two orders")
    return [42, 1215, 17, pool, int(domain == "image"), panel, order]


def answer_oracle(path, shape):
    source = np.load(path, mmap_mode="r", allow_pickle=False)
    if source.shape != shape:
        raise ValueError(f"Expected binary answers of shape {shape}")

    def query(i):
        y = source.flat[i]
        if y not in (0, 1):
            raise ValueError("Each purchased answer must be binary")
        return 2 * int(y) - 1

    return query


def complete(data, signs, domain, pool, k):
    """Independent full-panel check after every label has been purchased."""
    from encoders import fits, positions

    if not np.all(np.isin(signs, [-1, 1])):
        raise ValueError("The fallback needs the complete paid pool")
    r = 6 if domain == "image" else 8
    generator = np.random.default_rng([42, 1215, 987, pool, int(domain == "image"), 1])
    draws = generator.integers(2048, size=(4096, 64))
    test_signs = signs[2048 * r :]
    result = np.empty((len(draws), k, len(PENALTIES)))
    peak = 0.0
    for j, name in enumerate(ENC[:k]):
        x = transform(data, domain, name)
        if not np.all(np.linalg.norm(x, axis=-1) <= 1.0 + 1.0e-13):
            raise ValueError("The loss caps require unit-bounded rows")
        test = x[2048:].reshape(len(test_signs), -1)
        for t, indices in enumerate(draws):
            score, err = fits(x[indices].reshape(64 * r, -1), test, signs[positions(indices, r)])
            if not np.isfinite(err) or err >= 1.0e-7:
                raise ArithmeticError("Inaccurate full-data fit")
            peak = max(peak, err)
            result[t, j] = np.logaddexp(0.0, -test_signs * score).mean(axis=1)
    caps = np.log(2.0) + np.sqrt(0.279 / np.tile(PENALTIES, k)) + 0.25
    return population_fallback(
        result.reshape(len(draws), -1),
        caps,
        g=0.05,
        level=0.001,
        fit_error=2 * peak + 2.0e-7,
        guard=1.0e-8,
    )


def purchase(record, data, oracle, *, target, domain, pool, panel, order):
    fixed = target == "fixed"
    r = 6 if domain == "image" else 8
    rng = np.random.default_rng(order_seed(target, domain, pool, panel, order))
    paid = np.array(record["observed"] if fixed else data["paid"], copy=True, dtype=float)
    if paid.shape != ((1024 if fixed else 2560) * r,) or not np.isin(paid, (-1, 0, 1)).all():
        raise ValueError("Expected one signed or missing entry per position")
    for i in np.flatnonzero(paid):
        if oracle(int(i)) != paid[i]:
            raise ValueError("The opening record and local answers disagree")
    opening = int(np.count_nonzero(paid))
    purchases = []

    def buy(i):
        if not 0 <= i < len(paid) or paid[i]:
            raise ValueError("Each request must be for a distinct unpaid position")
        sign = oracle(i)
        if sign not in (-1, 1):
            raise ValueError("Bad oracle sign")
        paid[i] = sign
        purchases.append(i)
        return int(sign)

    if fixed:
        size = len(record["c"])
        plan = samples.fixed(domain, panel)
        final = plan["final"]
        train = np.unique(np.concatenate([plan[f"train{i}"] for i in range(5)]))
        if not np.all(paid.reshape(-1, r)[train]):
            raise ValueError("Training union does not match the requested plan")
    else:
        size = len(record["margin"]) + 1
        final = samples.population(domain, pool)[panel - 1]["final"]
        if (
            not np.array_equal(record["indices"], np.flatnonzero(paid == 0))
            or not np.array_equal(record["pred"], data["pred"])
            or not np.array_equal(record["err"], data["err"])
            or np.any(paid[2048 * r :] == 0)
        ):
            raise ValueError("The bound and opening records must refer to the same panel")
    k, rest = divmod(size, len(PENALTIES))
    if k not in (2, 3) or rest:
        raise ValueError("Expected two or three encoders with the study grid")
    if not np.all(paid.reshape(-1, r)[final]):
        raise ValueError("The prescribed final sample must be included in the opening bill")
    if fixed:
        selection, bill = decision.fixed(record, buy, rng=rng)
        winner = selection.choice
        fallback = selection.completed
        audit_count = len(selection.attempts[-1].positions)
    else:
        winner, audit, bill = decision.population(record, buy, rng=rng)
        fallback = not audit.passed
        audit_count = len(audit.positions)
    if tuple(purchases) != bill:
        raise RuntimeError("Decision and purchase records disagree")
    if fallback and not fixed:
        for i in np.flatnonzero(paid == 0):
            buy(int(i))
        winner = complete(data, paid, domain, pool, k)
    return dict(
        target=target,
        domain=domain,
        k=k,
        pool=pool,
        panel=panel,
        order=order,
        choice=int(winner) if winner is not None else None,
        encoder=ENC[winner // len(PENALTIES)] if winner is not None else None,
        penalty=float(PENALTIES[winner % len(PENALTIES)]) if winner is not None else None,
        opening=opening,
        queries=audit_count,
        fallback=bool(fallback),
        completion_labels=len(purchases) - audit_count,
        final_extra=0,
        total=opening + len(purchases),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target", choices=("fixed", "population"))
    p.add_argument("rows", type=Path, help="Output of encoders.py fixed or training.py")
    p.add_argument("labels", type=Path, help="Private binary table made with answers.py")
    p.add_argument("--domain", choices=("image", "text"), required=True)
    p.add_argument("--pool", type=int, choices=range(4), default=0)
    p.add_argument("--panel", type=int, choices=(1, 2), required=True)
    p.add_argument("--order", type=int, required=True)
    p.add_argument("--features", type=Path, help="Population opening inputs used by training.py")
    opt = p.parse_args()
    if (opt.target == "population") != (opt.features is not None):
        p.error("--features is required only in population mode")
    r = 6 if opt.domain == "image" else 8
    oracle = answer_oracle(opt.labels, (1024 if opt.target == "fixed" else 2560, r))
    data = {}
    if opt.features is not None:
        with np.load(opt.features, allow_pickle=False) as source:
            data = dict(source)
    with np.load(opt.rows, allow_pickle=False) as record:
        result = purchase(
            record,
            data,
            oracle,
            target=opt.target,
            domain=opt.domain,
            pool=opt.pool,
            panel=opt.panel,
            order=opt.order,
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
