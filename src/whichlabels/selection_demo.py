"""An exact n=1 illustration of the population comparison in Algorithm 2.

Two encoders, two positive penalties, one attribute. The training object is
uniform on a finite pool. The test panel contains a single positive answer.
This example integrates over the training distribution exactly. On larger
problems the two callbacks can instead use independent simulations and
upper bounds from the training equations.
"""

import argparse
import json
from types import SimpleNamespace

import numpy as np

from .main_audit import audit, plan, prepare
from .purchase_limit import purchase_limit, select


def example(seed=42, *, g=0.05, delta=0.05):
    size = 512
    # Training feature x is +1 or -1. With a label s and a positive test
    # feature, theta = x*s*t solves the training equation for this lambda.
    t = np.array([1.0, 2.0, 1.0, 2.0])
    lam = 1 / (t * (1 + np.exp(t)))
    feature = np.where(np.arange(size) < size // 2, 1.0, -1.0)
    logits = np.outer(t * np.array([1, 1, -1, -1]), feature)
    truth_rng, final_rng, audit_rng, rng = [
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)
    ]
    truth = np.ones(size + 1, dtype=int)
    truth[truth_rng.choice(np.arange(1, 65), 4, replace=False)] = -1
    truth[truth_rng.choice(np.arange(65, size), 2, replace=False)] = -1
    panel = size
    # The final object's label also supplies the pilot prediction.
    final = int(final_rng.integers(size))
    missing = np.delete(np.arange(size), final)
    cap = purchase_limit(2, 1, lam.min(), g, delta, len(truth), 1)
    record = {"seed": seed, "revised": False}

    def early(read):
        prediction = read(final)
        test = read(panel)
        # The auxiliary predictor supplies the same sign with varying
        # confidence. Both tables below use only the two possible answers.
        loss = np.logaddexp(0.0, -test * prediction * logits)
        flipped = np.logaddexp(0.0, test * prediction * logits)
        means = loss.mean(axis=1)
        nominee = int(means.argmin())
        rivals = np.delete(np.arange(len(t)), nominee)
        h = g - (means[nominee] - means[rivals])
        shift = (flipped - loss) / size
        change = (shift[nominee] - shift[rivals])[:, missing]
        # Dropping negative corrections yields a valid upper bound for
        # every completion, simultaneously for all error allowances.
        weights = np.maximum(change, 0.0)
        prob = np.where(missing <= 64, 0.25, 0.01)
        x = prepare(prob, rivals, lambda j: (h, weights), delta=delta)
        record.update(ceiling=int(x.ceiling), m0=int(x.m), list_size=int(plan(x).u))

        def revise(ids, signs):
            # Only errors on the preselected list enter this revision.
            # The audit handles any other paid answers separately.
            retained = np.delete(np.arange(len(missing)), ids)
            revised_margin = h - change[:, ids] @ (signs < 0)
            record["revised"] = True
            return SimpleNamespace(
                retained=retained, h=revised_margin, w=weights[:, retained]
            )

        passed, positions = audit(
            x,
            lambda i: prediction * read(int(missing[i])),
            revise,
            [int(audit_rng.integers(2**32))],
            g=g,
            delta=delta,
        )
        record["audit_purchases"] = len(positions)
        return nominee if passed else None

    def whole(read, level, random):
        labels = np.array([read(i) for i in range(size)])
        losses = np.logaddexp(0.0, -read(panel) * labels * logits).mean(axis=1)
        return int(losses.argmin())

    # This small design always uses the finite-table limit.
    if cap.active:
        raise ValueError("This demonstration needs the full-table completion rule.")
    result = select(cap, [final], lambda i: truth[i], early, whole, None, None, rng)
    # Independent of all buying decisions, now check the exact excess loss.
    full = np.logaddexp(0.0, -truth[panel] * truth[:size] * logits).mean(axis=1)
    choice = result.choice
    record.update(
        encoder="AB"[choice // 2],
        penalty=float(lam[choice]),
        route=result.route,
        total=int(result.total),
        full_annotation=len(truth),
        excess=float(full[choice] - full.min()),
    )
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--g", type=float, default=0.05)
    parser.add_argument("--delta", type=float, default=0.05)
    print(json.dumps(example(**vars(parser.parse_args())), indent=2))
