"""Label-Efficient Selection for already fitted binary classifiers.

The user-facing API accepts a matrix of logits and a one-label oracle.
For general affine loss tables see algorithm1.fixed and algorithm2.select.
"""

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from . import algorithm1, algorithm2

__all__ = ["Decision", "select"]


@dataclass(frozen=True)
class Decision:
    """The selected row and accounting in distinct labels, with zero-based indices."""

    choice: int
    tolerance: float
    training: int
    reviews: tuple[int, ...]
    # (labels reviewed at batch start, nominee, tolerance for that nominee)
    trace: tuple[tuple[int, int, float], ...]

    @property
    def total(self) -> int:
        return self.training + len(self.reviews)


def select(
    logits,
    read,
    prediction,
    *,
    training,
    g,
    adaptive=False,
    delta=0.05,
    retention=0.95,
    panel_size=None,
    seed=0,
    batch=128,
    training_tasks=None,
    validation_tasks=None,
    task_weight=None,
):
    """Choose one row from M by N validation logits under mean log loss.

    training counts distinct opening labels, disjoint from these N positions.
    read(i) discloses one previously unseen 0/1 label. prediction is either
    a vector of N prior probabilities or a callable (known, remaining) giving
    probabilities for remaining indices. known uses -1 for missing and 0/1
    for reviewed entries. The callback may refit the auxiliary predictor.
    Candidate logits must stay fixed throughout selection.

    With adaptive=True, g is the evaluation standard. The reported validation
    tolerance may move in either direction. By default the planned panel
    contains 1,024 trials. Pass one task ID per training and validation
    record to plan for new tasks instead. Then panel_size counts planned
    tasks (default 20). task_weight is "A" (default, share of validation
    trials from tasks absent in training), "V" (variance-weighted share)
    or a number in [0, 1]. It scales the correction to the simulated test
    center only. No test records are inputs to the procedure.
    """
    z = np.asarray(logits, dtype=float)
    if z.ndim != 2 or z.shape[0] < 2 or z.shape[1] < 1 or not np.isfinite(z).all():
        raise ValueError(
            "Expected finite logits for at least two models and one validation trial."
        )
    if not (np.isfinite(g) and g > 0 and 0 < delta < 1):
        raise ValueError("Require g > 0 and 0 < delta < 1.")
    if (
        not all(isinstance(x, Integral) and x >= 0 for x in (training, seed, batch))
        or not batch
    ):
        raise ValueError(
            "training and seed must be nonnegative integers and batch must be positive."
        )
    n = z.shape[1]
    w = -z / (2 * n)
    c = np.logaddexp(0.5 * z, -0.5 * z).mean(axis=1)
    reviews, seen = [], set()

    def buy(i):
        if i in seen:
            raise RuntimeError("Duplicate review.")
        y = read(i)
        if y not in (0, 1):
            raise ValueError("read(i) must return a binary 0/1 answer.")
        seen.add(i)
        reviews.append(i)
        return 2 * int(y) - 1

    if not callable(prediction):
        prior = np.array(prediction, dtype=float, copy=True)
        if prior.shape != (n,):
            raise ValueError("Supply one probability per validation trial.")

    def forecast(paid, ids):
        if callable(prediction):
            known = np.where(paid == 0, -1, paid > 0).astype(np.int8)
            probs = np.asarray(prediction(known, ids.copy()), dtype=float)
        else:
            probs = prior[ids]
        if probs.shape != ids.shape or not ((probs >= 0) & (probs <= 1)).all():
            raise ValueError(
                "Expected one probability in [0, 1] for every remaining trial."
            )
        return 2 * probs - 1

    if adaptive:
        result = algorithm2.select(
            dict(c=c, W=w, opening=training, seed=seed),
            forecast,
            buy,
            g,
            delta=delta,
            r=retention,
            block=batch,
            future_size=panel_size,
            training_tasks=training_tasks,
            validation_tasks=validation_tasks,
            task_weight=task_weight,
        )
        trace = tuple((int(t), int(a), float(v)) for t, a, v in result["trace"])
        return Decision(
            int(result["choice"]), result["v"], training, tuple(reviews), trace
        )

    if any(v is not None for v in (training_tasks, validation_tasks, task_weight)):
        raise ValueError("Task planning requires adaptive=True.")
    rng = np.random.default_rng([42, 1213, seed, 1, 17])
    choice, route = algorithm1.fixed(
        c, w, None, buy, rng, g, forecast, delta, block=batch
    )
    return Decision(
        choice, g, training, tuple(reviews), tuple((t, a, g) for t, a in route)
    )
