import numpy as np


def safe_ratio(a, b):
    return np.divide(a, b, where=b > 0, out=np.full(a.shape, np.inf))


def task_radii(te, loss, S, F, g, TASK):
    labels, ids, count = np.unique(TASK[te], return_inverse=True, return_counts=True)
    sums = np.zeros((len(labels), loss.shape[1]))
    np.add.at(sums, ids, loss)

    def radii(i):
        difference = sums[:, i, None] - sums - g * count[:, None]
        pos = np.maximum(difference, 0.0).sum(0)
        neg = np.maximum(-difference, 0.0).sum(0)
        bound_s = safe_ratio(neg, pos).min()
        bound_f = np.divide(
            pos, neg, where=neg > 0, out=np.where(pos > 0, np.inf, 0.0)
        ).max()
        return float(bound_s), float(bound_f)

    ls, _ = radii(S)
    _, lf = radii(F)
    return ls, lf
