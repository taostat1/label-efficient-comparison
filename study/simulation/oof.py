"""Re-use the out-of-fold predictive scores of the paid training union."""

from fixed import *
from scipy.special import softmax


def predict(d, k, c, w, known):
    # All folds partition the objects, including members of the paid union.
    # Reconstruct public logits from validation coefficients with actual fold weights.
    u = np.zeros_like(w)
    for _, te in d.parts:
        ix = cols(te)
        u[:, ix] = -2 * len(ix) * len(d.parts) * w[:, ix]
    paid = np.flatnonzero(known)
    assert len(paid) == 4 * len(d.train)
    scores = -np.logaddexp(0.0, -u[:, paid] * known[paid]).sum(1)
    weights = softmax(scores)
    return np.clip(weights @ np.tanh(u * 0.5), -0.995, 0.995)
