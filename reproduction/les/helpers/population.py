from functools import lru_cache
import numpy as np
from scipy.special import roots_hermitenorm, expit
from whichlabels.les import simulation as sim

coef = np.array([1.0, 0.32, -0.36, 0.34, 1.8])


@lru_cache(None)
def quad(n):
    x, w = roots_hermitenorm(n)
    w = w / w.sum()
    eta = x * np.linalg.norm(coef)
    sig = expit(eta)
    k = w @ (sig * (1 - sig))
    return x, w, k


def risk(B, n):
    x, w, k = quad(n)
    return (
        np.logaddexp(0.0, B[:, 0, None] + np.linalg.norm(B[:, 1:], axis=1)[:, None] * x)
        @ w
        - 0.5 * B[:, 0]
        - k * (B[:, 1:] @ coef)
    )


def grades(rep):
    rng = np.random.default_rng([42, 1220, 199, rep])
    X = rng.normal(size=(1664, 5))
    Y = (rng.random(len(X)) < expit(X @ coef)).astype(float)
    X = np.c_[np.ones(len(X)), X]
    B = np.zeros((33, 6))
    for i in range(3):
        for j, lam in enumerate(sim.PEN):
            h = [0, 1, i + 2]
            B[i * 11 + j, h] = sim.fit(X[:128, h], Y[:128], lam)
    z = X[128:] @ B.T
    V = np.logaddexp(0.0, z * (1 - 2.0 * Y[128:, None])).mean(0)
    R = risk(B, 384)
    err = np.max(abs(R - risk(B, 192)))
    assert err < 2.0e-10, err
    return V, R, err
