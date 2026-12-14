"""Check the conditional first-draw bound by summing over both answers.

The proof covers arbitrary positive laws. These numerical checks include
binding upper endpoints in the stake search and nearly zero margins.
"""

import numpy as np
from whichlabels import probabilities, stakes


def inspect(c, D, m, q):
    sd = np.sqrt(1 - m * m)
    w = np.abs(D)
    h = -c - D @ m
    v = w @ sd
    floor = np.maximum(np.maximum(h, (w * sd).max(1)), 1.0e-14)
    score = w / floor[:, None] * (1 + v[:, None] / floor[:, None] * sd)
    Z = np.max(np.sqrt(np.sum(score**2, 0)) / q)
    eta = stakes(c, D, m, 0.0, q)
    z = eta[:, None] * D
    beta = 0.5 * (q + np.hypot(q + 2 * z * m, 2 * z * sd))
    denom = beta.sum(1) + eta * c
    assert np.all(denom > 0) and np.all(beta > abs(z))

    def log_gain(sign):
        p = (1 + sign * m) / 2
        return ((p * q) * np.log((beta - sign * z) / (q * denom[:, None]))).sum(1)

    exact = log_gain(1) + log_gain(-1)
    lower = 3 * (h / floor) ** 2 / (16 * Z)
    assert np.min(exact - lower) >= -5 * 2.0**-34 - 1.0e-12
    return len(h), int(np.count_nonzero(eta * (2 * w.sum(1)) > 4.9999999))


def run():
    rng = np.random.default_rng(78542)
    checked, endpoints = 0, 0
    for width in (1, 2, 9, 23):
        for _ in range(12):
            D = rng.normal(size=(9, width))
            D *= 10.0 ** rng.uniform(-4, 2, size=(9, 1))
            m = rng.uniform(-0.99, 0.99, size=width)
            worst = abs(D).sum(1)
            ratio = np.array([1.0e-6, 0.01, 0.1, 0.3, 0.5, 0.8, 0.97, 0.9999, 1.0 - 1.0e-10])
            c = -(D @ m) - ratio * (worst - D @ m)
            for q in (
                probabilities(c, D, m, 0.0),
                np.ones(width) / width,
                rng.dirichlet(np.ones(width) * 2),
            ):
                n, t = inspect(c, D, m, q)
                checked += n
                endpoints += t
    assert endpoints > 0
    print(
        f"Verified {checked} row-law pairs including {endpoints} stakes at the upper search limit."
    )


if __name__ == "__main__":
    run()
