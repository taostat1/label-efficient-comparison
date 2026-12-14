"""Map frozen encoder coordinates and attribute codes to row-normalized features."""

import numpy as np

ENC = ("small", "base", "large")


def transform(data, domain, key):
    h = data[key].astype(np.float64)
    h /= np.linalg.norm(h, axis=1, keepdims=True)
    N, d = h.shape
    code = data[key + "_attr"]
    r = len(code)
    c = h[:, None, :] * code if domain == "image" else np.sqrt(d) * h[:, None, :] * code
    b = np.broadcast_to(np.eye(r) * (0.25 if domain == "image" else 0.5), (N, r, r))
    Z = np.concatenate((c, b), axis=-1)
    Z /= np.maximum(1.0, np.linalg.norm(Z, axis=-1, keepdims=True))
    return Z
