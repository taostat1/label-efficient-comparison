"""Family-independent forecast update for a prepared fixed validation table."""

import numpy as np, numba
from sklearn.ensemble import ExtraTreesClassifier


@numba.njit(cache=True, nogil=True)
def boost(B, groups, initial, ids, target, rounds, lr, pen, group_pen):
    """Penalized logit offsets on the queried positions, using 32 quantile bins."""
    n, f = B.shape
    ng = groups.max() + 1
    score = initial.copy()
    G = np.zeros((f, 32))
    H = np.zeros((f, 32))
    gs = np.zeros(ng)
    hs = np.zeros(ng)
    for it in range(rounds):
        G[:] = 0.0
        H[:] = 0.0
        gs[:] = 0.0
        hs[:] = 0.0
        gsum = 0.0
        hsum = 0.0
        for j in ids:
            pr = 1.0 / (1.0 + np.exp(-score[j]))
            gg = 0.5 * (target[j] + 1.0) - pr
            hh = pr * (1 - pr)
            gsum += gg
            hsum += hh
            gs[groups[j]] += gg
            hs[groups[j]] += hh
            for k in range(f):
                t = B[j, k]
                G[k, t] += gg
                H[k, t] += hh
        if it % 10 == 0:
            for i in range(n):
                a = groups[i]
                score[i] += lr * gs[a] / (group_pen + hs[a])
        else:
            best = -1.0
            feat = 0
            cut = 0
            up = 0.0
            down = 0.0
            for k in range(f):
                gl = 0.0
                hl = 0.0
                for t in range(31):
                    gl += G[k, t]
                    hl += H[k, t]
                    gr = gsum - gl
                    hr = hsum - hl
                    gain = gl**2 / (hl + pen) + gr**2 / (hr + pen)
                    if gain > best:
                        best = gain
                        feat = k
                        cut = t
                        up = gl / (hl + pen)
                        down = gr / (hr + pen)
            for i in range(n):
                score[i] += lr * (up if B[i, feat] <= cut else down)
    return score


def tree(X, paid, n=48):
    v = np.flatnonzero(paid)
    y = paid[v]
    assert np.isin(y, [-1, 1]).all()
    if np.ptp(y) == 0:
        return np.full(len(X), y[0] * len(v) / (len(v) + 2))
    f = ExtraTreesClassifier(
        n_estimators=n, random_state=42, max_features="sqrt", n_jobs=1
    )
    f.fit(X[v], y)
    raw = f.predict_proba(X)[:, 1]
    return 2 * raw.clip(0.005, 0.995) - 1


def forecaster(m, opening, X, groups, orient, offset, feat, start, ix):
    pred = m.copy()
    at = opening
    unc = float(np.mean(1.0 - m**2))
    w = unc**5 / (unc**5 + (1.0 - unc) ** 5)

    def refresh(paid, left):
        nonlocal at, pred
        count = len(paid) - len(left)
        if count >= at:
            buf = start.copy()
            buf[ix] = paid * orient
            pred = tree(feat, buf, 48)[ix] * orient
            at = 2.0 * at + opening
        if not count:
            return np.tanh(offset[left] * 0.5) * orient[left]
        seen = np.flatnonzero(paid)
        adj = boost(X, groups, offset, seen, paid * orient, 44, 0.21, 4.0, 3.0)
        f0 = np.tanh(0.5 * adj[left]).clip(-0.995, 0.995) * orient[left]
        if count < opening:
            return f0
        f = np.tanh(1.24 * np.arctanh(pred[left])).clip(-0.995, 0.995)
        return (1.0 - w) * f0 + w * f

    return refresh


def build_forecaster(v):
    return forecaster(
        v["m"],
        int(v["opening"]),
        v["X"].astype(np.int32),
        v["groups"],
        v["orient"],
        v["offset"],
        v["feat"],
        v["start"],
        v["ix"],
    )
