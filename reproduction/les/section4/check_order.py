"""Rebuild the post-selection checks from the frozen CSV files; no fitting.
Run python check_order.py [directory of LES_12.26_Transfer_Results] from Python 3
with numpy, pandas and scipy. The published test uses 40 for each of two
endpoints within a plan. We also report the joint four-endpoint check (80).
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.optimize import brentq
from math import log

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent


def read(name):
    file = root / (name + ".csv.gz")
    return pd.read_csv(file if file.exists() else root / (name + ".csv"))


def portfolio(z):
    return logsumexp(
        np.log1p(np.asarray(z)[..., None] * np.array([0.125, 0.25, 0.5, 0.75])).sum(
            axis=-2
        ),
        axis=-1,
    ) - log(4.0)


def sets():
    a = read("new_grades").sort_values("rep")
    assert a["g"].eq(0.005).all() and len(a) == 4000 and a.rep.is_unique
    a.loc[a.applicable == 0, ["sim_s", "sim_f"]] = 0
    b = read("taskconfirm_intervals").query("k==5").sort_values("rep")
    c = read("taskconfirm_choices").query("k==5")
    b = b.merge(c, on=["rep", "k", "cost", "S", "v"], validate="one_to_one").rename(
        columns={"S1": "X", "F1": "Y"}
    )
    assert b.v.gt(0).all() and len(b) == 4000 and b.rep.is_unique
    return [("trials", a), ("tasks", b)]


def order(plan, d):
    r = 0.95
    diff = d.S != d.F
    n = len(d)
    assert (d.X[~diff] == d.Y[~diff]).all()
    u, v, X, Y = d.loc[diff, ["sim_s", "sim_f", "X", "Y"]].to_numpy().T
    a0 = d.X[~diff].sum()
    assert (20 * u >= 19 * v).all()
    m = len(u)
    cut = np.unique(np.r_[u, v, 0, 1025])
    W = (u >= cut[:, None]).astype(float) + r * (v < cut[:, None])
    M = W.sum(axis=1).min()
    D = r * m - M

    def keep(z, mass):
        _, idx, cnt = np.unique(z, return_inverse=True, return_counts=True)
        return np.clip((mass - np.r_[0, cnt.cumsum()[:-1]]) / cnt, 0, 1)[idx]

    A, B = keep(-u, M), keep(v, M / r)
    actual = (r * B @ Y - A @ X) / M
    allowed = ((1 - r) * a0 - D) / M
    rest = ((1 - A) @ X + r * (1 - B) @ (1 - Y)) / n
    gain = (d.X.sum() - r * d.Y.sum()) / n
    assert abs(gain - (allowed - actual) * M / n - rest) < 2.0e-13
    out = dict(
        plan=plan,
        n=n,
        I=m,
        s_S=d.X.sum(),
        s_F=d.Y.sum(),
        cost=d.cost.mean(),
        a0=a0 / n,
        D=D / n,
        M=M / n,
        matched_error=actual,
        allowance=allowed,
        score_bound=gain - rest,
        remainder=rest,
        surplus=gain,
    )

    def lower(e):
        zz = ((1 - e) * W - r) / r
        z = np.array([0.125, 0.25, 0.5, 0.75])
        v0 = a0 * np.log1p((1 - r) / r * z)
        return np.min(
            logsumexp(np.log1p(zz[..., None] * z).sum(axis=1) + v0, axis=1) - log(4)
        )

    c = (8 + np.r_[0.0, np.cumsum(X + Y)[:-1]]) / (16 + 2 * np.arange(m))
    # Unique binary tails, with the empty and the full selections.
    ia = np.unique(-u, return_inverse=True)[1]
    ib = np.unique(v, return_inverse=True)[1]

    # Fractional ties are allowed: concavity of log wealth in the two
    # fractions implies that extrema for the minimum occur at the corners.
    def prof(e, nocut=False):
        sx = X - c + e / 4
        fy = r * (c - Y + e / 4)
        lo = np.inf
        for w in W:
            z0 = np.log1p(e * w / 6)
            z1 = np.log1p((sx + e * w / 2) / 3)
            z2 = np.log1p((fy + e * w / 2) / 3)
            z3 = np.log1p((sx + fy + e * w / 2) / 3)
            mat = np.zeros((ia.max() + 2, ib.max() + 2))
            mat[0, 0] = z0.sum()
            mat[1:, 0] = np.bincount(ia, weights=z1 - z0)
            mat[0, 1:] = np.bincount(ib, weights=z2 - z0)
            np.add.at(mat, (ia + 1, ib + 1), z3 - z1 - z2 + z0)
            lo = min(lo, mat.cumsum(0).cumsum(1).min())
        return lo

    for thresh in [40, 80]:
        out[f"LB{thresh}"] = (
            np.floor(1e4 * brentq(lambda e: lower(e) - log(thresh), 0.0, 1.0)) / 1e4
        )
        out[f"UB{thresh}"] = (
            np.ceil(1e4 * brentq(lambda e: prof(e) - log(thresh), 0.0, 1.0)) / 1e4
        )
        assert (
            lower(out[f"LB{thresh}"])
            >= log(thresh)
            > lower(out[f"LB{thresh}"] + 0.0001)
        )
        assert (
            prof(out[f"UB{thresh}"]) >= log(thresh) > prof(out[f"UB{thresh}"] - 0.0001)
        )
    return out


if __name__ == "__main__":
    results = pd.DataFrame([order(name, d) for name, d in sets()])
    print(results.T.to_string())
    results.to_csv(Path(__file__).with_name("paired_bounds.csv"), index=False)
