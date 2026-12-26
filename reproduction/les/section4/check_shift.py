"""Check the common lower limits (Table 9) and the five calibration checks.
Run in the same way as check_order.py. Uses the saved half-line intersections,
the two selections and their test outcomes. Nothing here chooses a model.
"""

from check_order import read, portfolio, brentq, pd, np, log, Path
from scipy.stats import beta


def rectangle():
    tables = read("taskconfirm_intervals")
    ans = []
    for k, a in tables.groupby("k"):
        assert len(a) == 4000 and a.rep.is_unique and (a["cost"] <= a["full"]).all()
        assert (a["far_panel"] == (a["nfar"] >= 6)).all()
        lo, hi, lf, hf = [a[x].values[:, None] for x in ("slo", "shi", "flo", "fhi")]
        cells = np.linspace(1.0, 4.0, 121)
        left, right = cells[:-1][None, :], cells[1:][None, :]
        full_lo = np.maximum(left, lf)
        full_hi = np.minimum(right, hf)
        anyF = full_lo <= full_hi
        # For each study-cell, if any point is F only, it sets the minimum.
        # Otherwise the minimum is zero unless S succeeds throughout that cell.
        bad = anyF & ((full_lo < lo) | (full_hi > hi))
        allS = (lo <= left) & (hi >= right)
        L = np.where(bad, 0, allS).astype(int)
        H = np.where(bad, 1, allS & anyF).astype(int)
        A = a.far_panel.to_numpy().astype(int)
        # Tally the eight possible values of (A,L,H) in each cell.
        counts = np.stack(
            [((4 * A[:, None] + 2 * L + H) == c).sum(axis=0) for c in range(8)], axis=1
        )
        z = np.arange(8)

        def score(q):
            Z = ((z // 2) % 2) / q - (z % 2)
            weight = np.where(z < 4, 0.25, 1.0)
            return min(portfolio_cells(counts, Z), portfolio_cells(counts, Z * weight))

        limit = brentq(lambda q: score(q) - log(60.0), 0.00001, 1)
        for v in [1, 2, 4]:
            assert np.array_equal((lo[:, 0] <= v) & (v <= hi[:, 0]), a["S" + str(v)])
            assert np.array_equal((lf[:, 0] <= v) & (v <= hf[:, 0]), a["F" + str(v)])
        w = 1 + 3 * A
        ans.append(
            dict(
                g=k / 1000.0,
                n=len(a),
                cost=a.cost.mean(),
                sd=a.cost.std(),
                full=a.full.mean(),
                full_sd=a.full.std(),
                pF=a.F1.mean(),
                pS=a.S1.mean(),
                pF44=np.average(a.F4, weights=w),
                pS44=np.average(a.S4, weights=w),
                lower=limit,
                lower_down=np.floor(10000 * limit) / 10000,
            )
        )
    return pd.DataFrame(ans)


def portfolio_cells(counts, Z):
    from scipy.special import logsumexp

    logs = np.log1p(Z[:, None] * np.array([0.125, 0.25, 0.5, 0.75]))
    return (logsumexp(counts @ logs, axis=1) - log(4)).min()


def direction():
    d = read("dir_choices").merge(
        read("dir_grades"), on=["rep", "S"], validate="one_to_one"
    )
    f = read("dir_forecasts")
    assert len(d) == 6000 and d.rep.is_unique and (d.far_panel == (d.nfar >= 6)).all()
    ans = []
    for gamma, tau in [(1, 1), (4, 1), (1, 4), (2, 2), (4, 4)]:
        a = d.merge(f.query("mu==@tau"), on=["rep", "S"], validate="one_to_one")
        assert len(a) == 6000 and a["B"].eq(256).all()
        w = np.where(a.far_panel, 1.0, 1.0 / gamma)
        qC = (a.Both / a.B).values
        qD = ((a.OnlyS + a.OnlyF) / a.B).values
        qB = (a.OnlyF / a.B).values
        S = a["S" + str(tau)].to_numpy(float)
        F = a["F" + str(tau)].to_numpy(float)
        C = S * F
        D = np.abs(S - F)
        B = (1.0 - S) * F
        alpha = 0.05 / 15

        def odds_upper(C, D):
            return brentq(lambda x: portfolio(w * (x * C - D)) + log(alpha), 0.0, 10.0)

        dplus = odds_upper(qC, qD)
        bhat = (w @ qB) / (w @ qD)
        if gamma == 1:
            upper = beta.ppf(1.0 - alpha, D.sum() + 1, C.sum())
            dU = upper / (1.0 - upper)
            bU = beta.ppf(1.0 - alpha, B.sum() + 1, D.sum() - B.sum())
        else:
            dU = odds_upper(C, D)
            bU = brentq(
                lambda x: portfolio(w * (x * D - B) / (1.0 - x)) + log(alpha),
                0.0,
                0.999999,
            )
        bmax = min(1.0, (1 + 0.05 / dplus) / 1.95)
        low = brentq(lambda q: portfolio(w * (S / q - F)) - log(100), 0.0001, 1)
        ans.append(
            dict(
                gamma=gamma,
                tau=tau,
                cost=np.average(a.cost, weights=w),
                full=np.average(a.full, weights=w),
                both=int(C.sum()),
                only_S=int(S.sum() - C.sum()),
                only_F=int(B.sum()),
                dplus=dplus,
                dU=dU,
                bhat=bhat,
                bmax=bmax,
                bU=bU,
                errorU=bU - bhat,
                allowed=bmax - bhat,
                passed=dU <= dplus and bU <= bmax,
                ratio=(w @ S) / (w @ F),
                low=low,
            )
        )
    return pd.DataFrame(ans)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    for name, frame in [("rectangle", rectangle()), ("direction", direction())]:
        print(frame.round(7).to_string(index=False))
        frame.to_csv(root / (name + ".csv"), index=False)
