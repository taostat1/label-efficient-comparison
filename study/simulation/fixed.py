"""Independent synthetic finite pools with correlated attribute labels."""

from support import *
from scipy.special import ndtr
from time import perf_counter
from functools import lru_cache


def fit(Z, sign):
    Z = Z.reshape(-1, Z.shape[-1])
    y = (1.0 + np.asarray(sign).ravel()) * 0.5
    assert len(y) == len(Z) and np.all((y == 1) | (y == 0))
    dim = Z.shape[1]
    ridge = GRID[:, None] * len(Z)
    theta = np.zeros((M, dim))
    for _ in range(45):
        u = theta @ Z.T
        p = expit(u)
        residual = (p - y) @ Z + ridge * theta
        gap = np.linalg.norm(residual, axis=1) / ridge[:, 0]
        if gap.max() < 1.0e-7:
            break
        J = (Z.T[None] * (p * (1 - p))[:, None, :]) @ Z + ridge[:, :, None] * np.eye(dim)
        dx = np.linalg.solve(J, residual[..., None])[..., 0]
        old = (np.logaddexp(0.0, u) - y * u).sum(1) + 0.5 * ridge[:, 0] * (theta**2).sum(1)
        for _ in range(20):
            trial = theta - dx
            v = trial @ Z.T
            new = (np.logaddexp(0.0, v) - y * v).sum(1) + 0.5 * ridge[:, 0] * (trial**2).sum(1)
            worse = new > old + 1.0e-12
            if not worse.any():
                break
            dx[worse] *= 0.5
        theta = trial
    else:
        raise ArithmeticError(float(gap.max()))
    return theta


def generate(index, noise, strength, N=2048):
    r = 4
    R = seed(11, index)
    U, V = R.choice([-0.5, 0.5], size=(2, N, 4))
    h = np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]])

    def expand(u):
        return np.concatenate(
            (h[None] * u[:, None], np.broadcast_to(np.eye(r), (N, r, r))), axis=2
        ) / np.sqrt(2.0)

    x = expand(U)
    y = expand((1.0 - noise) * U + noise * V)
    Z = [x, y, (x + y) / 2]
    pr = expit(x @ (strength * np.array([1.0, 0.5, -0.5, 0.25, 0.0, 0.0, 0.0, 0.0])))
    norm = np.sqrt(0.3) * R.normal(size=(N, 1)) + np.sqrt(0.7) * R.normal(size=(N, r))
    signs = (2 * (ndtr(norm) <= pr).astype(np.int8) - 1).ravel()
    folds = np.array_split(R.permutation(N), 5)
    tr = np.concatenate([v[:16] for v in folds])
    parts = [(np.setdiff1d(tr, test), test) for test in folds]
    final = R.permutation(tr)[:64]
    assert all(len(train) == 64 for train, test in parts)
    return NS(index=index, r=r, Z=Z, signs=signs, train=tr, parts=parts, final=final, N=N)


def fits(d):
    book = Book(d.signs, cols(d.train))
    c = np.zeros(3 * M)
    w = np.zeros((3 * M, d.N * d.r))
    for j, Z in enumerate(d.Z):
        q = slice(M * j, M * (j + 1))
        for tr, te in d.parts:
            trial = fit(Z[tr], book.s[cols(tr)])
            v = trial @ Z[te].reshape(-1, 8).T
            c[q] += (np.logaddexp(0.0, v) - v * 0.5).mean(1) / len(d.parts)
            w[q, cols(te)] = -v / (2.0 * v.shape[1] * len(d.parts))
    return c, w


def piloting(d):
    @lru_cache(None)
    def score(m):
        sub = d.final[:m]
        a = Book(d.signs, cols(sub))
        losses = np.zeros((2, 3, M))
        for r in range(2):
            order = seed(16, d.index, r).permutation(d.final)
            order = order[np.isin(order, sub)]
            for test in np.array_split(order, 5):
                train = np.setdiff1d(sub, test)
                for j, z in enumerate(d.Z):
                    trial = fit(z[train], a.s[cols(train)])
                    u = trial @ z[test].reshape(-1, 8).T
                    losses[r, j] += np.logaddexp(0.0, -u * a.s[cols(test)]).mean(1) * (
                        len(test) / m
                    )
        return losses

    def run(k, g):
        m = 10
        while True:
            loss = score(m)[:, :k]
            win = loss.mean((0, 1)).argmin()
            if abs(np.diff(loss.mean(1)[:, win])[0]) <= g / 2.0 or m == 64:
                break
            m = min(m * 2, 64)
        return np.argmin(loss.mean(0), axis=1), m

    return run
