"""Rebuild all external controls from the real population panels.

The two local 0/1 attribute tables are required in the order of the archived
encoder outputs. They are read only by the simulator. Each method receives
the results of fits it has paid for and the answers to its own test queries.
Control policies share offline floating-point computations but never a ledger.
"""

import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
from pathlib import Path
from time import perf_counter
import csv, hashlib, argparse, math
import numpy as np
import torch
from feature_map import transform, ENC

torch.set_num_threads(1)
GRID = np.array([1e-5, 3e-5, 1e-4, 3e-4, 0.001, 0.003, 0.01, 0.1, 0.5, 1.0, 2.0])
M = len(GRID)
GUARD = 2.5e-5
P = 2048
N = 64
END = 4096
INPUTS = Path(".")
POOL = 0
METHODS = ("active_cv", "at", "ams", "active_cv_one", "at_one", "ams_one", "direct", "certificate")


def gridfit(x, y, grid=GRID):
    # Solve for b = X' alpha. Jacobian of p-y+lambda*N*alpha is D G + lambda*N I.
    # Work in row coordinates for the Newton step including duplicated training rows.
    B, N, f = x.shape
    m = len(grid)
    y = y.reshape(B, 1, N, 1)
    K = x @ x.mT
    km = K[:, None]
    gam = torch.as_tensor(grid, device=x.device, dtype=x.dtype).reshape(1, m, 1, 1) * N
    A = x.new_zeros((B, m, N, 1))
    T = A
    Ks = km.float()
    for it in range(21):
        p = torch.sigmoid(T)
        grad = p - y + gam * A
        if it >= 5:
            # row-by-row operator norm <= sqrt(N) for the whole design
            dist = (grad / gam).norm(dim=2) * math.sqrt(N)
            if float(dist.max()) < 1.0e-7:
                break
        D = (p * (1 - p)).clamp_min(1.0e-16)
        lhs = (
            Ks.expand(B, m, N, N).contiguous().clone()
            if m == 1
            else Ks.expand(B, m, N, N).contiguous()
        )
        lhs.diagonal(dim1=-2, dim2=-1).add_((gam / D).squeeze(-1).float())
        L, info = torch.linalg.cholesky_ex(lhs, check_errors=False)
        if int(info.max()):
            raise ArithmeticError("Cholesky failed")
        dx = torch.cholesky_solve((grad / D).float(), L).double()
        dz = km @ dx

        # A backtracking check in row coordinates.
        def f(a, t):
            return (torch.logaddexp(t, torch.zeros_like(t)) - y * t + 0.5 * gam * t * a).sum(
                dim=2, keepdim=True
            )

        val = f(A, T)
        descent = (dz * grad).sum(dim=2, keepdim=True)
        z = 1.0
        for j in range(15):
            bad = f(A - z * dx, T - z * dz) > val - 0.0001 * z * descent + 2.0e-12
            if not bad.any():
                break
            z = torch.where(bad, z / 2, z)
        A, T = A - z * dx, T - z * dz
    else:
        raise ArithmeticError(("Newton convergence", float(dist.max())))
    beta = A.squeeze(-1) @ x
    return beta, float(dist.max()), it


def proposals(z, prev):
    # Average over unordered pairs. The AMS expression uses monotonicity
    # of softplus(u) and of -softplus(-u). No hidden labels in these scores.
    n = z.shape[1]
    p = z.sigmoid()
    s = torch.logaddexp(z, torch.zeros_like(z))
    at = s.mean(1) - 0.5 * (
        (z * p).mean(1) + (z.sum(1) * p.sum(1) - (z * p).sum(1)) / (n * (n - 1))
    )
    z1, k = z.sort(dim=1)
    p1 = p.gather(1, k)
    s1 = s.gather(1, k)
    rank = torch.arange(n, device=z.device, dtype=z.dtype)[None, :, None]
    c = 2 * rank - (n - 1)
    cross = (p1 * c + 2 * p1.cumsum(1) - p1 - p1.sum(1, keepdim=True)) * 0.5
    ams = (s1 * c + (z1 - 2 * s1) * cross).sum(1)
    uncertainty = (z1 * c).sum(1) * torch.sqrt(torch.clamp(4 * prev * (1 - prev), min=0.01))
    mass = z1[:, -1] - z1[:, 0]

    def mix(x):
        x = x.clamp_min(1.0e-16)
        return 0.9 * x / x.sum(1, keepdim=True) + 0.1 * mass / mass.sum(1, keepdim=True).clamp_min(
            1.0e-18
        )

    q = torch.stack([mix(x) for x in [uncertainty, at, ams]])
    q /= q.sum(2, keepdim=True)
    return q


def designs(domain, panel, stream):
    with np.load(INPUTS / f"pop_{domain}{panel}.npz") as f:
        seed = int(f["seed"])
    rng = np.random.default_rng(seed + 1000 * (stream - 1) + 2)
    pos = np.random.default_rng([42, 1213, 45, panel, stream])
    for j in range(0, END, 16):
        tr = rng.choice(P, (16, N))
        test = rng.choice(512, 16)
        yield tr, np.column_stack([test, pos.choice(512, (16, 63))])


def uniforms(dom, panel, stream):
    bits = (
        [42, 1213, 371, panel, stream]
        if POOL == 0
        else [42, 1215, 371, POOL, int(dom == "image"), panel, stream]
    )
    draws = np.random.default_rng(bits).random((END, 8))
    return (
        [(POOL, stream, name) for name in METHODS],
        np.stack(
            [
                draws if i < 3 else np.repeat(draws.ravel()[:END, None], 8, axis=1)
                for i in range(len(METHODS))
            ],
            axis=1,
        ),
    )


def pos(rows, r):
    return (rows[..., None] * r + np.arange(r)).reshape(*rows.shape[:-1], -1)


def panel_loss(z, prev, k):
    z = z[:, : M * k]
    p = torch.as_tensor(prev, device=z.device).repeat(1, 64)
    q = proposals(z, p)
    ctr = torch.logaddexp(z * 0.5, -z * 0.5).mean(2)
    cap = ctr[:, :, None] - ctr[:, None, :] + torch.cdist(z, z, p=1) / (2 * z.size(2))
    return z.cpu().numpy(), q.cpu().numpy(), cap.cpu().numpy()


class Fitter:
    def __init__(self, dom, device):
        self.readout = []
        self.device = device
        radii = []
        for j in range(3):
            with np.load(INPUTS / (dom + "_pop.npz"), allow_pickle=False) as d:
                x = transform(d, dom, ENC[j])
            assert len(x) == P + 512 and np.linalg.norm(x, axis=-1).max() < 1 + 1.0e-12
            self.r = x.shape[1]
            a = x[P:]
            rmax = (
                math.sqrt(np.linalg.eigvalsh(a @ a.swapaxes(-1, -2) / self.r)[:, -1].max()) + 1.0e-9
            )
            radii.extend(rmax * np.sqrt(0.279 / GRID))
            self.readout.append(torch.as_tensor(x, device=device, dtype=torch.float64))
        v = np.tile(np.sqrt(0.279 / GRID), 3)
        v1 = np.asarray(radii)
        self.B = (
            np.minimum(
                np.maximum.outer(v, v),
                np.minimum(math.log(2) + v1[:, None], v1[:, None] + 0.5 * v1[None, :]),
            )
            + 2 * GUARD
        )
        self.high = 0.0

    @torch.no_grad()
    def score(self, tr, labels, panel, chunk):
        blocks = []
        for j in range(0, len(tr), chunk):
            ind = tr[j : j + chunk]
            rows = pos(panel[j : j + chunk], self.r)
            raw = torch.as_tensor(labels[ind].astype(float), device=self.device)
            parts = []
            ix = torch.as_tensor(rows, device=self.device)
            for feat in self.readout:
                x = feat[ind].flatten(1, 2)
                beta, err, _ = gridfit(x, raw)
                self.high = max(self.high, err)
                assert float((beta - beta.float()).norm(dim=-1).max()) < 1.1e-5
                # Reproduce the score precision after checking the coefficient displacement.
                b = beta.float().double().reshape(-1, feat.size(2))
                v = feat[P:].flatten(0, 1).mT.contiguous()
                z = (b @ v).reshape(len(ind), M, -1)
                parts.append(z.gather(2, ix[:, None].expand(-1, M, -1)))
            blocks.append(torch.cat(parts, 1))
        return torch.cat(blocks)


def whole(z, s, r, matrix, record, completion):
    # Either buy every attribute or continue until the remaining price is small.
    z = z[:, :r]
    indices = matrix[:r]
    if completion:
        w = (z[None, :, :] - z[:, None, :]) / (2 * r)
        free = ~record[indices].copy()
        R = np.abs(w[:, :, free]).sum(2)
        for j in np.argsort(-np.ptp(z, axis=0), kind="stable"):
            if R.max() <= 0.05 / 4:
                break
            if free[j]:
                record[indices[j]] = True
                R -= np.abs(w[:, :, j])
    else:
        record[indices] = True
        R = 0.0
    v = np.zeros(r)
    seen = record[indices]
    v[seen] = s[indices[seen]]
    L = np.logaddexp(0.5 * z, -0.5 * z).mean(1) - z @ v / (2 * r)
    return L[:, None] - L[None, :] + R


def weighted(z, probs, cap, rng, indices, s, record, active, types):
    mode = types % 3
    uniform = rng[active]
    sel = np.empty(uniform.shape, dtype=int)
    cdf = probs.cumsum(1)
    for j in range(3):
        subset = mode == j
        sel[subset] = np.searchsorted(cdf[j], uniform[subset], side="right").clip(
            0, len(indices) - 1
        )
    # One-query paths repeat the same position in the seven unused slots.
    picks = indices[sel]
    record[active[:, None], picks] = True
    y = s[picks] / (probs[mode[:, None], sel] * len(indices))
    delta = np.zeros((len(active), len(z), len(z)))
    count = np.where(types < 3, 8, 1)
    for j in range(8):
        h = np.flatnonzero(count > j)
        if len(h):
            x = z[:, sel[h, j]].T * y[h, j, None]
            delta[h] += np.maximum(0.0, x[:, :, None] - x[:, None, :])
    return cap - delta / count[:, None, None]


class Trials:
    def __init__(self, dom, panel, stream, k, f, y, reference):
        self.dom = dom
        self.panel = panel
        self.stream = stream
        self.k = k
        self.ref = reference
        self.keys, self.uniform = uniforms(dom, panel, stream)
        self.types = np.array([METHODS.index(m) for g, h, m in self.keys])
        self.tr = np.zeros(P, dtype=bool)
        self.r = f.r
        self.labels = 2 * y[P:].ravel().astype(float) - 1
        self.test = np.zeros((len(self.keys), len(self.labels)), dtype=bool)
        with np.load(INPUTS / f"pop_{dom}{panel}.npz") as p:
            self.tr[p["ids" + str(k)]] = True
            self.final = p["final"]
        self.pilot = int(self.tr.sum()) * f.r
        self.t = 0
        self.sel = np.arange(len(self.keys))
        n = k * M
        self.price = f.B[:n, :n]
        self.divisor = np.maximum(self.price + GUARD - 0.05, 1.0e-7)
        self.stop = math.log((n - 1) / 0.05)
        self.sum = np.zeros((len(self.keys), n, n))
        self.sq = np.zeros_like(self.sum)
        self.log = np.zeros_like(self.sum)
        self.passed = np.broadcast_to(np.eye(n, dtype=bool), self.sum.shape).copy()
        self.rows = []

    def step(self, tr, indices, z, prob, cap):
        if not len(self.sel):
            return
        self.tr[tr] = True
        kinds = self.types[self.sel]
        W = np.empty_like(self.log)
        sub = kinds < 6
        if sub.any():
            W[sub] = weighted(
                z,
                prob,
                cap,
                self.uniform[self.t],
                indices,
                self.labels,
                self.test,
                self.sel[sub],
                kinds[sub],
            )
        for a in np.flatnonzero(~sub):
            W[a] = whole(z, self.labels, self.r, indices, self.test[self.sel[a]], kinds[a] == 7)
        assert np.max(W - self.price) < 1.0e-6
        r = (0.05 - GUARD - W) / self.divisor
        stake = np.divide(
            self.sum, self.sq, out=np.full_like(self.sum, 0.95), where=self.sq > 0.0
        ).clip(0.002, 0.97)
        self.log += np.log1p(stake * r)
        self.passed |= self.log >= self.stop
        self.sum += r
        self.sq += r**2
        self.t += 1
        flags = self.passed.all(2)
        done = flags.any(1) | (self.t == END)
        if done.any():
            for a in np.flatnonzero(done):
                ix = self.sel[a]
                win = np.flatnonzero(flags[a])
                self.finish(ix, int(win[0]) if len(win) else -1)
            self.sel = self.sel[~done]
            for name in ["sum", "sq", "log", "passed"]:
                setattr(self, name, getattr(self, name)[~done])

    def finish(self, ix, choice):
        group, rep, method = self.keys[ix]
        post = self.tr.copy()
        if choice >= 0:
            post[self.final] = True
        v = int(self.test[ix].sum())
        b = int(self.tr.sum()) * self.r + v
        c = int(post.sum()) * self.r
        fingerprint = hashlib.sha256(np.packbits(np.r_[post, self.test[ix]]).tobytes()).hexdigest()
        self.rows.append(
            dict(
                domain=self.dom,
                pool=self.ref,
                panel=self.panel,
                stream=self.stream,
                k=self.k,
                method=method,
                steps=self.t,
                pilot=self.pilot,
                train=c,
                validation=v,
                before_final=b,
                extra_final=c + v - b,
                total=c + v,
                choice=choice,
                cache_digest=fingerprint,
            )
        )


def compare(dom, panel, stream, labels, f, chunk=4, stop_after=None):
    methods = [Trials(dom, panel, stream, k, f, labels, POOL) for k in (2, 3)]
    location = np.random.default_rng([42, 1215, 45, POOL, int(dom == "image"), panel, stream])
    for b, (tr, test) in enumerate(designs(dom, panel, stream)):
        if POOL:
            test[:, 1:] = location.integers(512, size=(16, 63))
        logits = f.score(tr, labels, test, chunk)
        trials = pos(test, f.r)
        for method in methods:
            if not len(method.sel):
                continue
            val, q, cap = panel_loss(logits, (labels[tr].sum(1) + 0.5) / (N + 1), method.k)
            for i, sample in enumerate(tr):
                method.step(sample, trials[i], val[i], q[:, i], cap[i])
        if all(not len(m.sel) for m in methods):
            break
        if stop_after and b + 1 >= stop_after:
            return None
    out = [item for method in methods for item in method.rows]
    assert len(out) == 16
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prepared", type=Path)
    p.add_argument("labels", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--domain", choices=["image", "text"], required=True)
    p.add_argument("--pool", type=int, choices=range(4), required=True)
    p.add_argument("--panel", type=int, choices=(1, 2), default=1)
    p.add_argument("--order", type=int, default=1)
    p.add_argument("--device", default="cpu")
    p.add_argument("--chunk", default=4, type=int)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    INPUTS, POOL = args.prepared, args.pool
    assert 1 <= args.order <= (2 if POOL else 3)
    truth = np.load(args.labels, allow_pickle=False)
    assert truth.shape == (2560, 6 if args.domain == "image" else 8)
    assert np.isin(truth, [0, 1]).all() and args.chunk > 0
    fit = Fitter(args.domain, args.device)
    results = compare(
        args.domain,
        args.panel,
        args.order,
        truth.astype("int8"),
        fit,
        args.chunk,
        stop_after=1 if args.smoke else None,
    )
    if results is not None:
        args.dest.parent.mkdir(exist_ok=True, parents=True)
        with args.dest.open("w", encoding="utf-8", newline="") as h:
            writer = csv.DictWriter(h, fieldnames=results[0])
            writer.writeheader()
            writer.writerows(results)
    print("Maximum gradient-based fit allowance", fit.high)
