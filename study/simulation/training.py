"""Rebuild the training-error bounds from a prepared, partially labeled panel.

Check the shape and meaning of all inputs in docs/POPULATION.md. The program
cannot access the held-out training answers. Order probabilities and evidence
are computed separately by whichlabels.audit_population.
"""

import argparse
import csv
import hashlib
import math
import time
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import torch
from feature_map import ENC, transform
from lec_training import Fast, GRID, Penalize, Link, Fchoose, improve, decide_plane
from reduction import address, signature, distributions, calculate, P, N
from whichlabels import audit_population


def load_panel(path, domain, device):
    r = 6 if domain == "image" else 8
    with np.load(path, allow_pickle=False) as inputs:
        signs, pred, error = [np.array(inputs[k], dtype=float) for k in ("paid", "pred", "err")]
        assert signs.shape == ((P + 512) * r,) and np.isin(signs, [-1, 0, 1]).all()
        assert np.all(signs[P * r :] != 0)
        keys = np.flatnonzero(signs == 0)
        assert len(keys) >= 108 and len(keys) == len(pred) == len(error)
        assert np.all(abs(pred) == 1) and np.all((error >= 0) & (error <= 1))
        maps = [transform(inputs, domain, k) for k in ENC]
    assert all(
        x.shape[:2] == (P + 512, r)
        and np.isfinite(x).all()
        and np.linalg.norm(x, axis=-1).max() <= 1.0 + 1.0e-13
        for x in maps
    )
    filled = signs.copy()
    filled[keys] = pred
    d = NS(P=P, n=N, r=r, q=np.arange(P, P + 512), keys=np.arange(P * r, (P + 512) * r), raw=maps)
    return NS(
        d=d,
        a=NS(s=signs),
        filled=filled,
        n=len(keys),
        train=keys,
        domain=domain,
        valid=np.empty(0, dtype=np.int64),
        device=device,
        err=error,
        pred=pred,
    )


def signed_loss(f, cfg, batch_size):
    op = address(cfg["arm"])
    enc, li, direction = op
    X = f.d.raw[enc][f.d.q].reshape(len(f.d.keys), -1)
    score = (f.a.s[f.d.keys] @ X) * (0.5 / len(X))
    low = math.log(2.0) - np.linalg.norm(score) * math.sqrt(0.279 / GRID[li]) - 1.0e-7
    if direction < 0 and low >= 0.39:
        return dict(n=-1, arm=np.array(op), analytic=1, constant=-low, k=0, failed=0)
    n = int(cfg["n"])
    draws = np.random.default_rng([42, 1213, 6701, int(cfg["seed"])]).integers(
        P, size=(n, N), dtype=np.int64
    )
    bat = Fast(f.d, f, enc, device=f.device)
    top, loops = int(cfg["top"]), int(cfg["loops"])
    tiers = list(map(int, cfg["levels"].split()))
    params = np.array([[float(cfg["coef"]), float(cfg["power"])]])
    if top:
        book = Link(f, op, tiers, params, top=top, anchor=int(cfg["anchor"]), max_m=100)
    else:
        book = Penalize(f, op, tiers, params)
    for start in range(0, n, batch_size):
        bat.data(draws[start : start + batch_size], [li]).work(li, direction, precision=2)
        if float(cfg["bend"]):
            decide_plane(bat, float(cfg["bend"]))
        prev = 0
        trials = []
        for level in tiers:
            item = Fchoose(bat, level, precision=2, refine=improve(loops) if loops else None)
            if top:
                trials.append(item)
            else:
                book.add(bat, item, level, prev)
            prev = level
        if top:
            book.feed(bat, trials)
    result = book.data()
    assert result.n == n and np.isfinite(result.base) and np.isfinite(result.fees).all()
    result.T = hashlib.sha256(draws.tobytes()).hexdigest()
    return dict(analytic=0, **vars(result))


def settings(path):
    with path.open(encoding="utf-8-sig") as h:
        rows = list(csv.DictReader(h))
    assert len(rows) in (22, 33)
    ids = [address(v["arm"]) for v in rows]
    assert {j * 11 + l for j, l, s in ids} == set(range(len(ids)))
    assert [s for j, l, s in ids] == [1] + [-1] * (len(ids) - 1)
    return rows


def compute(source, cfg, dest, *, domain, device="cpu", batch=4):
    """Use a new output directory for each panel and grid."""
    if batch < 1:
        raise ValueError("batch size must be positive")
    inputs = load_panel(source, domain, device)
    rows = settings(cfg)
    out = Path(dest)
    out.mkdir(parents=True, exist_ok=True)
    # A cached result must describe exactly the same inputs and settings.
    token = hashlib.sha256()
    for p in (Path(source), Path(cfg)):
        with p.open("rb") as h:
            for chunk in iter(lambda: h.read(2**20), b""):
                token.update(chunk)
    key = token.hexdigest()
    m0 = 33 if domain == "image" else 62
    other, full = distributions(inputs.train, inputs.d.r, m0)
    all_rows = []
    for p in rows:
        start = time.monotonic()
        address(p["arm"])
        p["sig"] = signature(p, inputs.train, inputs.filled)
        if not p["arm"].replace("_", "").isalnum():
            raise ValueError("invalid direction name")
        path = out / (p["arm"] + ".npz")
        if not path.exists():
            values = signed_loss(inputs, p, batch)
            temp = out / ("pending_" + path.name)
            np.savez_compressed(temp, key=key, sig=p["sig"], **values)
            temp.replace(path)
        with np.load(path, allow_pickle=False) as f:
            if str(f["key"]) != key:
                raise ValueError("the output directory belongs to another comparison")
        p["file"] = path
        res = calculate(p, inputs.train, inputs.filled, m0, other, full)
        all_rows.append(res)
        print(
            p["arm"], res[2], "simulations in", round(time.monotonic() - start, 2), "s", flush=True
        )

    j, l, _ = address(rows[0]["arm"])
    base, v, _ = all_rows[0]
    margin = np.array([base + c + 1.0e-7 for c, w, t in all_rows[1:]])
    price = np.stack([v + w for c, w, t in all_rows[1:]])
    np.savez_compressed(
        out / "rows.npz",
        margin=margin,
        price=price,
        m0=m0,
        nominee=11 * j + l,
        indices=inputs.train,
        pred=inputs.pred,
        err=inputs.err,
    )


def check(path, buy, rng):
    """Only buy(full_position) can reveal a previously hidden training sign."""
    with np.load(path, allow_pickle=False) as rows:
        ids = rows["indices"]
        out = audit_population(
            rows["pred"],
            rows["err"],
            rows["margin"],
            rows["price"],
            int(rows["m0"]),
            lambda i: buy(int(ids[i])),
            g=0.05,
            delta=0.05,
            design_levels=(0.006, 0.006),
            fallback_level=0.001,
            rng=rng,
        )
        return (int(rows["nominee"]) if out.passed else None), out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("settings", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--domain", choices=["image", "text"], required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch", type=int, default=4)
    opt = parser.parse_args()
    torch.set_num_threads(1)
    compute(
        opt.input, opt.settings, opt.output, domain=opt.domain, device=opt.device, batch=opt.batch
    )
