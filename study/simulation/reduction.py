"""Reduce the output of a simulated signed training bound to one affine row."""

import math, hashlib, numpy as np
from functools import lru_cache

NAMES = ("Small", "Base", "Large")
P, N = 2048, 64


def address(tag):
    a, b, c = tag.split("_")
    return NAMES.index(a), int(b[1:]), 1 if c == "up" else -1


def signature(p, mask, filled):
    t = filled.astype("i1").tobytes() + mask.astype("int64").tobytes()
    if float(p["bend"]):
        t += str(("tangent", float(p["bend"]))).encode("ascii")
    if int(p["top"]):
        t += str(("edges", int(p["top"]), int(p["anchor"]), 1)).encode("ascii")
    label = (
        address(p["arm"]),
        int(p["loops"]),
        [int(i) for i in p["levels"].split()],
        int(p["seed"]),
        [[float(p["coef"]), float(p["power"])]],
    )
    return hashlib.sha256(t + str(label).encode("ascii")).hexdigest()


@lru_cache(maxsize=100)
def design_hash(seed, n):
    indices = np.random.default_rng([42, 1213, 6701, seed]).integers(P, size=(n, N), dtype=np.int64)
    return hashlib.sha256(indices.tobytes()).hexdigest()


def distributions(mask, r, M):
    capacity = np.bincount(mask // r, minlength=P)
    assert len(capacity) == P and capacity.max() <= r and len(np.unique(mask)) == len(mask)
    # Fill the largest objects first. Each object has equal sampling weight.
    remaining = M
    packed = np.zeros(P, dtype=int)
    for i in np.argsort(-capacity):
        packed[i] = min(remaining, capacity[i])
        remaining -= packed[i]
        if not remaining:
            break
    assert not remaining
    slot = np.bincount(packed, minlength=r + 1) / P
    other = np.ones(1)
    for _ in range(N - 1):
        other = np.convolve(other, slot)
    return other, np.convolve(other, slot)


def calculate(p, mask, filled, M, other, all_slots):
    assert p["sig"] == signature(p, mask, filled), p["arm"]
    with np.load(p["file"], allow_pickle=False) as z:
        assert z["sig"] == p["sig"] and tuple(z["arm"]) == address(p["arm"])
        count = int(z["n"])
        if z["analytic"]:
            assert count == -1 and -float(z["constant"]) >= 0.39 - 1.0e-8
            return float(z["constant"]), np.zeros(len(mask)), 0
        assert count == int(p["n"]) and z["T"] == design_hash(int(p["seed"]), count)
        assert int(z["k"]) == int(p["levels"].split()[-1])
        assert np.array_equal(z["terms"], [[float(p["coef"]), float(p["power"])]])
        assert float(z["cap"]) < float(z["K"]) and 0 <= int(z["failed"]) <= count
        if "pairs" in z:
            assert int(z["use_m"]) >= M and z["pairs"].shape[1] >= M
            terms = z["pairs"]
            assert np.all(terms[:, :-1] >= terms[:, 1:]) and np.min(terms) >= 0.0
            v = z["linear"][0] + terms[:, :M].sum(axis=1)
        else:
            v = z["fees"][0]
        assert v.shape == (len(mask),) and np.all(np.isfinite(v)) and np.min(v) >= -1.0e-12
        # Exponential inversion, the packed-count tail and the allowance
        # for interactions with the other n-1 slots.
        A = math.exp((math.log(0.006) + float(z["base"])) / count)
        k = int(z["k"])
        x = np.arange(len(all_slots))
        tail = min(float(all_slots @ np.maximum(0, x - i)) / (k + 1 - i) for i in range(k + 1))
        phi = 3 * float(p["coef"]) * (np.arange(len(other)) / 3.0) ** float(p["power"])
        extra = float(other @ phi) * N / P
        c = float(z["K"]) - A + (float(z["cap"]) + 1) * tail
        if "clip_bias" in z:
            c += float(z["clip_bias"])
        w = np.maximum(0.0, v * A / count) + extra
    return c, w, count
