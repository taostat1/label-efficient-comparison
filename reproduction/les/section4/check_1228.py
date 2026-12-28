"""Recalculate 12.28 confidence limits for Tables 9, 14 and 15."""
import csv
import gzip
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

if __package__:
    from .matched_1228 import check_matches
else:
    from matched_1228 import check_matches


HERE = Path(__file__).resolve().parent
RULES = ("anchor", "coverage", "information")
STAKES = np.array([1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 3 / 4])
COST_STAKES = np.r_[2. ** -np.arange(1, 16), .75, .875, 15 / 16, 31 / 32]
LEVEL9 = 18 / .05
LEVEL15 = (18 + 36) / .05
N = 5119
H = N - 128


def paired(n):
    """Load split outcomes. Integer arrays preserve signed differences."""
    table = defaultdict(lambda: defaultdict(list))
    path = HERE.parent / "results" / f"tasks_{n}.csv.gz"
    with gzip.open(path, "rt") as f:
        for row in csv.DictReader(f):
            k = round(1000 * float(row.pop("g")))
            for col, value in row.items():
                table[k][col].append(int(value))
    for data in table.values():
        if sorted(data["split"]) != list(range(1, n + 1)):
            raise ValueError(f"Missing or duplicated study in {path.name}")
    return {k: {col: np.array(x) for col, x in d.items()} for k, d in table.items()}


def frequencies():
    """Count paired successes at every endpoint and on every open interval."""
    groups = defaultdict(list)
    with gzip.open(HERE / "intervals_1228.csv.gz", "rt") as f:
        for k, name, *data in list(csv.reader(f))[1:]:
            groups[int(k), name].append(tuple(map(int, data)))
    out = {}
    for key, rows in groups.items():
        far, sl, sh, fl, fh, count = np.array(rows).T
        width = 2 * (max(sh.max(), fh.max()) + 1)

        def sweep(lo, hi):
            valid = (lo >= 0) & (hi >= lo)
            delta = np.zeros((2, width), dtype=int)
            np.add.at(delta, (far[valid], 2 * lo[valid]), count[valid])
            np.add.at(delta, (far[valid], 2 * hi[valid] + 1), -count[valid])
            return delta.cumsum(axis=1)[:, :-1]

        s = sweep(sl, sh)
        f = sweep(fl, fh)
        both = sweep(np.maximum(sl, fl), np.minimum(sh, fh))
        if count.sum() != 16384 or np.any(both > np.minimum(s, f)):
            raise ValueError(f"Inconsistent success counts for {key}")
        # Only three cells enter the product. Double failures contribute zero log.
        out[key] = np.stack((both, s - both, f - both), axis=-1)
    return out


def last_pass(test, lo=1, hi=20000):
    """Invert a decreasing test on the grid of proportions in basis points."""
    if not test(lo / 10000) or test(hi / 10000):
        raise ValueError("Limit outside search range")
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if test(mid / 10000):
            lo = mid
        else:
            hi = mid
    return lo


def success(counts, cutoff, stress):
    """Minimize the log mixture over study weights and task weights."""
    gammas = (1, 4) if stress else (1,)
    c = counts if stress else counts[:, :1]

    def passed(q):
        terms = [1 / q - 1, 1 / q, -1]
        for gamma in gammas:
            log_products = sum(c[i] @ np.log1p(np.outer(terms, w * STAKES))
                               for i, w in enumerate((1 / gamma, 1)))
            if np.logaddexp.reduce(log_products, axis=1).min() < math.log(cutoff * len(STAKES)):
                return False
        return True

    return last_pass(passed)


def upper_cost(difference):
    """Smallest passing upper endpoint in tenths of a training/validation label."""
    values, counts = np.unique(difference, return_counts=True)
    lo, hi = -10 * H, 10 * H - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        d = mid / 10
        ell = counts @ np.log1p(np.outer((d - values) / (H - d), COST_STAKES))
        if np.logaddexp.reduce(ell) >= math.log(LEVEL15 * len(COST_STAKES)):
            hi = mid
        else:
            lo = mid
    return hi / 10


def external(row, control):
    def passed(diff):
        ell = np.log1p(np.outer(diff, STAKES)).sum(axis=0)
        return np.logaddexp.reduce(ell) >= math.log(LEVEL9 * len(STAKES))

    def savings(s):
        return passed(((1 - s) * row[control + "_labels"] - row["coverage_labels"]) / N)

    def retention(q):
        return passed(row["coverage_ok"] / q - row[control + "_ok"])

    return last_pass(savings, hi=10000), last_pass(retention)


def check_limits():
    counts = frequencies()
    tasks = paired(16384)
    # Reported percentages in hundredths of a percentage point.
    main = {
        1: [(10132, 10132), (10181, 10181), (10226, 10226)],
        5: [(10526, 10493), (10604, 10519), (10613, 10566)],
        10: [(10838, 10837), (10808, 10807), (10824, 10824)],
    }
    joint = {
        1: [10088, 10139, 10183, -3.6, -5.0, -3519.6],
        5: [10454, 10480, 10527, -4.8, -5.9, -3586.3],
        10: [10808, 10778, 10795, -2.6, -3.7, -3641.0],
    }
    for k in (1, 5, 10):
        d = tasks[k]
        pairs, bounds = [], []
        for name in RULES:
            c = counts[k, name]
            both, s, f = c[:, 0].sum(axis=0)
            if both + s != d[name + "_ok"].sum() or both + f != d["full_ok"].sum():
                raise ValueError("Nominal and interval scores disagree")
            pairs.append((success(c, LEVEL9, False), success(c, LEVEL9, True)))
            bounds.append(success(c, LEVEL15, True))
        bounds.extend(upper_cost(d["anchor_labels"] - d[b + "_labels"])
                      for b in ("coverage", "information", "full"))
        print(f" 9   g={k/1000:.3f}  Lower/Mix (%)   " +
              "  ".join(f"{a/100:.2f}/{b/100:.2f}" for a, b in pairs))
        print(f"15b  g={k/1000:.3f}  Mix (%)  {[b/100 for b in bounds[:3]]}  "
              f"cost differences  {bounds[3:]}")
        if pairs != main[k] or bounds != joint[k]:
            raise ValueError(f"Table mismatch at g={k/1000}: {pairs}, {bounds}")

    controls = paired(2048)
    expected = {
        "active_cv": [7857, 7637, 7355, 9201, 9585, 9933],
        "at": [7804, 7437, 6884, 9123, 9501, 9979],
        "ams": [7730, 7320, 6721, 9240, 9584, 9897],
    }
    for name in expected:
        limits = [external(controls[k], name) for k in (1, 5, 10)]
        output = [a for a, b in limits] + [b for a, b in limits]
        print(f"15a  {name:10}  savings and relative success (%)  {[x/100 for x in output]}")
        if output != expected[name]:
            raise ValueError(f"External comparison mismatch for {name}")


if __name__ == "__main__":
    check_limits()
    check_matches()
