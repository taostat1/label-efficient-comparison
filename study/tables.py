"""Rebuild the study tables from label counts alone, using only Python 3.10+.

Subscripts are sample standard deviations. Repeated orders of the same
plan or object pool are averaged first when the unit is the plan or pool.
"""

from pathlib import Path
from itertools import product
from statistics import mean, stdev, median
from collections import defaultdict, Counter
from argparse import ArgumentParser
import csv

DOMAINS = ("image", "text")
SETS = list(product(DOMAINS, (2, 3)))
NAME = {"image": "ADE20K", "text": "GoEmotions"}
MAIN = ("active_cv", "at", "ams", "certificate")
ONE = ("active_cv_one", "at_one", "ams_one")
NAMES = {
    "active_cv": "Active CV",
    "at": "AT",
    "ams": "AMS",
    "certificate": "Certificate",
    "active_cv_one": "Active CV 1",
    "at_one": "AT 1",
    "ams_one": "AMS 1",
    "direct": "Direct refits",
    "grid": "Direct grid",
    "weighted": "Weighted",
    "LEC": "LEC",
    "growth": "Growth",
    "uniform": "Uniform",
    "review": "One review",
    "renew": "Two reviews",
    "frozen": "No review",
}


def read(file):
    with file.open("r", encoding="utf-8", newline="") as h:
        data = list(csv.DictReader(h))
    for r in data:
        for key in list(r):
            if r[key] and key not in ("method", "group", "domain", "plan"):
                r[key] = float(r[key])
    return data


def agg(rr, key="total", unit=()):
    if not unit:
        return [r[key] for r in rr]
    temp = defaultdict(list)
    for r in rr:
        temp[tuple(r[k] for k in unit)].append(r[key])
    assert len(set(map(len, temp.values()))) == 1
    return [mean(y) for y in temp.values()]


def stat(rr, key="total", unit=()):
    v = agg(rr, key, unit)
    return mean(v)


def cell(rr, dec=0, key="total", unit=(), mark=False):
    v = agg(rr, key, unit)
    sd = stdev(v)
    num = r"\numsd{" + f"{mean(v):,.{dec}f}" + "}{" + f"{sd:,.{dec}f}" + "}"
    if mark and count(rr, "issued") < len(rr):
        num += r"$^{\dagger}$"
    return num


def count(rr, v):
    return sum(int(r[v] or 0) for r in rr)


def pick(rr, **spec):
    return [r for r in rr if all(r[k] == v for k, v in spec.items())]


def table(fn, contents):
    dest = DIR / f"results_{fn}.tex"

    def text(r):
        if isinstance(r, str):
            return r
        return " & ".join(str(a) for a in r) + r" \\"

    dest.write_text("\n".join(text(r) for r in contents) + "\n", encoding="utf-8")


def mark(group):
    return {m: pick(group, method=m) for m in sorted({r["method"] for r in group})}


def columns(rr, group):
    sub = pick(rr, group=group)
    return [mark(pick(sub, domain=d, k=k)) for d, k in SETS]


def ref(col):
    x = [m for m in MAIN + ONE + ("direct",) if m in col and count(col[m], "issued") == len(col[m])]
    return min(x, key=lambda m: stat(col[m]))


def saving(col):
    return 100 * (1 - stat(col["LEC"]) / stat(col[ref(col)]))


def wins(a, b):
    key = lambda r: (r["pool"], r["panel"], r["plan"], r["order"])
    A = {key(x): x["total"] for x in a}
    B = {key(x): x["total"] for x in b}
    assert A.keys() == B.keys() and len(A) == len(a) == len(b)
    return sum(A[j] < B[j] for j in A)


def real_results(R, group):
    cols = columns(R, group)
    new = group == "new_pop"
    ispop = group != "fixed"
    n = 12 if new else (6 if ispop else 24)
    unit = ("pool",) if new else ()
    assert all(len(w) == n for c in cols for w in c.values())

    def row(m):
        label = NAMES[m]
        if ispop and m in MAIN[:3]:
            label += " 8"
        if m == "weighted":
            label += " refits" if ispop else " validation"
        return [label] + [cell(c[m], int(not ispop), unit=unit, mark=True) for c in cols]

    out = [row(m) for m in MAIN]
    if ispop:
        out.extend(row(m) for m in ("direct",) + ONE)
    out.append(r"\midrule")
    if not new:
        out.extend([row("grid"), row("weighted")])
    out.append(row("LEC"))
    out.append([r"LEC saving in \%"] + [f"{saving(c):.1f}" for c in cols])
    out.append(["LEC cost lower"] + [str(wins(c["LEC"], c[ref(c)])) + "/" + str(n) for c in cols])
    table("data_" + group, out)
    rows = []
    tuning = []
    print("\n", group)
    for (d, k), c in zip(SETS, cols):
        m = ref(c)
        ctl = c[m]
        L = c["LEC"]
        assert count(L, "issued") == n or new
        print(
            d,
            k,
            "LEC",
            cell(L, int(not ispop), unit=unit),
            "issued/in",
            count(L, "issued"),
            count(L, "accepted"),
            "vs",
            m,
            round(stat(ctl), 2),
            "saving",
            round(saving(c), 2),
            "output",
            [(s, count(y, "issued")) for s, y in c.items() if count(y, "issued") < n],
        )
        if ispop:
            vals = [stat(w, j) for w in (L, ctl) for j in ("train", "validation")]
            rows.append(
                [NAME[d], k, NAMES[m]]
                + [
                    f"{v:,.0f}"
                    for v in vals + [vals[2] - vals[0], vals[1] - vals[3], stat(ctl) - stat(L)]
                ]
            )
        if not new:
            span = [r["eligible"] for r in L]
            u = [r["grid_stop"] - r["pilot_stop"] for r in L]
            assert min(u) >= 0 and all(r["opening"] + r["grid_stop"] == r["total"] for r in L)
            elig = (
                str(int(min(span)))
                if len(set(span)) == 1
                else str(int(min(span))) + "--" + str(int(max(span)))
            )
            tuning.append(
                [
                    NAME[d],
                    k,
                    elig,
                    f"{stat(L, 'opening'):,.0f}",
                    cell(L, 1, "pilot_stop"),
                    cell(L, 1, "grid_stop"),
                    f"{mean(u):,.1f}",
                    f"{sum(a > 0 for a in u)}/{n}",
                ]
            )
            print(
                "additional",
                mean(u),
                max(u),
                "penalty differs",
                len(L) - count(L, "pilot_match"),
                "excess",
                round(stat(L, "excess"), 6),
                max(r["excess"] for r in L),
            )
        if group == "fixed":
            print(
                "fixed components", stat(L, "train"), stat(L, "validation"), stat(ctl, "validation")
            )
        if new:
            print("by pool", agg(L, unit=unit), "extra", agg(L, "fallback", unit=unit))
    if new:
        concise = []
        for (d, k), c in zip(SETS, cols):
            m = ref(c)
            ctl, L = c[m], c["LEC"]
            ok = count(L, "issued")
            print("Full-panel reference successes", d, k, count(L, "accepted"), "of", ok)
            lab = NAMES[m] + (" 8" if m in MAIN[:3] else "")
            concise.append(
                [
                    NAME[d],
                    k,
                    lab,
                    cell(ctl, unit=unit),
                    cell(L, unit=unit),
                    f"${saving(c):.1f}$",
                    f"{wins(L, ctl)}/{n}",
                    f"{ok}/{n}",
                ]
            )
        table("fresh", concise)
    if ispop:
        table("ledger_" + group, rows)
    if tuning:
        table("price_" + group, tuning)


def diagnostics(R):
    c = columns(R, "fixed_order")
    out = [
        [NAMES[m]] + [cell(t[m], 1) for t in c]
        for m in ["uniform", "active_cv", "at", "ams", "LEC"]
    ]
    table("orders", out)
    for gr in ["fixed_nomination", "extra_pop", "extra_fixed"]:
        print(gr, [(m, [round(stat(t[m]), 1) for t in columns(R, gr)]) for m in columns(R, gr)[0]])
    unit = ("panel", "plan")
    out = []
    for (d, k), t in zip(SETS, columns(R, "plans")):
        b = ref(t)
        v = [cell(t[m], 1, unit=unit) for m in (b, "grid", "growth", "LEC")]
        out.append([NAME[d], k, NAMES[b]] + v + [f"{saving(t):.1f}"])
        print(
            "plans",
            d,
            k,
            b,
            round(saving(t), 2),
            "LEC maximum",
            max(agg(t["LEC"], unit=unit)),
            count(t["LEC"], "accepted"),
        )
    table("plans", out)


def simulation(R):
    S = pick(R, group="fixed")
    out = []
    for step, (k, ft, x) in enumerate(product([2, 3], [0, 4], [0.1, 0.6])):
        t = mark(pick(S, k=k, noise=x, strength=ft))
        assert all(len(a) == 40 for a in t.values())
        vals = [cell(t[m]) for m in ("grid",) + MAIN + ("LEC",)]
        if step == 4:
            out.append(r"\midrule")
        out.append([k, ft, f"{x:.1f}"[1:]] + vals)
    table("fixed", out)
    assert count(S, "accepted") == len(S)
    print(
        "sim fixed",
        [
            (m, round(stat(t), 3), min(r["eligible"] for r in t), count(t, "fallback"))
            for m, t in mark(S).items()
        ],
    )
    S = pick(R, group="population", delta=0.05, method="LEC")
    out = []
    for g in (0.01, 0.05, 0.1):
        V = pick(S, g=g)
        print("sim population", g, len(V), round(stat(V), 2), sum(r["eligible"] == 1 for r in V))
        for a in sorted({r["agreement"] for r in V}):
            b = pick(V, agreement=a)
            single = pick(b, eligible=1)
            both = [cell(pick(b, k=k), 1) for k in (2, 3)]
            out.append(
                [f"{g:.2f}"[1:], f"{a:.2f}"[1:]]
                + both
                + [
                    len(single),
                    sum(r["total"] < 2304 and r["accepted"] == 1 for r in single),
                    sum(r["total"] == 2304 for r in b),
                    len(b) - count(b, "accepted"),
                ]
            )
    assert len(out) == 9 and len(S) == 720
    table("pop", out)
    I = pick(R, group="mistakes")
    print("error columns", [(m, len(w), round(stat(w), 1)) for m, w in mark(I).items()])
    out = []
    for x in (0.002, 0.01, 0.03):
        t = mark(pick(I, flip=x))
        u = t["minimum"]
        print(x, [(m, round(stat(w), 3)) for m, w in t.items()])
        out.append(
            [f"{x:.3f}"[1:], cell(u, 1, "errors"), sum(v["errors"] <= 32 for v in u)]
            + [cell(t[m]) for m in ["within", "pooled", "minimum", "scalar"]]
            + [sum(v["total"] == 2304 for v in u)]
        )
    table("interact", out)


def reviews(R):
    out = []
    for g in (0.001, 0.005, 0.05):
        for lo, hi in [(81, 100), (101, 120), (121, 140)]:
            if lo == 81 and g == 0.05:
                continue
            t = mark([r for r in R if r["g"] == g and lo <= r["pool"] <= hi])
            assert all(len(v) == 160 for v in t.values())
            print(
                g,
                lo,
                [
                    (
                        m,
                        round(stat(v), 2),
                        count(v, "fallback"),
                        sum(bool(r["changed"]) for r in v),
                        160 - count(v, "accepted"),
                    )
                    for m, v in t.items()
                ],
            )
    for k, g in product([2, 3], [0.001, 0.005, 0.05]):
        w = [r for r in R if r["k"] == k and r["g"] == g and r["group"] == "tight"]
        h = mark(w)
        ext = min(MAIN, key=lambda m: stat(h[m]))
        assert set(Counter(r["pool"] for r in h["renew"]).values()) == {4}
        z = h["renew"]
        out.append(
            [k, f"{g:.3f}"[1:], NAMES[ext]]
            + [cell(h[m], unit=("pool",)) for m in (ext, "grid", "frozen", "review", "renew")]
            + [str(sum(r["changed"] > 0 for r in z)) + "/" + str(len(z)), count(z, "fallback")]
        )
    table("review", out)
    for g in (0.001, 0.005, 0.05):
        h = mark([r for r in R if r["g"] == g and r["group"] == "tight"])
        print(
            "tight",
            g,
            [
                (
                    m,
                    len(w),
                    round(stat(w), 2),
                    count(w, "fallback"),
                    len(w) - count(w, "nominee_ok") if m == "frozen" else None,
                )
                for m, w in h.items()
            ],
        )
    print("review at .05, original", stat(pick(R, group="fixed")))


def run(src, dest):
    global DIR
    DIR = dest
    DIR.mkdir(exist_ok=True, parents=True)
    original = read(src / "original.csv")
    for target in ("fixed", "pop"):
        real_results(original, target)
    diagnostics(original)
    simulation(read(src / "simulations.csv"))
    if (src / "reviews.csv").exists():
        reviews(read(src / "reviews.csv"))
    if (src / "new_pools.csv").exists():
        real_results(read(src / "new_pools.csv"), "new_pop")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.records, args.dest)
