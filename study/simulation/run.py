"""Regenerate the paper's simulated comparisons or one example from each design.

Run from the repository root. No private labels or network calls are used.
The reporting ledger is read only after decisions have been made.
"""

import argparse
import csv
from pathlib import Path
import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
from functools import lru_cache
from whichlabels import choose_fixed
import controls
import population
import interaction
from oof import predict
from fixed import generate, fits, piloting
from support import Book, M, GUARD, cols, seed, propose, summarized
from renominate import test

RECORDS = Path(__file__).resolve().parents[1] / "records"
CELLS = ((0.1, 0), (0.1, 4), (0.6, 0), (0.6, 4))


def fixed_paths(i, noise, strength):
    data = generate(i, noise, strength)
    C, W = fits(data)
    pilot = piloting(data)
    paid = cols(data.train)
    make_book = lambda: Book(data.signs, paid)
    known = make_book()
    free = np.flatnonzero(known.s == 0)
    main = i <= 80
    settings = (0.05,) if main else ((0.001, 0.005) if i <= 100 else (0.001, 0.005, 0.05))
    for k in (2, 3):
        c, w = C[: k * M], W[: k * M]
        mu = predict(data, k, c, w, known.s)
        base = c + w @ known.s
        scores = base + w[:, free] @ mu[free]
        h = int(np.argmin(scores))
        policies, av = controls.proposals(w, known.s, data.parts, data.r)
        for g in settings:
            _, num = pilot(k, g)
            meta = dict(
                target="fixed",
                pool=i,
                g=g,
                delta=0.05,
                k=k,
                noise=noise,
                strength=strength,
                pilot=num * 4,
            )

            def finish(method, book, first, chosen, bought, completed=False, **other):
                bill = book.close(cols(data.final))
                assert bill["extra_final"] == 0
                exact = c + w @ data.signs
                return summarized(
                    meta, method, bill, len(paid), bought, first, chosen, exact, completed, **other
                )

            schedules = [
                ("LEC" if main else "frozen", h, (), (1.0,)),
                ("review", h, (0.125,), (0.8, 0.2)),
            ]
            if not main:
                schedules.append(("renew", h, (0.125, 0.5), (0.8, 0.15, 0.05)))
            if i <= 100 or i > 120:
                alt = propose(base, w[:, free], mu[free], g)
                schedules.append(("growth", alt, (), (1.0,)))
                if not main:
                    schedules.append(("grow_renew", alt, (0.125, 0.5), (0.8, 0.15, 0.05)))
            for rule, first, marks, shares in schedules:
                book = make_book()
                out, q, full, _, path = test(
                    data, k, c, w, book, free, mu, first, g, "ensemble", marks, shares
                )
                if not marks and first == h and rule in ("LEC", "frozen"):
                    # Cross-check the released API against the independent simulation kernel.
                    fresh = make_book()
                    result = choose_fixed(
                        base,
                        w[:, free],
                        mu[free],
                        lambda idx: fresh.read(free[idx]),
                        g=g,
                        delta=0.05,
                        rng=seed(21, i, k),
                        fit_error=GUARD,
                    )
                    assert out == result.choice and fresh.count() == book.count()
                yield finish(rule, book, first, out, q, full, changes=len(path) - 1)
            for rule in ("grid", "active_cv", "at", "ams", "certificate"):
                book = make_book()
                if rule == "certificate":
                    first = out = controls.deterministic(c, w, free, book, g)
                else:
                    first, out = controls.run(
                        c,
                        w,
                        mu if rule == "grid" else av,
                        g,
                        0.05,
                        free,
                        book,
                        seed(21, i, k),
                        policies.get(rule),
                    )
                yield finish(rule, book, first, out, book.count() - len(paid))


def pop_paths(i, q):
    for stage in (True, False):
        values, _ = population.one_pool(i, q, once=stage)
        for r in values:
            if r["method"] in ("once", "uniform", "completion"):
                if r["method"] == "once":
                    r["method"] = "LEC"
                yield r


def mistakes(i, q, e):
    trials, checks = interaction.run(i, q, e, once=True)
    for row in checks:
        if row["inside"]:
            assert row["minimum"] >= row["true"] - 1.0e-9
    return trials


def key(group, r):
    return (
        group,
        int(r["pool"]),
        int(r["k"]),
        r["method"],
        *(
            float(r.get(name) or 0.0)
            for name in ("noise", "strength", "agreement", "flip", "g", "delta")
        ),
    )


@lru_cache(None)
def expected(name):
    data = {}
    with (RECORDS / (name + ".csv")).open(encoding="utf-8", newline="") as stream:
        for r in csv.DictReader(stream):
            tag = key(r["group"], r)
            assert tag not in data, tag
            data[tag] = r
    return data


def confirm(group, trials):
    n = 0
    for x in trials:
        source = "reviews" if group == "tight" or x["method"] == "review" else "simulations"
        tag = key(group, x)
        ref = expected(source)[tag]
        for a, b in (
            ("total", "total"),
            ("eligible", "eligible"),
            ("correct", "accepted"),
            ("extra_final", "final_extra"),
            ("changes", "changed"),
            ("errors", "errors"),
        ):
            if ref[b] != "":
                assert int(x[a]) == int(ref[b]), (tag, a, x[a], ref[b])
        assert abs(float(x["excess"]) - float(ref["excess"])) < 1.0e-7, tag
        n += 1
    print("Checked", n, group, "comparisons", flush=True)
    return n


def run(which):
    small = which == "smoke"
    count = 0
    if small or which in ("all", "fixed", "reviews"):
        for i in (
            [41, 81]
            if small
            else range(41 if which != "reviews" else 81, 81 if which == "fixed" else 141)
        ):
            for a, b in [CELLS[0]] if small else CELLS:
                count += confirm("fixed" if i <= 80 else "tight", list(fixed_paths(i, a, b)))
    if small or which in ("all", "population"):
        for i in [1] if small else range(1, 41):
            for q in [0.75] if small else (0.50, 0.75, 0.90):
                count += confirm("population", list(pop_paths(i, q)))
        for i in [1] if small else range(1, 21):
            for q in interaction.cases[:1] if small else interaction.cases:
                for e in interaction.mistakes[:1] if small else interaction.mistakes:
                    count += confirm("mistakes", mistakes(i, q, e))
    if which == "all":
        assert count == sum(len(expected(name)) for name in ("simulations", "reviews"))
    print("Verified", count, "simulated outcomes.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "which",
        nargs="?",
        default="smoke",
        choices=("smoke", "fixed", "reviews", "population", "all"),
    )
    run(cli.parse_args().which)
