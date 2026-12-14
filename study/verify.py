"""Verify the public ledgers with the Python standard library.

This checks pairing, arithmetic and recorded crossings. The simulation
runner and interval checks rebuild their inputs separately from these bills.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from collections import Counter, defaultdict
from math import isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "records"
DOMAINS = {"text": 8, "image": 6}
TARGETS = {"fixed": 24, "pop": 6, "new_pop": 12}
CONTROLS = {"active_cv", "at", "ams", "certificate"}
EXTRA = {"direct", "active_cv_one", "at_one", "ams_one"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_hashes():
    expected = dict()
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        value, name = line.split("  ")
        require(name not in expected, f"Duplicate manifest entry {name}")
        expected[name] = value
    require(set(expected) == {p.name for p in ROOT.glob("*.csv")}, "Unexpected or missing ledger")
    for name, value in expected.items():
        data = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
        require(value == hashlib.sha256(data).hexdigest(), f"Checksum mismatch for {name}")
    print(f"Matched {len(expected)} ledger hashes.")


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def int_field(row, name):
    return int(float(row[name]))


def real(rows):
    pairs = defaultdict(lambda: defaultdict(set))
    for r in rows:
        k, domain, group = int(r["k"]), r["domain"], r["group"]
        key = (domain, k, int(r["pool"]), int(r["panel"]), r["plan"], int(r["order"]))
        require(k in (2, 3) and domain in DOMAINS, key)
        entries = pairs[group][r["method"]]
        require(key not in entries, f"Duplicate in {group}, {r['method']} {key}")
        entries.add(key)
        n, t, v, final, a, choice, accepted = (
            int(r[j])
            for j in ("total", "train", "validation", "final_extra", "issued", "choice", "accepted")
        )
        size = 1024 if group == "plans" or "fixed" in group else 2560
        require(n == t + v and 0 <= final <= t and v >= 0 and n <= size * DOMAINS[domain], key)
        require(a in (0, 1) and -1 <= choice < 11 * k and a == (choice >= 0), key)
        require(bool(r["excess"]) == bool(a), key)
        require(accepted == int(a and float(r["excess"]) <= 0.05 + 1.0e-10), key)
        if r["grid_stop"]:
            require(0 <= int(r["pilot_stop"]) <= int(r["grid_stop"]), key)
            require(int(r["opening"]) + int(r["grid_stop"]) == n, key)
    for group, methods in pairs.items():
        first = next(iter(methods.values()))
        require(all(w == first for w in methods.values()), f"Unpaired runs in {group}")
        if group in TARGETS:
            expected = CONTROLS | {"LEC"}
            if group != "fixed":
                expected |= EXTRA
            if group != "new_pop":
                expected |= {"grid", "weighted"}
            require(set(methods) == expected, group)
            cells = Counter(x[:2] for x in first)
            require(len(cells) == 4 and set(cells.values()) == {TARGETS[group]}, group)
    print(f"Checked {len(rows):,} real-data records across {len(pairs)} protocols.")


def simulations(name):
    rows = read(name)
    setups = defaultdict(set)
    for r in rows:
        key = tuple(
            r[j]
            for j in ("group", "k", "pool", "g", "delta", "noise", "strength", "agreement", "flip")
        )
        require(r["method"] not in setups[key], key)
        setups[key].add(r["method"])
        require(0 <= int(r["final_extra"]) <= int(r["total"]), key)
        require(int(r["accepted"]) == int(float(r["excess"]) <= float(r["g"]) + 1e-10), key)
        if r["opening"]:
            require(int_field(r, "opening") <= int(r["total"]), key)
        if r["changed"]:
            limit = 2 if r["method"] in ("renew", "grow_renew") else 1
            require(0 <= int_field(r, "changed") <= limit, key)
    for key, ms in setups.items():
        if key[0] == "tight":
            require(CONTROLS | {"grid", "frozen", "review", "renew"} <= ms, key)
        elif key[0] == "fixed":
            require(({"review"} if name == "reviews" else CONTROLS | {"grid", "LEC"}) <= ms, key)
    print(f"Checked {len(rows):,} records in {name}.csv.")


def independent(rows):
    risks = defaultdict(dict)
    for r in read("independent_losses"):
        a = int(r["combination"])
        key = (r["domain"], int(r["pool"]), int(r["k"]))
        require(a not in risks[key] and float(r["paired_se"]) >= 0, key)
        risks[key][a] = r
    require(len(risks) == 12, "Expected 2 domains x 3 pools x 2 grid sizes")
    for key, U in risks.items():
        require(set(U) == set(range(11 * key[2])), key)
        values = [float(U[i]["loss"]) for i in range(len(U))]
        best = min(values)
        for i, v in U.items():
            require(values[int(v["best"])] == best, key)
            require(isclose(float(v["excess"]), values[i] - best, abs_tol=2e-12), key)
            require(int(v["eligible"]) == sum(x - best <= 0.05 for x in values), key)
    pools = {(r["domain"], int(r["pool"])): r for r in read("pool_checks")}
    require(len(pools) == 6, "Expected six new object pools")
    for (d, j), u in pools.items():
        require(int(u["opening"]) + int(u["unpaid"]) == 2560 * DOMAINS[d], (d, j))
        require(
            all(int(u[c]) == 1 for c in ("same_purchases", "same_predictions", "same_nominees")),
            (d, j),
        )
    for r in rows:
        d, j, k = r["domain"], int(r["pool"]), int(r["k"])
        if int(r["issued"]):
            est = risks[d, j, k][int(r["choice"])]
            require(isclose(float(r["excess"]), float(est["excess"]), abs_tol=2e-12), (d, j, k))
        if r["method"] == "LEC":
            require(r["opening"] == pools[d, j]["opening"], (d, j, k))
            count = int(r["queries"])
            completion = int(r["completion_labels"])
            require(
                min(count, completion) >= 0
                and int(r["opening"]) + count + completion == int(r["total"]),
                r,
            )
            if not int(r["fallback"]):
                require(completion == 0 and 0 <= int(r["count_stop"]) <= count, r)
                require(-2 <= int(r["last"]) < 11 * k and int(r["last"]) != int(r["choice"]), r)
            if int(r["fallback"]) == 0:
                require(int(r["choice"]) == int(pools[d, j]["nominee" + str(k)]), (d, j, k))
    print("Matched every new issued choice to a separate reference estimate.")


def numerical(real_rows):
    check = read("outward_checked")
    require(
        len(check) == 528 and sum(int(x["distinct"]) for x in check) == 4576, "Assignment counts"
    )
    require(all(float(x["minimum_slack"]) >= 0 for x in check), "Invalid scalar upper bound")
    fixed = read("verified_fixed")
    require(
        len(fixed) == 660 and 2 * max(float(x["uniform_error"]) for x in fixed) < 2.5e-5,
        "Loss allowance",
    )
    key = lambda t, d, k, p, j, o: (t, d, int(k), int(p), int(j), int(o))

    # Independent replays cover the initial runs and two additional panels.
    def replayed(r):
        return (
            r["method"] == "LEC"
            and r["group"] in TARGETS
            and (
                r["group"] != "new_pop"
                or (r["domain"], int(r["pool"])) in {("text", 1), ("image", 2)}
            )
        )

    keys = {}
    for r in real_rows:
        if replayed(r):
            t = "fixed" if r["group"] == "fixed" else "pop"
            tag = key(t, r["domain"], r["k"], r["pool"], r["panel"], r["order"])
            if not int(r["fallback"] or 0):
                require(tag not in keys, tag)
                keys[tag] = int(r["total"]) - int(r["opening"]) - int(r["final_extra"])
    # An independent implementation received the observed prefix one answer at a time.
    expected = {}
    core = len(real_rows) == 4776
    for r in real_rows:
        if replayed(r):
            t = "fixed" if r["group"] == "fixed" else "pop"
            tag = key(t, r["domain"], r["k"], r["pool"], r["panel"], r["order"])
            expected[tag] = r
    api = 0
    for p in ROOT.glob("api_*.csv"):
        if core and p.stem != "api_0_all":
            continue
        for r in read(p.stem):
            tag = key(r["target"], r["domain"], r["k"], r["pool"], r["panel"], r["order"])
            v = expected.pop(tag)
            if int(r["nominee_pass"]):
                require(r["choice"] == v["choice"] and int(r["queries"]) == keys[tag], tag)
            else:
                require(v["fallback"] == "1", tag)
            require(r["opening"] == v["opening"], tag)
            api += 1
    require(not expected, "Missing decision replays")
    print(f"Matched {api:,} simulated online purchase paths to their published outcomes.")
    verified = 0
    for p in ROOT.glob("passes_*.csv"):
        if len(real_rows) == 4776 and p.stem != "passes_0_all":
            continue
        for r in read(p.stem):
            tag = key(r["target"], r["domain"], r["k"], r["pool"], r["panel"], r["stream"])
            require(keys.pop(tag, None) == int(r["queries"]), tag)
            count = int(r["deterministic"]) + int(r["evidence"])
            require(count > 0 and int(r["precision"]) >= 128, tag)
            if tag[0] == "fixed":
                require(count == 11 * tag[2] - 1, tag)
            verified += count
    require(not keys, f"Missing terminal checks {list(keys)[:5]}")
    print(f"Matched {verified:,} recorded row closures to their purchase paths.")


def inputs():
    for method, count, n in (("fixed", 4, 5), ("reference_2", 6, 2)):
        data = read("encoders_" + method)
        require(len(data) == count and all(int(r["n"]) == n for r in data), method)
        require(
            all(0 <= float(r["largest_change"]) < (1.0e-7 if n == 5 else 2.5e-5) for r in data),
            method,
        )
    corpora = read("corpus_check")
    targets = {
        (d, name, j)
        for d in DOMAINS
        for name, ids in (("fixed", (1, 2)), ("population", range(4)))
        for j in ids
    }
    require(
        len(corpora) == 12
        and {(r["domain"], r["target"], int(r["pool"])) for r in corpora} == targets,
        "Benchmark layout",
    )
    for r in corpora:
        n = 1024 if r["target"] == "fixed" else 2560
        require(
            int(r["labels"]) == n * DOMAINS[r["domain"]]
            and int(r["different"]) == 0
            and int(r["objects"]) == n,
            r,
        )
    print("Verified the corpus comparison records for four fixed plans and eight population pools.")
    for method, n in (("fixed", 8), ("text", 3)):
        rows = read("auxiliary_" + method)
        require(
            len(rows) == n
            and all(int(r["different"]) == 0 and 0 <= float(r["max_error"]) < 1.0e-6 for r in rows),
            method,
        )
        if method == "fixed":
            require(
                {(r["domain"], int(r["panel"]), int(r["k"])) for r in rows}
                == {(d, p, k) for d in DOMAINS for p in [1, 2] for k in [2, 3]},
                "Forecast plans",
            )
        else:
            require(
                {(r["domain"], int(r["pool"])) for r in rows} == {(method, j) for j in range(1, 4)},
                method,
            )
        for r in rows:
            size = 1024 if method == "fixed" else 2560
            total = size * (6 if r["domain"] == "image" else 8)
            require(int(r["paid"]) + int(r["unpaid"]) == total, r)
            if method != "fixed":
                require(
                    0 < int(r["initial"]) < int(r["first"]) < int(r["paid"])
                    and int(r["unpaid"]) == round(0.46 * total),
                    r,
                )
    print(
        "Verified eight fixed forecast records and the opening costs and signs on three additional text pools."
    )
    checks = read("native_actual")
    require(
        len(checks) == 4 and {r["domain"] for r in checks} == set(DOMAINS),
        "Real training calculations",
    )
    for r in checks:
        require(
            int(r["n"]) == 64
            and int(r["test_n"]) == 512
            and float(r["reference"]) <= float(r["intercept"]),
            r,
        )
    print("Verified recorded fitting discrepancies and four interval checks on full test panels.")


def run(core_only=False):
    check_hashes()
    base = read("original")
    require(len(base) == 4776 and len(read("simulations")) == 4880, "Core ledger sizes")
    real(base)
    simulations("simulations")
    if not core_only:
        more = read("new_pools")
        require(len(more) == 432, "New pool ledger size")
        real(more)
        independent(more)
        inputs()
        base += more
        simulations("reviews")
    numerical(base)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--core-only", action="store_true", help="check just the original plans and pools"
    )
    run(p.parse_args().core_only)
