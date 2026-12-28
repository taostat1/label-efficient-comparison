"""Recompute LES 12.28 application results from anonymized paired splits."""

import argparse
import csv
import gzip
import statistics
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
STANDARDS = ("0.001", "0.005", "0.010")
SIZES = {"trials": 2000, "tasks_2048": 2048, "tasks_16384": 16384, "ade20k": 2000}
TABLES = {
    4: (("trials",), "full active_cv at ams fixed adaptive"),
    5: (("trials",), "ams_g les_g uniform ams_order adaptive"),
    6: (("trials",), "les_g les_1_5g les_2g cap adaptive"),
    7: (("trials",), "adaptive_1 adaptive"),
    8: (("tasks_2048",), "full active_cv at ams F020 fixedg original cluster matched_ams coverage"),
    9: (("tasks_16384",), "anchor information coverage"),
    10: (("tasks_16384",), "coverage_one coverage_several"),
    11: (("ade20k",), "fixed ams_order adaptive"),
}


def read_splits(study):
    n = SIZES[study]
    groups = {g: {} for g in STANDARDS}
    compressed = study.startswith("tasks_")
    opener = gzip.open if compressed else open
    path = HERE / (study + (".csv.gz" if compressed else ".csv"))
    with opener(path, "rt", newline="", encoding="ascii") as f:
        for row in csv.DictReader(f):
            g, i = row.pop("g"), int(row.pop("split"))
            if g not in groups or not 1 <= i <= n or i in groups[g]:
                raise ValueError(f"{study}: unexpected or duplicate split {i}, g={g}")
            values = {key: int(x) for key, x in row.items()}
            for key, x in values.items():
                if key.endswith("_labels"):
                    valid = 128 <= x <= values["full_labels"] < 5119
                elif key == "eligible":
                    valid = 1 <= x <= 33
                else:
                    valid = key.endswith("_ok") and x in (0, 1)
                if not valid:
                    raise ValueError(f"{study} split {i}, g={g}: invalid {key}={x}")
            groups[g][i] = values
    if any(len(group) != n for group in groups.values()):
        raise ValueError(f"{study}: expected {n} splits at each standard")
    for i in range(1, n + 1):
        rows = [groups[g][i] for g in STANDARDS]
        flags = [r["full_ok"] for r in rows]
        if len({r["full_labels"] for r in rows}) != 1 or flags != sorted(flags):
            raise ValueError(f"{study} split {i}: inconsistent full validation")
        if study == "ade20k" and rows[0]["full_labels"] != 3512:
            raise ValueError(f"{study} split {i}: inconsistent development size")
        if study == "tasks_16384":
            counts = [r["eligible"] for r in rows]
            if counts != sorted(counts):
                raise ValueError(f"{study} split {i}: decreasing eligibility count")
    return {g: [group[i] for i in range(1, n + 1)] for g, group in groups.items()}


def lower_pct(both, full_only, les_only, cutoff):
    """Invert the four-component mixture exactly at the displayed precision."""
    # At q = k / 10000 and v = j / 8 the factor is 1 + v*(X/q - Y).
    # Group equal factors by (X,Y) and clear denominators. Neither contributes 1.
    def passes(k):
        t = 8 * k
        numerator = sum(
            (t + j * (10000 - k)) ** both
            * (8 - j) ** full_only
            * (t + j * 10000) ** les_only
            for j in (1, 2, 4, 6)
        )
        denominator = 4 * t ** (both + les_only) * 8 ** full_only
        return numerator >= cutoff * denominator

    lo, hi = 0, 10001
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if passes(mid):
            lo = mid
        else:
            hi = mid
    return f"{lo / 100:.2f}"


def summarize(rows, table, method):
    if table == 10:
        # A retrospective grouping. Selection is already complete in these records.
        one = method == "coverage_one"
        rows = [r for r in rows if (r["eligible"] == 1) == one]
        method = "coverage"
    cost = [r[method + "_labels"] for r in rows]
    out = {
        "mean_labels": f"{statistics.mean(cost):.1f}",
        "sd_labels": f"{statistics.stdev(cost):.1f}",
    }
    if table == 5 or (table == 11 and method != "adaptive"):
        return out
    x = [r[method + "_ok"] for r in rows]
    y = [r["full_ok"] for r in rows]
    if table in (4, 8):
        out["success_pct"] = f"{100 * sum(x) / len(x):.2f}"
        return out
    if table in (9, 10, 11):
        out["successes"] = str(sum(x))
        out["full_successes"] = str(sum(y))
    if table == 10:
        out["panels"] = str(len(rows))
    out["relative_pct"] = f"{100 * sum(x) / sum(y):.2f}"
    if table == 9:
        # The six-component equal-weight and rectangle limits are in ../section4.
        out["both"] = str(sum(a * b for a, b in zip(x, y)))
    if table in (7, 11):
        both = sum(a * b for a, b in zip(x, y))
        full_only, les_only = sum(y) - both, sum(x) - both
        if table == 7:
            out.update(both=str(both), full_only=str(full_only), les_only=str(les_only))
        # Table 11 retains the original six-comparison cutoff.
        out["lower_pct"] = lower_pct(both, full_only, les_only, 120)
    return out


def check_trial_contrasts(rows):
    """Paired comparisons at g=.005 in the text following Tables 5 and 6."""
    ams = sum(r["ams_order_ok"] for r in rows)
    adaptive = sum(r["adaptive_ok"] for r in rows)
    wins = sum(r["adaptive_ok"] > r["les_2g_ok"] for r in rows)
    losses = sum(r["adaptive_ok"] < r["les_2g_ok"] for r in rows)
    if (ams, adaptive, wins, losses) != (1638, 1638, 208, 78):
        raise SystemExit("Trial comparisons at g=.005 disagree with the paper")


def check_task_contrasts(controls, tasks):
    """Verify the common prefix and the descriptive sensitivity in Section 6.2."""
    for g in STANDARDS:
        for i, prefix in enumerate(controls[g]):
            for key in ("full_labels", "full_ok", "coverage_labels", "coverage_ok"):
                if prefix[key] != tasks[g][i][key]:
                    raise ValueError(f"Nonmatching task prefix at {i + 1}, {g}, {key}")
    one = [r for r in tasks["0.010"] if r["eligible"] == 1]
    several = [r for r in tasks["0.010"] if r["eligible"] > 1]

    def surplus(group):
        return statistics.mean(r["coverage_ok"] - 0.95 * r["full_ok"] for r in group)

    # Changing the single-fit share only, solve the linear surplus equation.
    a, b = surplus(one), surplus(several)
    if not a < 0 < b or round(b / (b - a), 3) != 0.440:
        raise SystemExit("Task sensitivity at g=.010 disagrees with the paper")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", action="store_true", help="print the recomputed rows")
    args = parser.parse_args()
    studies = {}
    calculated = {}
    for table, (names, methods) in TABLES.items():
        for study in names:
            if study not in studies:
                studies[study] = read_splits(study)
            for g, rows in studies[study].items():
                for method in methods.split():
                    key = (table, study, g, method)
                    calculated[key] = summarize(rows, table, method)

    # The manuscript values are used only for comparison, after aggregation.
    result = []
    with (HERE / "published.csv").open(newline="", encoding="ascii") as f:
        reference = csv.DictReader(f)
        for row in reference:
            identity = {k: row.pop(k) for k in ("table", "study", "g", "method")}
            key = (int(identity["table"]), identity["study"], identity["g"], identity["method"])
            expected = {k: v for k, v in row.items() if v}
            actual = calculated.pop(key, None)
            if actual != expected:
                raise SystemExit(f"{key}: calculated {actual}, published {expected}")
            result.append({**identity, **actual})
    if calculated:
        raise SystemExit(f"Missing reference rows: {list(calculated)}")
    check_trial_contrasts(studies["trials"]["0.005"])
    check_task_contrasts(studies["tasks_2048"], studies["tasks_16384"])
    if args.csv:
        writer = csv.DictWriter(sys.stdout, fieldnames=reference.fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)
    else:
        print(f"Verified {len(result)} rows in Tables 4-11. Table 9 limits are checked in section4.")


if __name__ == "__main__":
    main()
