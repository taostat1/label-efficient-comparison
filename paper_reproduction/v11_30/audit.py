"""Recompute the 11.30 interval and selection audits from the published paths."""

import argparse
import csv
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import mean


RECORDS = Path(__file__).resolve().parent / "records"
COMPARATORS = {"refit", "active_cv", "at", "ams", "certificate", "shared_refit"}
DESIGNS = {"image": "ADE20K 8 splits", "long": "ADE20K 32 splits", "text": "GoEmotions risk"}


def read_records(filename):
    with (RECORDS / filename).open(encoding="utf-8", newline="") as handle:
        yield from csv.DictReader(handle)


def two_rule_summary():
    groups = defaultdict(list)
    seen = set()
    for row in read_records("two_rule_intervals.csv"):
        target = row["target"]
        g = float(row["g"])
        key = target, row["dataset"], row["representation"], row["plan"], g
        path_id = key, row["pool"], row["path"]
        lower, upper, gap = (float(row[name]) for name in ("lower", "upper", "reference"))
        choice = row["choice"]
        if path_id in seen or lower > upper or not all(map(isfinite, (lower, upper, gap))):
            raise ValueError(f"Invalid interval record at {path_id}")
        if target not in {"fixed", "population"} or choice not in {"A", "B", "unresolved"}:
            raise ValueError(f"Unknown target or decision at {path_id}")
        seen.add(path_id)
        # Gap = loss(A) - loss(B). Either rule is acceptable at equality.
        qualified = (choice == "A" and gap <= g) or (choice == "B" and -gap <= g)
        groups[key].append((lower <= gap <= upper, choice != "unresolved", qualified, int(row["labels"])))

    summaries = []
    for (target, dataset, representation, plan, g), records in sorted(groups.items()):
        covered, selected, qualified, labels = zip(*records)
        summaries.append(dict(target=target, dataset=dataset, representation=representation,
                              plan=plan, g=g, paths=len(records), inside=sum(covered),
                              selected=sum(selected), within_g=sum(qualified), mean_labels=round(mean(labels), 2)))
    return summaries


def multi_rule_summary():
    costs = defaultdict(dict)
    for row in read_records("multi_rule_costs.csv"):
        key = row["case"], float(row["g"]), row["method"]
        path = int(row["pool"]), int(row["path"])
        if path in costs[key]:
            raise ValueError(f"Duplicate cost at {key}, {path}")
        costs[key][path] = int(row["labels"])

    groups = defaultdict(dict)
    for row in read_records("multi_rule_choices.csv"):
        case, g = row["case"], float(row["g"])
        path = int(row["pool"]), int(row["path"])
        k, eligible, selected = (int(row[name]) for name in ("rules", "eligible", "selected"))
        excess = float(row["excess"])
        labels = int(row["labels"])
        if path in groups[case, g] or labels != costs[case, g, "lec"][path]:
            raise ValueError(f"Choice and cost records disagree at {case}, {g}, {path}")
        if not (0 <= selected < k and 1 <= eligible <= k and isfinite(excess) and excess >= 0):
            raise ValueError(f"Invalid choice at {case}, {g}, {path}")
        groups[case, g][path] = excess <= g

    summaries = []
    for (case, g), records in sorted(groups.items()):
        expected = COMPARATORS if case != "text" else COMPARATORS - {"active_cv", "shared_refit"}
        by_method = {method: costs[case, g, method] for method in expected | {"lec"}}
        if any(paths.keys() != records.keys() for paths in by_method.values()):
            raise ValueError(f"Unmatched comparison paths at {case}, {g}")
        means = {method: mean(paths.values()) for method, paths in by_method.items()}
        best = min(expected, key=lambda method: (means[method], method))
        saving = 100 * (1 - means["lec"] / means[best])
        summaries.append(dict(design=DESIGNS[case], g=g, paths=len(records), within_g=sum(records.values()),
                              mean_labels=round(means["lec"], 2), comparator=best,
                              comparator_labels=round(means[best], 2), saving_pct=round(saving, 1)))
    return summaries


def write_summary(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="also write the design-level summaries as CSV files")
    args = parser.parse_args()
    pairs = two_rule_summary()
    multi = multi_rule_summary()
    for target, reference in (("fixed", "exact CV gaps"), ("population", "independent risk audit estimates")):
        rows = [r for r in pairs if r["target"] == target]
        paths = sum(r["paths"] for r in rows)
        inside = sum(r["inside"] for r in rows)
        selected = sum(r["selected"] for r in rows)
        qualified = sum(r["within_g"] for r in rows)
        print(f"{target}: intervals contained {inside}/{paths} {reference}; {qualified}/{selected} choices within g.")
    for row in multi:
        print("{design}, g={g}: {within_g}/{paths} choices within g; {mean_labels:,.1f} labels, "
              "{saving_pct:+.1f}% saved against {comparator}.".format(**row))
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        write_summary(args.output / "two_rule_summary.csv", pairs)
        write_summary(args.output / "multi_rule_summary.csv", multi)


if __name__ == "__main__":
    main()
