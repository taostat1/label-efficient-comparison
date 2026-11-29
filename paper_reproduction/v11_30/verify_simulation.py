"""Compare a fresh four-rule simulation with the 11.30 path records."""

import csv
from math import isclose
from pathlib import Path


HERE = Path(__file__).resolve().parent
RESEARCH = HERE / "multiple" / "experiments" / "shared_resource" / "lec_start_conditions_1129"


def read_paths(filename):
    paths = {}
    with filename.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            key = int(row["pool"]), int(row["path"]), float(row["g"]), row["arm"]
            if key in paths:
                raise ValueError(f"Duplicate path {key} in {filename}")
            paths[key] = row
    return paths


def main():
    actual = read_paths(RESEARCH / "retained_margin" / "four_rule_simulation.csv")
    expected = read_paths(HERE / "records" / "four_rule_simulation.csv")
    if actual.keys() != expected.keys():
        raise ValueError("Fresh and archived simulations have different path keys")
    for key, row in expected.items():
        for name in ("choice", "accepted", "total"):
            if int(actual[key][name]) != int(row[name]):
                raise ValueError(f"Different {name} at {key}")
        if not isclose(float(actual[key]["excess"]), float(row["excess"]), rel_tol=0, abs_tol=1e-10):
            raise ValueError(f"Different excess loss at {key}")
    print(f"Matched {len(expected)} fresh paths: decisions, purchases and excess losses.")


if __name__ == "__main__":
    main()
