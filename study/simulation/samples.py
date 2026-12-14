"""Object positions and sample indices. No label file is needed here."""

import argparse
import csv
from pathlib import Path

import numpy as np

SAMPLES = Path(__file__).resolve().parents[1] / "settings" / "samples.csv"


def _fields(domain, target, number, panel=0):
    if domain not in ("image", "text"):
        raise ValueError("Use 'image' or 'text'")
    result = {}
    with SAMPLES.open(newline="", encoding="utf8") as inp:
        for row in csv.DictReader(inp):
            if (row["domain"], row["target"], int(row["number"]), int(row["panel"])) != (
                domain,
                target,
                number,
                panel,
            ):
                continue
            name = row["field"]
            if name in result:
                raise ValueError("Duplicate field")
            values = np.array([int(x) for x in row["indices"].split()], dtype=np.int64)
            if name == "seed":
                values = values.item()
            result[name] = values
    if not result:
        raise ValueError("Unknown sample")
    return result


def objects(domain, target, number):
    """Return the zero-based object row numbers in the order used for fitting."""
    return _fields(domain, target, number)["objects"]


def fixed(domain, number):
    """Return five training and validation sets and a final training set."""
    out = _fields(domain, "fixed", number)
    out.pop("objects")
    return out


def population(domain, number):
    """Return the two pilot and final-sample records in the study's pool order."""
    return [_fields(domain, "population", number, panel) for panel in (1, 2)]


def image_codes():
    raw = np.loadtxt(Path(__file__).with_name("image_signs.csv"), delimiter=",")
    if raw.shape != (6, 1024) or not np.isin(raw, (-1, 1)).all():
        raise ValueError("Image codes")
    return {
        tag + "_attr": raw[:, :size]
        for tag, size in zip(("small", "base", "large"), (384, 768, 1024))
    }


def check():
    image_codes()
    for domain, count in (("image", 22210), ("text", 54263)):
        prior = set()
        for j in (1, 2):
            s = objects(domain, "fixed", j)
            if (
                s.shape != (1024,)
                or min(s) < 0
                or max(s) >= count
                or len(set(s)) != 1024
                or prior.intersection(s)
            ):
                raise ValueError("Fixed objects")
            prior.update(s)
            z = fixed(domain, j)
            validation = []
            training = set()
            for t in range(5):
                train, test = z[f"train{t}"], z[f"test{t}"]
                validation.extend(test)
                training.update(train)
                if (
                    len(set(train)) != 32
                    or set(train).intersection(test)
                    or min(train) < 0
                    or max(train) >= 1024
                ):
                    raise ValueError("Training split")
            if (
                sorted(validation) != list(range(1024))
                or len(training) != 44
                or not set(z["final"]) <= training
            ):
                raise ValueError("Plan coverage")
        for j in range(4):
            s = objects(domain, "population", j)
            if s.shape != (2560,) or min(s) < 0 or max(s) >= count or len(set(s)) != 2560:
                raise ValueError("Population objects")
            if j and prior.intersection(s):
                raise ValueError("Additional pool overlaps a previous sample")
            prior.update(s)
            for panel in population(domain, j):
                if set(panel) != {"ids2", "ids3", "final", "seed"} or len(panel["final"]) != 64:
                    raise ValueError("Pilot layout")
                for field in ("ids2", "ids3", "final"):
                    if min(panel[field]) < 0 or max(panel[field]) >= 2048:
                        raise ValueError("Position outside the training pool")
    print("Checked four fixed plans, eight population samples and both pilots per sample.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--output", type=Path, help="Optionally export index arrays to an empty directory"
    )
    a = p.parse_args()
    check()
    if a.output is None:
        return
    if a.output.exists() and any(a.output.iterdir()):
        p.error("Choose an empty output directory")
    for domain in ("image", "text"):
        for plan in (1, 2):
            dest = a.output / "plans"
            dest.mkdir(parents=True, exist_ok=True)
            np.savez(
                dest / f"{domain}_plan{plan}.npz",
                objects=objects(domain, "fixed", plan),
                **fixed(domain, plan),
            )
        for j in range(4):
            dest = a.output / f"pool{j}"
            dest.mkdir(parents=True, exist_ok=True)
            np.save(dest / f"{domain}_objects.npy", objects(domain, "population", j))
            for i, panel in enumerate(population(domain, j), 1):
                np.savez(dest / f"pop_{domain}{i}.npz", **panel)


if __name__ == "__main__":
    main()
