import csv
from pathlib import Path


def read(fn):
    with Path(fn).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(fn, rows):
    with Path(fn).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
