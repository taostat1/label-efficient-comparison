"""Optional, rebuild the anonymous verification inputs from the study records.

Run with two directory arguments. The first contains decisions.csv.gz, and the
second holds trial_4000.csv, task_old_4000.csv and task_A_16384.csv. The public
verification script uses the bundled outputs directly.
"""
import argparse
import csv
from collections import Counter, defaultdict
import gzip
from pathlib import Path

HERE = Path(__file__).resolve().parent
RULES = ("anchor", "information", "coverage")
MATCHES = {"trial": "trial_4000", "task": "task_old_4000", "A": "task_A_16384"}


def rows(archive):
    # Absolute endpoint values cancel from the minimum over the rectangle.
    # Preserve order, ties, both endpoints and all intervening open intervals.
    groups = defaultdict(Counter)
    with gzip.open(archive / "decisions.csv.gz", "rt", encoding="utf8") as stream:
        for line in csv.DictReader(stream):
            if line["name"] not in RULES:
                continue
            intervals = []
            for prefix, flag in (("s", "good"), ("f", "full_good")):
                lo = max(1., float(line[prefix + "lo"]))
                hi = min(4., float(line[prefix + "hi"]))
                if int(lo <= 1 <= hi) != int(line[flag]):
                    raise ValueError("Interval and nominal success disagree")
                intervals.extend((lo, hi) if lo <= hi else (None, None))
            groups[int(line["k"]), line["name"]][
                (int(line["far_panel"]), *intervals)
            ] += 1
    yield "k", "rule", "marked", "slo", "shi", "flo", "fhi", "count"
    for key, counts in sorted(groups.items()):
        cuts = {1., 4.}
        for group in counts:
            cuts.update(c for c in group[1:] if c is not None)
        ranks = {x: i for i, x in enumerate(sorted(cuts))}
        ranks[None] = -1
        data = [
            (marked, *(ranks[x] for x in limits), count)
            for (marked, *limits), count in counts.items()
        ]
        for entry in sorted(data):
            yield (*key, *entry)


def scores(folder):
    # Keep disagreement order for the predictable centering in Appendix C.3.
    yield "design", "different", "X", "Y", "sim_s", "sim_f"
    for name, source in MATCHES.items():
        with (folder / (source + ".csv")).open(encoding="utf8") as stream:
            for z in csv.DictReader(stream):
                different = int(z["S"] != z["F"])
                yield name, different, z["X"], z["Y"], (
                    z["sim_s"] if different else 0
                ), (z["sim_f"] if different else 0)


def save(name, records):
    with gzip.GzipFile(str(HERE / name), "wb", mtime=0) as out:
        for row in records:
            out.write((",".join(map(str, row)) + "\n").encode("ascii"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task_results", type=Path)
    parser.add_argument("matched_scores", type=Path)
    args = parser.parse_args()
    save("intervals_1228.csv.gz", rows(args.task_results))
    save("scores_1228.csv.gz", scores(args.matched_scores))
