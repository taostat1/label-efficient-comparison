"""Extract the illustrated draws from the projected ADE20K fixed-CV experiment."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from whichlabels import ArrayLabelProvider, LabelCache, compare, prepare_comparison


HERE = Path(__file__).resolve().parent
RECORDS = HERE.parents[1] / "reproduction" / "records" / "two_rule_intervals.csv"
ATTRIBUTES = ("building", "sky", "tree", "road", "person", "car")
def select_replay(pairs):
    """Follow a real person label from its first purchase to two later cache hits."""
    first = {}
    starts = {}
    middle = {}
    for n, two in enumerate(pairs, 1):
        pair = tuple(map(int, two))
        new = [key for key in pair if key not in first]
        for key in pair:
            first.setdefault(key, n)
        if len(new) == 2:
            for key in pair:
                if key % len(ATTRIBUTES) == ATTRIBUTES.index("person"):
                    starts[key] = (n, pair)
        elif len(new) == 1:
            old = next(k for k in pair if k not in new)
            if old in starts:
                middle.setdefault(old, (n, pair))
        else:
            for key in pair:
                if key not in middle: continue
                other = next(k for k in pair if k != key)
                n1,p1=starts[key]; n2,p2=middle[key]
                if first[other] <= n2+2 or first[other]+2 >= n: continue
                keys=set(p1+p2+pair)
                if len({k//6 for k in keys}) <= 4 and len({k%6 for k in keys}) <= 3:
                    return (n1,n2,n), range(first[other]-1,first[other]+3), key
    raise ValueError("No three linked purchases with an intervening four-draw window")


def extract(features, labels, schedule):
    with RECORDS.open(encoding="utf-8-sig", newline="") as handle:
        record, = (r for r in csv.DictReader(handle)
                   if r["dataset"] == "ADE20K" and r["representation"] == "projected"
                   and r["target"] == "fixed" and r["plan"] == "coverage"
                   and r["pool"] == "4" and r["path"] == "0" and float(r["g"]) == 0.0025)
    with np.load(schedule) as design:
        ids, train, test, final = (design[k] for k in ("pool_ids", "train", "test", "final"))
    with np.load(features) as public, np.load(labels) as oracle:
        np.testing.assert_array_equal(public["ids"], oracle["ids"])
        a, b = (public[k][ids].astype(float) for k in ("a", "other"))
        y = ((oracle["y"][ids] + 1) // 2).astype(np.int8)
    for z in (a, b):
        z /= np.maximum(1, np.linalg.norm(z, axis=-1, keepdims=True))

    seed, tolerance = int(record["seed"]), float(record["g"])
    prepared = prepare_comparison(a, b, list(zip(train, test)), penalty=1.0)
    cache = LabelCache(*y.shape, ArrayLabelProvider(y))
    result = compare(prepared, cache, final[0], tolerance=tolerance, delta=0.05,
                     inspections=[128 * 2**j for j in range(9)], seed=seed)
    np.testing.assert_allclose(result["interval"], [float(record[k]) for k in ("lower", "upper")],
                               atol=1e-10, rtol=0)
    assert result["choice"] == record["choice"] and result["total_labels"] == int(record["labels"])

    # The production routine batches purchases. Traverse the same term indices in
    # draw order to attribute each distinct label to its first request in the batch.
    rng = np.random.default_rng(seed)
    points = rng.random(result["draws"])
    cdf = prepared.proposal["cdf"]
    terms = np.searchsorted(cdf, points, side="right")
    pairs = np.column_stack([prepared.polynomial[side][terms] for side in ("left", "right")])
    complete_count = max(row["draws"] for row in result["history"] if row["unrevealed_draws"] == 0)
    terms, pairs = terms[:complete_count], pairs[:complete_count]
    illustrated, window, tracked = select_replay(pairs)
    first_draw, draws, consecutive = {}, [], []
    for n, term in enumerate(terms, 1):
        pair = [int(prepared.polynomial[side][term]) for side in ("left", "right")]
        for key in pair:
            first_draw.setdefault(key, n)
        if n in illustrated:
            draws.append({"n": n, "pair": pair})
        if n in window:
            consecutive.append({
                "n": n, "pair": pair,
                "values": [int(y.flat[key]) for key in pair],
                "first_draws": [first_draw[key] for key in pair],
                "total_labels": len(first_draw),
            })
    assert len(first_draw) == next(row["labels"] for row in result["history"] if row["draws"]==complete_count)

    # Include the small window of the cache actually drawn in the animation.
    width = len(ATTRIBUTES)
    images = list(dict.fromkeys(key // width + 1 for draw in draws for key in draw["pair"]))
    attrs = list(dict.fromkeys(key % width for draw in draws for key in draw["pair"]))
    visible = []
    for image in images:
        for col in attrs:
            key = (image - 1) * width + col
            if first_draw.get(key, result["draws"] + 1) <= illustrated[-1]:
                visible.append({"key": key, "image": image, "attribute": ATTRIBUTES[col],
                                "value": int(y[image - 1, col]), "first_draw": first_draw[key]})
    assert [sum(first_draw[key] == d["n"] for key in d["pair"]) for d in draws] == [2, 1, 0]
    # Magnify the actual neighborhood of the first illustrated draw on the CDF.
    n = draws[0]["n"]
    picked = terms[n - 1]
    boundaries = cdf[picked - 3:picked + 3]
    span = boundaries[-1] - boundaries[0]
    edges = (boundaries - boundaries[0]) / span
    point = (points[n - 1] - boundaries[0]) / span
    assert len(edges) == 6 and edges[2] <= point < edges[3]
    return {
        "dataset": "ADE20K", "representation": "projected", "plan": "full validation coverage",
        "presentation": "Cache panels replay completed products in draw order. Inspection panels use actual batch purchases.",
        "penalty": 1.0, "pool": 4, "path": 0, "seed": seed, "tolerance": tolerance,
        "image_indexing": "One-based positions in the sampled pool",
        "images": images, "attributes": [ATTRIBUTES[c] for c in attrs],
        "labels": visible, "draws": draws,
        "coordinate_attributes": ATTRIBUTES, "consecutive_draws": consecutive,
        "weighted_draw": {"edges": edges.tolist(), "point": float(point), "selected": 2},
        "inspections": [{k: row[k] for k in ("draws", "lower", "upper", "labels", "choice", "unrevealed_draws")}
                        for row in result["history"]],
        "comparison_labels": result["comparison_labels"], "final_new": result["new_final_training_labels"],
        "total_labels": result["total_labels"], "pool_labels": int(y.size), "tracked": tracked, "choice": result["choice"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("features", "labels", "schedule"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "path.json")
    args = parser.parse_args()
    data = extract(args.features, args.labels, args.schedule)
    args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
