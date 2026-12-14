"""Build a private answer table from the official benchmark files.

Keep this table inside the query service. The comparison sees individual
signs from its callback. Reference evaluation reads the table separately.
"""

import argparse
import csv
from pathlib import Path
import numpy as np
import samples

EMOTIONS = (
    "admiration",
    "amusement",
    "anger",
    "approval",
    "curiosity",
    "gratitude",
    "joy",
    "sadness",
)


def image_answers(root, rows):
    from PIL import Image

    for i in rows:
        path = (
            root / "annotations" / "training" / f"ADE_train_{i + 1:08d}.png"
            if i < 20210
            else root / "annotations" / "validation" / f"ADE_val_{i - 20210 + 1:08d}.png"
        )
        with Image.open(path) as image:
            a = np.asarray(image)
        if a.ndim != 2 or not np.issubdtype(a.dtype, np.integer):
            raise ValueError("Expected a single channel with integer class indices")
        counts = np.bincount(a.ravel(), minlength=151)
        valid = int(counts[1:151].sum())
        if not valid:
            raise ValueError("An object without class annotations is outside the study samples")
        yield (counts[[2, 3, 5, 7, 13, 21]] * 100 >= valid).astype(np.int8)


def text_answers(root, rows):
    emotions = (root / "emotions.txt").read_text(encoding="utf8").splitlines()
    target = [emotions.index(name) for name in EMOTIONS]
    need = set(rows)
    found = {}
    index = 0
    for file, n in (("train", 43410), ("dev", 5426), ("test", 5427)):
        old = index
        with (root / (file + ".tsv")).open("r", encoding="utf8", newline="") as h:
            for _, raw, _ in csv.reader(h, delimiter="\t"):
                if index in need:
                    labs = set(map(int, raw.split(",")))
                    found[index] = [int(value in labs) for value in target]
                index += 1
        if index - old != n:
            raise ValueError("Incorrect TSV length")
    for pos in rows:
        yield found[pos]


def table(root, domain, rows):
    if domain not in ("image", "text"):
        raise ValueError("Use 'image' or 'text'")
    fn = image_answers if domain == "image" else text_answers
    return np.asarray(list(fn(Path(root), rows)), dtype=np.int8)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "root",
        type=Path,
        help="Local ADEChallengeData2016 directory or directory containing the GoEmotions TSV files",
    )
    p.add_argument("domain", choices=["image", "text"])
    p.add_argument("target", choices=["fixed", "population"])
    p.add_argument("number", type=int, help="Fixed plan 1 or 2, or population pool 0 through 3")
    p.add_argument("output", type=Path, help="Private .npy file, outside the checkout")
    a = p.parse_args()
    if (
        a.output.suffix != ".npy"
        or Path(__file__).resolve().parents[2] in a.output.resolve().parents
    ):
        p.error("Choose a .npy file outside the public repository")
    rows = samples.objects(a.domain, a.target, a.number)
    result = table(a.root, a.domain, rows)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("xb") as out:
        np.save(out, result, allow_pickle=False)
    print(f"Prepared {len(rows)} objects. Keep this table private.")


if __name__ == "__main__":
    main()
