# Auxiliary label predictions

[Reproduction guide](../../docs/REPRODUCING.md) · [Training bounds](../../docs/POPULATION.md) · [Source](auxiliary.py)

Prepare the predictors separately from the comparisons. The fixed plan needs a mean sign for each validation position that remains unobserved. A population comparison starts with a predicted sign and an estimated error probability for each remaining training position. Both use one shared table. The comparison checks its own proposal against the full grid.

## Samples and answer sources

The [sample reader](samples.py) returns zero-based row indices in the public benchmark files. Use `objects("image", "fixed", 1)` for the first image plan and `objects("text", "population", 3)` for the third additional text pool. Pool zero is the initial population sample. The three replication samples have no objects in common with one another or with the initial fixed and population samples from that corpus.

- For ADE20K, put the 20,210 training images before the 2,000 validation images in ADEChallengeData2016. Use filename number order within each split and retain all entries when indexing. Class values 2, 3, 5, 7, 13 and 21 correspond to the six attributes below. The answer is positive if the class covers at least 1% of pixels whose mask value lies between 1 and 150. Void pixels are excluded from the denominator.
- For GoEmotions, concatenate the original train, development and test TSV files in that order, preserving row order. An attribute is present when its index in `emotions.txt` is among the row's comma-separated emotion indices.

Use `fixed(domain, plan)` to obtain the split indices and final sample, or `population(domain, pool)` to obtain the two pilot and final-sample records. Indices inside these records refer to the ordered sample. They may repeat across draws. Only the answer source may read the annotation columns or masks.

[answers.py](answers.py) reconstructs a private binary table for either target. Run this example from the repository root with the source data on your machine.

```sh
python study/simulation/answers.py /path/to/ADEChallengeData2016 image population 1 ../private/pool1/image.npy
python study/simulation/answers.py /path/to/goemotions/data text fixed 2 ../private/text_plan2.npy
```

Use `2 * int(table.flat[i]) - 1` inside the purchase callback to return a sign. Compute the independent evaluation only after the comparison. The [corpus check](../records/corpus_check.csv) compares the private tables reconstructed in this way with the arrays used in the original runs.

## Object and attribute arrays

Keep all files in the same object order. The three keys `small`, `base` and `large` contain unit vectors of lengths 384, 768 and 1,024. The corresponding keys ending in `_attr` contain one code per attribute and have the same column counts. The matrices use the feature transformation in [feature_map.py](feature_map.py).

- Images use the average of the DINOv2 patch coordinates for each RGB image resized to 224 by 224 pixels. Normalize the average to unit length. The rows of [image_signs.csv](image_signs.csv) are for building, sky, tree, road, person and car, in that order. Read the first 384, 768 or 1,024 columns as needed. These are the public codes used in the study.
- Texts use the first token from BGE English v1.5 at each size, normalized to unit length. The codes use the same encoder on `This text expresses {emotion}.` with the emotion names in `auxiliary.ATTRS`. Truncate the inputs at 128 tokens.

One integer indexes an object–attribute pair. For zero-based indices it is `object * r + attribute` with `r = 6` or `8`. A paid answer is a sign, either −1 or +1. Zero denotes an unpaid position. The answer source and the arrays used for prediction must stay separate.

## Fixed plans

Run the snippets from this directory. Use 1,024 objects and five pairs of index vectors corresponding to the five training and validation sets. Write `paid` as a flat array after buying the pilot and the union of all training sets. Positions in the union must have real answers even when they also occur in a validation set.

```python
import numpy as np
import auxiliary

with np.load("image_plan1.npz", allow_pickle=False) as archive:
    data = dict(archive)
data["aux"] = auxiliary.fixed_forecasts(data, "image", k=2)
assert len(data["aux"]) == np.count_nonzero(data["paid"] == 0)
np.savez("image_fixed1.npz", **data)
```

Use the resulting file with [encoders.py](encoders.py) in fixed mode. Recompute `aux` when changing the number of encoders. Text plans take the keyword argument `language` specified below. Image plans only require the global feature vectors. The predicted means correspond to unpaid indices in increasing order. A training label reused in validation contributes its actual sign.

## Population comparisons

Place the 2,048 training objects before the 512 test objects. Each of the two panel records contains object indices `ids2` and `ids3` from the pilots and `final` from the final draw. Each distinct position is charged once, including overlaps between the pilots and final samples. A callback `buy` must return the real sign for one requested position. Use a callback that rejects a repeated request to check the ledger.

```python
from pathlib import Path
import numpy as np
import auxiliary

def read(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)

def prepare_image(folder, buy):
    root = Path(folder)
    data = read(root / "image_features.npz")
    panels = [read(root / f"pop_image{j}.npz") for j in (1, 2)]
    opening = auxiliary.opening_forecasts(
        data, "image", panels, buy,
        spatial=np.load(root / "spatial.npy", mmap_mode="r"),
        patches=np.load(root / "patches.npy", mmap_mode="r"),
    )
    np.savez(root / "image_pop.npz", **data, **opening)
    return opening["counts"]
```

The three counts are cumulative. They record the initial labels, the first uncertainty pass and the final opening cost. The image predictor also uses 180 random training objects. The first uncertainty pass reveals 21% of remaining image positions or 27% of text positions. The second leaves 7,066 image or 9,421 text signs to check. The two grid sizes share this opening. Each run charges all of it. Pass `pass_hook=log` for a function `log(stage, paid, scores)` that inspects copies of the ledger and scores before each uncertainty pass.

### Image predictors

The two predictors use DINOv2 Base patch tokens from the same images. For the study use CUDA with PyTorch. Convert images to RGB, divide the pixels by 255, then normalize the channels with means 0.485, 0.456, 0.406 and standard deviations 0.229, 0.224, 0.225. Exclude the first token and pool each spatial channel in row-major order.

| Array | Resize | Patch grid | Average pooling | Stored shape |
| --- | --- | --- | --- | --- |
| `spatial` | 224, bilinear | 16 × 16 | 4 × 4, stride 2 | 2,560 × 49 × 768 |
| `patches` | 448, bicubic | 32 × 32 | 2 × 2, stride 2 | 2,560 × 256 × 768 |

The first pass uses mixed precision. The second uses a half-precision encoder. Average the patch tokens in single precision and store both arrays in half precision. Preserve the object order when reading from a cache.

### Text predictors

Use `opening_forecasts(data, "text", panels, buy, language=language)`. Both comparisons use a dictionary `language` with five fields.

| Field | Contents |
| --- | --- |
| `comments` | Ordered raw comment strings |
| `small_templates`, `base_templates` | Corresponding normalized BGE first tokens for every string returned by `auxiliary.phrases()`, indexed by emotion, phrase and coordinate |
| `small_nli`, `base_nli` | Three class logits from the corresponding DeBERTa v3 NLI cross-encoder, indexed by object, emotion, class and statement |

For each size use `cross-encoder/nli-deberta-v3-small` or `cross-encoder/nli-deberta-v3-base`. Pair each comment with the four hypotheses for each emotion in `auxiliary.ENTAILMENT`. Use paired truncation at 128 tokens. Preserve the three raw logits with entailment in column one, counting from zero. The resulting array has shape `(N, 8, 3, 4)`. The study used bfloat16 autocasting and stored single-precision logits.

## Checks on the published records

The [fixed records](../records/auxiliary_fixed.csv) compare predicted sign means in eight plan and grid settings. The [text records](../records/auxiliary_text.csv) compare acquisition masks, signs and estimated error probabilities on the three additional text pools. The replay supplied answers only at positions on the original bill. A request outside this set or a second request for any position failed the check.

These checks start from the stored feature arrays. Changing model weights, precision or batching during extraction can alter close rankings. For a new extraction, recompute the proposal and the training bounds from its own paid set before the audit.
