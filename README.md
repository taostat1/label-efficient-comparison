# Label-Efficient Comparison of Shared Logistic Models with Finite-Sample Guarantees

[简体中文](README.zh-CN.md)

Which labels do two training rules need before we can choose between them? Label-Efficient Comparison (LEC) estimates their loss difference by sampling products of binary labels. It buys the missing factors of each product and reuses every answer. It fits the selected rule once the interval, including the approximation error, certifies the requested tolerance.

## Watch LEC choose which labels to buy

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/label-replay/label-purchases.png">
  <img src="docs/label-replay/label-purchases.gif" width="960" alt="Three weighted pairs buy two, one and zero new labels. A cumulative interval certifies a rule.">
</picture>

Follow the person label on image 850 across three draws from one ADE20K comparison. Amber marks a purchase and a teal outline marks a cache hit.

<details>
<summary>Read the replay at your own pace</summary>

| Draw | Labels requested | New purchases |
|---:|---|---:|
| 67 | person on image 850 and sky on image 2850 | 2 |
| 91 | road on image 144 and person on image 850 | 1 |
| 1,776–1,779 | Four consecutive draws add four products. | 2, 1, 2, 2 |
| 5,687 | person on image 850 and road on image 2911 | 0 |

At 4,096 draws the choice was still open. At 8,192 draws the upper endpoint was 0.00367 and LEC selected A at tolerance 0.005. It bought 11,896 labels during comparison and 379 for final training, for a total of 12,275. [Replay data](docs/label-replay/path.json) · [Experiment records](reproduction/records/two_rule_intervals.csv)

</details>

## Algorithms

| Algorithm | Quantity compared | Implementation |
|---|---|---|
| 1 · Fixed cross-validation | Loss on the same prespecified splits. If the query budget ends before a choice, complete exact CV through the label cache. | [Python API](src/whichlabels/api.py) · [Algorithm guide](docs/ALGORITHM.md) |
| 2 · Population risk | Expected test loss over fresh training samples of a fixed size. A betting interval accumulates evidence across samples. | [Population protocol](docs/POPULATION.md) · [Interval code](reproduction/population/intervals.py) |
| 3 · Several training rules | Choose one of `K > 2` rules within tolerance of the best, using either loss target. Pair comparisons share a label cache. | [Pair scheduler](reproduction/multiple/experiments/shared_resource/pair_scheduling/policies.py) · [Experiment entry points](reproduction/README.md#multiple-rules) |

## Try a comparison

From the repository root, use Python 3.10 or later.

```bash
python -m pip install -e ".[reproduce]"
python -m whichlabels.demo --relative-drop 0.005 --output demo_output
```

The demo runs fixed CV on synthetic data and compares LEC with active CV. Open `demo_output/summary.csv` for the choice and purchase count, and `demo_output/results.json` for the interval endpoints. The total includes labels acquired for final training.

To use the fixed-CV API on your own data, supply two feature arrays shaped `(objects, attributes, feature_width)`, a fixed split plan and a function that returns the requested binary answers. The two feature widths may differ.

```python
from whichlabels import LabelCache, compare, prepare_comparison

prepared = prepare_comparison(a, b, plan, penalty=0.5)
cache = LabelCache(a.shape[0], a.shape[1], acquire)
result = compare(prepared, cache, final_indices, relative_drop=0.005, delta=0.05, seed=42)
print(result["choice"], result["interval"], result["total_labels"])
```

Here `acquire(object_ids, attribute_ids)` returns one label per requested object–attribute pair. Specify the acceptable extra log loss directly with `tolerance` or the relative drop in geometric mean assigned probability with `relative_drop`. The [API guide](docs/ALGORITHM.md) gives the feature normalization and split requirements.

## Reproduce the paper

```bash
python reproduction/audit.py --output build/audit
python reproduction/tables.py --output build/tables
python reproduction/verify_simulation.py --rerun
```

The first command checks recorded intervals and decisions. The second rebuilds the numerical tables and Figure 3. The third runs the four-rule simulation from its seeds and checks each path against its recorded result. The [reproduction guide](reproduction/README.md) gives the data requirements for real-data refits. See the [results](docs/RESULTS.md) for the coverage and label-cost summaries.

The complete rerun starts by regenerating the feature projections, pools and splits. [End-to-end study runner](reproduction/studies/run.py) · [Matching design files](reproduction/records/designs.zip)

## Citation

*Label-Efficient Comparison of Shared Logistic Models with Finite-Sample Guarantees*. Manuscript, November 30, 2026.
