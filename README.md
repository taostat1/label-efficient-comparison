# Label-Efficient Comparison of Shared Logistic Models with Finite-Sample Guarantees

[简体中文](README.zh-CN.md)

Which labels do two training rules need before we can choose between them? Label-Efficient Comparison (LEC) estimates their loss difference by sampling products of binary labels. Within a batch, fitted coefficients from the paid training answers prioritize missing labels. Known answers are reused, and every unresolved product stays in the interval. It fits the selected rule once the interval, including the approximation error, certifies the requested tolerance.

## Watch LEC choose which labels to buy

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/label-replay/label-purchases.png">
  <img src="docs/label-replay/label-purchases.gif" width="960" alt="Three weighted pairs buy two, one and zero new labels. A cumulative interval certifies a rule.">
</picture>

Follow the person label on image 1301 in an ADE20K comparison. The cache scenes replay completed products in draw order. The last two inspections follow the actual purchase order and show why LEC stopped with some signs still unknown.

<details>
<summary>Read the replay at your own pace</summary>

| Draw | Label pair | New labels |
|---:|---|---:|
| 933 | person on image 1301, building on image 3622 | 2 |
| 1,283 | person on image 39, person on image 1301 | 1 |
| 2,824 | person on image 1301, car on image 2713 | 0 |

With 76 of 8,192 sampled signs still unknown, the interval for the loss of A minus the loss of B was [−0.00238, 0.00271]. Its lower endpoint exceeded −0.0025, so B was within tolerance. The run bought 11,733 labels for comparison and 392 more for final training, totaling 12,125. [Replay data](docs/label-replay/path.json) · [Experiment records](reproduction/records/two_rule_intervals.csv)

</details>

## Algorithms

| Algorithm | Quantity compared | Implementation |
|---|---|---|
| 1 · Fixed cross-validation | Loss on the same prespecified splits. If the query budget ends before a choice, complete exact CV through the label cache. | [Python API](src/whichlabels/api.py) · [Algorithm guide](docs/ALGORITHM.md) |
| 2 · Population risk | Expected test loss over fresh training samples of a fixed size. A betting interval accounts for unresolved signs in each block. | [Population protocol](docs/POPULATION.md) · [Batch interval code](src/whichlabels/_batch_buy.py) · [Study runner](reproduction/studies/run.py) |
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

prepared = prepare_comparison(a, b, plan, penalty=1.0)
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

*Label-Efficient Comparison of Shared Logistic Models with Finite-Sample Guarantees*. Manuscript, December 1, 2026.
