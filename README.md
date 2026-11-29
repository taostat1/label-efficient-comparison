# Label-Efficient Comparison of Shared Logistic Models with Finite-Sample Guarantees

Label-Efficient Comparison (LEC) chooses a training rule before all object–attribute labels are known. It samples weighted label products, buys their missing factors, and reuses each answer. At each inspection the decision interval includes both sampling uncertainty and the current prediction approximation bound. Final training uses the same label cache.

## Algorithms in the 11.30 manuscript

| Algorithm | Decision | Code |
|---|---|---|
| 1 · Fixed cross-validation | Compare two rules on specified splits with exact binomial limits. An unresolved comparison completes CV. | [Installable `whichlabels.compare` API](src/whichlabels/api.py) · [algorithm guide](docs/ALGORITHM.md) |
| 2 · Population risk | Compare expected test losses over random training sets. A bounded-mean betting interval accumulates the block contributions. At the query cap, independent paired refits handle an unresolved choice. | [Population protocol and research code](docs/POPULATION.md) |
| 3 · Several rules | Choose one of `K > 2` rules within tolerance of the best. Fixed CV and population risk use the same focused pair schedule and label cache. | [Pair scheduler](paper_reproduction/v11_30/multiple/experiments/shared_resource/lec_k_scheduling_1129/policies.py) · [fixed CV and population runners](paper_reproduction/v11_30/README.md#multiple-rules) |

The installable API accepts an absolute excess-loss tolerance `tolerance` or a relative decrease `relative_drop`. Algorithms 2 and 3 have research entry points in the [11.30 reproduction guide](paper_reproduction/v11_30/README.md). The [Chinese guide](docs/ALGORITHM_ZH.md) summarizes the three targets.

## Reproduce the 11.30 interval and selection audits

Run from the repository root with Python 3.10 or later.

```bash
python paper_reproduction/v11_30/audit.py --output build/audit
```

The command uses only the standard library. It checks final intervals against 840 exact fixed-CV gaps and 108 independent population-risk audit estimates. For 96 further paths with three or four rules, it checks the selected rule's excess loss and compares label purchases with the least costly comparator on the same paths. Each purchase total includes final training. [Path records, replay instructions and interpretation](paper_reproduction/v11_30/README.md)

On the two-rule real-data plans, LEC used 70.5%–94.3% fewer image labels and 89.2%–89.8% fewer text labels on average than full annotation. With four image rules at `g = 0.0025`, LEC bought 31.6% fewer labels than the cheapest comparator on 32 splits and 10.4% more on eight splits. Both plans used 128 training and 128 validation images per split.

The [11.25 table and figure reporter](paper_reproduction/current/README.md) remains available for the earlier manuscript.

## Installation

Python 3.10 or later is required. From this directory:

```bash
python -m venv .venv
# Activate .venv using your shell, then:
python -m pip install -e .
```

The main package depends only on NumPy and SciPy. To run the archived paper scripts and all regression checks:

```bash
python -m pip install -e ".[reproduce]"
```

## A complete example

```bash
python -m whichlabels.demo --relative-drop 0.005 --output demo_output
python -m unittest discover -s tests -v
```

The example generates correlated binary attributes and compares:

1. **LEC** (recorded as selective moments in the demo output): the manuscript's Algorithm 1.
2. **Active CV:** complete training labels, selective evaluation attributes, valid sequential intervals, label reuse, and early stopping.

It writes `results.json`, `summary.csv`, and `progress.json`. Results include the supporting interval, distinct label counts by stage, fallback, final fitted coefficients, and measured computation time. A separate full-label audit runs **after** both decisions. The example is an executable illustration, not additional evidence for the paper's reported percentages.

## Use your own label provider

```python
from whichlabels import prepare_comparison, compare, LabelCache

# a.shape == (objects, attributes, d_a), b.shape == (objects, attributes, d_b).
# plan: fixed list of (training_object_ids, evaluation_object_ids).
# Each feature row has Euclidean norm at most one.
prepared = prepare_comparison(a, b, plan, penalty=0.5)

def acquire(object_ids, attribute_ids):
    # Return one binary label for every requested object-attribute pair.
    return annotation_service(object_ids, attribute_ids)

cache = LabelCache(a.shape[0], a.shape[1], acquire)
result = compare(
    prepared, cache, final_indices,
    relative_drop=0.005, delta=0.05, seed=17,
)
print(result['tolerance'], result['choice'], result['interval'], result['total_labels'])
```

`annotation_service`, the feature arrays, the fixed plan, and `final_indices` are supplied by the caller. The provider is called only for distinct, unbought labels. For a labeled dataset replay, `ArrayLabelProvider(y)` supplies the same interface.

Match the object and attribute order in both arrays. Each candidate fits its own coefficient vector. Designs of shape `(100, 6, 3)` and `(100, 6, 4)` compare predictions for the same 600 labels. LEC computes a paired bound on these common prediction rows for both equal and unequal feature widths. When the bound alone prevents stopping, it recomputes the split bounds using the training labels already in the cache.

The final subset has the same training size as the CV splits and must be fixed before acquisition. All coefficients, including any attribute intercepts, receive the L2 penalty.

## What the decision means

The target is the exact mean paired binary cross-entropy (BCE) difference on the **fixed finite CV plan**, conditional on the pool, its labels, and its features. Candidate A is acceptable when its score is at most `tolerance` above B's; B is acceptable under the symmetric condition. The probability statement concerns the randomized queries. Algorithm 2 instead averages test risk over random training sets.

Before querying, specify either `relative_drop` or `tolerance`. The example allows a **0.5% decrease** in the geometric-mean probability assigned to the observed validation labels. The API converts this fraction to an excess log-loss tolerance using `g = -log1p(-relative_drop)`, about `0.00501254`. To set the loss tolerance directly, pass `tolerance=g`. Both use the same query and stopping rules.

The approximation is not an unbiased estimator of the exact logistic score. Sampled terms are unbiased for the **approximate** score, and the interval includes its feature-based error bound. Large error bounds can require exact-CV fallback. See [the algorithm guide](docs/ALGORITHM.md) for the formulas and [scope and numerical checks](docs/SCOPE.md) for implementation conditions.

## Layout

| Path | Purpose |
|---|---|
| `src/whichlabels/api.py` | Prepare, query, stop, fall back, and train the selected candidate |
| `src/whichlabels/labels.py` | Callback-based label acquisition and distinct-label accounting |
| `src/whichlabels/_prediction_bound.py` | Prediction-space paired certificate for public features and partially observed training labels |
| `src/whichlabels/_bounds.py`, `_cache_bounds.py` | Bounds used by the baseline or explicitly selected historical controls |
| `src/whichlabels/_moments.py` | Sparse label polynomial and fixed sampling probabilities |
| `src/whichlabels/_intervals.py` | Exact binomial endpoints, numerical guard, and stopping |
| `src/whichlabels/_active.py` | Same-permission active-CV comparator |
| `tests/` | Algebra, cache, decision branches, and archived-code regression checks |
| `paper_reproduction/` | Original scripts with their relative imports preserved |
| `paper_evidence/` | Compact frozen summaries and input-cache hashes |
| `source_provenance.json` | Function-level provenance of extracted implementations |

The private modules retain the public-feature and fitting implementations; `_intervals.py` supplies the CP revision. The public API adds input validation, a real acquisition callback, explicit numerical-residual checks, and one complete decision function. `paper_reproduction` preserves the original experiment scripts separately so the package refactoring does not replace the frozen research record.

## Reproduce the manuscript

See [REPRODUCING.md](docs/REPRODUCING.md). The controlled simulation is self-contained. GoEmotions and ADE20K reruns require the documented prepared feature/label caches. Those datasets, model weights, and hidden label arrays are not bundled in this code repository.

The [11.30 reproduction guide](paper_reproduction/v11_30/README.md) lists the current audit records and research code. The [11.25 index](paper_reproduction/current/README.md) documents the archived snapshot.

For fixed CV, each batch uses the same public sampling probabilities and preserves all earlier draws. Refinement runs when the raw CP interval supports a choice but its current approximation enlargement does not. Otherwise the previous bound is retained. The active-CV comparator retains its original confidence sequences. Uniform-term and general prediction-assisted statistics retain their applicable bounded-variable intervals. Complete-label counts include final training; coverage and acceptable choices are reported separately.

## Citation and license

The manuscript title is **Label-Efficient Comparison of Shared Logistic Models with Finite-Sample Guarantees**. The repository name, Python package name (`which-labels-logistic`), and import name (`whichlabels`) remain stable.

The [citation template](docs/CITATION.cff.example) contains the current title and package version; author names and a public manuscript link remain to be filled in. A code license has not yet been selected. See [the repository maintenance notes](docs/GITHUB_UPLOAD_ZH.md).
