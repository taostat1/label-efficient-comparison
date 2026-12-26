> This page covers the earlier LEC procedures. [LES 12.26](../README.md) · [Current algorithms](LES.md) · [Replication guide](../reproduction/les/README.md)

# Population risk on a finite pool

[Algorithm 2](ALGORITHM2.tex) · [Shared audit](ALGORITHM.md) · [Planning](PLANNING.md) · [Selection guarantee](SCOPE.md)

Draw $n$ training objects with replacement from the designated pool. Fit a ridge logistic rule and compute its mean loss on the fixed test panel. The target is the expectation of this loss over training draws. A repeated object uses the same attribute answers on every occurrence.

## What changes when we correct a prediction

For an unpaid training position $i$, let $e_i$ indicate a prediction error. The loss bound against rival $b$ takes the form

$$
\sum_i e_i\le m_0 \quad\Longrightarrow\quad
L_a-L_b\le a_b+\sum_i w_{bi}e_i, \qquad w_{bi}\ge0.
$$

The training equations bound the change in the fitted logits. Theorem 4 averages over training samples. The upper bounds for $L_a$ and $-L_b$ are added, using the same indicator when a label occurs more than once. The count and the loss bounds must all pass. The planning model need not describe the true joint distribution of the errors.

## Preparing a comparison

Use [prepare](../src/whichlabels/main_audit.py) with forecasts for unpaid positions, a vector of rival indices and a function `price(j)`. This function returns the available margins $g-a_b(j)$ and the nonnegative weights at a trial allowance $j$. Hold the designs fixed across these calls. As $j$ increases, margins must be nonincreasing and weights nondecreasing. The [planning calculation](PLANNING.md) chooses the allowance before receiving an audit answer.

```python
from whichlabels import prepare_population_audit, run_population_audit

opening = prepare_population_audit(error_probabilities, rivals, price, delta=delta)
passed, purchases = run_population_audit(
    opening, buy, revise, seed=42, g=g, delta=delta
)
```

The callback `buy(i)` returns +1 for a correct prediction and −1 for an error. It is called only on a new position. An unsuccessful audit passes its paid answers to the [completion procedure](../src/whichlabels/purchase_limit.py).

## One revision

The priority list $J$ consists of positions in decreasing order of predicted error probability. The list is used if the predicted burden of at least one rival exceeds its margin by more than the largest single weight. Within the list the allocation uses the product of the predicted error probability and the weight for the most difficult qualifying comparison.

With $j$ positions left on the list, the ordinary sampling law has mixture weight $1/(1+\sqrt j)$. Every purchase updates evidence by equation (19). If the list is exhausted while comparisons are open, `revise(ids, signs)` uses just the listed answers and fresh designs to return margins `h`, weights `w` and ascending complementary indices `retained`. The algorithm subtracts the mistakes on the list from the allowance and incorporates off-list purchases separately. The nominee and the accumulated evidence persist. A second revision is unnecessary in this procedure.

## Exact example

```sh
python -m whichlabels.selection_demo
python -m whichlabels.selection_demo --g .01
```

The [example](../src/whichlabels/selection_demo.py) uses one training draw, two encoders and two penalties. For a feature $x=\pm1$, answer $s=\pm1$ and $\lambda=1/[t(1+e^t)]$, the fitted coefficient is $xst$. This makes exact averaging over all 512 training objects possible. Only the test answer and the final training answer are bought at the start. The latter doubles as a pilot. Full-table excess loss is calculated after the decision.

For an additional numerical example, install the intervals extra and run `python -m whichlabels.joint_demo --population`. That example isolates a fixed count check with outward-rounded bounds. The selection demo above exercises the automatic allowance, the revision and completion.
