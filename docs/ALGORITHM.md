> This page covers the earlier LEC procedures. [LES 12.26](../README.md) · [Current algorithms](LES.md) · [Replication guide](../reproduction/les/README.md)

# How one purchase checks several comparisons

[Home](../README.md) · [中文](ALGORITHM_ZH.md) · [Fixed CV pseudocode](ALGORITHM1.tex) · [Population pseudocode](ALGORITHM2.tex)

An encoder and a positive ridge penalty form one rule. The pilot predicts the answers still missing. We propose a rule and check whether its loss is at most $g$ above that of **every** rival. Each object–attribute pair has one sign $s_i=2y_i-1$. All rules and splits share it.

| Operation | Algorithm 1, fixed CV | Algorithm 2, population risk |
|---|---|---|
| Prepare and predict | Lines 1–3. Fit each rule on each training split and predict validation answers. | Lines 1–3. Buy the test panel and part of the training pool. Impute the missing training labels. |
| Propose | Line 4. Minimize predicted validation loss. | Line 4. Use predicted losses on exploratory training samples. Keep this proposal fixed. |
| Compare | Lines 5–6. Add each answer’s coefficients across splits. | Lines 5–7. Set the count allowance and build a count check and loss bounds. |
| Query and check | Lines 7–9. Update the open rows with one validation answer. | Lines 8–10. Update the open rows with one training answer. |
| Review or revise | Line 10. A replacement proposal starts fresh evidence. Retain the labels. | Lines 11–13. Revise the bounds at most once. Retain the evidence for each rival. |
| Select and fit | Lines 12–13. Finish a fixed-plan comparison if necessary. | Lines 15–16. Use an independent comparison if necessary. |

The comments marked with # indicate the target-specific details. Both algorithms include the distinct final training labels in their totals.

## Pilot and proposal

[`run_pilot`](../src/whichlabels/pilot.py) starts with ten objects. It computes validation losses for each grid entry using two five-fold partitions and records the average minimizer for each encoder. The pooled score at each penalty averages over the encoders. At the penalty minimizing the average of both pooled scores, a difference greater than $g/2$ between partitions doubles the sample, up to the length of the pilot list. Every answer enters the cache.

For fixed CV the nomination minimizes the predicted validation loss. For population risk the algorithm first chooses the encoder attaining the lowest estimated risk on the predicted table. It proposes the largest penalty on this encoder within $g/3$ of that minimum. The comparison with every rival uses the full $g$. Neither the pilot nor this nomination discards a grid entry.

## Fixed cross-validation

The mean logistic training loss includes the penalty $\lambda\|\theta\|_2^2/2$. A rule shares one coefficient vector across attributes. Embedding widths can vary. After fitting on each split, a fitted logit $v$ and a sign $s$ contribute

$$
\ell(v,s)=\log(2\cosh(v/2))-sv/2 .
$$

For a proposal $a$ and a rival $b$, collect the contributions at the same validation position $i$ over all splits $t$. Let $\omega_t$ be the reciprocal of the number of splits times the reciprocal of the number of attribute positions on that validation split. Then

$$
d_{bi}=-\tfrac12\sum_{t:\,i\in V_t}\omega_t(v_{ati}-v_{bti}).
$$

A predicted sign mean $m_i$ gives an exact residual identity

$$
L_a-L_b=\widetilde L_a-\widetilde L_b+\sum_{i\in U} d_{bi}(s_i-m_i).
$$

The coefficient can be small even when both logits are large. The sum also allows opposite effects on different splits to cancel.

[`fixed_rows`](../src/whichlabels/fixed_grid.py) takes a list of pairs of position indices and logit arrays. Each array has one row per grid entry. The vector `observed` contains the paid signs and a zero for each unanswered question. The callback receives one index in the returned unpaid list. The example below assumes that `obtain_sign` accepts an original position and `means` contains the predicted sign means for the whole pool.

```python
import numpy as np
from whichlabels import choose_fixed
from whichlabels.fixed_grid import fixed_rows

rows = fixed_rows(splits, observed)
result = choose_fixed(
    rows.intercepts, rows.coefficients, means[rows.positions],
    lambda i: obtain_sign(int(rows.positions[i])),
    g=0.05, delta=0.05, rng=np.random.default_rng(42),
    fit_error=pairwise_fit_allowance,
)
```

Set the pairwise allowance to a verified bound on numerical error in a difference. The experiments use $2.5\times10^{-5}$ on fixed plans. Combine the paid training set, the returned purchases and the final training set before counting distinct answers.

## Shared audit

For each open comparison write the required inequality as $c_l+\sum_i d_{li}s_i\le t_l$. Fixed CV supplies an equality for the gap. [Population risk](POPULATION.md) supplies upper bounds. A check is complete when it holds for all remaining answers or when the evidence crosses its threshold.

One purchase at $I$ updates every intercept by $d_{lI}s_I$ and removes position $I$. Before this update the multiplicative factor is

$$
F_l(I,s_I)=
\frac{\beta_{lI}-\eta_l d_{lI}s_I}
 {p_I\{\sum_{i\in U}\beta_{li}+\eta_l(c_l-t_l)\}} .
$$

The next position has positive conditional probability $p_i$. The stake satisfies $\eta_l\ge0$ and $\beta_{li}\ge\eta_l|d_{li}|$. Under an adverse comparison the conditional mean of the factor is at most one because the probabilities cancel in its expectation. This remains true when predictions are inaccurate. Each product starts at one and the row passes at $1/\alpha_l$. [`audit`](../src/whichlabels/joint.py) generates a weighted random order by exponential clocks and updates the probability mass after each draw.

If the nominated combination is unacceptable, its comparison with a fixed minimizer is adverse. Issuing the nominee requires that comparison to pass. This controls the error for **one selection**. [The scope note](SCOPE.md) gives the error accounting for new proposals and independent design calculations.

## A revision or a new proposal

Fixed CV can reconsider the proposal at a scheduled purchase count. A predicted improvement above $g/2$ permits a replacement. The next test uses the paid signs, a fresh order on the remaining positions and a separate allowance. The demonstration with two reviews uses fractions .80, .15 and .05 of the available error probability. Retaining the proposal preserves the original test.

For [population risk](POPULATION.md), a listed position can help verify the error count and improve the loss bounds. The mixture in equation (19) lets the test use evidence from the first purchase. If a comparison is still open when the list is complete, recompute the bounds using the listed answers and fresh training designs. Carry the evidence forward and substitute all other known answers.

## Completion and cost

The [purchase limit](../src/whichlabels/purchase_limit.py) applies to preparation and the audit together. Reserve $0.02\delta$ for a fresh comparison. On the reported finite tables the limit allows full annotation. Exact fixed CV then scores every rule. For population risk the full-data comparison integrates over training draws, using an independent procedure when the average needs estimation.

See [planning](PLANNING.md) for the automatic allowance and [scope](SCOPE.md) for the assumptions on predictions, error levels and numerical fits.
