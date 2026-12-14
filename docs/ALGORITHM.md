# Choosing an encoder and a penalty

[Home](../README.md) · [中文](ALGORITHM_ZH.md) · [Fixed CV pseudocode](ALGORITHM1.tex) · [Population pseudocode](ALGORITHM2.tex)

A comparison starts with a grid of encoders and positive ridge penalties, public feature rows, a target loss, a tolerance $g$ and an error probability $\delta$. A purchase reveals one sign $s_i=2y_i-1$. The same position always refers to the same object and attribute. A repeated occurrence in a split or in a new training sample costs nothing once its answer is known.

## Common steps

| Lines in both algorithms | Action | Fixed CV | Population risk |
|---|---|---|---|
| 1–3 | Predict and nominate | Fit the grid on the training union and predict validation signs. | Use the test panel and paid training entries to predict training signs. |
| 5 | Calculate the effect of errors | Use exact differences of fitted logits. | Use the training equations and independent design draws. |
| 6–9 | Check one proposal | Apply the shared audit to loss rows. | Check the training error count along with the loss rows. |
| 10–14 | Review if scheduled | Keep all labels. A replacement gets a fresh order. | A replacement also needs fresh design draws. |
| 15–16 | Finish and fit | Complete the fixed plan if needed. | Use independent refits if needed. A comparison can remain unresolved. |

The asterisks in the pseudocode identify lines 2, 5 and 15. The same audit handles two, three or more encoders. The number of rivals is the grid size minus one.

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

For a pre-purchase calculation, the [label cost guide](PLANNING.md) bounds the expected length of one attempt over all tables with a specified maximum number of prediction errors.

## Reviews

At a scheduled number of purchases the algorithm can substitute newly observed signs, update the forecasts and reconsider the predicted losses. An improvement greater than $g/2$ triggers a replacement. Only a replacement starts fresh evidence. The next audit uses a new random order on the still-unpaid positions.

The simulation with two reviews uses one eighth and one half of the original unpaid list. Successive attempts receive fractions .80, .15 and .05 of the error limit. One review uses .80 and .20. With no reviews the first attempt has the full allowance. [`joint_demo.py`](../src/whichlabels/joint_demo.py) contains a complete fixed-plan example, including the pilot, fitting, a review callback and a separate evaluation.

Both [`choose_fixed` and `choose_population`](../src/whichlabels/joint.py) accept the same `review_at` schedule. For the population procedure, first reserve the fallback allowance. Divide the remaining level among attempts. Each attempt must cover its own design calculation and audit. On replacement, `build` receives the current paid signs, the new proposal, its allowance and a fresh random generator. It must return a row for every rival. The population experiments at $g=.05$ use a single proposal. The [tests](../tests/test_joint_population_reviews.py) cover the optional review procedure separately.

## Limits on purchases

The [planning guide](PLANNING.md) computes the cost for a specified number of prediction errors. It also gives a second option when a decision is required on every run. Reserve an independent fallback, and stop the early audit before its additional purchases exceed the reserved cap. The early audit and fallback each receive half the total error allowance. Both stages share the purchased answers.
