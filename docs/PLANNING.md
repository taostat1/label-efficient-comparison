# Planning a label audit

[Overview](../README.md) · [Audit rule](ALGORITHM.md) · [Implementation](../src/whichlabels/planning.py)

The planning calculations below run before any **audit** answers are purchased. They use the initial rows, public information and predictions. The pilot, the labels needed to form the rows, any extra purchases at fallback and final training belong in the total bill. A reused answer costs nothing.

## An error-count check

The population comparison requires fewer than $b$ incorrect predictions among $N$ unpaid signs. The following calculation uses the error allowance for that row alone.

```python
from whichlabels.planning import count_cost

for n, b in [(7066, 34), (9421, 63)]:
    plan = count_cost(n, b, level=.049)
    print(round(float(plan.mean), 2), plan.fixed_size)
```

| Setting | Unpaid signs | First adverse count | Minimum mean on a correct forecast | Fixed size |
|---|---:|---:|---:|---:|
| ADE20K | 7,066 | 34 | 598.39 | 599 |
| GoEmotions | 9,421 | 63 | 438.93 | 439 |

The benchmark requires a pass on a correct forecast and a false-pass probability at most .049 whenever there are at least $b$ errors. Draw the fixed size uniformly without replacement and pass on full agreement. A disagreement requires completing the check, for example by obtaining the exact count. Randomizing between the two adjacent sizes attains the minimum mean. The real audits allow errors and use the same answers for comparisons with every rival.

## Planning for errors

Consider a proposed combination with two rivals and 1,000 unpaid signs. The following example varies the largest number of signs that may disagree with the forecasts. A sign with predicted mean zero is assigned the reference sign +1 by default. The optional `reference` argument accepts an explicit vector of signs.

```python
import numpy as np
from whichlabels.planning import audit_cost

n = 1000
c = np.array([0., .01])
D = np.vstack([-np.ones(n), np.linspace(-1., -.5, n)]) / n
m = np.full(n, .8)
for b in (0, 10, 100, 500):
    plan = audit_cost(c, D, m, threshold=.05, level=.05, errors=b, limit=800)
    print(b, plan.margins.min(), plan.expected, plan.fallback)
```

Each row is $c_l+\sum_i d_{li}s_i\le t_l$. The smallest margin on the stated class of tables is the forecast margin less the largest $b$ positive changes from flipping a sign. Sorting these changes needs no unseen answers.

- `plan.expected` bounds the mean number of audit queries in one attempt, up to its limit.
- `plan.tail[t]` bounds the probability that at least one comparison remains open after $t$ purchases. `plan.fallback` is the last such value.
- If a margin is nonpositive, the routine returns the query limit and a fallback bound of one. A loose bound leaves the actual stopping rule unchanged.
- By default the function uses the same exposure probabilities and predicted-growth stakes as `audit`. Set `strict=True` for strict inequalities, pass a vector for mixed rows or supply positive `sampling` weights. The optional `calibrated=True` uses the sufficient stakes from the large-grid corollary for this planning scenario. It has no effect on a later call to `audit`.

These are upper bounds conditional on a mistake count, calculated for the mathematical rule in floating point. They apply in exact arithmetic with the specified thresholds and levels. A replacement starts a separate attempt. The planning routine has no purchase callback and issues no choice. The error count is a scenario input for the cost curve. The selection guarantee continues to cover every completion.

## A small exact-table benchmark

For small problems one can supply the acceptable set of each hypothetical table. Row zero refers to the predicted table. Row $d$ flips precisely the signs whose bits are set in $d$. Each column is one available choice. Mark every choice within tolerance, including ties.

```python
from whichlabels.planning import nominal_cost

# Only the first answer changes which choice is acceptable.
ok = [[True, False], [False, True], [True, False], [False, True]]
cost, policy = nominal_cost(ok, delta=.1)
print(round(cost, 3))  # 0.8
```

A feasible distribution assigns probability .8 to reading the first sign, and .1 to each choice without any query. After a disagreement with the prediction, complete the table and select a minimizer. A procedure must read the first sign with probability at least .8 to protect both answers. The same problem with `final_mask=1` costs exactly one, since the final fit needs that sign.

The solver computes the optimal expected bill on the predicted table among procedures that always choose and obey the error limit on every completion. It returns a numerical solution of the linear program, with probabilities indexed by choice and query mask. Its matrix can have $KM\,3^N$ nonzero entries. Use it on small problems only.

## A retained order

The order-specific bound in Proposition 4 uses the initial sampling weights and a single draw of the order. Preserve that draw and its planned audit. Searching across orders for a cheaper forecast can change the sampling law.

```python
from whichlabels.joint import probabilities
from whichlabels.planning import order_cost

q = probabilities(c, D, m, .05)
seed = 42
order = np.argsort(np.random.default_rng(seed).exponential(size=n) / q,
                   kind="stable")
for b in (0, 1, 5, 10):
    cost = order_cost(c, D, m, threshold=.05, level=.05, errors=b,
                      sampling=q, order=order, guard=1.e-9)
    print(b, cost.queries, cost.resolved)
```

This example continues the two-row example above. Both rows start open. With initially closed rows, compute the probabilities using the open rows alone. A later audit can reproduce the order by taking the same seed and probabilities. A false `resolved` flag means that the calculation reached its limit without guaranteeing a pass. The cap covers the audit attempt only.

In the first two-encoder population comparison on ADE20K, 7,066 signs remained after preparation. For zero, one and five possible mistakes the bounds on the first order were 1,153, 2,928 and 6,683 queries. At ten mistakes the bound reached 7,066. The [planning record](../study/records/planning.csv) gives scenarios for both targets, both corpora and both grid sizes. Its figures describe hypothetical completions, separately from the realized purchase records.

## Worst-case rates

For fixed CV let $w_i$ be the range of coefficient $i$ across all combinations, and $D_j$ the mass left after removing the $j$ largest weights. Theorem 5 covers all plans and grids with $D_0\le D$ and $0<g\le D/8$. The worst-case expected order is $\min\{N,(D/g)^2\log(KM/\delta)\}$ for $N$ unpaid signs. The function `fixed_budget` implements the proof schedule. It returns a prefix, the proposal draw count, the first audit limit and an expected cost bound.

For any given positive penalty grid with floor $\lambda_0\le 1/4$, unit-bounded features and fixed attribute count, Theorem 6 gives order $\min\{P,g^{-2}\log(K/\delta)\}$ for both targets. Here $P$ counts objects on the side being audited. The result holds for $0<g,\delta\le .10$. The constants may depend on the penalty floor and the number of attributes. The rate is uniform over the grid size and the training size. Both rates count distinct signs through selection after conditioning on the required training union or test panel. They compare procedures that always issue a choice.

## Capping the cost of poor predictions

[Corollary 5](../src/whichlabels/limits.py) gives an optional procedure that allocates half the error probability to early selection and half to an independent fallback. The grid fallback buys a deterministic prefix, then samples the remaining signs with replacement in proportion to their weights. It uses the same sample to estimate all loss differences. If the remaining mass is within tolerance, a minimizer of the known losses suffices.

```python
import numpy as np
from whichlabels.joint import choose_fixed
from whichlabels.limits import grid_limit, grid_fallback, limited_choice

n = 2000
losses = np.array([.7, .7])
rows = np.array([np.zeros(n), np.full(n, .15 / n)])
forecast = np.full(n, .7)
# Only this callback may look up an unpaid sign.
def buy(i):
    return -1 if i % 4 == 0 else 1

g, delta = .05, .05
plan = grid_limit(rows, g=g, level=delta / 2)
def early(read, level, rng):
    return choose_fixed(losses, rows, forecast, read, g=g, delta=level,
                        rng=rng, complete=False).choice

def fallback(read, level, rng):
    return grid_fallback(losses, rows, read, g=g, level=level, rng=rng)

out = limited_choice(n, buy, early, fallback, cap=plan.cap, delta=delta,
                     rng=np.random.default_rng(42))
print(out.choice, out.used_fallback, len(out.purchases), 2 * plan.cap)
```

Both stages use the original coefficients. Keep the fallback sampling law fixed and use the supplied generator in each stage. Each request through `read` reuses the same paid answer. Use `early_limit` to reduce the cap on the first stage. Charge any preparation beyond the paid side through the same callback. For approximate fits, supply a valid pairwise `fit_error` to the plan and both procedures.

For the first two-encoder image plan the fitting allowance is $2.5\times10^{-5}$. The fixed fallback pays for 4,390 signs and takes 505 draws, so its cap is 4,895. With at most 500 early queries, at most 5,395 of the 5,880 validation signs can be bought. This is a budget calculation. The reported experiments use the completion steps of Algorithms 1 and 2.

For a prescribed grid, `path_limit(P, r, K, penalties, g=g, level=delta/2, n=n)` returns an alternative fallback cap, replicate count and sample size. For population risk use the training size of the target. For fixed CV take `n=1`. When both schedules apply, select the cheaper one before the early stage. Supply `path_fallback` with a function that evaluates the entire grid on a fresh common draw. For fixed CV sample a split uniformly, then an object uniformly within its validation set. For population risk draw the requested number of training objects with replacement and score every fit on the paid test panel. Cache every requested sign through `read`. At the smallest penalty in the study the general path bound reaches the full population pool and implies a very large simulation count. The paper's independent check instead limits computation and can return an unresolved result.
