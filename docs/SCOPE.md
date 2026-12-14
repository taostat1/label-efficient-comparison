# Statistical scope

[Algorithms](ALGORITHM.md) · [Training bounds](POPULATION.md) · [Numerical checks](PROOF_AUDIT.md)

## The target

An encoder supplies fixed features for each object and attribute. One ridge logistic coefficient vector is shared across attributes within a rule. All penalties are positive and apply to every coordinate. The target grid, features, training and evaluation laws, final training indices and tolerance are prespecified. Different encoders may have different widths.

A fixed CV loss averages the validation losses on a specified collection of splits. Population risk is expected log loss on a fixed test pool after a fresh training sample of a prescribed size from a finite training pool. The resampling law is part of the target. The guarantee covers the training rule. A realization of its final fit has its own performance.

The error event is issuing a choice whose target loss exceeds the full-grid minimum by more than $g$. In log-loss units a tolerated relative reduction $\rho$ in the geometric mean probability of the correct label gives $g=-\log(1-\rho)$. Thus $g=.05$ permits a reduction of about 4.88%.

## Why the number of rivals does not divide the level

Condition on the complete label table and the history that determines the nominee. If the nominee is unacceptable, a fixed true minimizer witnesses that fact. Acceptance requires passing every row, including a row that would have to pass in error. Its error probability controls acceptance of that nominee. An additional rival can make a successful decision more expensive by keeping a row open longer.

For a fixed plan and one proposal, each comparison can use level $\delta$. In a population comparison, if prediction errors exceed $m_0$, the count check alone protects the decision. Otherwise we need a bound for positive loss of the nominee, one for negative loss of a minimizer and a test of their sum. With independent checks of the design means and a separate fallback budget, the one-attempt requirement is

$$
\max\{\alpha_0,\gamma_++\gamma_-+\alpha\}+\delta_f\le\delta.
$$

The first term concerns tables with too many prediction errors and the second concerns the remaining tables. This is a selection guarantee. It does not give simultaneous confidence intervals for all risk differences or simultaneous claims about every near-optimal combination.

A replacement uses only paid information and fresh sampling randomness. Prespecify a total allowance for each attempt. Their sum plus the final fallback allowance must be at most $\delta$ on every path. The terms for a population attempt include its new design bounds.

## What the bill includes

Each object–attribute answer costs one unit at its first purchase. The bill includes preparation, the audit and all missing answers for the selected rule's final training sample. Repeated draws use the same cached answer. Runs ending without a choice retain their purchase costs. Exact CV scores and independent risk estimates used for retrospective evaluation are separate from each method's purchase history.

## What the cost theorems say

The cost question here is the smallest worst-case expected number of additional purchases among uniformly valid procedures that always choose. The bounds count distinct labels through selection, allowing unrestricted computation.

For validation after paying for the training union, let $N$ count unpaid signs. Sum the ranges of their coefficients across all combinations, and bound this sum by $D$. When $0<g\le D/8$, $0<\delta\le .10$ and the grid can vary with the design, Theorem 5 gives order

$$
\min\{N,(D/g)^2\log(KM/\delta)\}.
$$

The upper bound first buys positions with large coefficient ranges. A common weighted sample proposes a rule and fresh queries check it. The lower bound uses designs on which different grid entries require different choices.

For a prescribed grid with smallest penalty $0<\lambda_0\le 1/4$, unit-bounded feature rows, $K\ge2$ encoders, a fixed number of attributes and $0<g,\delta\le .10$, Theorem 6 gives order

$$
\min\{P,g^{-2}\log(K/\delta)\}.
$$

Here $P$ counts validation objects after paying for the training union, or training objects after paying for the population test panel. The constants can grow as the penalty floor decreases. They are uniform over the number of penalties and training sample size.

The [planning guide](PLANNING.md) connects the cost of one audit to a limit that holds for every completion. This optional procedure reserves enough purchases and error probability to finish with fresh draws. The reported experiments use the completion rules of Algorithms 1 and 2 and include preparation and final training.
