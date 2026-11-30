# Algorithm 2 · Population risk

Algorithm 2 compares two training rules by expected test loss over random training sets of a prescribed size. The [reproduction guide](../reproduction/README.md#fixed-cross-validation-and-population-risk) links the two-rule implementation, native-image replay and independent audit estimates. The installable [fixed-plan API](ALGORITHM.md) implements Algorithm 1.

At batch entry the cache and the sampling law are fixed. A working fit ranks the missing answers. Evaluate the increasing betting factors at each block’s smallest possible contribution and the decreasing factors at its largest. A surviving endpoint certifies the same choice for every completion. For several rules, the survivor set and scheduled pairs stay fixed throughout this test.

## Target and initialization

For training law P, test law Q, and training size n,

$$R_j(n)=\mathbb E_{S\sim P^n}\mathbb E_{W\sim Q}\ell_j(\widehat\theta_j(S);W),\qquad\Delta_n=R_A(n)-R_B(n).$$

Training draws are independent, and test draws are independent of training. Attributes on one object may be dependent. For the finite-pool experiments, P and Q are the fixed complete empirical laws, sampled with replacement. Conditioning on the acquired-label history does not redefine this target.

The zero anchors need **no pilot or calibration labels**. If the public interval supports a choice, LEC proceeds to final training. Every unresolved comparison starts querying, including when the initial approximation bound is at least the tolerance. New blocks can establish a sufficiently large loss difference even if the approximation bound stays wide.

The paired prediction-space bound compares the errors on common test rows. It applies to equal and unequal feature widths. Averaging the block bounds over the training and test laws controls the error in the population loss difference. Monte Carlo integration over public designs uses a prespecified error allocation and is completed before querying.

## Cumulative queries and interval

Theorem 6 represents the approximate population risk difference through one test object and two training positions. Its coefficients use all n public training features. Each sampled product requests at most two labels.

On a fresh independent feature block, substitute cached labels exactly and collect the remaining polynomial. For known constant c_t and remaining coefficients a_(t,k),

$$Z_t=c_t+\frac{a_{t,K}\psi_{t,K}}{p_{t,K}},\qquad p_{t,k}\propto|a_{t,k}|.$$

If no terms remain, use c_t. Averaging over the query and fresh block gives E(Z_t | history) = mu, the same approximate risk mean at every step. A public envelope bounds |Z_t| <= M even after cache substitution.

Algorithm 1 has fixed two-point contributions, enabling cumulative Clopper–Pearson intervals. Algorithm 2 has changing contribution magnitudes and uses cumulative **bounded-mean betting**. For fixed fractions c in G,

$$K_N^\pm(m)=\frac1{|G|}\sum_{c\in G}\prod_{t=1}^N\left(1\pm\frac{c(Z_t-m)}{M\pm m}\right),\qquad -M<m<M.$$

For an unresolved block, let $z_t^-$ and $z_t^+$ be the smallest and largest compatible values of $Z_t$. Evaluate the positive capital at the lower values and the negative capital at the upper values. Retain means for which both scores are at most $2/\delta_s$, and intersect with the previous interval to obtain $J_N$. Completed blocks contribute their observed values to both scores. When $M=0$, the mean is zero. [Batch implementation](../src/whichlabels/_batch_buy.py)

For a known finite pool, acquired labels restrict feasible completions. At full reveal, if only the approximation allowance prevents a choice, the method tightens it using the cache. Each bound covers all compatible completions, so the running minimum $\varepsilon_N$ remains valid after adaptive purchases. The exact-risk interval is

$$I_N=[\inf J_N-\varepsilon_N,\ \sup J_N+\varepsilon_N].$$

An upper endpoint at most g supports A. A lower endpoint at least −g supports B. An empty betting intersection supports neither choice, so the scheduled batches continue. A comparison still open at the query cap passes to independent paired refits with their own error allocation and numerical-error correction. If the refit budget expires without a decision, LEC reports unresolved. Final training on a new sample reuses all labels already acquired.

Theorems 4 and 5 bound the mean approximation error and its cache refinement. Theorem 6 gives the unbiased block contribution. The two directional betting scores and the fallback are specified in [Algorithm 2](ALGORITHM2.tex).

## Experimental records

The [path records](../reproduction/records/two_rule_intervals.csv) include the final interval, the independent audit estimate and its Monte Carlo standard error. They distinguish projected features from native image features. The [results summary](RESULTS.md) gives interval agreement and tolerance counts.
