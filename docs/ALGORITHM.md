# Algorithm 1: Label-Efficient Comparison (LEC) for a Fixed CV Plan

This guide describes Algorithm 1 of **Label-Efficient Comparison of Shared Logistic Models with Finite-Sample Guarantees**. The public `whichlabels.compare` API implements this fixed-plan algorithm. [Algorithm 2](POPULATION.md) extends the paper's analysis to expected test risk over random training sets.

## Why partial labels suffice

Model comparison needs a reliable estimate of the performance difference. With public features fixed, one Newton update from zero makes the approximate coefficients weighted sums of training labels coded as `-1` or `1`. A quadratic loss expansion then expresses the approximate score difference through label products with known weights. LEC estimates this sum by querying selected products, with at most two labels per draw. It adds a feature-based approximation bound to the sampling interval and stops when that interval supports a choice about the exact CV scores.

LEC presamples each batch at the registered probabilities. At batch entry it fits working coefficients to the training answers already in the cache. Those fits rank missing labels. As purchases reveal more signs, LEC checks whether every remaining completion supports the same choice.

At planned inspection $N$ the two-rule half-width is at most

$$\varepsilon_N+S_1\left\{\sqrt{2\log(2J/\delta)/N}+d/N\right\}.$$

Here $S_1$ is the sum of absolute term coefficients and $d$ counts unresolved draws with multiplicity. At $d=0$ this gives the complete-batch width bound. Within-batch checks use the planned inspection's error budget. Section 4.5 gives the corresponding result for several rules.

## Statistical target

There are `m` objects and `r` binary attributes per object. Candidate `j` uses a public feature row `z_j(i,a)` of length `d_j` for each object and attribute. Its coefficient vector is shared across attributes. The two candidates may use different feature widths. Each row has norm at most one. All coefficients receive an L2 penalty `lambda > 0`. Cross-validation (CV) refers to the prescribed training/evaluation splits below.

The prediction is $\widehat p_{ja}(X)=\sigma(z_{ja}(X)^\top\widehat\theta_j)$. Changing candidates changes the feature map and its fitted coefficient vector. Within a candidate, changing attributes changes the feature row while retaining the same vector. Three applications illustrate these distinctions.

- Dehghani et al. compare five ViT representations on the same CelebA faces for each of two attributes, attractiveness and smiling. This illustrates comparing feature maps with a common response. [ICML 2023, Figure 7](https://proceedings.mlr.press/v202/dehghani23a/dehghani23a.pdf#page=7)
- MedKLIP applies one two-class linear head to disease-specific representations of a chest radiograph. The difference between its two weight vectors gives the shared logistic direction. [Wu et al., ICCV 2023, Eq. 6](https://openaccess.thecvf.com/content/ICCV2023/papers/Wu_MedKLIP_Medical_Knowledge_Enhanced_Language-Image_Pre-Training_for_X-ray_Diagnosis_ICCV_2023_paper.pdf#page=4) · [Author implementation](https://github.com/MediaBrain-SJTU/MedKLIP/blob/adc2eb8672a37ad7e41b365aea41ac3af29878e2/PreTrain_MedKLIP/models/model_MedKLIP.py#L181)
- RAM++ applies the same scalar linear head and sigmoid to every tag representation. Two tags on the same image can therefore receive different probabilities from the same scoring vector. RAM++ trains with asymmetric loss. LEC fits a ridge-penalized binary logistic loss on fixed features. [Huang et al., ACM Multimedia 2025](https://doi.org/10.1145/3746027.3755316) · [Author implementation](https://github.com/xinyu1205/recognize-anything/blob/560542c0f4c5f0f60480de3fa9ea6cf483b50bb3/ram/models/ram_plus.py#L311-L325)

For a training subset `S`, the exact parameter minimizes

$$
\widehat\theta_{j,S}=\arg\min_\theta\left\{
\frac{1}{|S|r}\sum_{i\in S,a}\left[\log(1+e^{z_j(i,a)^\top\theta})-Y_{ia}z_j(i,a)^\top\theta\right]
+\frac\lambda2\|\theta\|^2\right\}.
$$

With label factors held fixed, Yu et al. obtain a ridge-penalized logistic fit on observed object-attribute pairs. They sum losses over pairs, so the numerical penalty scale depends on the loss normalization. [ICML 2014, Eq. (6)](https://proceedings.mlr.press/v32/yu14.pdf#page=4)

A fixed plan contains `B` pairs of training and evaluation subsets. Its target difference is

$$\Delta_{\mathcal V}=\frac1B\sum_{b=1}^B
\bigl[R_{A,b}(\widehat\theta_{A,b})-R_{B,b}(\widehat\theta_{B,b})\bigr].$$

`R` is mean evaluation binary cross-entropy (BCE), without the training penalty. A is acceptable if `Delta <= g`; B is acceptable if `Delta >= -g`. Both can be acceptable. The guarantee is conditional on the fixed pool and plan; `delta` bounds the probability of an unacceptable choice over the randomized queries.

The tolerance also has a relative interpretation. Write `G_j = exp(-mean_CV_loss_j)` for the geometric mean of probabilities assigned to the observed validation labels, with the same weights as the CV score. An acceptable choice satisfies

$$\mathcal G_{\widehat j}\ge e^{-g}\max(\mathcal G_A,\mathcal G_B).$$

Choose the allowed fractional decrease before querying. With `relative_drop=0.005`, the selected rule must retain at least 99.5% of the better geometric-mean score. The API computes `g = -log1p(-relative_drop)` and returns it in `result['tolerance']`. Supply `tolerance=g` to work directly on the loss scale.

| Symbol | Meaning |
|---|---|
| `n`, `r`, `B` | Training objects per fit, attributes per object, and splits |
| `Delta_V` | Exact candidate-A-minus-candidate-B score on the fixed plan |
| `T`, `epsilon_0`, `epsilon_N` | Fixed approximate score difference, public error bound, and cache-refined bound |
| `a_k`, `psi_k` | Public coefficient and signed-label product |
| `S1`, `p_k` | Sum of absolute coefficients and term-query probabilities |
| `g`, `delta` | Excess-risk tolerance and selection-error probability bound |
| `N`, `J` | Sampled terms at an inspection and number of inspections |
| `C`, `F` | Acquired-label cache and prescribed final-training labels |

In the matrix derivation below, `N = n r` instead counts training feature rows. Neither use of `N` is the number of distinct labels purchased.

## Public preparation

Write each binary label as `x = 2Y - 1`. For one split, let `Z_j` contain the training rows, `W_j` the evaluation rows, and `N = n r`, `M = n_test r`.

$$H_j=\lambda I+\frac{Z_j^\top Z_j}{4N},\qquad
L_j=\frac{H_j^{-1}Z_j^\top}{2N},\qquad t_j=L_jx_{\rm tr},\qquad Q_j=W_jL_j.$$

The zero-anchor Newton update is linear in the signed labels. The quadratic BCE expansion gives the paired split statistic

$$T_b=-\frac{x_{\rm ev}^\top(Q_A-Q_B)x_{\rm tr}}{2M}
+\frac{x_{\rm tr}^\top(Q_A^\top Q_A-Q_B^\top Q_B)x_{\rm tr}}{8M}.$$

After averaging over splits and combining repeated label pairs,

$$T=c_0+\sum_k a_k\psi_k,\qquad\psi_k=x_{i_k}x_{j_k},\qquad S_1=\sum_k|a_k|.$$

Diagonal products equal one and enter `c0`. Both `Q_A` and `Q_B` map the same training labels to the same validation rows. The prediction-space bound compares the errors on those rows for any pair of feature widths. LEC first computes each split's bound with all training signs unknown. Averaging the split bounds gives `prepared.epsilon`.

## Queries and decisions

Algorithm 1 uses equal-tailed Clopper–Pearson (CP) limits. Each group of purchases gives new endpoints at the current planned sample size. [Manuscript pseudocode](ALGORITHM1.tex) · [Batch implementation](../src/whichlabels/_batch_trial.py)

```text
Input: public designs, fixed CV plan, lambda, g, delta, inspections N_1,...,N_J, final subset.
Stage 1: Label-free Preparation
 1. Initialize both anchors to zero and create an empty cache C.
 2. Form T = c0 + sum(a_k psi_k) from public weights and signed label products.
 3. Set epsilon = mean_b B_b(empty), and S1 = sum(abs(a_k)).
 4. Set I = [c0-S1-epsilon, c0+S1+epsilon]. Go to Stage 3 if I supports a rule or S1 = 0.
Stage 2: Sequential Label Queries
 5. For each prescribed inspection N:
 6.   Sample product indices through draw N with probabilities p_k = abs(a_k)/S1.
 7.   Rank missing labels using fits to the entry cache. Carry forward the previous epsilon.
 8.   Buy in groups and cache each answer. Count k known positives and d unresolved draws.
 9.   After each group, use the CP limits ell_N(k) and u_N(k+d) at level 1-delta/J.
10.   At d = 0, tighten epsilon with the cache if only the approximation error blocks a choice.
11.   Widen [c0+S1*(2*ell_N(k)-1), c0+S1*(2*u_N(k+d)-1)] by epsilon on each side.
12.   Stop buying when upper(I) <= g or lower(I) >= -g. Otherwise finish this batch.
13. End for.
Stage 3: Selection and Final Training
14. If unresolved, complete exact CV through C; obtain I with numerical radius <= g.
15. Select A if upper(I) <= g; otherwise select B.
16. Buy missing final-subset labels through C and fit the selected candidate.
Output: selected candidate, supporting interval I, and distinct-label count |C|.
```

For `J` prespecified inspections, define the binary contribution bit and its accumulated success count:

$$B_i=\frac{1+\operatorname{sign}(a_{K_i})\psi_{K_i}}2,\qquad
C_N=\sum_{i=1}^N B_i.$$

Conditional on the fixed complete labels and features, the independently sampled indices make these bits independent Bernoulli observations. Their success probability is `pi`, and

$$C_N\sim\operatorname{Binomial}(N,\pi),\qquad T=c_0+S_1(2\pi-1).$$

Reusing a cached label gives its exact value for each new draw. Repeated draws enter both counts with their multiplicity. Each distinct label costs one purchase.

For a completed count $c$, put $q=\delta/(2J)$. The equal-tailed Clopper–Pearson limits are

$$\ell_N(c)=\operatorname{Beta}^{-1}_q(c,N-c+1),\qquad
u_N(c)=\operatorname{Beta}^{-1}_{1-q}(c+1,N-c),$$

with $\ell_N(0)=0$ and $u_N(N)=1$. After some purchases, $k$ positives are known and $d$ draws remain unresolved. Every completed count lies between $k$ and $k+d$. Both limits increase with the count, so the following interval covers all completions of this batch:

$$[c_0+S_1(2\ell_N(k)-1)-\varepsilon_N,\ c_0+S_1(2u_N(k+d)-1)+\varepsilon_N].$$

At a refinement, `_prediction_bound.py` substitutes the known training signs in each split. The split certificate still covers every assignment of the remaining signs. The updated error bound is

$$\varepsilon_N=\min\left\{\varepsilon_{N^-},\frac{1}{B}\sum_b B_b(\mathcal C_N)\right\}.$$

The true labels belong to that completion set after every purchase. The implementation refines the approximation bound once all sampled signs are known and the raw sampling interval supports a choice that the widened interval still leaves open.

Each planned sample size receives error probability `delta/J`. The union bound covers all planned sizes with probability at least `1-delta`. At a given size, every within-batch check encloses the same complete-count interval. These checks therefore share that inspection's error budget.

Decisions use the interval endpoints directly. If the sampling interval has midpoint $m_N$ and half-width $h_N$, widening it by $\varepsilon_N$ supports a choice exactly when $h_N+\varepsilon_N\le g+|m_N|$.

$N$ counts sampled terms. Each term uses at most two labels. The fixed-CV proposal stays fixed across batches, and the interval is checked after each group of purchases. The first planned count is at least two. A zero coefficient mass leads directly to the public decision or exact completion. With the same draws, purchase order and final subset, refining the bound costs at most as many labels as `refine_error=False`.

The implementation adds outward numerical padding and checks that its fixed floating-point sampling distribution differs from the ideal coefficient law by less than the numerical guard. The mathematical interval above omits those small guards.

## Complete label use

Let `C` be the set of labels acquired for comparison and fallback, and `F` the labels required by the preassigned final subset. The complete count is `|C union F|`. The main algorithm uses zero pilot and zero calibration labels. If all pool labels are required for final training, acquisition cannot reduce that final union.

## The active-CV comparator

The comparator fits both candidates using complete training labels for a selected split. It actively queries evaluation attributes, corrects the samples by their probabilities, and uses sequential intervals inside and across splits. It reuses all acquired labels and may stop early. Thus the remaining difference concerns whether complete labels must be purchased for the training subsets used in comparison.

## How the guarantees support the algorithm

| Paper result | Role |
|---|---|
| Theorem 1 | Bounds the paired approximation error using public features in Stage 1 |
| Theorem 2 | Covers the exact CV score at every prescribed inspection in Stage 2 |
| Theorem 3 | Controls selection error and total distinct labels through fallback and final training |
| Theorem 8 and Corollary 3 | Give an information lower bound and matching-order conditions; these results benchmark acquisition rather than drive the implementation |

The matching order requires sensitivity, dispersion, and approximation conditions. Algorithm 1's upper bound also includes the logarithmic cost of the prescribed inspections. Theorems 4–6 support the [population-risk interval](POPULATION.md). Theorem 7 protects the choice among several rules under [Algorithm 3](ALGORITHM3.tex).

