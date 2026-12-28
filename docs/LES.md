# Label-Efficient Selection (LES)

LES reviews labels until one model passes against all its rivals. The remaining models can stay unranked. Algorithm 1 fixes the validation tolerance at $g$. Algorithm 2 adjusts that tolerance while keeping the standard $g$ for new observations fixed.

[Run both algorithms](../reproduction/les/README.md) · [Review the purchase sequence](robot/trace.json) · [Compare the results](../reproduction/les/results/README.md)

## What counts as a label?

Buy the labels in the union of all training sets, including any used by the auxiliary predictor. Fit the $M$ candidates and hold them fixed. Let $A_0$ count these distinct opening labels and $N$ count the remaining validation records. After $Q$ additional reviews, the cost is

$$
C = |\mathcal T \cup \mathcal R| = A_0 + Q \le A_0 + N,
$$

where $\mathcal T$ and $\mathcal R$ are the training and review sets. A label used by multiple fits, folds or comparisons counts once. If the training sets already cover the archive, $Q=0$. Labels used only to evaluate the completed choices on a held-out panel are excluded.

## Algorithm 1 — Fixed validation tolerance

Let $V_a$ be the full validation loss of model $a$ and $F$ the first minimizer in a fixed order. For binary labels $s_i\in\{-1,+1\}$, combine each record's appearances in the validation plan. After $t$ reviews the difference against rival $b$ is

$$
V_a-V_b=c_{ab,t}+\sum_{i\in\mathcal U_t}d_{ab,i}s_i.
$$

The constant includes all known contributions. The coefficient $d_{ab,i}$ measures how much the difference depends on an unreviewed answer. If it vanishes, that answer cannot affect this comparison.

**Nominate one model.** At each batch boundary, use the purchased labels to forecast the remaining signs by $\mu_i$ and impute losses $\widehat L_a$. For each open comparison, define

$$
h_{ab}=g-\widehat L_a+\widehat L_b,\qquad
\sigma_i^2=\max(0.01,1-\mu_i^2),\qquad
S_{ab}=\sum_{i\in\mathcal U_t}|d_{ab,i}|\sigma_i.
$$

With $d^\star_{ab}$ units of log evidence still needed, estimate the review cost by $d^\star_{ab}S_{ab}^2/h_{ab}^2$ for positive margins and infinity otherwise. Nominate the model with the smallest maximum cost over open rivals. Break ties by imputed loss, then index.

**Share each purchase.** For the nominee $a$, pool the open rivals' contributions using

$$
\bar h_b=\max\{h_{ab},S_{ab}/\sqrt{n},10^{-15}\},\qquad
u_i^\circ=\sigma_i\sqrt{\sum_{b\text{ open}}d^\star_{ab}d_{ab,i}^2/\bar h_b^2},
$$

where $n$ records remain. Mix the normalized weights with 1% uniform sampling, using uniform weights if all scores vanish. Draw without replacement for up to 128 reviews, renormalizing the remaining probabilities after each draw.

**Check before and after each review.** A pair closes if its worst completion satisfies $c_{ab,t}+\sum_{i\in\mathcal U_t}|d_{ab,i}|\le g$. It can also close by accumulating evidence against $V_a-V_b>g$. Rank distinct models by first nomination starting at $j=0$. Given error budget $\delta$, keep the assigned level

$$
\alpha_{ab}=\delta\left[0.98(1-0.22)0.22^j+0.02/M\right].
$$

Before drawing, LES fixes positive masses $u_i$ for both possible answers per record. For each pair these satisfy $Z-\sum_i u_i=\nu(V_a-V_b-g)$ with known $Z$ and $\nu\ge0$. After earlier draws $\mathcal S$ in this batch, set $Z'=Z-\sum_{j\in\mathcal S}u_j$. Drawing $i$ with conditional probability $\pi_i$ gives

$$
K_i=\frac{u_i}{\pi_i Z'},\qquad
E_{ab}\gets E_{ab}K_i,\qquad
d^\star_{ab}=[\log(1/\alpha_{ab})-\log E_{ab}]_+.
$$

Start each product at one. Only the nominee's open comparisons gain evidence. Close a pair at $E_{ab}\ge 1/\alpha_{ab}$ and retain progress across nominations. Select the nominee once every rival clears. On a complete table return $F$.

## Algorithm 2 — Adaptive validation precision

For one training sample and $N$ equally weighted validation records, fix the test standard $g$, the desired fraction $0.5<r<1$ of full validation's success rate and the planned test size $m$. Count $m$ in trials for a trial split and in tasks when holding out whole tasks. Start with $v_{a,0}=g$.

**Simulate paired choices.** Each review corrects every model's pre-draw imputed loss by adding $D_{ai}(s_i-\mu_i)/\pi_i$, where $D_{ai}$ is the sign coefficient in $V_a$. At subsequent batch boundaries, average the corrected vectors with greater weight on later draws. Write $\widehat\Sigma_t$ for the estimated covariance of this mean and $V^0$ for the initial forecast of validation loss. Draw

$$
V^{(j)}=\bar V_t+\widehat\Sigma_t^{1/2}\xi_j,\qquad
T^{(j)}=V^0+\omega(V^{(j)}-V^0)+\widehat\Psi_t^{1/2}\eta_j.
$$

Use 512 independent pairs of standard normal vectors and their negatives for 1,024 scenarios. Recompute the validation winner $F_j$ in each scenario. Score $a$ and $F_j$ on the **same** simulated test vector. Let $X_{aj}$ and $Y_j$ indicate whether their respective losses are at most $\min_b T_b^{(j)}+g$. Actual test labels stay hidden.

**Choose the unit of variation.** For new trials take $\omega=1$ and $\widehat\Psi_t=(1/N+1/m)\widehat\Omega_t$, using the individual loss covariance. For new tasks, sum centered imputed losses within each of the $K$ validation tasks. Let $C$ contain these $K$ vector totals as columns. For an unreviewed trial $i$ in task $k$, let $d_i$ denote its vector of sign coefficients in the individual losses, and let $p_k$ be task $k$'s share of validation trials. Form a matrix $E$ with columns $d_i\sqrt{(1-\mu_i^2)(1-2p_k+\sum_l p_l^2)}$. The working covariance is

$$
\widehat\Psi_t=\frac{K^2}{(K-1)N^2}\left(\frac1K+\frac1m\right)(CC^\top+EE^\top).
$$

Rule A sets $\omega$ to the fraction of validation trials from tasks absent in training. Rule V weights this fraction by $(1-\mu_{i,0}^2)\operatorname{Var}_a(d_{ai})$ and uses A if all weights vanish. The zero-weight rule centers simulated test losses at $V^0$. All three rules still use every reviewed answer for validation and evidence. The task weights use only development information. See the [replay instructions](../reproduction/les/README.md) and [joint comparison of weights](../reproduction/les/section4/README.md).

**Set the tolerance.** Order scenarios by validation excess $e_{aj}=V_a^{(j)}-V_{F_j}^{(j)}$. After each group of ties, check the cumulative surplus

$$
H_{a,t}(v)=\sum_{j:e_{aj}\le v}(X_{aj}-rY_j).
$$

Take the largest tolerance up to $g+\Phi^{-1}(r)s_t$, stopping just below the first excess with negative surplus. Require $Y_j=1$ in at least one included scenario. Use zero if no tolerance qualifies. Here $\Phi$ is the standard normal CDF. For the two leaders $i,k$ of $\bar V_t$, use

$$
s_t^2=\widehat\Psi_{ii,t}+\widehat\Psi_{kk,t}-2\widehat\Psi_{ik,t}.
$$

**Reuse earlier evidence.** Repeat Algorithm 1's nomination and sampling at working threshold $\kappa\le v_{a,t}$ in place of $g$. Starting from zero, add $\log K_i+\beta(z-\kappa)$ to the log evidence line $A_{ab}+B_{ab}z$ on each active draw, with $\beta=\nu/Z'$. Retain the smallest upper bound seen from worst completions and $(\log(1/\alpha_{ab})-A_{ab})/B_{ab}$, treating a zero slope as infinity. Reopen comparisons whose bounds exceed the new threshold. Select a model once all its bounds are at most that threshold. A complete table returns $F$ at tolerance zero.

The experimental code evaluates the evidence at $\kappa=v-2.5001\cdot10^{-5}$ and adds $10^{-9}$ to log thresholds as numerical safeguards. It reports $v$. The full-table fallback compares the complete losses directly.

## What the guarantee covers

For every fixed table $x$, with thresholds chosen before each draw, the selected model $S$ satisfies

$$
\Pr_x(V_S-V_F>\hat v)\le\delta.
$$

Here $\hat v=g$ in Algorithm 1 and equals the reported stopping tolerance in Algorithm 2. The probability is over the procedure's random decisions. In Algorithm 2, evaluating $\exp(A_{ab}+B_{ab}z)$ at the true loss difference gives a nonnegative supermartingale, so changing precision preserves the bound. Any erroneous selection must pass against $F$, and the levels against that rival sum to at most $\delta$.

Across studies, the separate goal is $p_S\ge r p_F$, where success means finishing within $g$ of the best loss on new observations. This depends on how well simulated scores predict actual successes. Evaluate both choices on the same held-out panel in each study. Finite-panel success and population-risk success are distinct outcomes.
