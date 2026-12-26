> This page covers the earlier LEC procedures. [LES 12.26](../README.md) · [Current algorithms](LES.md) · [Replication guide](../reproduction/les/README.md)

# How theory guides the purchases

[Home](../README.md) · [Population audit](POPULATION.md) · [Statistical scope](SCOPE.md)

## Allowing for errors

Algorithm 2 takes forecasts, a fixed grid and design, tolerance $g$ and error level $\delta$. The allowance $m_0$ is computed by the [planning routine](../src/whichlabels/auto_limit.py). Each trial $j$ has two costs.

* Theorem 6 bounds how many positions an audit must check to verify the count. Averaging the avoidance bound over a working model of independent errors with probabilities $\pi_i$ gives $C(j)$. It decreases or stays constant as the count allowance rises.
* Proposition 2 gives the least number $u_*(j)$ required by the individual rival constraints before rounding. For each rival, sort $w_{bi}(j)\pi_i$ in decreasing order and remove contributions until the rest fit its margin. Take the largest number removed. This lower bound on list length increases or stays constant.

A purchase can help verify both conditions. Equation (36) chooses

$$
m_0\in\arg\min_{0\le j\le\bar m}\max\{C(j),u_*(j)\}.
$$

The algorithm compares the two integers bracketing the crossing. It uses the same initial simulations at every trial. Only the purchase plan uses the working model. Errors can be dependent in the selection guarantee.

For the first GoEmotions pool with 22 rules, the search ceiling was 81 and the selected allowance was 73. The two costs at 73 were 2,912.3 and 3,033. The common list, ordered by forecast error probability and rounded up to a multiple of eight, contained 3,128 positions. A common ordering can cost more than the bound calculated for each rival separately.

## The next label and the next comparison

For fixed CV, one query checks the signed residual in every comparison that uses it. For population risk, the [priority mixture](../src/whichlabels/main_audit.py) combines the ordinary order with draws from the list. We collect evidence from the first purchase. If a check remains open once the list is complete, we revise its bound using the verified predictions. The audit stops as soon as all rows pass.

## A bound on total purchases

Let $f$ denote the expected number of distinct final training labels, $rP_\circ$ the size of the full table and $K$ the number of encoders. Under Theorem 5, for bounded features, $K\ge2$, $0<g,\delta\le .10$ and fixed $0<\lambda_0=\min\Lambda\le1/4$, the minimax order for either target is

$$
f+\min\{rP_\circ,\ g^{-2}\log(K/\delta)\}.
$$

The constants can depend on the penalty floor. The bound is uniform in the number of grid penalties. It concerns the worst-case expected cost. Theorem 7 identifies an optimal leading constant in two designs with equal contributions.

The [purchase limit](../src/whichlabels/purchase_limit.py) reserves $0.02\delta$ for a fresh comparison. If twice the limit $B$ is below the number of positions outside the final sample, the early comparison receives at most $B$ new answers and the independent completion can spend another $B$. Otherwise the full table is available. For fixed plans, equation (30) can tighten the limit after buying the training union.

The [tests](../tests/test_automatic_audit.py) compare the search with exhaustive enumeration and check that final training, the audit and completion share a single cache.
