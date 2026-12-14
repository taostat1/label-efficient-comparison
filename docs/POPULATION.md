# Population risk on a finite pool

[Shared decision rule](ALGORITHM.md) · [Algorithm 2](ALGORITHM2.tex) · [Evidence and levels](SCOPE.md) · [Reproduction](REPRODUCING.md)

A training sample contains $n$ independent draws with replacement from a fixed training pool. A draw brings all attributes of the object into the fit. The mean test loss on the paid panel is then averaged over this training distribution. Each label has one unknown value shared across every occurrence.

## Turning a prediction error into a number

Let $\widetilde s_i$ be the sign used for a missing training label and $e_i=(1-\widetilde s_i s_i)/2$. Once a label is purchased, its error indicator becomes known. Given the count condition $\sum_i e_i\le m_0$, we require a one-sided bound for each rival $b$,

$$
L_a-L_b\le c_b+\sum_i w_{bi} e_i,\qquad w_{bi}\ge0 .
$$

The unobserved signs remain fixed throughout the calculation. A fresh design draw uses the filled table to fit the logistic rule. Subtracting the two training equations gives an exact relation between a change in a label and the resulting logit changes. The scalar and matrix checks in Proposition 1 bound the signed test loss. Repeated occurrences of a position share one error indicator.

The sign of the direction determines whether the calculation bounds the proposal's test loss or the negative of a rival's loss. The comparison adds the two upper bounds. The practical implementation groups equal interactions across designs for selected directions and charges an upper bound on rare samples with many erroneous occurrences. The [simulation settings](../study/settings) fix the design counts, occurrence limits and coefficient searches for each direction.

The algorithm also checks $\sum_i e_i<m_0+1$ as a separate row. If an observed answer matches the prediction, its possible contribution disappears. If it differs, every affected comparison charges the full corresponding weight.

## Two implementations

The [small reference](../src/whichlabels/population.py) averages the untruncated design bounds using interval arithmetic. The [interval checker](../src/whichlabels/interval_certificate.py) covers complete scalar intervals and validates positive definiteness by a congruence test. It falls back to a deterministic loss cap on an inconclusive design. This version is suitable for inspecting the mathematics on small examples.

The [batched study implementation](../study/simulation/training.py) uses [training equations](../study/simulation/lec_training.py) and a [design reduction](../study/simulation/reduction.py). It uses double precision with residual checks, multiple occurrence limits and a separate bound for the omitted tail. The numerical checks in [PROOF_AUDIT.md](PROOF_AUDIT.md) distinguish the tested layers.

## Running the small example

```sh
python -m pip install -e ".[intervals]"
python -m whichlabels.joint_demo --population
```

The example has two encoders, penalties .25 and 1, a pilot of four training objects, a paid test panel of twelve and a tolerance of .25. It fixes the proposal before taking 96 design draws per direction. It illustrates the sign conversion and the common audit. The paper experiments use the larger grid and a tolerance of .05.

## Input for the batched calculation

Create an NPZ with numeric arrays. Rows 0 through 2,047 are training objects. The last 512 objects form the paid test panel. Attribute positions are flattened in object-major order. The input contains only purchased signs and predictions.

| Field | Contents |
|---|---|
| `small`, `base`, `large` | 2,560 encoder outputs of widths 384, 768 and 1,024 |
| `small_attr`, `base_attr`, `large_attr` | One attribute code per row at the corresponding width |
| `paid` | A vector of length $2560r$ with signed answers and zero at missing training positions |
| `pred` | One predicted sign in $\{-1,1\}$ per missing position, ordered by increasing flat index |
| `err` | One estimated probability of prediction error in the same order |

On ADE20K, the six attributes are building, sky, tree, road, person and car. Their [codes](../study/simulation/image_signs.csv) are random sign vectors. On GoEmotions the eight attributes are admiration, amusement, anger, approval, curiosity, gratitude, joy and sadness. Their codes are unit-normalized text embeddings of the corresponding emotion descriptions. [Feature construction](../study/simulation/feature_map.py) normalizes each object vector, applies the attribute codes, adds attribute offsets and bounds the row norms by one.

The [opening procedure](../study/simulation/AUXILIARY.md) records every queried position. For the study, the paid training set includes both pilot samples and both final samples. Images also use a uniform sample of 180 training objects. We buy the most uncertain 21% of remaining image answers or 27% of text answers. We refit the auxiliary predictor and continue to a total of 7,066 unpaid image positions or 9,421 unpaid text positions. The error-count limits are 33 and 62. Exploratory training draws propose a combination. The settings must match the resulting proposal and be fixed before the design draws used for certification.

```sh
python -m pip install -e ".[reproduce]"
python -m pip install torch
python study/simulation/training.py inputs/image_pop.npz study/settings/image_1_2.csv build/image --domain image --device cpu
```

This command needs the local input just described. The settings name identifies the domain, pool and grid size. Pool 0 is the initial comparison. In an initial three-encoder file, remove the eleven Large challenger rows to recover its two-encoder schedule. The first row gives the positive direction. The others give one negative direction each. Use a clean output directory for each configuration. The program can reuse completed directions from an interrupted run with identical inputs and settings. The output `rows.npz` contains only the row parameters needed for [the decision](../study/decision.py).

The search on image pool 1 uses more simulated designs and multiplier iterations than the searches on the other five additional pools. Simulation affects the bound and computing time. Only a request for a missing answer adds to the label bill.

To reproduce a selection, use [the purchase command](REPRODUCING.md#run-one-audit-from-the-fitted-rows) on the rows and the original opening file.

## Completing a comparison

At $\delta=.05$ each sign direction has design allowance .006. The loss rows use .037, the count row .049 and the fallback .001. The initial test and training purchases are charged even when a comparison needs no further answers. If the audit fails, buy the remaining answers and use new training draws. [`population_fallback`](../src/whichlabels/joint.py) takes their full-panel loss matrix and a prespecified upper bound for each rule. It returns no choice if no entry passes. The simulation used to evaluate a reported choice stays independent of this procedure.
