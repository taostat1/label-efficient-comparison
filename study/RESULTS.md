# Additional comparisons on the study records

[Primary results](../docs/RESULTS.md) · [Records](records) · [Reproduction](../docs/REPRODUCING.md) · [Scope](../docs/SCOPE.md)

These additional controls use their own purchase orders and pool definitions. We compare Small and Base, then add Large. Eleven penalties per encoder give 22 or 33 combinations. The real-data comparisons use log-loss tolerance $g=.05$ and error limit $\delta=.05$. A pilot recommends candidates. The final check covers the entire grid.

Each bill counts distinct object–attribute answers through final training. Mean costs include unresolved runs. The reference is the external control with the smallest mean among those that always issued a choice in the same setting. Savings use unrounded means. Cheaper counts paired runs with a strictly smaller LEC bill. Chose gives the number of LEC decisions. Within tolerance counts qualifying decisions among these choices.

AT denotes active testing and AMS denotes active model selection. The suffix 1 or 8 gives the number of test queries per training draw. For population risk we evaluate returned choices using independent mean losses on 1,024 fresh training designs per pool. These estimates are separate from the evidence used to stop.

## Fixed cross-validation

| Data | Encoders | Control | Control labels | LEC labels | Saved | Cheaper | Chose | Within tolerance |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| ADE20K | 2 | AT | 1,025.3 ± 241.2 | 457.5 ± 132.2 | 55.4% | 24/24 | 24/24 | 24/24 |
| ADE20K | 3 | AT | 1,097.1 ± 225.8 | 471.5 ± 124.5 | 57.0% | 24/24 | 24/24 | 24/24 |
| GoEmotions | 2 | AMS | 581.2 ± 58.7 | 443.1 ± 43.7 | 23.8% | 23/24 | 24/24 | 24/24 |
| GoEmotions | 3 | AMS | 620.0 ± 62.5 | 461.5 ± 30.2 | 25.6% | 24/24 | 24/24 | 24/24 |

Each cell has 12 orders on each of two plans. The plans use five splits of 1,024 objects. We count 264 training labels for an image plan or 352 for a text plan. The remaining cost is paid for verification. Standard deviations describe the 24 runs. Complete CV losses evaluate the choices.

## Population risk on the initial pools

| Data | Encoders | Control | Control labels | LEC labels | Saved | Cheaper | Chose | Within tolerance |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| ADE20K | 2 | AMS 1 | 14,064 ± 233 | 9,696 ± 392 | 31.1% | 6/6 | 6/6 | 6/6 |
| ADE20K | 3 | AMS 1 | 14,166 ± 75 | 9,714 ± 385 | 31.4% | 6/6 | 6/6 | 6/6 |
| GoEmotions | 2 | AMS 1 | 17,898 ± 431 | 13,684 ± 1,799 | 23.5% | 6/6 | 6/6 | 6/6 |
| GoEmotions | 3 | Active CV 1 | 18,238 ± 534 | 13,725 ± 1,757 | 24.7% | 6/6 | 6/6 | 6/6 |

Each training sample contains 64 draws from 2,048 objects. The fixed test panel has 512 objects. Each cell has two pilot and final samples and three purchase orders per sample. The standard deviations describe these six runs on one pool.

## Population risk on additional pools

| Data | Encoders | Control | Control labels | LEC labels | Saved | Cheaper | Chose | Within tolerance |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| ADE20K | 2 | Active CV 1 | 14,182 ± 66 | 11,735 ± 2,783 | 17.3% | 8/12 | 12/12 | 12/12 |
| ADE20K | 3 | Active CV 8 | 15,341 ± 2 | 11,732 ± 2,784 | 23.5% | 12/12 | 12/12 | 12/12 |
| GoEmotions | 2 | AMS 1 | 17,758 ± 326 | 19,336 ± 999 | -8.9% | 2/12 | 12/12 | 12/12 |
| GoEmotions | 3 | Active CV 1 | 17,936 ± 152 | 19,240 ± 1,074 | -7.3% | 2/12 | 12/12 | 12/12 |

Each data set contributes three additional, mutually disjoint samples of training and test objects. Each pool uses two pilot and final samples and two purchase orders per sample. The costs are means and sample standard deviations across the three pool means. The counts use all 12 runs.

### Between-pool variation

| Data | Encoders | Pool | Mistakes | Proposed | Excess | Largest bound | Control labels | LEC labels | Fallback |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ADE20K | 2 | 1 | 2 | Base .0003 | 0.00928 | 0.01903 | 14,140 ± 305 | 9,813 ± 452 | 0/4 |
| ADE20K | 2 | 2 | 9 | Base .0003 | 0.00820 | 0.03047 | 14,148 ± 52 | 10,466 ± 486 | 0/4 |
| ADE20K | 2 | 3 | 16 | Base .0003 | 0.01179 | 0.04458 | 14,257 ± 97 | 14,927 ± 460 | 0/4 |
| ADE20K | 3 | 1 | 2 | Base .0003 | 0.00928 | 0.01903 | 15,342 ± 13 | 9,813 ± 433 | 0/4 |
| ADE20K | 3 | 2 | 9 | Base .0003 | 0.00820 | 0.03047 | 15,338 ± 9 | 10,459 ± 518 | 0/4 |
| ADE20K | 3 | 3 | 16 | Base .0003 | 0.01179 | 0.04458 | 15,343 ± 7 | 14,925 ± 461 | 0/4 |
| GoEmotions | 2 | 1 | 20 | Base .003 | 0.01319 | 0.04377 | 18,130 ± 277 | 18,896 ± 1,873 | 0/4 |
| GoEmotions | 2 | 2 | 38 | Base .003 | 0.01279 | 0.05995 | 17,626 ± 164 | 20,480 ± 0 | 4/4 |
| GoEmotions | 2 | 3 | 22 | Small .003 | 0.01397 | 0.04711 | 17,518 ± 229 | 18,634 ± 3,653 | 0/4 |
| GoEmotions | 3 | 1 | 20 | Large .003 | 0.01344 | 0.04296 | 18,087 ± 372 | 18,644 ± 2,031 | 0/4 |
| GoEmotions | 3 | 2 | 38 | Large .003 | 0.01383 | 0.05957 | 17,937 ± 248 | 20,480 ± 0 | 4/4 |
| GoEmotions | 3 | 3 | 22 | Large .003 | 0.01328 | 0.04647 | 17,783 ± 584 | 18,596 ± 3,668 | 0/4 |

The control is the same one used for the three-pool mean above. Each entry shows the mean and standard deviation of four runs on that pool. Mistakes count incorrect signs among the 7,066 image or 9,421 text predictions, using the full table after selection. Excess compares the original proposal with the best estimated loss over the entire grid. Largest bound evaluates the original affine loss bounds using the complete training error pattern after selection and reports the largest value across rivals. These bounds apply under the indicated count limit, which the six pools meet. Fallback counts uses of the independent check. Its choice can differ from the proposal.

## All comparison methods

Each cell gives mean ± standard deviation and the number of choices among the paired runs. The column number is the number of encoders. The statistical units match the corresponding summaries above.

### Fixed CV

| Method | ADE20K · 2 | ADE20K · 3 | GoEmotions · 2 | GoEmotions · 3 |
|:---|---:|---:|---:|---:|
| Active CV | 1,200.7 ± 314.1 · 24/24 | 1,323.3 ± 326.3 · 24/24 | 648.8 ± 72.4 · 24/24 | 702.2 ± 90.2 · 24/24 |
| AT | 1,025.3 ± 241.2 · 24/24 | 1,097.1 ± 225.8 · 24/24 | 610.3 ± 73.4 · 24/24 | 649.1 ± 84.7 · 24/24 |
| AMS | 1,053.8 ± 256.3 · 24/24 | 1,191.1 ± 251.2 · 24/24 | 581.2 ± 58.7 · 24/24 | 620.0 ± 62.5 · 24/24 |
| Certificate | 5,047.5 ± 1.5 · 24/24 | 5,102.5 ± 0.5 · 24/24 | 6,627.5 ± 265.1 · 24/24 | 6,743.5 ± 126.2 · 24/24 |
| Direct grid | 530.7 ± 45.5 · 24/24 | 579.9 ± 55.4 · 24/24 | 542.9 ± 71.6 · 24/24 | 543.6 ± 48.9 · 24/24 |
| Weighted validation | 1,302.0 ± 257.2 · 24/24 | 1,297.3 ± 237.7 · 24/24 | 768.7 ± 80.8 · 24/24 | 851.3 ± 75.2 · 24/24 |
| LEC | 457.5 ± 132.2 · 24/24 | 471.5 ± 124.5 · 24/24 | 443.1 ± 43.7 · 24/24 | 461.5 ± 30.2 · 24/24 |

### Population risk on the initial pools

| Method | ADE20K · 2 | ADE20K · 3 | GoEmotions · 2 | GoEmotions · 3 |
|:---|---:|---:|---:|---:|
| Active CV 8 | 15,332 ± 12 · 6/6 | 15,343 ± 7 · 6/6 | 20,092 ± 86 · 6/6 | 20,147 ± 49 · 6/6 |
| AT 8 | 15,354 ± 2 · 6/6 | 15,358 ± 3 · 6/6 | 20,120 ± 70 · 6/6 | 20,192 ± 97 · 6/6 |
| AMS 8 | 15,353 ± 3 · 6/6 | 15,354 ± 4 · 6/6 | 20,156 ± 80 · 6/6 | 20,177 ± 45 · 6/6 |
| Certificate | 15,343 ± 6 · 6/6 | 15,348 ± 4 · 6/6 | 20,159 ± 57 · 6/6 | 20,229 ± 58 · 6/6 |
| Active CV 1 | 14,120 ± 203 · 6/6 | 14,268 ± 171 · 5/6 | 18,160 ± 627 · 6/6 | 18,238 ± 534 · 6/6 |
| AT 1 | 14,124 ± 174 · 6/6 | 14,274 ± 60 · 6/6 | 17,934 ± 479 · 6/6 | 18,148 ± 485 · 5/6 |
| AMS 1 | 14,064 ± 233 · 6/6 | 14,166 ± 75 · 6/6 | 17,898 ± 431 · 6/6 | 18,256 ± 405 · 6/6 |
| Direct refits | 15,343 ± 6 · 6/6 | 15,348 ± 4 · 6/6 | 20,159 ± 57 · 6/6 | 20,229 ± 58 · 6/6 |
| Direct grid | 12,602 ± 41 · 6/6 | 12,750 ± 90 · 6/6 | 17,104 ± 341 · 6/6 | 17,166 ± 301 · 6/6 |
| Weighted refits | 14,662 ± 383 · 6/6 | 14,855 ± 69 · 6/6 | 19,919 ± 8 · 6/6 | 19,917 ± 8 · 6/6 |
| LEC | 9,696 ± 392 · 6/6 | 9,714 ± 385 · 6/6 | 13,684 ± 1,799 · 6/6 | 13,725 ± 1,757 · 6/6 |

### Population risk on additional pools

| Method | ADE20K · 2 | ADE20K · 3 | GoEmotions · 2 | GoEmotions · 3 |
|:---|---:|---:|---:|---:|
| Active CV 8 | 15,342 ± 5 · 12/12 | 15,341 ± 2 · 12/12 | 20,121 ± 37 · 12/12 | 20,200 ± 26 · 12/12 |
| AT 8 | 15,358 ± 1 · 12/12 | 15,358 ± 2 · 12/12 | 20,134 ± 55 · 12/12 | 20,236 ± 45 · 12/12 |
| AMS 8 | 15,351 ± 5 · 12/12 | 15,352 ± 3 · 12/12 | 20,141 ± 45 · 12/12 | 20,182 ± 94 · 12/12 |
| Certificate | 15,347 ± 6 · 12/12 | 15,350 ± 7 · 12/12 | 20,103 ± 16 · 12/12 | 20,185 ± 9 · 12/12 |
| Active CV 1 | 14,182 ± 66 · 12/12 | 14,309 ± 112 · 8/12 | 17,850 ± 134 · 12/12 | 17,936 ± 152 · 12/12 |
| AT 1 | 14,284 ± 58 · 12/12 | 14,347 ± 100 · 10/12 | 17,964 ± 254 · 12/12 | 17,984 ± 85 · 12/12 |
| AMS 1 | 14,260 ± 45 · 11/12 | 14,325 ± 48 · 9/12 | 17,758 ± 326 · 12/12 | 18,053 ± 261 · 12/12 |
| Direct refits | 15,347 ± 6 · 12/12 | 15,350 ± 7 · 12/12 | 20,103 ± 16 · 12/12 | 20,185 ± 9 · 12/12 |
| LEC | 11,735 ± 2,783 · 12/12 | 11,732 ± 2,784 · 12/12 | 19,336 ± 999 · 12/12 | 19,240 ± 1,074 · 12/12 |

## Reconsidering the proposal in simulated fixed plans

| Encoders | Tolerance | Direct grid | No review | One review | Two reviews | Changed | Full purchases |
|:---|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0.001 | 3,678 ± 775 | 4,824 ± 1,877 | 3,895 ± 1,236 | 3,437 ± 955 | 111/240 | 0/240 |
| 2 | 0.005 | 1,332 ± 270 | 1,795 ± 1,548 | 1,278 ± 705 | 1,207 ± 592 | 35/240 | 0/240 |
| 2 | 0.050 | 389 ± 14 | 413 ± 272 | 380 ± 52 | 380 ± 52 | 1/160 | 0/160 |
| 3 | 0.001 | 3,824 ± 743 | 5,053 ± 1,875 | 3,965 ± 1,245 | 3,530 ± 962 | 123/240 | 1/240 |
| 3 | 0.005 | 1,307 ± 241 | 1,904 ± 1,718 | 1,455 ± 961 | 1,327 ± 642 | 38/240 | 0/240 |
| 3 | 0.050 | 396 ± 15 | 418 ± 264 | 385 ± 61 | 385 ± 61 | 1/160 | 0/160 |

A review uses the observed answers to reconsider the nomination. One review occurs after one eighth of the original missing signs. The second occurs halfway through that list. Replacing a proposal restarts the evidence and preserves every purchased answer. Changed and Full purchases refer to the two-review procedure. Each cost summarizes pool means over four settings. There are 60 pools at each of the two tighter tolerances and 40 at .05.

## Inspect the records

[All initial comparisons](../study/records/original.csv) · [Additional pools](../study/records/new_pools.csv) · [Reference losses](../study/records/independent_losses.csv) · [Simulations](../study/records/simulations.csv) · [Reviews](../study/records/reviews.csv)

Rebuild these tables with `python study/results.py`. Use `python study/verify.py` to check run counts, pairing, the cost calculations and recorded decisions.
