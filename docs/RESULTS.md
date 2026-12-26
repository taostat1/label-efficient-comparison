> This page covers the earlier LEC procedures. [LES 12.26](../README.md) · [Current algorithms](LES.md) · [Replication guide](../reproduction/les/README.md)

# Total label purchases

[Home](../README.md) · [Reproduction guide](REPRODUCING.md) · [Population bounds](POPULATION.md)

The full grid has eleven penalties per encoder. Small and Base give 22 rules. Adding Large gives 33. We retained all 384, 768 and 1,024 output coordinates of the DINOv2 and BGE encoders. Each image has six attributes and each text eight. Both $g$ and $\delta$ are .05.

One answer to one attribute question costs one label. Totals include the pilot, preparation, all comparisons and final training. A reused answer costs nothing. Means include purchases on undecided runs. Savings use unrounded costs. The external comparison in each column uses the least expensive external method that chose a rule in every run of that column.

## Fixed cross-validation

Five validation sets partition 1,024 objects. Each training split contains 32 objects. The training union contains 44, including the 32 reserved for the final fit. Table 3 reports means and standard deviations across 12 orders on each of two plans per column.

| Method | ADE20K, 22 | ADE20K, 33 | GoEmotions, 22 | GoEmotions, 33 |
|---|---:|---:|---:|---:|
| Full annotation | 6,144 | 6,144 | 8,192 | 8,192 |
| Active CV | 1,200.7 ± 314.1 | 1,323.3 ± 326.3 | 648.8 ± 72.4 | 702.2 ± 90.2 |
| AT | 1,025.3 ± 241.2 | 1,097.1 ± 225.8 | 610.3 ± 73.4 | 649.1 ± 84.7 |
| AMS | 1,053.8 ± 256.3 | 1,191.1 ± 251.2 | 581.2 ± 58.7 | 620.0 ± 62.5 |
| Certificate | 5,047.5 ± 1.5 | 5,102.5 ± 0.5 | 6,627.5 ± 265.1 | 6,743.5 ± 126.2 |
| Direct grid | 530.7 ± 45.5 | 579.9 ± 55.4 | 542.9 ± 71.6 | 543.6 ± 48.9 |
| Weighted validation | 1,302.0 ± 257.2 | 1,297.3 ± 237.7 | 768.7 ± 80.8 | 851.3 ± 75.2 |
| **LEC** | **457.5 ± 132.2** | **471.5 ± 124.5** | **443.1 ± 43.7** | **461.5 ± 30.2** |
| Saved vs. full (%) | 92.6 | 92.3 | 94.6 | 94.4 |
| Saved vs. external (%) | 55.4 | 57.0 | 23.8 | 25.6 |
| Runs costing less than the comparator | 24/24 | 24/24 | 23/24 | 24/24 |

All 96 LEC choices were within tolerance under exact CV. AT was the least costly fully deciding external method on images, and AMS on text. Direct grid and weighted validation are internal comparisons.

## Population risk

For Table 4 each training sample contains 64 objects drawn with replacement from 2,048. The separate test panel contains 512 objects. Each image column uses three pools and each text column two, with four orders per pool. Standard deviations are across the pool means. The second text pool was used to develop the revision rule and is reported separately in Appendix E.5.

| Method | ADE20K, 22 | ADE20K, 33 | GoEmotions, 22 | GoEmotions, 33 |
|---|---:|---:|---:|---:|
| Full annotation | 15,360 | 15,360 | 20,480 | 20,480 |
| Direct refits | 15,347 ± 6 | 15,350 ± 7 | 20,110 ± 14 | 20,187 ± 13 |
| Certificate | 15,347 ± 6 | 15,350 ± 7 | 20,110 ± 14 | 20,187 ± 13 |
| Active CV 1 | 14,182 ± 66 | 14,309 ± 112 [4 undecided] | 17,817 ± 170 | 17,935 ± 215 |
| AT 1 | 14,284 ± 58 | 14,347 ± 100 [2 undecided] | 18,084 ± 207 | 18,006 ± 106 |
| AMS 1 | 14,260 ± 45 [1 undecided] | 14,325 ± 48 [3 undecided] | 17,824 ± 433 | 18,132 ± 315 |
| Active CV 8 | 15,342 ± 5 | 15,341 ± 2 | 20,135 ± 38 | 20,214 ± 7 |
| AT 8 | 15,358 ± 1 | 15,358 ± 2 | 20,166 ± 8 | 20,262 ± 11 |
| AMS 8 | 15,351 ± 5 | 15,352 ± 3 | 20,166 ± 19 | 20,236 ± 4 |
| **LEC** | **10,596 ± 869** | **10,604 ± 885** | **15,559 ± 393** | **15,403 ± 287** |
| Saved vs. full (%) | 31.0 | 31.0 | 24.0 | 24.8 |
| Saved vs. external (%) | 25.3 | 30.9 | 12.7 | 14.1 |
| Runs costing less than the comparator | 12/12 | 12/12 | 7/8 | 7/8 |

The suffixes 1 and 8 give test queries per training sample. Brackets count runs ending without a choice. For 33 image rules, Active CV 1 ended undecided in four of twelve runs, so the comparison uses Active CV 8. LEC selected a rule in all 40 primary runs. An independent evaluation using 1,024 training samples put every estimated excess loss below .014.

## Effect of revising a bound

Over the same 40 population runs, the mean total was 14,615.9 with the original bounds, 12,677.8 when evidence collection began after verifying the priority list and 12,552.3 when it began on the first purchase with a revision if required. In 2,560 additional orders on those same pools the respective means were 14,972.8, 12,852.5 and 12,865.4. The additional orders isolate variation in purchase order.

The automatic allowance brought the main mean from 12,599.3 at the forecast ceiling to 12,552.3. All 24 image orders had the same total under both choices, and all 16 text orders used fewer labels under the automatic allowance.
