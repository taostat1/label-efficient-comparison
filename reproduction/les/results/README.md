# Paired results for LES 12.28

From the repository root, use Python 3.9 or newer with the standard library.

```console
python reproduction/les/results/check.py
python reproduction/les/results/check.py --csv
```

The first command checks 108 rows from Tables 4–11 against
[published.csv](published.csv). The second also prints the recomputed CSV.
A discrepancy returns a nonzero exit code. Each row combines a table, study,
test standard and method. The [Section 4 checks](../section4/README.md)
handle the two Table 9 confidence limits separately.

| Paired records | Randomization | Splits | Tables |
| --- | --- | ---: | --- |
| [trials.csv](trials.csv) | ViFailback, random trials | 2,000 | 4–7 |
| [tasks_2048.csv.gz](tasks_2048.csv.gz) | ViFailback, 20 entire tasks held out | 2,048 | 8 |
| [tasks_16384.csv.gz](tasks_16384.csv.gz) | Same task series, including the 2,048 above | 16,384 | 9–10 |
| [ade20k.csv](ade20k.csv) | ADE20K, random images | 2,000 | 11 |

Each row of an input file pairs procedures on the same split and standard
`g`. The two task files share split numbers. The checker verifies that full
validation and rule A agree across files for the first 2,048 splits.
Other studies use independent numbering.

Columns ending in `_labels` count 128 training labels plus distinct validation
labels reviewed. Test labels never enter this cost. A 1 in `_ok` indicates
that the selected model's mean test log loss was within `g` of the smallest
among the 33 fits. Cell means and sample standard deviations refer to total
label counts. Relative success divides the number of successes by the
full-validation count on the same panels, including gains on panels where
full validation failed. In Table 7 at `g = 0.005` the wider cap gives
(1,591 + 47) / (1,591 + 56) = 99.45%. The checker inverts the paired
four-component mixture at each candidate basis point with integer arithmetic.
The two separate confidence families in Tables 7 and 11 each use cutoff 120.
Table 11 retains the original adjustment for six comparisons.

## Procedure names

- `full` uses every development label. `active_cv`, `at` and `ams` are
  the fixed-precision controls described in Appendix D.4.
- `fixed` uses Algorithm 1. On random trials `les_g`, `les_1_5g` and
  `les_2g` apply Algorithm 2 with constant tolerances of 1, 1.5 and 2
  times the standard. `cap` uses the cap alone. `ams_g` uses the AMS
  order at fixed precision. `adaptive` and `adaptive_1` use LES ordering
  with cap multipliers 1.645 and 1. `uniform` and `ams_order` change the
  ordering under adaptive precision.
- On task splits `fixedg` and `F020` use tolerances of `g` and 0.020
  in Algorithm 2. `original` and `cluster` use the full correction with
  trial and task covariance, respectively. With task covariance, `anchor`
  uses correction weight zero, `information` uses the variance weight,
  and `coverage` uses rule A, the fraction of validation trials on tasks
  absent from training. `matched_ams` uses rule A with AMS ordering.

## Reading Table 10

The `eligible` count comes from the held-out panel after selection.
`coverage_one` and `coverage_several` summarize rule A when one or
several models met the standard. At `g = 0.010`, the differences in
success counts were 570 − 911 = −341 and 6,954 − 5,827 = 1,127.
Holding the four within-group rates fixed, the overall ratio reaches
0.95 when the single-model share is about 44.0%, compared with 14.1%
observed. This is a descriptive sensitivity calculation.

These checks start with anonymized records after model selection. They omit
raw features, diagnoses, trial identities, review sequences and model weights.
The earlier `tasks.csv` and `goemotions.csv` remain available for version
12.26 and do not enter the checks above.
