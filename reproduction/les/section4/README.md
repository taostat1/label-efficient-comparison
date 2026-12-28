# LES confidence limits

## 12.28, Tables 9, 14 and 15

From the repository root, run the following command with Python 3.9 or
newer and NumPy installed.

```console
python reproduction/les/section4/check_1228.py
```

The script recomputes 62 printed limits from saved study outcomes and
exits with an error on a mismatch. It uses the two task files in
[results](../results/README.md) and two additional inputs in this folder.
All studies use splits of one robot archive. No video, trial identifiers
or individual diagnoses are needed.

| Table | Paired studies | Inversion | Cutoff |
| --- | ---: | --- | ---: |
| 9 | 16,384 | Lower and Mix for zero, A and V | 360 |
| 14 | 4,000 or 16,384 | Upper shortfall and lower allowance at g = .005 | 120 |
| 15, external controls | 2,048 | Savings and relative success of A against each control | 360 |
| 15, joint analysis | 16,384 | Mix and upper cost differences for zero versus A, V and full validation | 1,080 |

Each cutoff applies to its own family at 95% confidence. The joint analysis
allocates error across 18 success limits and 36 directed cost differences,
including directions omitted in print. The output reports lower ratios
rounded down to hundredths of a percent and upper cost differences rounded
up to tenths of a label. A negative upper difference favors zero correction.

* `intervals_1228.csv.gz` groups identical paired success intervals with
  multiplicities. Within each standard (`k = 1000 g`) and rule, columns
  `slo,shi` and `flo,fhi` are inclusive ranks of the two endpoints for
  LES and full validation on [1,4]. Two values of -1 mean an empty set.
  Ranks preserve all changes in success as the weight varies. The checker
  sweeps the endpoints and all intervening open intervals. It evaluates
  the study multiplier at both extremes, 1 and 4, using the `marked` flag
  for panels with at least six marked tasks. The equal-weight calculation
  uses the first endpoint and multiplier 1.
* `scores_1228.csv.gz` keeps the study order needed for predictable
  centering. `different` marks distinct model choices, `X,Y` give their
  test successes, and `sim_s,sim_f` count simulated successes out of 1,024
  on disagreements. For agreements those two counts are unused and set
  to zero. The first 4,000 A studies are a prefix of the 16,384.
  [matched_1228.py](matched_1228.py) minimizes over all ordered score cuts
  using prefix sums. It checks each endpoint and the adjacent grid point
  in the unfavorable direction. A small tied-score example checks the
  implementation against direct enumeration.

[prepare_1228.py](prepare_1228.py) documents how these summaries were
formed. Its two arguments point to the original study archives, which
are unnecessary for the public check. No fitting or random sampling is
performed by the checker.

## 12.26, archived Section 4 checks

These files reproduce the post-selection calculations in Sections 4.3,
4.4 and 6.2 and Appendix C. They start at the saved study outcomes and
the intervals for test successes. They do not refit models or choose new
partitions. No image files or individual trial labels are needed.

Run the following commands in this folder with NumPy, pandas and SciPy installed.

    python verify.py

To save recalculated CSVs, run the two scripts individually.

    python check_order.py
    python check_shift.py

The scripts also accept a path to the original transfer-results folder.
They write CSV files next to the scripts. Copies of the expected results
are in expected/. The analysis unit throughout is a randomized split of
one fixed archive. Splits do not represent independent robot platforms.

### Matching scores on equal-weight panels at g = .005

check_order.py uses new_grades.csv for the 4,000 random trial splits, and
taskconfirm_intervals.csv together with taskconfirm_choices.csv for the
4,000 whole-task splits. k is 1000 times g. S and F index the LES and full
validation choices. X and Y are their test success indicators. On whole
tasks the equivalent columns are S1 and F1. sim_s and sim_f give counts
out of 1,024 and are zeroed when inapplicable. The upper LES tail and
lower full-validation tail are trimmed to equal weighted mass with
fractional inclusion at ties.

In paired_bounds.csv the fields UB80 and LB80 give the simultaneous
upper limit for the positive part of the matched shortfall and lower
limit for the allowable shortfall. The cutoff 80 uses .05/4 for two
endpoints on two designs. The older cutoff 40 covers two endpoints on
one design. The two cutoffs answer different questions. Columns score_bound,
remainder and surplus check the signed identity in Appendix C.2.

### Rescoring under task weights

check_shift.py reproduces Table 9 from taskconfirm_intervals.csv.
The study multiplier gamma changes the relative frequency of studies
with at least six marked tasks, as recorded by far_panel. A multiplier
tau changes the weights of trials of marked tasks when scoring a model.
The column pairs slo/shi and flo/fhi contain the closed intervals for
success as tau varies. The interval is empty when its lower endpoint
exceeds its upper endpoint. lower_down in rectangle.csv is the lower
confidence limit on the ratio rounded down to four decimals.

The five additional checks use 6,000 whole-task partitions at .005.
dir_choices.csv contains the selected models, costs and group indicators.
dir_forecasts.csv contains the 256-completion frequencies before scoring.
dir_grades.csv contains the outcomes. mu in these source files denotes tau
in the paper. The fields passed and low in direction.csv are separate
inferences. The first uses the family of 15 limits for frequency and
direction. The second is the paired lower limit for each of five ratios.

The common cutoffs give simultaneous 95 percent coverage within each
specified family. There is no single simultaneous coverage claim for the
entire manuscript. Costs include training and purchased validation answers.
No test diagnosis enters a purchase or nomination decision.

The gzip files contain the split-level columns needed for these calculations. The two scripts also accept the original plain CSVs. No raw trial records are included.
