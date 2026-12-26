# LES 12.26, Section 4 checks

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

## Matching scores on equal-weight panels at g = .005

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

## Rescoring under task weights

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
