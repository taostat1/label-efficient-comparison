# Paired results for LES 12.26

Run from the repository root with Python 3.9 or newer. The checker uses only
the standard library and reads files relative to its own location.

```console
python reproduction/les/results/check.py
python reproduction/les/results/check.py --csv
```

The first command checks 78 rows in Tables 4–8 and 10. The second prints the
recomputed rows as CSV after the checks pass. A mismatch returns a nonzero
exit code. [published.csv](published.csv) contains the corresponding values
from the manuscript, with a separate row per method and test standard.
Blank cells denote quantities the table does not report.

| Records | Split design | Tables |
| --- | --- | --- |
| [trials.csv](trials.csv) | ViFailback, random trials | 4–7 |
| [tasks.csv](tasks.csv) | ViFailback, 20 entire tasks withheld | 8 |
| [ade20k.csv](ade20k.csv) | ADE20K, image representation | 10 |
| [goemotions.csv](goemotions.csv) | GoEmotions, text representation | 10 |

Each file contains 2,000 randomized splits scored at three values of `g`.
The split numbers are local to a file. A row pairs all methods on the same
split. Columns ending in `_labels` count the 128 training labels plus distinct
validation labels reviewed. Test labels are excluded. A value of 1 in
`_ok` means the chosen model's mean test loss was within `g` of the best
of the 33 fits. Some controls report cost only.

- `full` uses full validation. `active_cv`, `at` and `ams` are the Table 4 controls.
- `fixed` uses Algorithm 1. `les_g`, `les_1_5g` and `les_2g` use Algorithm 2
  with the LES order and a constant tolerance of 1, 1.5 or 2 times `g`.
  `cap` is the cap-alone rule in Table 6.
- `adaptive` and `adaptive_1` use the LES order with cap multipliers 1.645
  and 1. `uniform` and `ams_order` change the order under adaptive precision.
  `ams_g` uses the AMS order with tolerance fixed at `g` in Algorithm 2.

Costs use sample standard deviations. Relative success divides the number of
successes by the full-validation count. For example, at `g = 0.005` in Table 7,
the wider cap gives (1,591 + 47) / (1,591 + 56) = 99.45%. The checker inverts
the paired mixture in Section 4.4 with integer arithmetic at each candidate
basis point. The cutoffs are 120 for Tables 7 and 10 separately and 60 for
Table 8. This rounds the lower limits down to the reported precision.

These checks begin with recorded outcomes after model selection. They do
not retrain the models, replay purchases or recompute losses from individual
test labels. The files omit original split identifiers, labels, features and
review sequences. Table 9 uses a separate set of 4,000 task splits.
