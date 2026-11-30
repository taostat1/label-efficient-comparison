# Experimental results

All main real-data settings use a ridge coefficient of 1 on the mean logistic loss. Bills count distinct labels, including final training.

| Study | Reference inside the final interval | Selection within tolerance |
|---|---:|---:|
| Two rules, fixed CV | 840/840 exact CV gaps | 840/840 |
| Two rules, population risk | 108/108 independent audit means | 108/108 |
| Four image rules, fixed CV | — | 72/72 |
| Three text rules, population risk | — | 24/24 |

Relative to full annotation, LEC used 72.2%–96.0% fewer image labels and 98.1% fewer text labels across the two fixed CV plans. Both rules qualified throughout these two-rule fixed-plan comparisons. The full pools contain 24,576 image labels or 32,768 text labels. [Two-rule records](../reproduction/records/two_rule_intervals.csv)

On the full-coverage image task at tolerance 0.0025, all 60 projected-feature paths reached a batch with a nonzero working fit. On GoEmotions at 0.005, all 60 paths stopped in the first batch. Leaving a mean of 68.1 of 128 signs unresolved reduced mean purchases from 763 with complete-batch checks to 629, including the 512 final labels. [Matched complete-batch records](../reproduction/records/ledgers/fully_revealed.csv)

## Several training rules

Savings compare against the least costly external comparator for the matched paths.

| Design | Tolerance | LEC | Comparator | Comparator labels | Saving |
|---|---:|---:|---|---:|---:|
| ADE20K 8 splits | 0.0025 | 4,356.9 | Shared-validation refit | 6,240.6 | 30.2% |
| ADE20K 8 splits | 0.005 | 2,694.2 | Active CV | 6,119.3 | 56.0% |
| ADE20K 32 splits | 0.0025 | 6,786.2 | Active CV | 15,952.3 | 57.5% |
| ADE20K 32 splits | 0.005 | 3,389.7 | Active CV | 15,952.3 | 78.8% |
| GoEmotions risk | 0.005 | 659.2 | Completion certificate | 29,300.0 | 97.8% |
| GoEmotions risk | 0.02 | 633.3 | Completion certificate | 29,299.6 | 97.8% |

## Independent starting estimate

In a matched complete-batch control at tolerance 0.005, 32 independently labeled objects supplied a nonzero Newton expansion point. Mean bills at zero and at the paid anchor were 2,730 and 2,782 on ADE20K, and 762 and 1,018 on GoEmotions. Each arm made 60 acceptable selections per dataset. [Pilot records](../reproduction/records/ledgers/paid_anchor.csv)
