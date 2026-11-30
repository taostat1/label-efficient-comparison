# Coverage, choices and label cost

The final interval and the selected rule answer different questions. For fixed cross-validation, interval coverage asks whether the interval contains the exact fitted loss gap. A choice meets tolerance if the selected rule's loss is at most $g$ above the best. For population risk, the reference is an estimate from independent paired refits. The [audit script](../reproduction/audit.py) reports each quantity separately.

| Experiment | Reference | Final intervals containing the reference | Choices within tolerance |
|---|---|---:|---:|
| Two rules, fixed CV | Exact loss on the specified splits | 824/840 | 838/840 |
| Two rules, population risk | Independent risk estimate | 108/108 | 108/108 |
| Four rules, fixed CV | Exact excess loss of the selected rule | — | 72/72 |
| Three rules, population risk | Estimated excess risk of the selected rule | — | 24/24 |

## How many labels did LEC buy?

With full validation coverage on the two-rule real-data tasks, mean label purchases fell by 70.5%–94.3% on ADE20K and 89.2%–89.8% on GoEmotions, relative to full annotation. Both totals include final training. The largest image saving occurred with native features where both rules met the tolerance in every pool. See the [two-rule paths](../reproduction/records/two_rule_intervals.csv) and [table inputs](../reproduction/table_sources/).

For several rules, the table compares LEC's mean **distinct purchases** with the cheapest external comparator in the same configuration. A negative saving means that comparator bought fewer labels.

| Design | Tolerance | LEC mean labels | Saving vs. cheapest comparator |
|---|---:|---:|---:|
| ADE20K, 8 splits | .0025 | 6,922.3 | −10.4% |
| ADE20K, 8 splits | .005 | 5,546.6 | 11.2% |
| ADE20K, 32 splits | .0025 | 11,013.4 | 31.6% |
| ADE20K, 32 splits | .005 | 7,768.1 | 51.4% |
| GoEmotions, population risk | .005 | 680.7 | 97.7% |
| GoEmotions, population risk | .02 | 680.7 | 96.8% |

Both image plans use 128 training and 128 validation images per split. Eight splits require fewer distinct labels for the comparator that buys the training labels up front. At the tighter tolerance that comparator was cheaper than LEC on the eight-split plan. The [choice records](../reproduction/records/multi_rule_choices.csv) and [matched costs](../reproduction/records/multi_rule_costs.csv) retain the individual paths.
