# Coverage, choices and label cost

For fixed CV, the reference is the exact loss difference on the specified splits. For population risk, it is the estimate from an independent audit using 2,048 paired refits. A rule qualifies when its loss is within the specified tolerance of the best rule. The columns distinguish interval coverage from the quality of the decision. [Path audit](../reproduction/audit.py)

| Experiment | Final intervals containing the reference | Choices within tolerance |
|---|---:|---:|
| Two rules, fixed CV | 836/840 | 840/840 |
| Two rules, population risk | 108/108 | 108/108 |
| Four image rules, fixed CV | — | 72/72 |
| Three text rules, population risk | — | 24/24 |

Across the two fixed split plans, including the final fit, LEC used 31.7%–94.5% fewer image labels and 97.1%–97.3% fewer text labels on average than full annotation. Both image rules qualified in every pool at each reported tolerance. Only text rule B qualified in every pool. Full annotation costs 24,576 labels for six image attributes and 32,768 for eight text attributes. [Fixed-plan ledgers](../reproduction/records/ledgers/fixed.csv)

## Several training rules

Savings below compare mean distinct purchases, including final training, with the cheapest external comparator for the same paths. A negative percentage means that comparator bought fewer labels.

| Design | Tolerance | LEC purchases | Cheapest comparator | Comparator purchases | LEC saving |
|---|---:|---:|---|---:|---:|
| ADE20K 8 splits | 0.0025 | 6,262.4 | Shared-validation refit | 6,241.3 | -0.3% |
| ADE20K 8 splits | 0.005 | 4,504.4 | Shared-validation refit | 6,241.3 | 27.8% |
| ADE20K 32 splits | 0.0025 | 7,901.6 | Active CV | 15,952.3 | 50.5% |
| ADE20K 32 splits | 0.005 | 4,965.9 | Active CV | 15,952.3 | 68.9% |
| GoEmotions risk | 0.005 | 667.7 | Completion certificate | 29,300.0 | 97.7% |
| GoEmotions risk | 0.02 | 667.7 | Completion certificate | 21,270.8 | 96.9% |

Each ADE20K split uses 128 training and 128 validation images. The shorter plan uses the first eight of the 32 splits and the same 128 final training images. [Choices](../reproduction/records/multi_rule_choices.csv) · [Matched costs](../reproduction/records/multi_rule_costs.csv)
