# Reproducing the 11.30 LEC results

## Check coverage and decisions

From the repository root run

```bash
python paper_reproduction/v11_30/audit.py --output build/audit
```

This command reads the [path records](records/) with Python's standard library and writes two design-level CSV summaries. The independent sampling unit in the fixed-CV experiments is a pool. Several query paths reuse each pool.

| Target | Reference for the check | Recorded result |
|---|---|---:|
| Two rules, fixed CV | Directly fitted loss difference on the same splits | 824/840 intervals contain the gap. 838/840 choices meet the tolerance. |
| Two rules, population risk | Independent estimate of the expected loss difference | 108/108 intervals contain the estimate. 108/108 choices meet the estimated tolerance. |
| Several rules, fixed CV | Excess fixed-CV loss of the selected rule | 72/72 choices meet the tolerance. |
| Several rules, population risk | Excess risk of the selected rule under the independent audit | 24/24 choices meet the estimated tolerance. |

An interval can miss the reference gap while its selected rule still meets the tolerance. For population risk, agreement with an independent estimate measures agreement with that audit. The population gap itself is unknown. The multi-rule guarantee protects the **selected rule**.

### Reading the records

- [Two-rule intervals](records/two_rule_intervals.csv) give the final interval endpoints, choice, seed and distinct purchases including final training. `reference` is loss of A minus loss of B. A meets tolerance when `reference <= g`, B when `-reference <= g`. Population records also give the Monte Carlo standard error of the independent audit. Rows distinguish native DINOv2 from projected features, including the two V4 settings.
- The fixed-CV rows use `repeated` for repeated random splits and `coverage` for full validation coverage. Each design and tolerance has 20 pools with three query paths each. Population configurations T1–T4 and V1–V4 have 12 query paths each, as does native V4.
- [Multi-rule choices](records/multi_rule_choices.csv) give the index selected, number of eligible rules, its audited excess above the minimum, and purchases. The indices start at zero. [Comparator costs](records/multi_rule_costs.csv) use identical pool, path and tolerance keys. Savings equal one minus the ratio of mean costs to the cheapest comparator in the same design. Ablations are excluded from that comparator set.

## Fixed CV

The [package API](../../src/whichlabels/api.py) implements Algorithm 1 for two shared ridge-logistic rules. Its [guide](../../docs/ALGORITHM.md) documents label acquisition, the paired error bound, fallback, final training, and the choice of an absolute or relative tolerance.

## Population risk

Algorithm 2 updates a cumulative betting interval across independent blocks and widens it by the current approximation bound. The [betting implementation](../current/reference/logistic_population_betting_20261115/intervals.py) and [pseudocode](../../docs/ALGORITHM2.tex) give its interval and stopping rules. The [native-image replay](native_image_replay.zip) contains the fixed-CV and population research runners, split schedules, fixed seeds, and expected outputs. To verify the extracted records from the repository root:

```bash
python -m zipfile -e paper_reproduction/v11_30/native_image_replay.zip build/native
python build/native/replay.py verify-records
```

The archive's `README.md` gives the commands for extracting the public ADE20K features, rerunning the comparisons, and rebuilding the independent audit. Native population block calculations use CUDA-enabled PyTorch. Checking final endpoints and verifying the archive require only the published records.

## Multiple rules

Algorithm 3 performs a joint first draw across surviving pairs. Later batches focus on one candidate and the rivals that still prevent its certification. A shared cache charges each object–attribute answer once. For fixed CV, each directed endpoint spends `delta / ((K - 1) * J)` at a planned look. The population procedure uses a directional betting threshold for sampling and separate budgets for public integration and fallback. The [pseudocode](../../docs/ALGORITHM3.tex) describes both targets.

- [Pair selection](multiple/experiments/shared_resource/lec_k_scheduling_1129/policies.py) implements the `focus_g` policy. [Fixed-CV queries](multiple/experiments/shared_resource/lec_k_scheduling_1129/fixed.py) and [population queries](multiple/experiments/shared_resource/lec_k_scheduling_1129/population.py) use its requests.
- [Experimental entry points](multiple/experiments/shared_resource/lec_start_conditions_1129/final_replay.py) cover four image rules on eight or 32 splits and three text rules for population risk. For both image plans each split uses 128 training images and 128 validation images. Final training uses 128 images. The eight splits form a prefix of the 32-split plan.
- [Replay notes](multiple/CURRENT_REPLAY.txt) specify the input feature files, random seeds, and supported configurations. Full real-data fits require the prepared features and label oracle. Query routines acquire labels through their cache. Direct refits and independent audits supply the reference scores.

The four-rule simulation generates its own inputs. Install the research dependencies, then run these commands from the repository root:

```bash
python -m pip install -e ".[reproduce]"
python paper_reproduction/v11_30/multiple/experiments/shared_resource/lec_start_conditions_1129/simulation_check.py
python paper_reproduction/v11_30/verify_simulation.py
```

This reruns 12 pools, two query paths, two tolerances and two sampling arms. The verifier matches decisions, distinct purchases and excess losses against all 96 [recorded paths](records/four_rule_simulation.csv).
