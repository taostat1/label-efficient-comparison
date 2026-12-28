# Label-Efficient Model Selection with Finite-Sample Guarantees

[简体中文](README.zh-CN.md) · [Algorithms](docs/LES.md) · [Reproduce the results](reproduction/les/README.md) · [Paired comparisons](reproduction/les/results/README.md) · [Earlier LEC work](LEGACY.md)

A robot misses a grasp. To diagnose the failure, an expert may need to review several camera views. That single diagnosis scores **all 33 models**. If correcting the predicted label changes two models’ losses by the same amount, their comparison stays unchanged.

**Label-Efficient Selection (LES)** spends reviews on trials likely to change the choice. It stops as soon as it can certify one model within tolerance of the best. It can leave the other models unranked.

[![One recorded LES run. The validation tolerance first falls and then rises. The procedure uses 128 training diagnoses and 535 additional reviews.](docs/robot/les-replay.gif)](docs/robot/trace.json)

<details>
<summary>Read the example from Figure 2 at your own pace</summary>

The test standard stays at 0.005. Each amber square represents one purchased validation label. At each batch boundary, LES considers one model at a time and estimates how precise validation needs to be.

| Reviews so far | Current proposal | Validation tolerance |
|---:|---|---:|
| 0 | Right wrist, penalty 0.01 | 0.00500 |
| 128 | Right wrist, penalty 0.003 | 0.00336 |
| 256 | Right wrist, penalty 0.003 | 0.00572 |
| 384 | Right wrist, penalty 0.003 | 0.00875 |
| 512 | Right wrist, penalty 0.003 | 0.02261 |

The last comparison clears after another 23 reviews. This split costs **663 of 4,095** development labels. [Purchase positions and updates](docs/robot/trace.json) · [Animation source](docs/robot/render.py)

</details>

## Try it

From a checkout with Python 3.11 or 3.12, run

```bash
python -m pip install -e .
python -m whichlabels.les
python reproduction/les/results/check.py
```

The demo fits 33 models on one simulated training set and runs both procedures on the same validation records. The last command recalculates 108 rows of Tables 4–11 in manuscript 12.28 from anonymized split summaries. It needs only the Python standard library. For the confidence limits, run `python reproduction/les/section4/check_1228.py` after installation.

## Two ways to choose one model

- [Algorithm 1](src/whichlabels/les/algorithm1.py) fixes the validation tolerance. It proposes the model expected to require the fewest further reviews against its hardest rival. Each answer updates the open comparisons for this proposal.
- [Algorithm 2](src/whichlabels/les/algorithm2.py) fixes the standard for **new observations**. After each batch of up to 128 reviews, it uses 1,024 paired simulations to tighten or relax the validation tolerance. Its [confidence curves](src/whichlabels/les/curves.py) preserve earlier evidence when the tolerance changes.

For a fixed validation table, both procedures control the probability of exceeding the **reported validation tolerance** at level $\delta$. Relative success on new observations is a separate objective. Its interpretation depends on how the studies and test panels are drawn. See [the statistical argument](docs/LES.md) and [the task-shift checks](reproduction/les/section4/README.md).

## Robot failure diagnosis

The [ViFailback](https://huggingface.co/datasets/sii-rhos-ai/vifailback-dataset-lerobot) study compares three camera configurations and eleven ridge penalties. Each procedure uses the same 128 training diagnoses, including those used to initialize the auxiliary predictions. A new validation diagnosis counts once. Test labels stay hidden until selection ends and are excluded from the cost.

Mean total labels on 2,000 paired trial splits at $\delta=.05$. The last column gives the share of splits on which the selected model’s mean test log loss was within 0.005 of the best of the 33 fitted models.

| Procedure | g = .001 | g = .005 | g = .010 | Test success at .005 |
|---|---:|---:|---:|---:|
| Full validation | 4,095.2 | 4,095.2 | 4,095.2 | 82.35% |
| Active CV [Zrnic & Candès, 2024](https://proceedings.mlr.press/v235/zrnic24a.html) | 2,878.5 | 2,288.5 | 1,824.1 | 81.65% |
| AT [Kossen et al., 2021](https://proceedings.mlr.press/v139/kossen21a.html) | 2,826.6 | 2,120.9 | 1,537.0 | 81.75% |
| AMS [Hara et al., 2024](https://doi.org/10.1007/s10994-024-06603-1) | 2,728.6 | 2,022.8 | 1,457.8 | 82.00% |
| LES, fixed | 2,084.1 | 1,556.2 | 1,164.9 | 80.80% |
| LES, adaptive | **1,254.3** | **1,150.7** | **964.8** | 81.90% |

At $g=.005$, adaptive LES used **71.9% fewer labels than full validation** and **43.1% fewer than the AMS control**. The latter comparison changes both the review strategy and the tolerance rule. With the same adaptive rule and evidence calculation, replacing AMS ordering with LES ordering saved **11.7%** (1,302.8 to 1,150.7).

The ratio of test success rates was **99.45%** (1,638 / 1,647), with a simultaneous 95% lower limit of 97.21%.

### Holding out entire tasks

When the test panel contains 20 unseen tasks, Algorithm 2 estimates variation across tasks. Rule A discounts the simulated loss correction by the share of validation trials whose task appeared in training. It uses task IDs from development only. At $g=.005$ the two comparisons in Table 8 give different answers to how much this saves.

| Comparison on the first 2,048 task splits | Other procedure | Rule A with LES | Fewer labels |
|---|---:|---:|---:|
| AMS with fixed tolerance | 2,006.5 | 506.9 | 74.7% |
| AMS review order with the same adaptive tolerance and evidence | 522.5 | 506.9 | 3.0% |

Across all 16,384 task splits, including those above, rule A averaged 506.1 labels. It succeeded on **35.45%** of panels and full validation on **32.09%**. Their ratio was 110.48% (5,808 / 5,257). A ratio above one can occur when LES gains more successes than it loses.

Table 10 separates panels by the number of acceptable fits. At $g=.010$, rule A recorded 570 successes against 911 for full validation when only one fit qualified, and 6,954 against 5,827 when several qualified. This grouping uses test outcomes only after selection. [Paired results](reproduction/les/results/published.csv) · [Task replay](reproduction/les/README.md) · [Bounds and weights](reproduction/les/section4/README.md)

## Citation

Anonymous Authors. *Label-Efficient Model Selection with Finite-Sample Guarantees*. Research manuscript, version 12.28. [Software and replication materials](https://github.com/taostat1/label-efficient-comparison).
