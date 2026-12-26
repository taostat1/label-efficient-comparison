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

The demo fits 33 models on one simulated training set and runs both procedures on the same validation records. The last command independently recalculates 78 rows of the application tables from saved, anonymized split results. It needs only the Python standard library.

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

The ratio of test success rates was **99.45%** (1,638 / 1,647), with a simultaneous 95% lower limit of 97.21%. When entire tasks were held out, only the middle standard cleared the 95% retention target by its lower limit. [All three standards, deviations and paired outcomes](reproduction/les/results/published.csv)

## Citation

Anonymous Authors. *Label-Efficient Model Selection with Finite-Sample Guarantees*. Research manuscript, version 12.26. [Software and replication materials](https://github.com/taostat1/label-efficient-comparison).
