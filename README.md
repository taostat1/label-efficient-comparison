# Label-Efficient Joint Model Selection and Regularization with Finite-Sample Guarantees

[简体中文](README.zh-CN.md) · [Algorithms](docs/ALGORITHM.md) · [Results](docs/RESULTS.md) · [Reproduction guide](docs/REPRODUCING.md)

One label answers one question about one object. An image may contain a road, a car and a person. Paying for the road label leaves the other two questions open.

Label-Efficient Comparison (LEC) uses answers already purchased to predict the missing ones. It proposes an encoder and a ridge penalty, then checks that pair against **every combination** on the grid. Each new answer updates all comparisons that depend on it. The audit stops as soon as it has enough evidence for one choice.

[![A fixed-plan audit of 22 combinations. One answer updates up to 21 comparisons.](docs/joint-replay/audit.gif)](docs/joint-replay/path.json)

<details>
<summary>Read the replay at your own pace</summary>

This is a simulated example with two encoders, eleven penalties and four attributes. Each encoder's pilot recommendation is .01. The predicted losses favor encoder A at .001. The full grid remains eligible.

| Stage | What the audit observes |
|---|---|
| Fit | The five training sets use 320 distinct labels. These include 40 pilot labels and the entire final sample. |
| Start | Four of the 21 rival comparisons pass for every possible completion. |
| Query 14 | The answer to attribute 1 on object 1,791 brings 13 more comparisons over their thresholds. |
| Query 19 | Object 812 lacks attribute 3 despite a predicted probability of .65. The audit uses the observed answer. |
| Query 22 | The last comparison passes. The final fit uses only previously purchased labels. |

The total is 342 of 8,192 labels. A separate full-table calculation puts the selected pair .00238 above the best mean log loss. The tolerance is .05. [Recorded draws](docs/joint-replay/path.json) · [Static view](docs/joint-replay/audit.png)

</details>

## Run a decision

Use Python 3.10 or later from a checkout of this repository.

```sh
python -m pip install -e .
python -m whichlabels.joint_demo --trace build/fixed.json
python -m whichlabels.joint_demo --k 3 --g .001 --review
```

The second example schedules two chances to replace the proposal at a tighter tolerance. A replacement keeps the labels and starts a fresh test.

```sh
python -m pip install -e ".[intervals]"
python -m whichlabels.joint_demo --population
```

The small population example uses four combinations, simulated training samples and outward-rounded bounds. The [population guide](docs/POPULATION.md) describes the larger image and text experiments.

## Two targets, one audit

| Target | Labels available for prediction | Effect of an incorrect prediction |
|---|---|---|
| [Fixed cross-validation](docs/ALGORITHM.md#fixed-cross-validation) | The union of the training sets | Fitted logits give the exact change in a validation loss difference. |
| [Population risk](docs/POPULATION.md) | A test panel and part of the training pool | The training equations bound the change in expected test loss over fresh training samples. |

Let $a$ index an encoder and penalty, $L_a$ its target loss, $g$ the tolerated excess loss and $\delta$ the error limit. The selection guarantee is

$$
\Pr\left\{\text{a choice is issued and } L_{\widehat a}>\min_a L_a+g\right\}\leq\delta .
$$

The pilot recommends penalties for comparison. Any grid entry can win. Fixed CV can finish by scoring the complete plan. A population comparison may return no choice after its independent final check. [Scope of the guarantee](docs/SCOPE.md) · [Numerical checks](docs/PROOF_AUDIT.md)

The [label cost guide](docs/PLANNING.md) gives a worked example for correct predictions and a cost curve for imperfect predictions. It also shows how to reserve enough labels to complete selection when forecasts are poor.

## Rebuild the tables

```sh
python study/verify.py
python study/tables.py study/records build/tables
python study/simulation/run.py smoke
```

The first two commands use the standard library. The third regenerates simulated comparisons and checks the resulting decisions and bills. The public records contain aggregate outcomes for each run. The [reproduction guide](docs/REPRODUCING.md) separates the data-free checks from experiments that require the source datasets and encoder outputs.

## Citation

Anonymous Authors. *Label-Efficient Joint Model Selection and Regularization with Finite-Sample Guarantees*. Research manuscript. [Software and experiment records](https://github.com/taostat1/label-efficient-comparison).
