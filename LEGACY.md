> Archived LEC implementation · [Current LES](README.md)

# Label-Efficient Joint Model Selection and Regularization with Finite-Sample Guarantees

[简体中文](LEGACY.zh-CN.md) · [Algorithms](docs/ALGORITHM.md) · [Results](docs/RESULTS.md) · [Reproduction guide](docs/REPRODUCING.md)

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

## Try the two algorithms

From a checkout with Python 3.10 or later, run

```sh
python -m pip install -e .
python -m whichlabels.joint_demo --trace build/fixed.json
python -m whichlabels.selection_demo
```

The first example reproduces the fixed-plan animation. The second integrates over the training distribution exactly in a small logistic model. At the default seed the population example buys 263 of 513 labels. It selects an error allowance, checks a list of 24 positions and revises the bound once. Run `python -m whichlabels.selection_demo --g .01` to see the same problem with a tighter tolerance and an exact final comparison.

## What one answer changes

| Target | Preparation | Effect on the comparison |
|---|---|---|
| [Fixed CV](docs/ALGORITHM.md#fixed-cross-validation) | Fit all rules on the training splits. | Add the signed coefficients of a validation answer across splits. Its effect on each loss difference is exact. |
| [Population risk](docs/POPULATION.md) | Obtain the test panel and part of the training pool. | Use the training equations to bound how a prediction error changes the expected loss difference. |

Both algorithms check one proposal against the full grid. A purchase updates every comparison that uses the answer. The final choice $\widehat a$ satisfies

$$
\Pr\{ L_{\widehat a}>\min_{a} L_a+g\}\le\delta
$$

under the [assumptions for the audit and its completion](docs/SCOPE.md). The [purchase guide](docs/PLANNING.md) explains how Algorithm 2 sets the number of prediction errors to allow, which labels it checks first and when it revises the bounds. The user supplies $g$ and $\delta$. The error count is chosen from the forecasts before the first audit draw.

## Total label cost

The experiments use Small and Base encoders, with Large added on the wider grid. Each encoder has eleven penalties. At $g=\delta=.05$ the following means include the pilot, the comparison and final training. A repeated answer costs nothing.

| Target | Dataset | Full table | LEC, 22 rules | LEC, 33 rules | Saved vs. full |
|---|---|---:|---:|---:|---:|
| Fixed CV | ADE20K | 6,144 | 457.5 | 471.5 | 92.3–92.6% |
| Fixed CV | GoEmotions | 8,192 | 443.1 | 461.5 | 94.4–94.6% |
| Population risk | ADE20K | 15,360 | 10,596 | 10,604 | 31.0% |
| Population risk | GoEmotions | 20,480 | 15,559 | 15,403 | 24.0–24.8% |

[Results and external comparisons](docs/RESULTS.md) give the standard deviations, sample sizes and completion counts. The [reproduction guide](docs/REPRODUCING.md) distinguishes the self-contained examples from the runs that require the manuscript supplement.

## Citation

Anonymous Authors. *Label-Efficient Joint Model Selection and Regularization with Finite-Sample Guarantees*. Research manuscript. [Software and experiment records](https://github.com/taostat1/label-efficient-comparison).
