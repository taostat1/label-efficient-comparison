# Reproducing LES 12.28

Run the commands from the repository root with a fresh environment. For a small example, install the base package and run `python -m whichlabels.les`. To run all the checks on this page, use

```bash
python -m pip install -e ".[reproduce,replay]"
```

The original experiments used Python 3.12, NumPy 1.26.4, SciPy 1.13.1, scikit-learn 1.4.2, Numba 0.59.1 and threadpoolctl 2.2.0. Set `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` and `OMP_NUM_THREADS` to 1 when comparing individual purchase orders. Floating-point ties can depend on the numerical libraries.

## Check the application tables without raw data

```bash
python reproduction/les/results/check.py
python reproduction/les/section4/check_1228.py
```

The [first check](results/README.md) reconstructs 108 rows in Tables 4–11 from split summaries. To print the recalculated rows, append `--csv`. The [second check](section4/README.md) verifies 62 confidence limits for the task comparisons and matched scores in Tables 9, 14 and 15. Both commands run on the bundled records. The 12.26 calculations remain available through `python reproduction/les/section4/verify.py`.

## Run LES on a simulated validation table

```bash
python reproduction/les/fixed_simulation.py --take 1 --out build/fixed_les
python reproduction/les/run.py select --design normal --take 1 --out build/normal_les
python reproduction/les/run.py evaluate --out build/normal_les
```

The fixed simulation compares LES with uniform sampling and a neutral forecast. Use `--take 512` for its full grid. The normal design runs adaptive LES and computes population losses by Gaussian quadrature after selection. It uses a future panel size of infinity. All three standards (0.001, 0.005, 0.010) and validation levels (0.01, 0.05, 0.10) are crossed on the first 512 draws. Repetitions 513 to 2,000 use level 0.05 only. The seed streams start with 42. Give each new selection run a separate output directory.

## Apply the two algorithms to fitted models

Supply a matrix with one row of validation logits per candidate, a function that reveals a single binary answer, and prior probabilities for the validation trials. The training labels must already have been counted and the candidate fits must stay fixed. This example uses a simulated oracle.

```python
from whichlabels.les import select
from whichlabels.les.simulation import synthetic

_, weights, prior_signs, signs, training = synthetic(0)
logits = -2 * len(signs) * weights

def review(i):
    return int(signs[i] > 0)

for adaptive in (False, True):
    decision = select(logits, review, (1 + prior_signs) / 2,
                      training=training, g=.005, delta=.05,
                      adaptive=adaptive, retention=.95, panel_size=1024)
    print(decision.choice, decision.total, decision.tolerance)
```

To update the auxiliary probabilities, pass a function `prediction(known, remaining)` in place of the probability vector. It receives a vector with values 0 and 1 on reviewed positions and −1 elsewhere, and the indices of the remaining positions. Return probabilities in that index order. The [robot predictor](helpers/replay_helpers.py) uses purchased answers to update a tree ensemble and logit offsets.

For a general binary loss table, use the affine interface in [Algorithm 1](../../src/whichlabels/les/algorithm1.py). A loss with possible values $l_0,l_1$ has constant $(l_0+l_1)/2$ and coefficient $(l_1-l_0)/2$ for sign $2y-1$. Sum weighted coefficients for repeated appearances of the same answer before review. The higher-level `select` example uses mean binary log loss on disjoint training and validation sets.

## Replay ViFailback from prepared inputs

This step requires the study's prepared arrays. The public repository includes summaries and source code. It excludes the videos, feature arrays and individual diagnoses. The [ViFailback archive](https://huggingface.co/datasets/sii-rhos-ai/vifailback-dataset-lerobot) is the source of the trials. Its raw download has a different format. The runner expects the following files in the same row order, as in the study supplement's `data/` directory.

| File | Expected contents |
|---|---|
| `vision.npy` | 5,202 × 3 × 768 DINOv2 features from eight frames per camera, ordered overhead, left wrist, right wrist |
| `state.npy` | 5,202 × 224 arm measurements, reshaped to 16 times by 14 coordinates |
| `task.npy` | 5,202 task identifiers covering 100 tasks |
| `contact.npz` | 5,202 × 54 motion summaries in `features`, with names in `keys` |
| `oracle.npy` | 5,202 diagnoses coded −1 and +1, where +1 denotes a gripper pose error |

Set the environment variable `LES_ROBOT_DATA` to that folder or place the files under `reproduction/les/data/`. The [split generator](helpers/inputs.py) takes one representative per group of identical stored features, holds out one fifth, then assigns 128 development records to training. The [candidate fits](helpers/views.py) use the overhead view alone or one wrist view and the corresponding arm measurements. Ridge multiplies half the squared norm, including the intercept, in the mean log loss. The 11 penalties range from 0.00001 to 2.

```bash
python reproduction/les/run.py select --design trials --take 1 --out build/robot_les
python reproduction/les/run.py evaluate --out build/robot_les
```

The first command records the choices, purchased positions and checksums. Its guarded label interface rejects access to held-out trials. The second verifies those records, then scores the choices and the full-validation reference. At $g=.005$, the first trial split used 1,033 labels for fixed LES and 663 for adaptive LES. Both chose model 27, the right wrist and penalty 0.003. Indices start at zero.

| Argument | Run |
|---|---|
| `--design trials` | Trial split, both algorithms, two caps and the [Active CV, AT and AMS controls](helpers/reference_tests.py) |
| `--design task-controls` | Table 8, nine procedures and full validation on up to 2,048 task splits |
| `--design task-transfer` | Tables 9–10, three correction weights on up to 16,384 task splits |
| `--design tasks` | Archived 12.26 task splits with the trial planner |
| `--design orders` | Additional diagnostic controls on the first 250 trial splits |
| `--core-only` | Both LES procedures on trial splits, or rule A alone on the new task splits |
| `--workers 4` | Run four split jobs in parallel |

Use up to 2,000 partitions for `trials` or `tasks`. In the raw output, `fixed` denotes Algorithm 1, `fzw` denotes Algorithm 2 with the normal-quantile cap, and `fwork` uses the one-standard-error cap. The smaller diagnostic run under `orders` is distinct from the 2,000-split factorial comparisons in [results](results/README.md).

## Refit the whole-task comparisons

These commands require the prepared inputs listed above. Run each selection in a fresh folder. Evaluation reads the saved decisions, checks the review sequence and training fit, then scores all 33 fits on the withheld trials.

```bash
python reproduction/les/run.py select --design task-controls --take 1 --out build/task8
python reproduction/les/run.py evaluate --out build/task8
python reproduction/les/run.py select --design task-transfer --take 1 --out build/task9
python reproduction/les/run.py evaluate --out build/task9
```

Both examples start on split 46000003. At $g=.005$ rule A (`coverage`) uses 287 labels, including 128 for training. In Table 8 the same planner with the AMS review order (`matched_ams`) uses 321. The external AMS control uses 1,995. The first 2,048 partitions of the longer run are exactly the Table 8 partitions. Count each once.

For your own data, add the arguments below to the earlier `select` call with `adaptive=True`. Supply one task ID for each training record and one for each validation column. The planned panel size counts tasks. No held-out features, labels or task IDs enter the call.

```python
decision = select(logits, review, prediction, training=len(train_ids),
                  g=.005, delta=.05, adaptive=True, retention=.95,
                  training_tasks=train_ids, validation_tasks=validation_ids,
                  panel_size=20, task_weight="A")
```

Use `"A"` for the fraction of validation records on tasks absent in training, `"V"` for the corresponding variance-weighted fraction, or a weight from 0 to 1. See [Algorithm 2](../../docs/LES.md) for the simulated test loss and [the procedure key](results/README.md) for all control names. The `test_eligible` output is computed during evaluation only. It gives the one-versus-several grouping of Table 10.

## Rebuild the animation and run the tests

```bash
python docs/robot/render.py
python -m unittest discover -s tests -v
```

The renderer uses [the purchase positions](../../docs/robot/trace.json) in development-set order. It needs Cambria, Liberation Serif or DejaVu Serif. The [older LEC experiments](../../LEGACY.md) remain available separately.
