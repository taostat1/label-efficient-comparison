# Reproducing the comparisons

[Home](../README.md) · [Study files](../study) · [Results](RESULTS.md) · [Numerical checks](PROOF_AUDIT.md)

Each run counts distinct object–attribute answers from the first pilot purchase through final training. One answer can serve the pilot, several fits, the audit and the final sample. Reset the cache between methods.

## Start with the reported numbers

Run these commands from the repository root with Python 3.10 or later. Both use the standard library.

```sh
python study/verify.py
python study/tables.py study/records build/tables
```

The first command verifies the checksums, pairs methods on the same inputs and checks the ledger arithmetic. The second regenerates the numerical rows for the paper's LaTeX tables. Calculations use the unrounded per-run records. A fresh checkout contains all inputs for these two commands.

| Record | Unit of observation |
|---|---|
| [original.csv](../study/records/original.csv) | One run of a real-data method on the initial experiments or a diagnostic plan |
| [new_pools.csv](../study/records/new_pools.csv) | One run on a new pair of training and test pools |
| [independent_losses.csv](../study/records/independent_losses.csv) | One combination evaluated on fresh training draws and the full test panel |
| [pool_checks.csv](../study/records/pool_checks.csv) | One new pool with auxiliary prediction and input checks |
| [simulations.csv](../study/records/simulations.csv) | One simulated fixed-plan, population or prediction-error comparison |
| [reviews.csv](../study/records/reviews.csv) | A simulated run in the proposal review study |

Match real-data outcomes by `group, domain, k, pool, panel, plan, order` before comparing methods. The grid is in encoder order, with eleven increasing penalties per encoder. Indices start at zero. A choice of −1 records an unresolved comparison. Include its purchases in the method mean. The reference for savings in each column is the least costly external control that issued a choice on every run in that column.

In real-data records `total = train + validation`. The training count already includes the additional cost of final fitting. The `final_extra` field records the part bought only for that fit. In a successful audit, `opening` counts purchases before the first audit query and `grid_stop` counts subsequent purchases for the full grid. A prefix for the recommended penalties uses the same purchase order. It isolates the cost of checking the other penalties.

For LEC on the additional pools, `queries` counts audit purchases and `completion_labels` counts any further purchases on the independent fallback. On a successful audit, `count_stop` records the first time the error-count row passed. The field `last` identifies the final comparison by its zero-based rival index. The codes −1 and −2 respectively denote the count row and a tie among several rows. These closing times are measured from the start of the audit.

For each new pool, `largest_row2` and `largest_row3` evaluate the original loss bounds on the realized error pattern after selection. They give the maximum over challengers including the numerical allowance. `challenger2` and `challenger3` identify maximizers. `above_limit2` and `above_limit3` count loss bounds above .05. These diagnostics use the complete answers and never enter the selection rule.

The reference score for fixed CV is computed on all validation answers. Population scores on image and text data use independent Monte Carlo evaluation. They measure performance after selection. The simulated population model permits exact evaluation.

## Generate the simulated comparisons

```sh
python -m pip install -e ".[reproduce,intervals]"
python -m unittest discover -s tests -v
python study/simulation/run.py smoke
python study/simulation/run.py all
```

The short run covers each simulation family. The full run can take several hours. It generates the data, chooses a combination, calculates its cost, then checks both against the stored outcomes. To run one family, replace `all` with `fixed`, `reviews` or `population`. Seeds, label caches and purchase counters are in [support.py](../study/simulation/support.py). The [tested package versions](../requirements-tested.txt) describe the environment used for the checks.

The initial fixed plans use 40 pools per setting. The proposal study at .001 and .005 uses 60 further pools per setting, with four combinations of noise and signal strength. The review at .05 is also evaluated on the initial plans. A review reuses paid answers. A new proposal starts fresh tests with its own error allowance.

## Work from local image or text data

The public records contain counts, losses and diagnostic results. Rebuilding individual fits requires local encoder outputs and an answer source. Obtain [ADE20K](https://ade20k.csail.mit.edu/) and [GoEmotions](https://github.com/google-research/google-research/tree/master/goemotions) under their respective access conditions. The paper's appendix on image and text comparisons gives the attributes, feature transformations, auxiliary predictors and sampling protocol.

The [sample indices](../study/settings/samples.csv) give the object order and the prescribed splits without any answers. Run `python study/simulation/samples.py --output build/indices` to export the fixed plans, pilot samples and final draws. The [data guide](../study/simulation/AUXILIARY.md) defines the corpus order and attributes.

1. Keep a separate answer source. Give the selection routine access to one answer at a time through the purchase callback. Reserve full-table evaluation for a separate pass.
2. Use the [pilot](../src/whichlabels/pilot.py) to recommend one penalty per encoder. The recommendations also define the smaller comparison used to measure the incremental cost of the full grid.
3. For fixed CV, label the union of the training splits. Record the validation logits of every combination for every split. [fixed_rows](../src/whichlabels/fixed_grid.py) merges repeated occurrences of each attribute. The [worked example](../src/whichlabels/joint_demo.py) passes the resulting rows and auxiliary predictions to `choose_fixed`.
4. For population risk, use the [input layout and training calculation](POPULATION.md). Freeze the proposal and use fresh draws for the bounds. [decision.py](../study/decision.py) exposes both audits with a callback on the original flat index.
5. Repeat each method from the same starting conditions. The [fixed controls](../study/simulation/controls.py) and [population controls](../study/simulation/external.py) adapt the published acquisition criteria to the shared comparison grid.

The [auxiliary prediction guide](../study/simulation/AUXILIARY.md) gives the input shapes, attribute codes and purchase callback for both targets. Its two entry points generate validation sign means or the opening training predictions. The [replay checks](../study/records/auxiliary_fixed.csv) use the stored features and the labels paid for by the original run.

The [encoder comparison program](../study/simulation/encoders.py) has three input modes. It solves the ridge equations in the span of the training rows and checks the gradient in the original coordinates. In fixed mode, provide the encoder arrays on 1,024 objects, object indices `train0, test0` through `train4, test4`, a flat `paid` vector of signs with zero for each unpaid answer and `aux` containing predicted sign means in increasing order of unpaid position. In proposal mode, provide the population input from [the training guide](POPULATION.md). Both modes operate on paid or predicted signs. Reference mode needs the complete binary table.

```sh
python study/simulation/encoders.py fixed inputs/image_fixed1.npz build/fixed.npz --domain image --k 3
python study/simulation/encoders.py proposal inputs/image_pop.npz build/forecast.npz --domain image --pool 1
python study/simulation/encoders.py reference inputs/image_pop.npz build/evaluation.npz --domain image --pool 1 --labels ../private/pool1/image.npy
```

The fixed output goes to `decision.fixed`. The proposal output gives the losses on 128 exploratory training designs and the nominees for both grids. The reference output has 1,024 independent evaluation designs. To check the solver on a few draws, append `--limit 2` to a population command. Only the complete exploratory run writes nominees.

For the batched population controls install PyTorch separately. Store the six encoder and attribute arrays listed in the [population input layout](POPULATION.md) in `inputs/image_pop.npz`. Store the scalar random seed, pilot object indices for the two grid sizes and final indices in `inputs/pop_image1.npz` with keys `seed, ids2, ids3, final`. The simulator reads a separate binary array of shape 2,560 by 6. For text substitute `text` throughout and use eight attributes.

```sh
python study/simulation/external.py inputs ../private/pool1/image.npy build/controls.csv --domain image --pool 1 --panel 1 --order 1 --smoke
```

The short command checks one batch. Omit `--smoke` to run the eight controls on both grids. Each has its own ledger. On the initial pool use `--pool 0` and three orders for each panel. The three additional pools use two orders per panel. Each pool has two pilot and final samples.

## Computing the population bounds

Use the [settings](../study/settings) for the corresponding data set, pool and grid. The first additional image pool uses more simulated training designs and a longer search for the multipliers. The other five pools use shorter searches. All six have the same label accounting and decision criterion. The settings were fixed before the audit draws.

## Run one audit from the fitted rows

The [purchase program](../study/simulation/purchases.py) reads one answer at a time from a private binary table. It first charges the opening positions and checks that they contain the stated answers. It then passes only a purchase callback to the audit. It reports the chosen encoder and penalty, opening bill, later queries, any completion cost and the final bill as JSON. The experiments include the final sample in the opening set.

```sh
python study/simulation/purchases.py fixed build/fixed.npz ../private/image_plan1.npy --domain image --panel 1 --order 1
python study/simulation/purchases.py population build/image/rows.npz ../private/pool1/image.npy --features inputs/image_pop.npz --domain image --pool 1 --panel 1 --order 1
```

Use the binary table created by [answers.py](../study/simulation/answers.py) for the exact sample. Keep it outside the repository. For fixed CV, `--panel` identifies plan 1 or 2 and orders run from 1 to 12. Population pool 0 uses three orders per panel. Additional pools 1 through 3 each use two. The program constructs the corresponding random stream before selection. The two grid sizes use the same stream.

The population example requires the training calculation above. The candidate in the settings must agree with the proposal made on the imputed data. If the check fails, the program charges the remaining answers and evaluates the geometric-mean fallback on 4,096 fresh designs. This is the fallback for the additional pools. The original population runs all passed the audit. Independent reference losses never enter this command.

## Check the arithmetic behind a decision

[PROOF_AUDIT.md](PROOF_AUDIT.md) gives commands for the rational enumeration, first-query allocation check, interval calculations, a complete four-rule population choice and exhaustive small populations. The public hashes validate the archived records. Replaying a particular purchase sequence also requires the fitted rows, the auxiliary predictions and the purchased answers from that run.
