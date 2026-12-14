# Numerical checks

[Home](../README.md) · [Scope](SCOPE.md) · [Experiment records](../study/records)

The selection proof separates three operations. The first turns a sign into a test factor. The second bounds the change in a fitted model when that sign changes. The third averages the training bounds over fresh designs. Each operation has a different numerical check.

## Sampling and stopping

```sh
python study/checks/exact.py
python study/checks/allocation.py
python study/verify.py
```

[Exact arithmetic](../study/checks/exact.py) enumerates every binary table on five signs, including branches with a new proposal. It checks the conditional mean inequality at 4,624 nodes with a true adverse claim. A separate count example tests the strict threshold, and a two-design example verifies the product argument for simulated upper bounds.

[The allocation check](../study/checks/allocation.py) computes the first-draw log growth directly by summing over positions and both answers under the forecast. It tests 1,296 combinations of rows and sampling laws. The numerical search ends at the upper limit in 447 of them. Theorem 2 bounds the loss from using 33 bisections to within an additive $5/2^{34}$ in its lower bound for the predicted first-draw growth.

Independent replays cover 96 initial fixed-plan decisions, 24 initial population decisions and 16 decisions on two additional pools, text pool 1 and image pool 2. Each replay supplies only the next requested sign. It checks the purchased prefix, the proposal's acceptance and each recorded closing index. The [terminal checker](../src/whichlabels/check_audit.py) takes an order, its answers, the rows, the initial probabilities and the stakes. It recomputes the test in 128-bit ball arithmetic. A row needs either a verified deterministic pass or a verified threshold crossing at its recorded time.

[The receipt verifier](../study/verify.py) checks hashes, unpaired or duplicate runs, training and test totals, cell sizes, recorded decisions, evaluation scores and consistency of the terminal checks. It works with aggregate records. Running the interval replay on new data requires the corresponding purchased signs.

## Training and validation fits

```sh
python -m pip install -e ".[intervals]"
python study/checks/check_prices.py
```

The [signed-loss checker](../src/whichlabels/interval_certificate.py) encloses a local upper bound with Arb through python-flint. Its inputs are the stored binary floating-point feature rows. It encloses the fit residual and its effect on the logits, the scalar inequalities over entire intervals, positive definiteness and the final quadratic. It can use a deterministic cap when a local check fails. The computation splits a large test panel into short blocks to bound memory use.

The [independent comparison](../study/checks/check_prices.py) solves the original logistic equations in the coefficient coordinates at 192-bit precision. The two implementations use different fit representations. Eight artificial tables, three designs per table, eleven penalties and both loss directions give 528 bound checks. Of these, 513 used the local check and 15 used the cap. All 4,576 distinct signed losses across the relevant completions were covered. The [recorded slack](../study/records/outward_checked.csv) measures the distance to the upper bound.

For the two original fixed plans per corpus, the [fit checks](../study/records/verified_fixed.csv) cover 660 fits. They combine the gradient allowance, the absolute intercept discrepancy and the sum of absolute validation-coefficient discrepancies. The bound therefore holds for every completion of the validation signs. The largest single-rule bound was below $9.51\times10^{-9}$. Every pairwise allowance in these runs was $2.5\times10^{-5}$.

## A population choice from start to finish

```sh
python study/checks/whole_selection.py
```

The [small example](../study/checks/whole_selection.py) has 64 possible training objects, a single labeled test object and one training draw per fit. One encoder assigns +1 and the other −1 to each training object. Both test features are +1. Each encoder has penalties 1 and 2. The auxiliary signs are all positive, with two errors on the hidden table. The first combination minimizes the loss predicted by this table.

Each signed bound uses 4,096 fresh design draws at level $1/128$. The directional levels and the audit level $1/32$ sum to $3/64$. The error-count row also uses $3/64$. The program bounds each signed fit and averages by interval arithmetic. Positive integer weights give the actual conditional draw probabilities under uniform random bits. The interval checker reconstructs the factors using those weights and the original prices.

In this example the count passes at purchase 11. The rival rows pass at 13, 8 and 7. Only after the decision does the program compute the true means by enclosing the logistic root for every possible training design. Their values are approximately 0.52512, 0.59510, 0.90112 and 0.80353. Only the proposed combination meets the tolerance $1/16$. The 13 purchases measure training answers through selection in this numerical check.

## Population calculations

On each first additional pool we checked the first training design for the Base proposal and for Small at the weakest penalty. All four [full-panel checks](../study/records/native_actual.csv) used 64 training draws, every observed attribute of the 512 test objects and only the imputed or previously paid training signs. The proposed signed intercept covered the independent primal enclosure. Additional checks use [four training draws](../study/records/native_native.csv) and [64 training draws](../study/records/native_full.csv) on eight test objects.

The batched population calculation uses double precision and checks residuals. The recorded audit crossings are conditional on the computed training rows. The independent interval calculations cover the artificial tables and the specified samples of real designs. The large batched calculations have no end-to-end interval enclosure.

With PyTorch installed, the following checks exercise the batched training equations, sparse and empty masks, repeated draws and exhaustive selection on small finite populations.

```sh
python study/simulation/check_equations.py --pools 1 --spot
python study/simulation/test_support.py
python study/simulation/full_check.py --worlds 1
```

Omit the command-line options to run the full checks. In the ten-pool exhaustive study, the training distribution has 64 equally weighted draws, six attributes remain unknown on separate objects and the sampler has 720 possible orders. Enumeration includes combinations for which the initial proposal violates the tolerance. All test outputs are saved under `build` or printed to the terminal.
