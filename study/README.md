# Additional experiment records and numerical checks

[Overview](../README.md) · [Results](../docs/RESULTS.md) · [Reproduction guide](../docs/REPRODUCING.md) · [Checks on the proofs](../docs/PROOF_AUDIT.md)

For the primary comparison tables use the [manuscript reproduction guide](../docs/REPRODUCING.md). The commands here check the [additional comparisons](RESULTS.md) in this directory.

Run the following commands from the repository root. The first two require only the Python standard library.

```sh
python study/verify.py
python study/tables.py study/records build/tables
python study/simulation/run.py smoke
```

The [decision adapter](decision.py) exposes the same two operations for fixed plans and population risk. The caller supplies the fitted comparison rows and a function that reveals one requested answer. The [examples](../docs/ALGORITHM.md) explain the difference between a validation correction and a training error bound.

## From labels to a bill

- [Original comparisons](records/original.csv) contain the fixed plans, initial population pools, alternative query orders and additional plans.
- [Replication](records/new_pools.csv) has two grid sizes, three fresh pools per corpus and four runs per grid and pool. Each run starts afresh. The paired control shares its inputs with the selection procedure but pays for its own answers.
- [Auxiliary predictors](simulation/AUXILIARY.md) use fixed training labels or two uncertainty passes on new pools. The records check the purchase sets and the resulting predictions.
- [Independent evaluation](records/independent_losses.csv) gives mean test losses on fresh training samples. [Pool checks](records/pool_checks.csv) verify that preparing the proposal gives identical outputs when the unpaid answers are inverted.
- [Cost scenarios](records/planning.csv) use forecast signs and comparison coefficients before the audit. The [planning guide](../docs/PLANNING.md) separates these bounds from realized costs.
- [Simulations](records/simulations.csv) and [reviews](records/reviews.csv) store the decisions and costs used to compare nomination strategies. The [simulation runner](simulation/run.py) rebuilds these trials from seeds.

The fields `k` and `pool` denote the number of encoders and the object sample. The eleven penalties per encoder are in ascending order. Index zero denotes the first penalty of Small. For example, index 16 denotes the sixth penalty of Base. The value `-1` denotes an unresolved selection. The field `accepted` uses exact loss when available and otherwise uses the independent evaluation. Values of `issued` record whether a selection was returned.

## Verification

The `api_` files record replays that were given only the next requested answer. The `passes_` files count verified comparisons at their recorded stopping times. These replays cover all initial decisions and two additional pools, text pool 1 and image pool 2. [Search settings](settings) identify the simulation size and numerical search for each signed population bound. [Training calculations](simulation/training.py) use these settings with the [local input arrays](../docs/POPULATION.md).

[SHA256SUMS](records/SHA256SUMS) covers every public CSV in the records directory. Checksums use LF line endings. The public files omit raw comments, images, native embeddings and individual real label sequences.
