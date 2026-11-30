# Reproducing a reported result

To check a coverage count or a choice, start with the [path audit](../reproduction/audit.py). To reproduce the values and rounding in a table, use the [table builder](../reproduction/tables.py). To repeat an experiment from its random seeds, use the [four-rule simulation](../reproduction/verify_simulation.py) or the corresponding real-data runner.

The [reproduction guide](../reproduction/README.md) lists the exact commands, required inputs and output files. The [results summary](RESULTS.md) explains which comparisons use exact losses and which use independent audit estimates.
