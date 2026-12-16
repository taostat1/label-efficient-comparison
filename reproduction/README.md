# Reproducing the joint selection study

Use the [reproduction guide](../docs/REPRODUCING.md) for the main fixed-plan and population-risk comparisons. The files here are additional calculations. Run the following commands in the repository root.

```sh
python study/verify.py
python study/tables.py study/records build/tables
```

The separate utilities in this directory support the two-rule product-sampling examples. Their inputs, output names and stopping rules differ from the joint encoder and penalty study.
