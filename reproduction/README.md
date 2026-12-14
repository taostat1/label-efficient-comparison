# Reproducing the joint selection study

Use the [study directory](../study) and [reproduction guide](../docs/REPRODUCING.md) for the fixed-plan and population-risk comparisons. Run the following commands in the repository root.

```sh
python study/verify.py
python study/tables.py study/records build/tables
```

The separate utilities in this directory support the two-rule product-sampling examples. Their inputs, output names and stopping rules differ from the joint encoder and penalty study.
