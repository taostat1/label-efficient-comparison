# Numerical checks for the theoretical examples

| Quantity | Calculation |
|---|---|
| Dense two-rule construction | [Rational-arithmetic check](../reproduction/checks/recheck_dense_fractions.py) reconstructs the polynomial over the signed label table and computes the design quantities. |
| Prediction-space error certificate | [Upper-bound check](../reproduction/checks/check_prediction_example.py) evaluates the certificate on the same dense design. |
| Label complexity as the number of rules grows | [Candidate-order check](../reproduction/checks/check_candidate_orders.py) evaluates the two finite constructions across rule counts. |

Run a script from the repository root with `python reproduction/checks/<filename>.py`. The candidate-order check uses NumPy and SciPy and writes `lower_bound_designs.csv` next to the script. The [experimental audit](../reproduction/audit.py) checks intervals and choices on the published paths.
