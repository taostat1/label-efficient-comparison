# Statistical scope

LEC compares training rules for binary object–attribute labels. Each rule fits ridge-penalized logistic regression on fixed feature rows and uses one coefficient vector across attributes. All rules see the same object and attribute indices. Their feature widths may differ because the approximation bound compares their predictions on common evaluation rows.

For fixed cross-validation, the split plan, final training subset, ridge penalty and loss tolerance are specified before annotation. The target is the loss gap under exact fitting on that plan. Repeated uses of an object–attribute label across splits and in the final fit count as one purchase. See the [package guide](ALGORITHM.md) for the API's feature and split checks.

For population risk the training and test laws and training size are specified in advance. The algorithm targets expected loss after training on a fresh sample. Independent paired refits supply an audit estimate in the experiments. For several rules the guarantee concerns the excess loss of the selected rule. The number of purchases depends on the public features, tolerance, available label reuse and comparison target. [Population protocol](POPULATION.md) · [Several-rule pseudocode](ALGORITHM3.tex)
