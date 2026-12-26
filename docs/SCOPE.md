> This page covers the earlier LEC procedures. [LES 12.26](../README.md) · [Current algorithms](LES.md) · [Replication guide](../reproduction/les/README.md)

# Statistical scope

[Algorithms](ALGORITHM.md) · [Costs](PLANNING.md) · [Numerical checks](PROOF_AUDIT.md)

## Target and selection error

Features, the grid of encoders and positive ridge penalties, the loss definition and the sampling laws are prespecified. Each rule fits a shared logistic coefficient vector across attributes. Dimensions may differ by encoder. A fixed plan averages loss over its given splits. Population risk averages test loss over fresh training samples drawn with replacement from a finite training pool.

The error event is selecting a rule whose target loss exceeds the full-grid minimum by more than $g$. With log loss, a tolerated relative drop $\rho$ in the geometric mean probability assigned to correct answers gives $g=-\log(1-\rho)$. Thus $g=.05$ permits a drop of about 4.88%.

## One proposal against all rivals

Fix the full table and the history used to nominate one rule. If its loss exceeds the minimum by more than $g$, at least one comparison against a minimizer is adverse. Accepting the proposal requires a false pass on that comparison whenever the bounds and count are valid. The test can therefore use the same level for every rival. More rivals may still delay the last pass. A replacement in fixed CV starts a fresh test with a separate error budget.

## Revising a population bound

The initial simulation must cover the family of admissible counts with a common design event. After the priority list is observed, keep the proposal and use fresh simulations for the revision. The probability budget in Corollary 2 covers the two simulations, count test, loss comparisons and any independent completion.

| Component | Allocation in the population experiments |
|---|---:|
| Count at the forecast ceiling | $0.98\delta$ |
| Count below the ceiling | $0.74\delta$ |
| Loss check without a revision list | $0.74\delta$ |
| Loss check with a revision list | $0.50\delta$ |
| Each set of design bounds for one rival | $0.24\delta$ |
| Independent completion | $0.02\delta$ |

These levels apply to different events. At $\delta=.05$ each set of simulated design bounds uses .006 per direction. Under a valid count the loss check can rely on a single adverse rival. If the count fails, accepting the proposal requires a false count pass. The two cases give the maximum in equation (28). Repeated inspection uses the same evidence process.

## What a run establishes

Both complete algorithms return a rule and count all labels purchased through final training. A standalone audit can return a request for completion. Its caller must then apply an independent comparison. The finite-sample claim requires valid loss bounds and the stated sampling and numerical conditions. The independent evaluation in the real population study estimates excess risk. Numerical residual checks and the outward-rounded examples are described [here](PROOF_AUDIT.md).
