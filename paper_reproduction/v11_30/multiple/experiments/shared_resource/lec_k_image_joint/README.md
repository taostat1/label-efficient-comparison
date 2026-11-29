# Four candidates on ADE20K

Each of six pre-existing ADE20K pools supplies the same eight train/validation splits
and three query paths as the compact fixed-plan experiment. A split uses 32 training
and 96 validation objects, each with six attributes. The four rules fit ridge logistic
heads on projected Small, projected Base, native Small and native Base DINOv2
features, with 22, 22, 390 and 774 coefficients, respectively. The penalty is .5.
The prespecified tolerances are .0025 and .005, the familywise error budget is .05,
and cumulative per-pair inspection counts double from 128 to 32,768. Each comparison
starts from the public-feature bound and refines the approximation bound with the
global cache when the bound affects a decision. Counts cover distinct labels purchased
for comparison and final training. Both runs for a path use its original final subset.
Each shared run uses the paper's joint exponential sampling law. Each independent run
uses the archived random seed, and its loss audit, decision, draws and cost are verified
against the earlier independent-sampling record.

The query laws are indexed by the same labeled product across all six pairs. To avoid
an exponential array with one entry per term and draw, superpose independent Poisson
processes for the terms. Write q for their mark distribution, proportional to the
pointwise maximum of the six per-pair mass functions. Term k has first arrival time
T_k, exponential with rate q_k, independently across terms. Hence E_k = T_k q_k is
unit exponential, as required. In arrival order, update each pair's best value
T_k q_k / p_ek. Once its current minimum is below t / max(p_ek / q_k), all arrivals
later than time t are too late to win. When the criterion holds for all six pairs
the draw is complete. The sampler uses the actual representable CDF increments.
Each run is checked on a small example against direct joint exponential draws.

## Results

| Tolerance | Independent mean | Shared mean | Reduction vs independent | Shared selections within tolerance |
|---|---:|---:|---:|---:|
| .0025 | 5,639.17 | 5,191.67 | 7.94% | 18/18 |
| .005 | 5,581.22 | 4,526.39 | 18.90% | 18/18 |

Exact CV and final training averaged 5,641 labels. At .0025 four pools had one
eligible rule and the other two had two. At .005 every rule qualified in every
pool. The shared sampler selected projected Small on all paths at both tolerances.
The two versions used identical label-counting, pairwise intervals and cache
refinements. Their stopping times can differ. The archive also includes the
previous independent runs used for checking the baseline.

## Reproduction

Install Python 3.12, NumPy and SciPy. From the extracted root run

    python experiments/shared_resource/lec_k_image_joint/replay.py

The 72 recorded rows are written to experiments/shared_resource/lec_k_image_joint/paths.csv.
The tree includes all numerical inputs, the relevant whichlabels source files,
and the independent reference paths. The compact files store the native features
of the first attribute plus the relative sign codes and intercepts for the other
attributes, preserving the full signed design. Their values were checked for exact
equality to the original six-attribute matrices before packaging. The pool and
path assignments precede this ablation. Raw streetscape images and model weights
are not required to replay the experiment.
