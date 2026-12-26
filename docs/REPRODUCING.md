> This page covers the earlier LEC procedures. [LES 12.26](../README.md) · [Current algorithms](LES.md) · [Replication guide](../reproduction/les/README.md)

# Reproducing the comparisons

[Home](../README.md) · [Algorithms](ALGORITHM.md) · [Results](RESULTS.md) · [Checks](PROOF_AUDIT.md)

## Run a comparison without external data

In a checkout, using Python 3.10 or later, run

```sh
python -m pip install -e .
python -m whichlabels.joint_demo --trace build/fixed.json
python -m whichlabels.joint_demo --k 3 --g .001 --review
python -m whichlabels.selection_demo
python -m whichlabels.selection_demo --g .01
python -m unittest discover -s tests -v
```

The fixed-plan example generates features and labels, runs the pilot, fits the grid and records the audit. The second call schedules two reviews. The population example uses a single training draw so that all designs can be averaged exactly. A fresh draw selects one of 512 objects. The two runs at seed 42 end with an audit decision and a full comparison, respectively.

| Part of the paper | Implementation |
|---|---|
| Algorithm 1, fixed-plan rows and decisions | [fixed_grid.py](../src/whichlabels/fixed_grid.py), [joint.py](../src/whichlabels/joint.py) |
| Algorithm 2, error allowance and evidence through revision | [auto_limit.py](../src/whichlabels/auto_limit.py), [main_audit.py](../src/whichlabels/main_audit.py) |
| End-to-end purchase limit and completion | [purchase_limit.py](../src/whichlabels/purchase_limit.py) |
| Complete population example | [selection_demo.py](../src/whichlabels/selection_demo.py) |
| Additional outward-rounded calculations | [population.py](../src/whichlabels/population.py), [interval_certificate.py](../src/whichlabels/interval_certificate.py) |

The [planning tests](../tests/test_automatic_audit.py) verify the integer minimization against exhaustive enumeration. The population test also checks that a list is complete before revision and that duplicate requests cost only one answer.

## Reproduce the manuscript totals with the supplement

The public [tables](RESULTS.md) contain aggregate results. The post-fit study uses a separate manuscript supplement containing the saved design summaries, forecasts, answers and evaluation records. The real-data input arrays are outside this checkout. In a fresh extracted copy of the supplement, run

```sh
python -m pip install -r requirements.txt
python check_files.py
python verify.py
python run_all.py
```

The reference environment used CPython 3.12.14, NumPy 2.5.4 and SciPy 1.18.1. Verify the checksums first. The last command regenerates files in its working directory. It reconstructs the population bounds, chooses the allowances, replays purchases and checks the reported totals against the supplied ledgers. The external comparisons use saved run records. The main settings have loss tolerance and error probability .05. Changing these values requires corresponding new margins and design bounds.

* `headline.csv` gives the eight mean costs in Tables 3 and 4. `fixed_paths.csv` contains 96 fixed-plan choices. The 40 primary population runs have `draw=-1` in `population_paths.csv`.
* `auto_limits.csv` and `limit_search.csv` record the chosen allowance and search. `check_planning.py` checks all 638 trial counts across twelve combinations of grid and pool.
* `dev_paths.csv` keeps the second text pool separate. The paper reports additional orders on the same pools separately from the main results.
* `python simulation/run.py smoke` reruns a small set of simulation comparisons. Use `python simulation/run.py all` for the full simulation grid.

## Inputs for new samples

The original tasks use [ADE20K](https://ade20k.csail.mit.edu/) and [GoEmotions](https://github.com/google-research/google-research/tree/master/goemotions). See Appendix E for attributes, frozen representations, pilot splits, pool construction and numerical settings. The post-fit calculations start after feature extraction. Rebuilding the fits requires the source data, encoder outputs and rules for constructing the ordered pools.

The [additional checks](../study/README.md) have their own records and commands. Run `python study/results.py --check` to verify its separate results page against those records. Use the supplement for the table numbers and study cohorts above.
