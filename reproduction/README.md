# Reproduce the experiments

Run all commands from the repository root. The audits and table generation use the Python standard library. Install the research dependencies for simulations and model fitting with `python -m pip install -e ".[reproduce]"`.

| Task | Command | What it checks |
|---|---|---|
| Audit the reported decisions | `python reproduction/audit.py --output build/audit` | Final intervals, tolerance of the selected rule and label counts in the retained paths |
| Rebuild four main tables, five appendix tables and Figure 3 | `python reproduction/tables.py --output build/tables` | LaTeX and TikZ outputs against the [manuscript digests](table_sources/outputs.json) |
| Rerun the four-rule simulation | `python reproduction/verify_simulation.py --rerun` | Decisions, distinct labels and excess losses for all 96 seeded paths |
| Run the package and research regression tests | `python -m unittest discover -s tests -v` | Fixed-CV decisions, prediction bounds, cache reuse, numerical parity and recorded audit counts |

## README animation

The [animation data](../docs/label-replay/path.json) come from the first projected ADE20K pool and its first full-coverage query path at $g=0.005$. The first scene magnifies five adjacent intervals from the actual sampling distribution. Their widths preserve the probability ratios, and the marker is the seeded random draw. The cache scenes follow three selected term draws in order. They attribute each distinct label to its first request within the batch.

The [extractor](../docs/label-replay/extract.py) accepts `--features`, `--labels` and `--schedule` for the prepared `features_public.npz`, `labels_oracle.npz` and `schedule_image_00.npz` of that coverage run. It reruns the installed fixed-CV algorithm and checks the final interval and total purchases against the [path record](records/two_rule_intervals.csv).

To render the animation from the included data, run `python docs/label-replay/render.py --lang en`. The GIFs use Pillow and the Windows system fonts Segoe UI and Microsoft YaHei UI. For Chinese use `--lang zh`. The renderer looks in the Windows Fonts directory by default. On another system, point `--font-dir` to a directory containing the corresponding font files.

## Read the records

The [two-rule records](records/two_rule_intervals.csv) give each path's final interval, choice, tolerance, purchases and reference loss difference. The reference is the exact loss difference for fixed CV and an independent risk estimate for population comparisons. The latter includes a Monte Carlo standard error. Distinguish projected from native features when grouping results, including the two V4 configurations.

The [multi-rule decisions](records/multi_rule_choices.csv) record which rule qualified, how many rules met tolerance, the selected rule's excess loss and its label cost. Match [comparator costs](records/multi_rule_costs.csv) by design, pool, path and tolerance. In fixed CV, paths from one pool share the same split plan. The cost includes labels still missing for the final fit. The [results summary](../docs/RESULTS.md) identifies the denominator for each saving.

## Fixed cross-validation and population risk

The [fixed-CV API](../src/whichlabels/api.py) accepts public feature arrays, a split plan and a label provider. The [population protocol](../docs/POPULATION.md) describes block generation, cumulative betting and paired refits. The [interval routines](population/intervals.py) and [stopping routines](population/stopping.py) implement the population calculations.

The two real-data tasks use six attributes per ADE20K image and eight per GoEmotions comment. To repeat fits on the original objects, obtain the datasets and prepare the feature and label arrays. The [file manifest](records/feature_files.json) identifies the prepared arrays for the projected designs. [ADE20K](https://ade20k.csail.mit.edu/) · [GoEmotions](https://github.com/google-research/google-research/tree/master/goemotions)

The [native-image replay](native_image_replay.zip) includes the extraction and experiment scripts for the 384- and 768-dimensional DINOv2 features. It also contains recorded outputs and their checksums. To verify the records without fitting models, run

```bash
python -m zipfile -e reproduction/native_image_replay.zip build/native
python build/native/replay.py verify-records
```

See `build/native/README.md` after extraction for feature preparation, the fixed-CV runs and the independent population-risk audit. The native population block calculations require CUDA-enabled PyTorch. The checks in the table above use the included records or generate their own data.

## Multiple rules

The [scheduler](multiple/experiments/shared_resource/pair_scheduling/policies.py) starts with all surviving pairs, then directs draws to the rivals still blocking a candidate's certification. Both the [fixed-CV runner](multiple/experiments/shared_resource/pair_scheduling/fixed.py) and [population runner](multiple/experiments/shared_resource/pair_scheduling/population.py) use that schedule.

The [real-data replay](multiple/experiments/shared_resource/startup/final_replay.py) uses the prepared experimental features and label pool. The four-rule ADE20K experiments use 128 training and 128 validation images per split and 128 images for final training. The eight-split plan is the first eight splits of the 32-split plan. The three-rule GoEmotions experiment uses the population-risk target. Each path is audited against the best rule for that target.

The [four-rule simulation records](records/four_rule_simulation.csv) cover 12 pools, two paths per pool, two tolerances and two sampling arms. The `--rerun` command above generates the simulation data and compares each path to its record.
