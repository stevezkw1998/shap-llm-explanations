# Does the highest-ranked feature provide the nearest edit?

On 1,152 held-out rows from three new UCI tasks, a one-coordinate
edit reached the opposite probability target on 408 rows. A grid of
up to 17 observed values per input found a feasible edit on 407 of them
but selected the **exact nearest edit on only 100**. A user looking for
any feasible value may have little reason to pay for precision. A user
asking for the smallest supported change has a different objective.

The largest absolute SHAP contribution was a poor selector on steel and a
useful one on beans. Our prespecified cross-domain criterion **failed**.
The satellite point estimate was high, but only 35 rows had a feasible
edit, below the required 40. The criterion for a grid shortfall passed
for exact nearest answers. The general profile speed criterion failed.

All **30,336 non-bias contribution terms** were independently recomputed
within tolerance. Both exact searches agreed with the exhaustive native
reference across **29,568 single-coordinate queries** and 68,089,728
candidate edits. The latter counts reuse the 1,152 rows. The scope is
these fitted models and this one-input query. A feature ranking is
computed relative to the attribution baseline, whereas the edit fixes
all other inputs.

## Selection results

Each domain uses 384 rows. Columns between “Empty” and “Random” count
rows reaching the target. For a single-feature selector, give the
selected feature its **best possible** supported edit. Abs chooses the
highest absolute native SHAP value among editable features. Opposing
chooses the contribution most opposed to the requested change (smallest
for an upward target, largest for a downward one). Gain uses global
training total split gain. Grid evaluates up to 17 values on every
editable feature. Random gives the expected success rate of uniform
single-feature choice conditional on a feasible row.

| Source | Feasible | Empty | Abs | Opposing | Gain | Grid | Random |
|---|---:|---:|---:|---:|---:|---:|---:|
| Steel | 253 | 131 | 127 | 152 | 194 | 252 | 9.6% |
| Bean | 120 | 264 | 111 | 115 | 114 | 120 | 16.3% |
| Landsat | 35 | 349 | 17 | 22 | 11 | 35 | 10.1% |

### Missed feasible cases with the largest absolute contribution

| Source | Missed / feasible | Miss rate | Row resampling range |
|---|---:|---:|---:|
| Steel | 126/253 | 49.8% | 43.8% to 55.6% |
| Bean | 9/120 | 7.5% | 3.3% to 12.8% |
| Landsat | 18/35 | 51.4% | 35.1% to 67.6% |

The pre-analysis rule required misses on at least 20% of feasible rows
in two or more domains with at least 40 feasible rows each. Only steel
qualified. A high pooled rate cannot change this decision.

### Exact nearest answers among feasible cases

Both complete methods returned the same nearest answer. The last column
counts **successful** grid probes whose extra normalized displacement
was greater than 0.01. Unsuccessful grid probes have no displacement.

| Source | Abs | Opposing | Gain | Grid | Both complete methods | Grid loss > 0.01 |
|---|---:|---:|---:|---:|---:|---:|
| Steel | 73 | 86 | 110 | 85 | 253 | 109 |
| Bean | 94 | 98 | 98 | 0 | 120 | 7 |
| Landsat | 9 | 10 | 4 | 15 | 35 | 17 |

| Source | Grid wrong nearest / feasible | Error rate | Row resampling range |
|---|---:|---:|---:|
| Steel | 168/253 | 66.4% | 60.3% to 71.9% |
| Bean | 120/120 | 100.0% | 100.0% to 100.0% |
| Landsat | 20/35 | 57.1% | 40.0% to 73.7% |

The grid criterion required at least 10% missed feasibility or 25%
incorrect nearest results on two qualifying domains. Only the nearest
condition triggered it, on steel and beans. An incorrect nearest answer
can still be very close. On beans, every selected value differed from
the optimum, but only seven missed by over 1% of a training span.

| Source | Grid successes | Mean extra movement | Median | Maximum |
|---|---:|---:|---:|---:|
| Steel | 252 | 1.9% | 0.5% | 52.8% |
| Bean | 120 | 0.3% | 0.2% | 3.3% |
| Landsat | 35 | 1.4% | 1.0% | 4.9% |

These percentages are **differences of normalized distances** expressed
as percentages of a training span. They are not relative errors divided
by the optimal movement. A grid and an optimum can change different
columns. The normalization is a convention, with no cost or utility model.

## Numerical results

| Source | Sample accuracy | Observed edits per row | Occupied global cells | Grid probes | Total native edits | Original coordinates outside fit range |
|---|---:|---:|---:|---:|---:|---:|
| Steel | 82.8% | 15,531 | 713 | 411 | 5,963,904 | 4 |
| Bean | 95.6% | 159,040 | 497 | 272 | 61,071,360 | 0 |
| Landsat | 95.8% | 2,746 | 640 | 612 | 1,054,464 | 6 |

| Source | Paths | With repeated splits | Max attribution error | Max bias error | Max additivity error | Near-zero terms | Sign disagreements | Top rank disagreements |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Steel | 1705 | 743 | 1.07e-6 | 4.08e-8 | 1.46e-6 | 1154 | 0 | 0 |
| Bean | 1372 | 663 | 7.84e-7 | 1.60e-7 | 3.58e-6 | 1152 | 0 | 0 |
| Landsat | 1820 | 382 | 9.05e-7 | 1.15e-7 | 3.25e-6 | 0 | 0 | 0 |

Near-zero counts use absolute contribution <=2e-5. All first-place
ranks among editable inputs agreed and none had a top-two gap within
4e-5. Errors are in class-1 log-odds. Descriptive accuracy uses the
sample labels and a 0.5 decision threshold. It was never used to select
the fits. The full observed-support sweep compared one pair of raw
margin and probability outputs per edit, with exact float32 agreement.
The original coordinate need not be in training support.

## Cost measurements

Warm milliseconds per row across **all** editable features. Each row
uses a median of five timings per method. Saving is the median of
1 − Profile / Compressed on paired rows. A ratio of the two marginal
medians need not give this result. Grid is approximate.

| Source | Profile | Compressed | Grid | Paired saving | Row resampling range |
|---|---:|---:|---:|---:|---:|
| Steel | 1.49 | 2.25 | 1.38 | 29.5% | 25.9% to 33.6% |
| Bean | 0.66 | 1.63 | 1.07 | 55.3% | 52.3% to 58.8% |
| Landsat | 1.25 | 1.91 | 1.81 | 31.2% | 28.8% to 32.4% |

From a fitted model, each cell below gives cumulative milliseconds for
setup, through one row and through 100 rows. This is a fresh support
and index build in an already-running Python process. It includes target
prediction, row handling and the method's required native winner checks.
Each batch total is a single measurement and sensitive to machine load.

| Source | Profile | Compressed | Grid |
|---|---:|---:|---:|
| Steel | 17.38 / 18.47 / 181.41 | 12.85 / 16.10 / 220.95 | 1.13 / 4.18 / 162.25 |
| Bean | 17.30 / 18.81 / 154.92 | 16.39 / 18.27 / 250.98 | 1.72 / 2.56 / 132.35 |
| Landsat | 27.10 / 30.23 / 291.03 | 22.95 / 25.93 / 284.38 | 2.86 / 4.77 / 220.57 |

Steel missed the 30% warm threshold. On Landsat the measured 100-row
total was higher for Profile than for Compressed. Both criteria were
required on every domain. These timings exclude fitting, the independent
reference, and explanation construction. The following separate costs
cover each 384-row dataset and include Python overhead.

| Source | Fit ms | Native contributions and predictions ms | v2 round trip and checks ms | Independent paths ms | Validation sweep seconds |
|---|---:|---:|---:|---:|---:|
| Steel | 145.09 | 111.05 | 371.19 | 198.23 | 33.33 |
| Bean | 267.31 | 127.98 | 376.31 | 244.50 | 302.52 |
| Landsat | 164.34 | 147.29 | 776.68 | 345.52 | 11.99 |

### Independent environment replay

Reapplying the patch in a separate clone and creating a fresh environment
reproduced all three fits, source and reference identities, snapshots,
per-feature decisions and count summaries. The paired warm savings in
steel, bean and satellite order were 26.5%, 53.4% and 30.1%. Profile and
Compressed totals at 100 rows were 268.53 / 356.77, 190.32 / 230.71 and
200.89 / 266.61 milliseconds respectively. The satellite total ordering
reversed on repetition. Steel remained below the warm criterion, so the
overall speed decision did not change.

## Reproduce

Use Python 3.12, Linux x86-64, a C++17 compiler and the pinned optional
[CPU requirements](xgb-requirements.txt). In a fresh clone, run these
commands from the repository root. The local package install supplies the
existing adapter and v2 modules.

```bash
cd research
python3.12 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r xgb-requirements.txt
python3 -m pip install --no-deps ..
python3 -m pip check
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
make evidence-test
python3 -B evidence_data.py --download
python3 -B evidence_replay.py
python3 -B evidence_check.py
```

The offline unit tests use generated inputs. The actual experiment
reads [hashed UCI archives](evidence_data.py), fits new models and
writes ignored aggregate files and case ledgers under `outputs/`. Omit
`--download` when the archives are cached. To inspect a single component,
use e.g. `python3 -B evidence_replay.py --dataset steel`. The joint checker
needs a full run. Run benchmarks without other CPU-heavy processes.
The direct all-value validation can take several minutes.

The [local pre-analysis plan](EVIDENCE_PROTOCOL.md) was frozen as
`3f3de95a83eae0bfd148177d8d60cbc0b54e733761a85c5175bf4fc6904aeba8`
after schema inspection and before fitting these three tasks. It identifies
the exact choices used here. No independent timestamp was obtained.
The [machine-readable record](results/evidence.json) includes the split,
model, reference, support, snapshot and decision digests, uncertainty
ranges, timing and environment. The [checker](evidence_check.py) recounts
every case, compares all deterministic fields and recomputes the local
timing decision. Different libraries or machines can change fitted models,
floating-point output or runtime.

## Sources and design

These three public datasets come from the UCI Machine Learning Repository
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Each is
converted to binary classification solely for this experiment. No source
records or model weights are included.

| Source | Positive class | Fit / holdout | Editable / model inputs |
|---|---|---:|---:|
| Buscema, Terzi and Tastle, [Steel Plates Faults](https://doi.org/10.24432/C5J88N) | Other_Faults | 1,455 / 486 | 25 / 27 |
| [Dry Bean](https://doi.org/10.24432/C50S4B), 2020 | DERMASON | 10,157 / 3,386 | 16 / 16 |
| Srinivasan, [Statlog Landsat Satellite](https://doi.org/10.24432/C55887) | Soil codes 4 or 7 | 4,435 / 2,000 | 36 / 36 |

Convert predictors to float32. Keep the first row of each identical feature
group with consistent binary labels. Remove conflicting groups before
splitting. Only Dry Bean had repeats (68 extra rows). No group had
conflicting binary labels. Split steel and beans with stratification.
Keep the original satellite partitions. No train/test feature vector
overlapped. Draw 384 test rows per source, without replacement. Satellite
neighborhoods can overlap, so distinct vectors do not establish independence.
Exclude the two steel-type indicators only from selection and editing.
Use all columns for fitting. See the original
[steel](https://archive.ics.uci.edu/dataset/198/steel+plates+faults),
[bean](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset) and
[satellite](https://archive.ics.uci.edu/dataset/146/statlog+landsat+satellite)
definitions.

Each positional Booster uses XGBoost CPU 3.1.3 with binary logistic
objective, histogram training, depth 5, 96 trees, learning rate 0.1,
one thread, no early stopping and seed 82013. A base probability below
0.5 requests a probability of at least 0.6. Otherwise request at most
0.4. Compare the native float32 probability against the binary64 target.
Change one coordinate to a value actually observed in that column of
the fit set. Minimize its absolute change divided by the column's fit
span. Break ties by source column order then lower numerical value. Use
exact binary-rational distances. No row is discarded for lacking a solution
or beginning outside a training range.

This is a question about a mathematical predictor. Training values by
column do not preserve joint feasibility. Several bean features are
algebraically related, steel measurements can be redundant and satellite
pixels have spatial structure. The distance has no physical or policy
meaning. There is no claim that any real-world outcome can be changed
by implementing an edit.

## Separate numerical checks

### Attributions

[The native predictor](https://xgboost.readthedocs.io/en/release_3.1.0/python/python_api.html#xgboost.Booster.predict)
supplies non-approximate `pred_contribs` and the last column is its bias.
For this binary model the contributions reconstruct class-1 log-odds.
[The bridge](evidence_bridge.py) also calls independent native margin and
probability paths. It passes the unmodified terms, bias and actual margin
through [the companion adapter](../shap_adapter.py), then serializes,
loads and describes each [v2 record](../shap_local_v2.py). A native JSON
model digest, input order, positive-class meaning and cover semantics bind
the reference. The caller must establish this mapping for a positional
Booster. The bridge checks identity, observed values and each term against
the fitted source. An internally consistent sum alone cannot detect a
permutation of contributions.

For a second calculation, [enumerate small leaf-path games](evidence_paths.py)
using the model's text dump with cover statistics. On each root-to-leaf
path, collapse repeated splits on feature j to two numbers. The first is
an indicator that this row satisfies **all** those turns. The second is
the product of child-to-parent cover ratios for those turns. A coalition
uses the indicator for included features and the cover product otherwise.
Multiply these factors by the leaf value. Evaluate every subset of
distinct path features, accumulate Shapley-weighted differences, then
sum across leaves and trees. Add the initial logit only to the baseline.
Features outside that path are null players. Enumerating distinct
features avoids treating multiple cuts as separate players.

This is an independent implementation of the same path-dependent game
using the fitted tree statistics. It does not test an interventional
background or establish that the model is useful. The exponential
audit is bounded to eight distinct features per path. The [TreeSHAP
paper](https://arxiv.org/abs/1802.03888) describes the underlying tree
attribution setting. We require absolute error at most 2e-5, with no
relative allowance, for each attribution, bias, additivity residual
and independently reconstructed margin. Native outputs are retained.

### Supported score queries

- **Profile.** [Compile the score profile](xgb_model.py) at the fixed
  context in native tree order. Intersect each half-open interval with
  sorted observed training values and drop unoccupied cells. In each
  feasible cell, the closest supported value lies at a neighbor of
  the current coordinate's insertion point, clipped to that cell.
  Recheck every per-feature winner with the native model. Include this
  extra batch in timing.
- **Compressed.** [Precompute the global split partition](observed_support.py)
  and occupied support ranges for all editable coordinates. Score a
  representative from every occupied cell in one native batch per row.
  The model's path is constant inside each such cell. Project to the
  nearest occupied value with the same ordering rule. This is a complete
  control that can reuse its index across rows.
- **Grid.** Select at most 17 equally spaced indices in each sorted
  distinct training support with round-to-nearest-even and both endpoints.
  Use a single native batch across features. This grid can miss narrow
  feasible regions or skip the closest supported value.
- **Reference.** [Independently enumerate all observed edits](observed_reference.py)
  from the fit table. Use the original Booster for every edited margin
  and probability. Scan the feasible values on either side and compare
  rational distances. Check every supported score against the compiled
  profile. Check per-feature values, empty statuses, probabilities and
  the final winner for both complete methods. Check grid answers
  separately using just the grid subset of the direct sweep.

The [replay](evidence_replay.py) checks one set of answers after five
randomized warm repetitions per row and separately checks the first
100 rows from fresh setups. [The analysis](evidence_stats.py) keeps
all features together in each of 2,500 seeded row resamples. The
ranges are descriptive and condition on feasibility for miss rates.

## Prior work and interpretation

[Bilodeau et al.](https://arxiv.org/abs/2212.11870) already demonstrate
limits to inferring model behavior from attributions and motivate direct
model queries. [Albini et al.](https://arxiv.org/abs/2110.14270) study
counterfactual backgrounds and a different recourse score. Our ranking
control uses ordinary native tree attributions. It does not evaluate
CF-SHAP. [Fokkema et al.](https://arxiv.org/abs/2205.15834) discuss
recourse and robustness. The [counterfactual-method comparison](COMPARATORS.md)
also explains why class-oriented and constrained search results should
not be treated as interchangeable with this probability-threshold task.
No priority or state-of-the-art claim is made here.
