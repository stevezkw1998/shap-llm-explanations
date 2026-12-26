# Binary XGBoost replay

**The score checks passed. The general speed criterion failed.** With the
same feasibility bound in the direct traversal and the interval method, the
paired median saving on observed inputs was +8.7% on Banknote, +1.0% on
Rice and −8.5% on HTRU2. All fall short of the prespecified 30% threshold.
The interval method was faster on the measured 100-query workloads than
calling the official native predictor on all global cells. The two comparisons
answer different engineering questions.

This is an extension to a model family discussed in the [companion
paper](https://arxiv.org/abs/2409.00079v2). It tests model responses to
numerical edits. It does not reproduce the paper's language-model experiment.

## Run

From the project root on Linux x86-64 with g++ 14.2.0 and Python 3.12.16,
use a fresh virtual environment. No GPU or model download is required.

```bash
cd research
python3.12 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r xgb-requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
make xgb-test
python3 -B xgb_data.py --download
python3 -B xgb_replay.py
python3 -B xgb_check.py
```

The [frozen local protocol](XGB_PROTOCOL.md) specifies the splits, models,
seeds and decision criteria. Its digest is checked before fitting. The scripts
write per-query records locally in `outputs/`. The [public summary](results/xgb.json)
includes the serialized model and answer digests, timings, row counts, observed
and masked arms, the data hashes and the environment. The checker compares
the regenerated ledger against the deterministic fields and recomputes the
timing summaries. Timings vary across runs.

## How to use the query

The following short fixture exercises the actual compiled entry point. Use a
trusted in-memory `xgboost.Booster` trained on a dense float32 matrix with NaN
as the missing value. Keep the model and column order unchanged after setup.

```python
import numpy as np
import xgboost as xgb
from xgb_model import Snapshot

X = np.array([[-2.0], [-1.0], [0.0], [1.0]] * 20, dtype=np.float32)
y = (X[:, 0] >= 0).astype(int)
model = xgb.train(
    dict(objective="binary:logistic", tree_method="hist", max_depth=1, nthread=1),
    xgb.DMatrix(X, label=y, nthread=1), num_boost_round=1
)
snapshot = Snapshot(model)
result = snapshot.solve(X[0], 0, -2.0, 1.0, 0.6, True)
assert result.value == 0.0 and result.probability >= 0.6
starts, margins, probabilities = snapshot.profile(X[0], 0, -2.0, 1.0)
assert starts.tolist() == [-2.0, 0.0]
```

The lower target uses `True` for >= and the upper target uses `False` for <=.
The return value is `None` in the `value` and `probability` fields for an
empty set. A profile starts each cell at an inclusive float32 coordinate.
A cell ends at the float32 predecessor of the next start, or the supplied
upper limit for the final cell.

## Numerical contract

The [scalar checks](NUMERICS.md) now reject lossy conversions before
calling either the compiled kernels or the native control. The recorded
times predate this change. All model and decision hashes were verified
again with the tighter input checks.

[The upstream prediction code](https://github.com/dmlc/xgboost/blob/v3.1.3/src/predictor/predict_fn.h#L18-L47)
takes a strict left branch. Equality goes right. At a missing fixed coordinate
it follows the stored default child. The editable coordinate needs a finite
origin to define distance. The score path uses the [binary logistic
intercept](https://github.com/dmlc/xgboost/blob/v3.1.3/src/objective/regression_loss.h#L62-L82),
[CPU tree accumulation](https://github.com/dmlc/xgboost/blob/v3.1.3/src/predictor/cpu_predictor.cc#L68-L97)
and [logistic transform](https://github.com/dmlc/xgboost/blob/v3.1.3/src/common/math.h#L28-L34).
We compute each cell's margin by adding the reached leaf of each tree in
original order using float32. Reordering via cumulative leaf differences
could introduce rounding discrepancies near a target.

The compiled implementation requires finite, float32-representable bounds,
a contiguous float32 row, round-to-nearest and a positional model with no
column metadata. It rejects categorical splits, parallel trees, early
stopping metadata, multiple outputs, other objectives and boosters,
infinite inputs, and excessive tree depths. It uses all rounds. Base-margin
overrides, special missing sentinels and custom objective semantics are
outside the contract. The caller must supply the original column order.
Compiler flags disable fast math and floating point contraction.

A score within 1e-6 of the binary64 target triggers a timed exhaustive
native recheck. A bound within that guard cannot reject the query.
A unit test exercises equality and adjacent binary64 targets. No guard
triggered on the measured workloads. This check provides an extra safeguard,
not a proof of equivalence across versions or different math libraries.

The [reference](xgb_reference.py) independently parses `get_dump` split
values and checks them against the [saved JSON](https://xgboost.readthedocs.io/en/release_3.1.0/tutorials/saving_model.html)
representation. Each query includes all in-range split values and their
float32 neighbors, both bounds and the original value when in range. Native
`inplace_predict` and `predict` on a fresh DMatrix must agree for every score
and raw margin. Exact rational distances determine the closest feasible point
with ties going to the lower coordinate. Every interval profile is compared
at all these points and every search result is checked, including negative
answers. Any difference stops the run. The check covers the tested models,
platform and inputs only.

## Comparisons

All C++ methods use the same arrays and return a nearest value and probability
or an empty result. The objective is identical across methods.

- **Walk** evaluates the closest in-range coordinate, tracks the common
  interval reached along all tree paths and walks outward to adjacent cells,
  stopping at the first qualifying point.
- **Reachable** collects compatible boundaries first, then evaluates cells
  by traversing all trees in increasing order of displacement.
- **Bounded** adds an optimistic bound to Reachable. Each tree contributes
  its most favorable reachable weight. These weights are accumulated in
  order. Monotonic addition permits rejection when even this favorable
  score misses the threshold. The favorable leaves need not be jointly
  reachable, so a passing bound still requires search.
- **Ordered** uses the same bound, stores leaf intervals and adds their
  contributions across the corresponding consecutive cells in tree order.
  It searches the resulting profile nearest-first.
- **Official** calls the native CPU predictor on a batch of all global
  cell representatives using precomputed cuts. This baseline is directly
  usable without custom C++.

## What happened

Six models, 96 held-out indices per dataset and four features per index.
The same 288 base indices are used in both arms. One arm uses the observed
features. The other injects missingness during training and into one fixed
coordinate per query. Three Banknote test vectors also appeared in training.
Excluding those rows post hoc leaves 181 feasible out of 372 observed
queries there and a +9.3% paired median saving against Bounded. This
sensitivity check leaves the decision unchanged.

| Dataset | Condition | Feasible / 384 | Empty | Bound rejections | Native check points |
| --- | --- | ---: | ---: | ---: | ---: |
| Banknote | Observed | 187 | 197 | 197 | 49,820 |
| Rice | Observed | 31 | 353 | 284 | 125,567 |
| HTRU2 | Observed | 12 | 372 | 351 | 111,168 |
| Banknote | Masked | 216 | 168 | 149 | 96,185 |
| Rice | Masked | 94 | 290 | 232 | 135,646 |
| HTRU2 | Masked | 2 | 382 | 365 | 120,672 |

All 2,304 answers matched, with 542 feasible and 1,762 empty. The native
and reconstructed margins and probabilities agreed exactly at 639,058
check points. The observed arm had 230 feasible and 922 empty results.
The common bound rejected 832 of those 922, explaining much of the small
or negative gain against Bounded. Corresponding masked totals were 312
feasible and 840 empty with 746 rejections.

Each percentage below is the median paired time saving of Ordered relative
to that control over the same queries. A negative value means slower.
Seven shuffled rounds per query, one CPU thread. Brackets show the
2.5th and 97.5th percentiles of 2,500 row-block resamples against Bounded.
These intervals are conditional on one fit and split.

| Dataset | Condition | Walk | Reachable | Bounded [95%] | Official |
| --- | --- | ---: | ---: | ---: | ---: |
| Banknote | Observed | 22.1% | 32.4% | 8.7% [4.9, 13.3] | 92.0% |
| Rice | Observed | 62.2% | 69.9% | 1.0% [−4.7, 7.7] | 95.5% |
| HTRU2 | Observed | 63.4% | 71.6% | −8.5% [−12.5, −4.2] | 95.9% |
| Banknote | Masked | 41.0% | 51.4% | 22.0% [17.0, 26.6] | 92.6% |
| Rice | Masked | 60.1% | 68.7% | 18.2% [11.3, 29.4] | 96.0% |
| HTRU2 | Masked | 64.6% | 73.3% | −4.6% [−6.8, −1.7] | 95.8% |

On observed **feasible** queries, Ordered saved 24.9%, 49.3% and 52.9%
versus Bounded. On observed **empty** queries it was slower by 10.8%,
1.8% and 10.2%. Feasibility is unknown in advance, and only 12 observed
HTRU2 queries were feasible. Choosing a method after seeing that label
would be an invalid deployment strategy.

## Total cost from an already fitted model

Medians over three shuffled repetitions in ms. Each entry gives **Ordered /
Bounded / Official**. Each timed block builds its own snapshot or cut cache
once, predicts the original score for each query, builds the target, validates
inputs and performs the search. Repeated rows still incur a base prediction.
The workload prefixes are fixed by the seeded query order. Dataset loading,
training, C++ build, preselected training bounds and reference verification
are excluded. Setup and fit measurements are reported separately in the JSON.

| Observed dataset | 1 query | 100 queries | 384 queries |
| --- | ---: | ---: | ---: |
| Banknote | 7.34 / 7.32 / 7.88 | 37.78 / 38.18 / 55.76 | 91.38 / 99.69 / 202.40 |
| Rice | 77.83 / 46.18 / 43.59 | 149.91 / 167.23 / 339.60 | 203.27 / 253.35 / 575.31 |
| HTRU2 | 21.38 / 30.59 / 25.92 | 57.83 / 75.37 / 142.49 | 163.36 / 168.31 / 480.71 |

The 100-query criterion against Official passed for these three fitted
models. Timing is noisy, including unusually high Rice setup costs. Avoid
using these measurements as a universal crossover point. For a handful
of edits, a direct batched prediction can avoid model inspection entirely.
When a full profile is needed for several questions on one slice, the
ordered method also returns all attainable scores.

## Data and credits

All three archives are provided by UCI under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
We use the numerical predictors as float32 and the binary target. The
masked variant is an artificial robustness test. Only aggregate results
and input digests are redistributed.

- V. Lohweg (2012), [Banknote Authentication](https://doi.org/10.24432/C55P57),
  [source](https://archive.ics.uci.edu/dataset/267/banknote+authentication).
- I. Cinar and M. Koklu (2019), [Rice, Cammeo and Osmancik](https://doi.org/10.24432/C5MW4Z),
  [source](https://archive.ics.uci.edu/dataset/545/rice+cammeo+and+osmancik),
  [study](https://doi.org/10.18201/ijisae.2019355381). Osmancik is class 1.
- R. Lyon (2015), [HTRU2](https://doi.org/10.24432/C5DK6R),
  [source](https://archive.ics.uci.edu/dataset/372/htru2).
