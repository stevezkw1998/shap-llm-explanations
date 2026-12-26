# What happens when an edit must be a training value?

**Feasibility held in all 328 successful searches at the fixed
targets. The nearest value changed 203 times.** In 69 cases the
extra distance was at least one percent of the feature's training
span. The two neighbor controls both returned all 328 exact supported
answers here. One can fail even in a three-value example shown below. A [separate threshold sweep](THRESHOLDS.md)
found real counterexamples on these same models.

Only glass met the minimum sample requirement for both models. All four
[prespecified cross-domain decisions](SUPPORT_PROTOCOL.md) failed.
In particular, six significant digits broke 182 of 328 continuous
answers on these new data, but the two small forest subsets do not
establish the prespecified transfer claim. Keep the per-model counts
and the eligibility rule together.

## How the same query changes

The goal is a class-1 probability at least 0.6 when initially below
0.5, otherwise at most 0.4, keeping all other inputs fixed. Compare
all binary32 values in the observed training range against **only**
the distinct training values of the edited coordinate. Ties favor
the lower value. A supported coordinate need never have occurred
in that combination with the other features. A parsed edit crossing
a model threshold does not establish physical feasibility or a
causal effect.

| Dataset | Fit | Rows with a solution / 64 | Continuous / queries | Supported | Different | Extra distance ≥ 1% of span | Median extra as % of span |
|---|---|---:|---:|---:|---:|---:|---:|
| Glass | XGBoost | 51 | 72 / 576 | 72 | 43 | 2 | 0.312 |
| Glass | Forest | 43 | 47 / 576 | 47 | 46 | 31 | 4.120 |
| Raisin | XGBoost | 62 | 97 / 448 | 97 | 45 | 0 | 0 |
| Raisin | Forest | 12 | 15 / 448 | 15 | 15 | 0 | 0.017 |
| Vehicle | XGBoost | 40 | 83 / 1,152 | 83 | 40 | 34 | 0.405 |
| Vehicle | Forest | 8 | 14 / 1,152 | 14 | 14 | 2 | 0.714 |

A domain needs 20 rows with a solution **per model**. To pass the
primary criterion, at least 10% of successful continuous queries
must disappear or cost at least one percent of the span in additional
distance, in each model on at least two qualifying domains. Even on
glass, the conditions disagree between the two families.

## When can a supported solution be guaranteed?

Take all the model's numerical split points for a feature. For each
split, use the first binary32 input routed right, including equality
for XGBoost and excluding it for sklearn. Add the lower bound, clip
to the training interval and sort the distinct starts. Two values
inside a cell take identical branches for every fixed context.

If every such cell contains a training value, then any successful
cell supplies a supported solution. The reverse implication follows
from set inclusion. This condition is sufficient. An empty global
cell can share its score with another cell, or be irrelevant to a
particular input.

For these targets the origin itself always fails. On each side,
consider the nearest continuous success. On the lower side the
greatest observed value no higher than this point must lie in that
same successful cell when it is occupied. No closer observed value
on that side can qualify. The analogous upper-side rule takes the
smallest observed value no lower than the successful point. Comparing
these two candidates by distance and then coordinate gives the exact
answer under the coverage condition, including when the origin lies
outside the range. If every cell **starts** at an observed value,
any higher full-interval winner is already supported.

| Dataset | Fit | Features covered / all | All starts observed, features | Unoccupied cells / total | Changed lower / lower | Changed higher / higher |
|---|---|---:|---:|---:|---:|---:|
| Glass | XGBoost | 9 / 9 | 9 | 0 / 87 | 43 / 43 | 0 / 29 |
| Glass | Forest | 0 / 9 | 0 | 191 / 458 | 34 / 34 | 12 / 13 |
| Raisin | XGBoost | 7 / 7 | 7 | 0 / 374 | 45 / 45 | 0 / 52 |
| Raisin | Forest | 0 / 7 | 0 | 399 / 1,486 | 3 / 3 | 12 / 12 |
| Vehicle | XGBoost | 18 / 18 | 18 | 0 / 189 | 40 / 40 | 0 / 43 |
| Vehicle | Forest | 1 / 18 | 0 | 112 / 586 | 2 / 2 | 12 / 12 |

The stronger condition held on these 34 histogram booster features.
All 124 higher continuous winners were observed and all 128 lower
winners changed. This statement is conditional on the tested cuts,
training support and numerical comparisons. Check a new fit directly.

The **adjacent** control only tests the floor and ceiling in the
training values around the nearest continuous answer. Suppose support
is 0, 4, 5 and the origin is 4. Everything below 4 and at least 5
succeeds. The continuous answer is the binary32 predecessor of 4.
Its support neighbors are 0 and 4, so this control returns 0. The
nearest supported answer is 5. The **two-sided** control uses the two
half searches in the preceding argument. If coverage fails, the first
success on a given side might be isolated in a gap and neither shortcut
certifies absence. The full profile projection checks every occupied
cell. [Tests](support_tests/test_support.py) include both examples.

## Printing the continuous value

| Dataset | Fit | Invalid .6g / feasible | Row bootstrap range |
|---|---|---:|---:|
| Glass | XGBoost | 43 / 72 | 48.2% to 73.6% |
| Glass | Forest | 19 / 47 | 27.5% to 53.9% |
| Raisin | XGBoost | 59 / 97 | 50.0% to 71.6% |
| Raisin | Forest | 9 / 15 | 38.5% to 87.1% |
| Vehicle | XGBoost | 40 / 83 | 36.4% to 58.5% |
| Vehicle | Forest | 12 / 14 | 60.7% to 100% |

Both .9g and the ordinary NumPy float32 string preserved every
coordinate and target. Values are re-entered as Python float then
binary32. See [the decimal experiment](DISPLAY.md) for the decoding
contract. Ranges resample 64 rows per domain 2,500 times with all
features of each row retained. The intervals are descriptive.

## Reproduce

Use [the CPU XGBoost installation](XGBOOST.md). Run inside
`research/` with the three thread limits and a C++17 compiler.

```bash
make support-test
python3 -B support_data.py --download
python3 -B support_replay.py
python3 -B support_replay.py --check
```

[Source and split identities](results/support.json) include the
two model digests and common support digest per domain. The
[replay](support_replay.py) uses a 96-tree random forest and a
96-round histogram booster at depth five. It compares all 4,352
full answers and the nonempty half searches with 609,223 split
and neighbor checks. It scores all 1,022,336 observed-coordinate
probes directly. Overlapping checks and print tests shared a single
native call per query, totaling 1,565,511 distinct inputs within
queries. The largest profile score difference was below 1.7e-15
on the forests and zero on XGBoost. Fourteen queries started outside
their training interval. All 4,024 unsuccessful full searches were
retained. Timings include shared-system load. No speed conclusion.

## Data and transformations

The following sources are licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
No original rows are included.

- B. German (1987), [Glass Identification](https://doi.org/10.24432/C5WW2P),
  [UCI](https://archive.ics.uci.edu/dataset/42/glass+identification).
  Drop the ID, classify types 5 through 7 against window glass and
  keep one copy of a repeated vector. Training size 149.
- İ. Çinar, M. Koklu and S. Tasdemir (2020), [Raisin](https://doi.org/10.24432/C5660T),
  [UCI](https://archive.ics.uci.edu/dataset/850/raisin) and
  [original study](https://doi.org/10.30855/gmbd.2020.03.03).
  Predict Besni versus Kecimen. Training size 836.
- P. Mowforth and B. Shepherd, [Statlog (Vehicle Silhouettes)](https://doi.org/10.24432/C5HG6N),
  [UCI](https://archive.ics.uci.edu/dataset/149/statlog+vehicle+silhouettes).
  Predict van versus the three other labels. Training size 782.

Convert numerical columns to binary32. There were no conflicting
labels among identical feature vectors. Each dataset supplied 64
distinct stratified test rows shared across both models. The vehicle
split does not isolate physical objects across all views. Results
count model responses, with no claim of representative sampling.
