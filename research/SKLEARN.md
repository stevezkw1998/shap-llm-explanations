# How far would one input have to move?

**Result.** The C++ interval sweep matched all 576 nearest-coordinate or
empty-set answers from a separate sklearn oracle. Only 69 searches found
a qualifying value. On this machine, with model arrays already prepared,
paired median search time fell by 41.2% to 66.3% versus a C++ reachable-cell
scan. Preparing the arrays once took 18.85 to 48.69 ms per model. This study
does not establish faster one-off use from an unprepared estimator.

## The question

Choose one input coordinate. Keep every other coordinate fixed. Search the
inclusive range between the training minimum and maximum over finite float32
values, minimizing absolute displacement from the observed coordinate. Ties
go to the lower coordinate. For original class-1 probability below 0.5 ask
for at least 0.6. Otherwise ask for at most 0.4. Keep empty results. The
domain can include implausible values and excludes edits beyond the training
range. The answer only describes a fitted classifier.

See [input precision](NUMERICS.md) for the scalar and array
requirements now applied by the public compiled query. The timings
below were collected before that follow-up validation change.

## Algorithm and checks

For a split on a fixed feature, follow the one branch determined by the
row. For a split on the edited feature, intersect the current interval
with both children. sklearn uses a double threshold and takes the left
child on equality. The right child starts at the first float32 value strictly
above that threshold. Coincident cuts are merged. Every tree is constant
between successive reachable cuts, so the aggregate is constant there as
well. Project the original coordinate onto each nonempty cell. This yields
its closest point, and the closest feasible projection solves the finite
search. Distances that round to the same binary64 value are resolved in
integer units of the smallest positive float32 subnormal.

- **Interval sweep** visits the reachable leaves of each tree and merges
  changes in class-1 probability or logit across coincident boundaries.
- **Reachable scan** collects cuts independently without accumulating leaf
  values. It retraverses every tree for each cell representative.
- **Global scan** uses all unique feature splits, including unreachable
  ones, precomputed per model and feature outside timing.
- **sklearn low-level control** feeds all global representatives to each
  compiled `tree_.predict` kernel as a single batch, then aggregates.
- **Independent oracle** uses all original double split thresholds, their
  rounded float32 values and adjacent values on each side, the domain
  endpoints and the original value when allowed. It makes a separate
  high-level `predict_proba` call and chooses the nearest feasible point
  using exact rational distances. This check shares no cut conversion,
  reachability filter or distance code with the candidate.

The C++ search arms share a flattened model. All arms verify every scored
representative against `predict_proba` outside timing, require absolute
probability error at most 1e-9 and exact agreement on the selected coordinate
or an empty set. A score within 1e-10 of the target triggers a timed native
recheck. No recheck occurred here. A synthetic test forces equality in both
directions. This numerical guard is empirical. There is no global rounding
bound for arbitrary trained ensembles. The support contract covers trusted
finite numeric inputs, binary classes 0 and 1, standard random forests,
extra trees and log-loss gradient boosting with a constant, non-extreme prior.

## Fixed design

The source tables, licenses and fetching commands are in the [overview](README.md).
For Wine Quality use red wine and label quality >= 6. For Concrete and
Appliances use the training median as the label threshold. Use a random 75/25
split for Wine and Concrete and chronological first 75% for Appliances.
For every dataset select **16 distinct test rows and four distinct feature
indices**, independently seeded without replacement. Reuse the rows and
features across all three classifier families. Each trial has 48 base rows,
not 576 independent observations. Chronological rows can also be correlated.
The follow-up reuses the same source datasets. Overlap between trials is
possible.

| Trial | Trees | Max depth | Split seed | Model seed | Row seed | Feature seed | Order seed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Python | 64 | 6 | 92814 | 20261226 | 6221 | 771 | 778 |
| Native | 128 | 8 | 10462 | 20261227 | 9091 | 10299 | 12876 |

Three shuffled rounds per query, median time per method. Savings are
the median of paired `1 - interval_time / control_time`. The displayed
95% percentile intervals resample the 16 base rows with all four features
kept together (2,500 draws, seed 334). They describe this one split and
fitted model. The original pilot instead bootstrapped medians within rows.
All timings include query-time compilation, selection and guard checks.
They exclude training, shared array setup, global-cut preparation,
the original prediction used to choose the target, and verification.
These costs have separate fields where measured. Run on Debian 13 x86-64,
Xeon Platinum 8573C, Python 3.12.16, g++ 14.2.0, C++17 `-O3`, one thread.
See the [pinned environment](requirements.txt) and exact aggregates below.

## Classification results

The [Python trial](results/sklearn_python.json) matched 576 answers, with
67 feasible and 509 empty. Peak absolute score error was 7.78e-16 or less.
It was slower than the global low-level control in all nine settings.
It failed the prespecified 30% paired median reduction gate. The follow-up
changed the models, splits and queries, so comparing the two trials directly
would confound implementation with workload.

The [native replay](results/sklearn_native.json) evaluated 35,910 reachable
cells versus 318,960 global cells. The separate native oracle checked 948,705
points. Maximum absolute score error was 1.59e-15 or less. Each row below
has 64 queries. The speed gate required >=30% against both C++ scans in every
setting. The global-scan savings ranged from 76.2% to 93.8%.

| Dataset | Estimator | Feasible | Sweep ms | Reachable ms | Paired saving | Row bootstrap 95% |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Wine | Random forest | 3 | 0.146 | 0.280 | 51.0% | 44.7–55.1% |
| Wine | Extra trees | 8 | 0.162 | 0.431 | 65.2% | 53.4–68.8% |
| Wine | Gradient boosting | 19 | 0.134 | 0.278 | 51.5% | 42.4–57.7% |
| Concrete | Random forest | 3 | 0.137 | 0.278 | 53.6% | 47.4–58.0% |
| Concrete | Extra trees | 2 | 0.161 | 0.423 | 66.3% | 61.1–70.5% |
| Concrete | Gradient boosting | 9 | 0.133 | 0.225 | 43.0% | 33.8–50.3% |
| Energy | Random forest | 0 | 0.150 | 0.327 | 52.8% | 45.2–59.1% |
| Energy | Extra trees | 0 | 0.146 | 0.320 | 56.6% | 45.4–62.8% |
| Energy | Gradient boosting | 25 | 0.135 | 0.258 | 41.2% | 33.7–52.7% |

The 507 empty sets matter. A solver allowed to stop on its first qualifying
point may behave differently on easier, usually feasible targets. Full
enumeration is a useful correctness control, not an upper bound on the speed
of all competing implementations. See [scope of prior methods](COMPARATORS.md).

## Earlier regression sweeps

In the [grid replay](results/regression.json), 72 distinct test indices
underlie 868,992 evaluations on overlapping grids and 34,820 extra edge
checks (27,794 on Wine and Concrete and 7,026 on Energy). The maximum
absolute error was below 2.28e-13 and grid change directions agreed using
a 1e-9 deadband. The training targets here are continuous.

Random forest with 64 trees and depth 6, seed 20261226. Wine and Concrete
use split seed 422, 24 held-out rows via seed 2246 and every feature. Energy
uses the chronological split, 24 held-out rows via seed 12876 and six
features via seed 995, reused with an extra-trees regressor. Each grid is
evenly spaced over the training range and deduplicated after conversion to
float32. Each comparison has three shuffled paired rounds. The control uses
compiled per-tree sklearn kernels in a batch. The table includes the cost of
compiling the slice on each call. Negative values mean slower.

| Dataset and model | 16 edits | 128 edits | 1,024 edits |
| --- | ---: | ---: | ---: |
| Wine, random forest | −83.0% | −31.0% | +55.8% |
| Concrete, random forest | −101.9% | −41.4% | +50.3% |
| Energy, random forest | −72.1% | −25.2% | +65.0% |
| Energy, extra trees | −79.1% | −20.9% | +64.9% |

The original gate required >=30% savings at both 128 and 1,024 edits.
It failed. A fixed follow-up rule on Energy used direct batch prediction for
fewer than 1,024 unique values and compiled the slice at 1,024. It saved
62.9% and 64.1% at the largest grid. Small-grid deltas around zero are
timing variability. Warm lookup results in the receipt assume an existing
slice for the identical model, fixed context and feature. No persistent
cache is implemented.
