# From a SHAP ranking to a one-input score query

Frozen design, 2026-12-26 UTC. This is a local pre-analysis record for a
new diagnostic, written after inspecting archive schemas and the FIFA
pilot, before training or reading any outcome for these three tasks.
It is not an independently time-stamped preregistration. Source checksums
and the subsequent run history are recorded with the implementation.

## Questions and decision criteria

1. If a user selects the largest absolute attribution and may vary that
   input over its complete observed training support, how often can no
   value attain a target that another input reaches? Among cases where at
   least one coordinate works, call this a material discrepancy only if
   the observed miss fraction is at least 20% in at least two domains
   with at least 40 feasible cases apiece. This descriptive criterion
   concerns a feature-selection heuristic. There is no assertion that
   SHAP optimizes this task.
2. Is exhaustive search useful compared with an inexpensive grid query?
   Report separately (i) missed feasible cases and (ii) wrong nearest
   edits, including missed cases, among all feasible cases. A material
   grid shortfall requires at least 10% missed feasible cases or at least
   25% incorrect nearest results in at least two domains with at least
   40 feasible cases apiece. This criterion measures exact answers.
   Include displacement regret to expose small near-ties.
3. Can the existing v2 companion represent and replay the correct
   attribution scale together with separate model-query evidence?
   Require every row to pass the adapter, v2 round trip and independent
   feature comparison. A numerical or identity failure stops that run.
   Keep failed runs and label corrected reruns. No claim about the
   accuracy of unrestricted narratives follows.
4. Compare a complete native-ordered profile with a batched native
   predictor on all occupied global split cells. Both must return all
   per-feature answers exactly. A general speed claim would require
   at least 30% paired median row latency reduction in every dataset
   and lower measured total over 100 rows including setup in each.
   Never trade correctness for latency. No optimization on these test
   data if this criterion fails.

## Data, fits and samples

Use UCI Steel Plates Faults (198, Other_Faults versus all other classes),
Dry Bean (602, DERMASON versus all other classes), and Statlog Landsat
Satellite (146, damp or very damp grey soil, codes 4 or 7, versus the
remaining classes). Fit all original numerical columns in source order.
Only the two steel material-type indicators are excluded from editing and
from feature selection. Exclude zero-span training coordinates too.
The remaining quantities include dependent measurements and derived
features. No edit is claimed physically realizable.

Convert predictors to float32 before grouping exact feature vectors.
Within each source partition remove groups with conflicting binary labels
and keep the first row of every other group. Use a 75/25 stratified split
(seed 82011) for steel and beans. Preserve the official Landsat partitions,
excluding any holdout vector present in the original training partition.
Draw 384 test rows per domain without replacement in a seeded random
order (NumPy default_rng 82012, restarted by domain). Never replace a
row for being difficult, outside a training range or infeasible. Report
split sizes and overlaps. Satellite neighborhoods can overlap even with
distinct vectors. A bootstrap by row is descriptive, with no assumption
that satellite pixels are independent.

For each fit, use xgboost-cpu 3.1.3, 96 rounds, CPU, one thread, positional
dense DMatrix, gbtree, binary:logistic, hist, max_depth 5, eta 0.1 and seed
82013. Use other defaults and no early stopping. Record fitted model,
feature order, label semantics, fit set, evaluation set and search support
digests. Report descriptive sample accuracy without tuning for it.

## Meaning of a checked answer

Use native predictions. If base probability p < 0.5, require p' >= 0.6.
Otherwise require p' <= 0.4. Compare in binary64 against the specified
thresholds. Hold all other inputs fixed. Search every distinct value of
the selected column in the fitted training table. These are marginal
observations and do not guarantee joint support. The primary answer is
the feasible edit with smallest absolute movement divided by that
column's training span. Break ties by lower column index then lower
value. Use exact binary-rational distance comparisons for final choices.
Retain empty sets. Keep the training support fixed for every method.

Score each of the following on each row.

- Largest absolute native contribution. Also report a target-aware
  ranking by largest contribution opposing the requested change, and
  global total split gain. Break ties by source order. Give all three
  the best possible edit on their chosen feature. Include the analytical
  success expectation under uniform choice of one editable coordinate.
- A single native batch across all features with up to 17 probes apiece.
  Choose rounded evenly spaced indices, including both endpoints, in
  sorted unique training values. Use the same distance and ordering rules
  for the nearest feasible probe. Report the training-span fraction lost
  among successful probes and the count with loss above 0.01.
- Exact native-order profiles over the feature's interval, restricted
  to occupied training support before minimization. Compare with a
  native batch using a precomputed global cut index per feature, one
  representative for each occupied cell and the exact nearest supported
  point within a feasible cell. Materialize full-row answers including
  all per-feature optima. A single native support sweep without cell
  compression separately supplies truth.

Validate all supported probabilities and raw margins with the original
Booster on actual edited numerical rows. Require exact equality of the
profile and native float32 values and of both methods' selected edits,
probabilities and empty statuses versus the direct reference. Recheck
each selected profile edit in a native batch inside its timed query.
Check rank, target and model-scale metadata via the existing companion.
Use native, non-approximate pred_contribs on the class-1 log-odds scale.
Recompute contributions independently by enumerating leaf-path coalitions
with cover-weighted marginalization and repeated-feature handling. Bound
absolute differences in each attribution, bias and native additivity
residual by 2e-5 with zero relative tolerance. Record maxima and signs
within 2e-5 of zero. Never replace native values with a reconstruction.

## Analysis and cost

Keep all features together when resampling the 384 rows within each
domain. For primary and grid miss proportions, use 2,500 row resamples
(seed 82014) and percentile ranges conditional on feasibility. Include
counts, numerator, denominator and empty-set incidence. No pooling for
a universal effect. Secondary descriptive metrics cannot reverse a
failed primary criterion.

Track training, common support preparation and method-specific setup.
Time the three row methods (profile, native compressed, grid) in seeded
random order over five warm repetitions per row (seed 82015). Report
the median per-row paired savings and the descriptive row-bootstrap
range. Measure the first 100 sampled rows again from an already fitted
model, including support, method setup, target prediction, row handling,
search and native winner checks. Track the first row separately. These
query-only measurements exclude model fitting, contributions, narrative
serialization and validation sweeps. Report companion construction and
separate native verification costs. Use one CPU thread per library.
Retain all seed, digest and failure information. No strong-baseline,
causal, free-form or novelty claim follows from the exercise.
