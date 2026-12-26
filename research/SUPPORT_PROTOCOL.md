# Can a score edit use a value seen in training?

Local study plan for 2026-12-26 UTC, recorded after checking source
formats, split counts and marginal cardinalities, before any model fit
on these data. The [first observed-support study](EVIDENCE.md) fixed
the edit set in advance. The [display study](DISPLAY_PROTOCOL.md) asks
about a binary32 coordinate and a fixed decimal grid. Here the very
same query is posed over two sets on new domains and two model families.
No claim about independent human judgments or joint feasibility.

## Population and fitted models

Use the three UCI archives pinned in [the loader](support_data.py).
Class 1 is non-window glass (types 5, 6, 7), Besni raisins or van
silhouettes respectively. Discard the glass identifier. Use numerical
float32 features in original order and vehicle files xaa through xai.
Keep the first vector per exact duplicate group, excluding all groups
with conflicting binary labels. Use a stratified 64-row test set per
dataset (random_state 94101). No vector overlap with training.
These are held-out records. This split cannot separate unrecorded
identities of the objects depicted in different source images.

Train a random forest (sklearn, 96 trees, maximum depth 5, sqrt feature
sampling, bootstrap, n_jobs=1) and a 96-round XGBoost CPU classifier
(binary:logistic, gbtree, hist, maximum depth 5, eta 0.1, nthread 1).
Use 94102 as the training seed in both, other pinned-version defaults.
Use all features, no imputation, tuning or model selection. Share split
indices within domain. This gives 192 base rows and 4,352 queries.
Each model uses its own class-1 probability. Model accuracies and a
comparison of their predictive performance are outside the question.

For each input and feature, if the original probability is below 0.5
seek at least 0.6, otherwise at most 0.4. Hold every other feature
fixed. Minimize absolute displacement from the original, breaking ties
toward lower values. Keep binary64 targets and binary32 coordinates.
Include inputs outside the training ranges and all empty answers.
Compare the closed train min/max interval over all finite binary32
values with the finite set of distinct training coordinates. Quantify
added distance in units of the feature's training span. Use exact
integer units of the least positive binary32 value for comparisons.

## Verification and controls

- Compare the public compiled query on the full interval and each
  nonempty half split at the original coordinate with native prediction
  at all global split neighbors, endpoints and the original where
  in range. Clip both halves to the training range. The half searches
  include the origin when in range, which cannot meet the new target.
- Project the fitted profile onto every occupied cell as in the prior
  observed-value study. Check every distinct training value, including
  those for negative queries, with the original native predictor.
  Use an independent exact rational distance rule. Require exact
  agreement on selected coordinates, empty sets and acceptance,
  a forest probability tolerance of 1e-12 and exact XGBoost probabilities.
  Recompute forest scores near target using the native predictor.
- A simple control tests the largest observed value at or below the
  full-interval solution and smallest at or above it. A second control
  takes the floor of the best lower edit and ceiling of the best higher
  edit, using both half searches. Both retain the closest admissible
  witness after a native score check. Count abstentions on feasible
  support and valid but non-nearest returns separately. No timing
  superiority is inferred.
- Build a model-level partition from all binary32 changes in path
  direction. A certificate holds if every nonempty global cell contains
  a training value. Under this sufficient condition the second control
  must return the exact supported choice and feasibility must be
  preserved. If every cell starts at a training value, additionally
  require that every higher continuous winner be directly supported.
  Record how often each check applies. Do not assume every fit passes
  the sufficient condition. A failed condition is inconclusive.
- Reparse formatted continuous answers (.6g, .9g and the ordinary
  NumPy float32 string) through a Python float then binary32. Re-evaluate
  bounds and score natively. Count any coordinate changes separately.
  These data are independent of those used for the first display trial.

Stop and document any reference discrepancy or counterexample to the
conditional guarantees. Reject binary32 round-trip claims for any format
with even one changed coordinate. Report fitting, preprocessing, solving,
native checking and elapsed costs separately. No timing gate.

## Decisions

A domain qualifies only when **each family** has at least 20 distinct
test rows with a continuous solution on some feature. Use the following
rules, without pooling families, domains or treating feature tests as
independent. Report per-domain and per-model counts and descriptive
2.5th and 97.5th percentiles from 2,500 resamples of 64 rows with
replacement using default_rng 94103. Preserve each row's feature group.
Skip zero denominators and report the number retained.

1. The primary cost of restricting support is material if at least 10%
   of continuous solutions disappear or require at least 1% of the
   training span in **additional** displacement for each model in at
   least two qualifying domains. Also show the two events separately.
2. Report a practical advantage for the full support solver over a
   control only if the control misses the exact supported minimum on at
   least 5% of support-feasible queries for each model in at least two
   qualifying domains. Require a nonzero denominator. Report the
   decisions separately for the two controls.
3. Six-significant-digit risk transfers across model families if at
   least 10% of continuous solutions become invalid in each family
   on at least two qualifying domains.

The thresholds are operational research decisions. They are not
equivalence tests, population guarantees or physical tolerances.
