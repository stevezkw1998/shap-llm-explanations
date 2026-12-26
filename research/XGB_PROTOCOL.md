# Binary XGBoost score search, frozen evaluation plan

Frozen before fitting or timing XGBoost on the three evaluation datasets.
The earlier sklearn studies used other datasets and helped motivate this
design. This is a local dated protocol. Its hash identifies this file and
does not establish independent or public preregistration.

## Estimand and data

Use the exact class-1 probability from xgboost-cpu 3.1.3 on Linux x86-64.
For each fixed row and one editable finite float32 feature, consider
every finite binary32 value in that feature's inclusive training min/max.
Choose the nearest absolute edit satisfying p >= 0.6 if the original
p < 0.5, otherwise p <= 0.4, with ties going to the lower coordinate.
Keep empty sets. Compare in binary64 against these thresholds. Hold
all other features fixed. This includes questionably plausible edits
and carries no assumption of feasible interventions.

Fresh UCI Banknote Authentication (267), Rice Cammeo and Osmancik
(545, positive Osmancik) and HTRU2 (372), numeric features in source order.
Use the source 0/1 target where available. No source data redistributed.
Use one stratified 75/25 split per dataset (seed 51021), choose 96 test
rows without replacement via default_rng(51022), sample four features
without replacement once per dataset via default_rng(51023). The same
rows and features are repeated across two conditions. Total 288 base rows,
six fitted models and 2,304 queries. Report feasible and empty outcomes
separately. No claim of 2,304 independent samples.

Train with xgboost.train, 128 rounds, binary:logistic, hist, gbtree, CPU,
one thread, max_depth=6, eta=0.1, seed=51024, other defaults including
the fitted base score. In the main arm use observed data. In the stress
arm mask independent 10% of training cells to NaN with default_rng(51025)
and set fixed test column (j+1) mod width to NaN for each edited index j.
Bounds always come from the complete training table. These missing values
are an artificial stress test and have no implications for the real data.

## Independent truth and safeguards

Reject unsupported objectives, boosters, multiple outputs, parallel trees,
categorical features, missing editable values, infinities, non-float32 or
misaligned feature contracts and ambiguous iteration ranges. Support dense
rows with NaNs in fixed coordinates through the fitted default child. Use
strict numerical comparisons x < split and exact float32 adjacent values.
Rebuild leaf contributions from saved JSON, preserving native tree order
and float32 accumulation. Use a separate source of splits (text JSON tree
dump), an all-split batch with each rounded split and both float32 neighbors,
bounds and original in range. Use Booster.inplace_predict with value and
margin and an independent distance routine. Check all candidate cell scores,
nearest edits and no-solution results against native outputs for every query.
Also compare predict on a DMatrix and exercise a target equal to a native
probability and immediately adjacent binary64 thresholds in unit tests.
Require exact equality for the nearest value, no-solution status and all
validated float32 margins and probabilities. Reject any discrepancy, report
the failed run, diagnose and label subsequent corrected runs separately.
No tolerance-based correctness pass. Near-boundary rechecks count in timings.

## Cost and controls

Time C++17 CPU interval aggregation in native tree order, a compiled
reachable-cell traversal, a compiled nearest-first search with early exit,
and the official native predictor on globally enumerated cells. A global
cut cache for the official control is allowed, with setup reported. Preserve
the same model arrays and precision for all custom methods. Include the same
available feasibility bounds in the strongest direct control if used by the
candidate. Retain both successful and unsuccessful searches. Randomize paired
timing order with seed 51026 and take medians over seven rounds. Report fit,
snapshot, threshold cache and warm latency separately. Include base prediction,
query preparation and required native rechecks in an end-to-end measurement
from a fitted model. Report one-off and amortized costs on a common workload.
Document all exclusions. Validation-only scans are outside query times.

For each dataset and condition, compare the paired median of (1 - candidate /
control) with each compiled control, keeping four features together in each
row-block bootstrap (2,500 resamples, seed 51027). Report conditional results
for feasible and empty queries. A general warm speed result requires >=30%
median reduction against each compiled control and the official batched
predictor in every main dataset, plus no correctness failures. Stress results
are separate. An adoption claim needs lower measured amortized total cost
than the official baseline at 100 queries per fitted model on each main
dataset. If a gate fails, keep the negative result and consider only a
targeted refinement on fresh held-out data or a deployment diagnostic.
No superiority or algorithmic priority claim against published approaches
with a different objective. Do not infer SHAP signs, prose quality or model
accuracy from these results.
