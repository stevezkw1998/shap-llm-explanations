# What else moves when just one input changes?

Follow-up design, frozen locally before evaluating the additional rows
on 2026-12-26 UTC. The ranking diagnostic informed this question.
The datasets and fitted depth-five models are reused. These are new
rows in known domains, with no claim of independent external validation.

## Population, controls and endpoints

Use the exact [study protocol](EVIDENCE_PROTOCOL.md) and published
fit digests. Exclude every training vector and all 384 previously sampled
test vectors per domain. Draw 96 from the remaining eligible holdout
indices without replacement per domain (default_rng 82016, reset for
each sorted list of remaining positions). Check feature-vector
disjointness and keep all empty answers. No replacement or tuning.

Obtain the nearest training-observed one-coordinate edit meeting the
same opposite-class probability threshold. Compare the full class-1
log-odds SHAP vectors before and after that edit. The primary analysis
is conditional on a feasible nearest edit. For edited coordinate j,
let d be the native margin change, and u the sum of attribution
changes on every feature other than j. Record |u| / |d|. Distinguish
a net shift from the sum of absolute changes, which can be large even
when changes cancel. Require d nonzero. Never infer a causal effect.

The practical criterion is |u| / |d| >= 0.10 on at least 25% of
feasible rows in at least two domains with at least 20 feasible rows
apiece. Disclose denominators and 2,500 within-domain row bootstrap
percentile ranges (seed 82017). These are descriptive resamples
conditional on a fitted model. The satellite rows can share pixels.
Report cancellation, sign of the net change relative to d, and the
number of fixed inputs whose attribution changes by more than 4e-5.
As a secondary check, repeat for the nearest successful 17-point
grid edit when available. Do not let it reverse the primary decision.

Fit a second Booster on each identical training set using depth one
and otherwise the same configuration. Evaluate these stumps on the
very same original and edited rows selected by the main model. There
is no requirement that the stumps attain the main model's target.
For additive stumps, every fixed input must retain its attribution
within 4e-5. This tests accounting and feature alignment. It does not
compare predictive quality.

## Verification

For every original row, check the chosen edit or empty status against
the complete direct native sweep. For all edited rows check their
native probability, exactly one changed feature and declared threshold.
Check every attribution, baseline, margin and residual against the same
independent depth-bounded path calculation and 2e-5 absolute tolerances
as the ranking study. Independently recompute the threshold classification
of the primary shift statistic using path contributions. Report any
classification changes. Use the companion's v2 snapshot and shared-reference
contrast. Reconcile native deltas, term changes and explicit residuals.
Stop on a numerical, feature-identity, stump-control or source mismatch.
Preserve and explain any failure before a corrected run.

## Optional local evidence report

Produce a deterministic report from the trusted model and designated
case. Include the observed-support question, base snapshot, top editable
contribution, its feasible status, nearest answer or empty result, updated
snapshot and contrast when feasible, and explicit non-causal scope.
Require independent source replay before offering any report as checked.
A verifier must bind its dataset and case independently of the submitted
report. It must reject changes to source identities, inputs, output unit,
attribution allocation with an unchanged sum, threshold relation, answer
status or edited probability, as well as an appended unsupported sentence.
Exercise every applicable fixture for all 288 original rows. Keep valid
and invalid counts and reject false acceptances or valid rejections as
implementation failures. Require deterministic JSON and detect duplicate
keys or non-finite data. These controlled changes test software behavior
on real model records. They do not estimate the incidence of natural
errors or evaluate an arbitrary text parser. A replayed exact reference
is the strong control. No general language-model quality, human benefit
or algorithmic novelty claim is warranted.
