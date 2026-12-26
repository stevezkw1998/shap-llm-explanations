# Every stricter native probability threshold

Local verification plan, 2026-12-26 UTC. The
[fixed-threshold study](SUPPORT_PROTOCOL.md) found no failure of
either neighbor shortcut on 328 feasible queries. This motivates a
separate search for counterexamples. Its inputs and models are exactly
the same, so this is a sensitivity analysis with no new test population.
Freeze this design before varying a target on those models.

## Claim to check

For each fixed row, editable coordinate, model and closed observed
range, can either shortcut replace a full search for the nearest
training value? Can an available binary32 edit disappear when the
allowed inputs are restricted to training values? One independently
confirmed exception refutes a universal statement on this workload.
A zero count only describes these models and inputs.

Use the original native class-1 probability p0. Consider every lower
probability bound strictly above p0 and every upper probability bound
strictly below p0. Include both directions irrespective of the predicted
class. Use the native binary64 probabilities of the single-thread
forest and the binary32 values of the CPU booster promoted to binary64.
Keep inclusive tests against binary64 thresholds.

## Finite exhaustive reduction

Over a single numeric coordinate the predictor takes finitely many
values. Within the train min/max bounds, enumerate endpoints, the
original input if in range, and each raw split rounded to binary32
and its two neighbors. These contain a nearest point in every cell.
Take unique native scores on those points. For each stricter lower bound
with a nonempty solution choose the smallest attainable score at least
as high as that bound. It produces the identical feasible points for
the interval, the two half intervals and all subsets of training values.
For the other direction use the largest attainable score at most the bound.
Thus one inclusive threshold at each distinct score unequal to p0
suffices. Beyond the extremes every method has no qualifying point.
Require that all training-coordinate scores occur among the cell scores.
Include the fixed 0.6 or 0.4 task as an extra check, including empties.
Never pool these thresholds as independent examples.

## Verification and accounting

Use the native model at all reference points and each distinct training
coordinate. Select by exact distance then lower coordinate. Compare both
neighbor controls with the true nearest supported answer. Re-evaluate
every apparent shortcut failure and support loss with an independent
rational-distance exhaustive selection and a fresh native call.
For a model with observed starts, require every higher continuous winner
to be observed. Under the weaker global coverage condition require
equal feasibility and an exact two-sided result. Stop on violation,
record it and investigate before making any claim.

For each phenomenon report the number of tested coordinate queries
showing at least one failure, the number of base rows affected and the
number of critical scores failing. Separate an abstention on available
support from a valid but suboptimal answer. Also separate failures with
a score change of **at least 0.1** from smaller changes. Compare score
differences to exactly one tenth by integer or rational arithmetic.
The latter is a descriptive subset of the attainable critical scores,
not a distribution over user thresholds or an end-user risk estimate.
No speed criterion, model tuning, additional cohorts or language-model
calls. Use the original train/test indices and verify all six fitted
model and support digests before comparing results.
