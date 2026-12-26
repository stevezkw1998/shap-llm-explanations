# Does a displayed edit still meet its target?

Local pre-analysis record, 2026-12-26 UTC. Frozen after reviewing
training spans and unused cohort sizes, before evaluating the new
holdouts. The [observed-input study](EVIDENCE.md) motivated the
distinction between returning an exact model coordinate and returning
an actionable numeric representation. This is an interface diagnostic.
It has no assumptions about human use or which edits are realistic.

## Models and population

Reuse the three observed-data CPU fits and exact splits from the
[binary XGBoost protocol](XGB_PROTOCOL.md). Verify each fitted model
digest against the published aggregate. In each original test partition
exclude any feature vector in training or in the earlier 96 observations.
Keep the first test index of each remaining distinct float32 vector
in source split order. Draw 192 unused rows per domain without replacement
using default_rng 93001 reset by domain. Query every input separately,
including coordinates outside their training ranges. This gives
576 rows and 3,648 one-coordinate problems. The models and domains
are reused. This is independent of prior test rows, not external
replication on new domains.

Use the earlier continuous-input contract on all finite binary32 values
in each feature's inclusive training min/max. For p < 0.5 request
p' >= 0.6. Otherwise request p' <= 0.4. Keep thresholds in binary64,
use the native class-1 probability and the same fixed features. Choose
the nearest allowed coordinate by absolute distance from the original,
breaking ties toward the lower input. Retain every empty case.

## Formats and the two-place constraint

For each continuous solution, convert the binary32 value to a Python
float and use format specifications .2f, .6g, .9g and .17g. Include
the ordinary string of the NumPy float32 scalar as a strong simple
round-trip control. Use locale-independent ASCII. Decode each string
through Python float (binary64), then cast the resulting number to
binary32, as the consumer would do here. Independently compare with
exact rational conversion to nearest binary32, ties to even. Record
any difference. Check the parsed coordinate against the inclusive
bounds and evaluate it using the fitted Booster. Separate coordinate
identity, target satisfaction, bounds, and length. A display is valid
only when the effective input is in bounds and the native score meets
the requested inequality. Identity is numeric, with signed zeros equal.
A different yet successful input is still a change to the reported
nearest answer.

Also study an interface accepting tokens k/100 with integral k and
exactly two decimal places. This is an illustrative fixed precision,
not a feature-specific data requirement. Eligibility, distance and
ties refer to the decoded binary32 value. Compare four methods.

- Ordinary nearest formatting with .2f, with ties as in Python.
- A two-probe control at the floor and ceiling hundredths around
  the continuous answer. Retain the better valid value, or abstain.
- Project the learned score intervals onto the two-place lattice by
  integer bisection through the actual parser. Recheck every selected
  value with the native model. Report a constrained empty result when
  no token meets the target.
- Independently enumerate and natively score every distinct allowed
  hundredth for **every** query, in bounded batches. Construct the
  reference directly from integer arrays and division, without calling
  the projection algorithm. Require all chosen values, probabilities
  and empty statuses to agree. Also verify the continuous solution
  with the earlier independent all-global-split oracle. Keep both
  failed and successful continuous queries in the reference sweep.

All training ranges are strictly within ±32,768. Reject inputs outside
this supported magnitude for the lattice experiment. The binary32
spacing there is smaller than one hundredth. Check strict order of
the decoded reference array and verify the first and last tokens and
their exterior neighbors. Validate every proposed token and recheck
continuous and constrained winners. Stop on any discrepancy between
either exact solver and its own independent reference. Retain the
failure and label any subsequent corrections.

## Decisions

A domain qualifies with at least 40 distinct base rows containing at
least one feasible continuous query. Keep all features of a row together
for 2,500 descriptive bootstrap draws, seed 93002, recomputing the
ratio on successful-query denominators. Report counts separately
by domain. Do not infer independent feature trials.

1. A six-significant-digit risk is material if at least 10% of
   continuously feasible queries become invalid in at least two
   qualifying domains. The two other significant-digit formats and
   NumPy string must preserve every coordinate and target to be
   called lossless on this workload.
2. A two-decimal-aware search helps compared with plain formatting
   if it restores a valid answer on at least 10% of continuously
   feasible queries in at least two qualifying domains. Count any
   task without a feasible two-place token separately.
3. Require at least 5% of constrained feasible queries in at least
   two qualifying domains where the strong two-probe control fails
   to return the exact constrained answer before claiming a practical
   advantage over that control. Record failures to recognize
   infeasibility separately. The two-probe control may abstain and
   cannot by itself certify an empty set.

Report fitting, setup, solving, string checks, exhaustive reference
cost and end-to-end run time separately. This is a correctness and
display study, with no general speed or novelty criterion. No use of
language model APIs or claims about unrestricted narrative quality.
