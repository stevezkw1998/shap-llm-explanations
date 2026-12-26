# A shortcut can pass a fixed threshold and fail at another

On [six earlier fits](SUPPORT.md), testing the two training values
around the nearest continuous edit recovered every supported answer
at the fixed 0.6 or 0.4 target. That did **not** hold as the target
varied. In 430 of 4,352 coordinate queries, a more
demanding target made at least one shortcut fail or left a continuous
solution without a training-supported counterpart.

This is a sensitivity check on the same 192 test rows, motivated by
the earlier result. No new rows were drawn. The 58,889 critical
scores are **not** independent observations and do not estimate
the frequency of user requests. See the [local plan](THRESHOLD_PROTOCOL.md)
and [aggregate output](results/thresholds.json).

## What changed

Consider a fixed row and feature. A target can either request a
probability above the original or one below it. We check both
directions, using inclusive comparisons at every attainable score
strictly different from the original. These can be much smaller moves
than crossing a class boundary. The original experiment's targets
are also verified separately.

| Dataset | Fit | Coordinate queries | Critical scores | Queries with an exception | Base rows affected / 64 | Queries with an exception at a change ≥ 0.1 |
|---|---|---:|---:|---:|---:|---:|
| Glass | XGBoost | 576 | 3,090 | 6 | 6 | 0 |
| Glass | Forest | 576 | 8,799 | 158 | 62 | 63 |
| Raisin | XGBoost | 448 | 8,968 | 7 | 7 | 1 |
| Raisin | Forest | 448 | 24,003 | 232 | 64 | 121 |
| Vehicle | XGBoost | 1,152 | 4,805 | 0 | 0 | 0 |
| Vehicle | Forest | 1,152 | 9,224 | 27 | 21 | 1 |

Each cell in the exception columns counts an affected query or row
once even if it has multiple failures. 4,114 coordinate queries had
at least one attainable score different from the original. There
were 17,639 critical scores separated from the original by at least
the exact rational 1/10. This subset describes the critical **scores**,
not a probability distribution over the real intervals between them.

The table below counts query and critical-score pairs. Events from
the two controls can overlap. An abstention counts only when a
supported solution exists. A suboptimal answer is valid but loses
on distance or the lower-coordinate tie rule. A lost solution means
a successful point exists in the full interval and none exists among
the observed training values.

| Dataset | Fit | Solution lost | Adjacent abstained | Adjacent suboptimal | Two-sided abstained | Two-sided suboptimal |
|---|---|---:|---:|---:|---:|---:|
| Glass | XGBoost | 0 | 0 | 8 | 0 | 0 |
| Glass | Forest | 18 | 122 | 166 | 87 | 15 |
| Raisin | XGBoost | 0 | 0 | 14 | 0 | 0 |
| Raisin | Forest | 9 | 530 | 85 | 455 | 30 |
| Vehicle | XGBoost | 0 | 0 | 0 | 0 | 0 |
| Vehicle | Forest | 2 | 5 | 26 | 2 | 3 |
| All tested pairs | Both | 29 | 657 | 299 | 544 | 48 |
| Score change ≥ 0.1 | Both | 2 | 383 | 54 | 365 | 2 |

Every fitted booster feature had the stronger
[observed-start property](SUPPORT.md). The two-sided shortcut was
exact there. On the same fits, the adjacent control could return a
valid but farther training value. On forest features with gaps,
even separate directional searches can each encounter an unoccupied
cell. A full projection over all occupied cells or direct evaluation
of all training values remains appropriate when coverage is unknown.

## Why the enumeration suffices

An ensemble with numerical splits is constant on a finite partition
of the closed binary32 input interval. Native prediction on split
neighbors, endpoints and the original coordinate when in range gives
a nearest representative in every cell. The same set supplies the
nearest representative on each side of the origin.

For an inclusive lower bound with a solution, raise the bound to
the smallest attainable score still satisfying it. This changes no
accepted coordinate. Every training-coordinate score is among the
attainable scores, which the replay checks. The feasible set in each
half and the results of both controls therefore also stay unchanged.
For an inclusive upper bound, use the largest qualifying score.
Beyond the most extreme scores the feasible set is empty throughout.
These arguments apply to the exact native score grid of the fixed
models and input representation.

The [sweep](threshold_sweep.py) ranks candidates using integer units
of binary32 distance. All 985 distinct query and critical-score
pairs with any exception were checked again using a fresh native
prediction, exact rational comparisons and an independent neighbor
implementation. No counterexample to the conditional coverage
guarantees was found. All 4,352 original fixed-target decisions
matched the per-query records, including empty answers. This study
does not establish that a compiled kernel reproduces native scores
under every possible build or that any model change is actionable.

## Reproduce

Install the [CPU dependencies](XGBOOST.md) and run the data download
and build step from [the support study](SUPPORT.md) inside `research/`.
The original fits are reconstructed from the verified archives.

```bash
make support-test
python3 -B threshold_sweep.py
python3 -B threshold_sweep.py --check
```

For the strongest cross-check, also run `python3 -B support_replay.py`
and `python3 -B support_replay.py --check` before replacing the first
sweep command with `python3 -B threshold_sweep.py --with-ledgers`.
This compares every original fixed-target choice with its local
record. Both paths check model and support identities. The local
threshold ledger contains reproducible row and feature indices and
the exceptional targets. Only aggregate counts and digests are tracked.
