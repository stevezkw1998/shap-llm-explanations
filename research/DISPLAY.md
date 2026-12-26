# Does a printed edit still work?

**513 of 845 nearest answers failed when printed to six
significant digits and entered again.** Printing nine significant
digits, seventeen significant digits or the ordinary NumPy float32
string reproduced every tested coordinate and target. The ordinary
string is a simple choice here. When a form enforces exactly two
decimal places, search that feasible set directly and recheck what
will actually be sent to the predictor.

Consider a numeric split that goes left for inputs strictly below 1.
The closest lower binary32 value is 0.9999999403953552. Formatting
it with `.6g` prints `1`, which follows the other branch. No
probability rounding is needed to produce this error. In a report
the resulting sentence may describe a different model query.

## Results

We used 576 distinct rows across three existing XGBoost fits, with
no exact vector overlap with their training data or earlier test
samples. All features were queried individually. These records reuse
datasets and model fits from the [binary protocol](XGB_PROTOCOL.md).
They are not a replication on new data sources.

| Source | Queries | Rows with an answer / 192 | Feasible over binary32 | Empty | .6g invalid | .6g invalid, row bootstrap range | .6g changed but valid |
|---|---:|---:|---:|---:|---:|---:|---:|
| Banknote | 768 | 192 | 364 | 404 | 143 | 32.5% to 46.6% | 0 |
| Rice | 1,344 | 192 | 277 | 1067 | 200 | 66.9% to 77.5% | 54 |
| HTRU2 | 1,536 | 191 | 204 | 1332 | 170 | 78.3% to 88.2% | 32 |

A display is invalid if it leaves the allowed range or loses the
requested native score. Coordinate identity is stricter. Ranges
resample 192 rows with their feature queries kept together, using
the 2.5th and 97.5th percentiles of 2,500 draws. The denominators
for invalid displays are continuously feasible queries. All three
qualifying domains crossed the precommitted 10% risk threshold.
The primary six-digit criterion passed.

| Source | .2f invalid | Restored by two-place search | Restoration range | Feasible on hundredths | Lost solutions | Two probes failed to return the nearest |
|---|---:|---:|---:|---:|---:|---:|
| Banknote | 189 | 189 | 46.4% to 57.3% | 364 | 0 | 0 |
| Rice | 149 | 146 | 47.1% to 58.2% | 274 | 3 | 3 |
| HTRU2 | 37 | 37 | 13.1% to 23.3% | 204 | 0 | 0 |

Restoration is the fraction of all continuous answers for which
ordinary two-place formatting fails but an allowed hundredth exists.
The 10% restoration condition passed. A strong control evaluates
the floor and ceiling hundredths around the continuous winner and
keeps the better valid answer. It missed the optimum on
3 of 842 constrained successes. These were abstentions on Rice,
separate from the three queries with no feasible hundredth. The 5% criterion for a practical
advantage over that control failed. The control can still miss a
different successful region and cannot certify absence in general.
Each criterion requires at least two qualifying domains with 40
or more distinct rows having a continuous solution.

## Boundary diagnostic

The [follow-up plan](DISPLAY_BOUNDARY_PLAN.md) was motivated by
Banknote and recorded before looking at Rice and HTRU2 outcomes.
Here a return to a split means that a lower-valued solution was
exactly the predecessor of a split, the decoded token landed on
that split and the native probability no longer met the target.

| Source | Failed .6g | Exact return to split | Printed below a split that was the answer | Failed outside range | Failed .2f | .2f return to split |
|---|---:|---:|---:|---:|---:|---:|
| Banknote | 143 | 143 | 0 | 0 | 189 | 4 |
| Rice | 200 | 40 | 70 | 0 | 149 | 10 |
| HTRU2 | 170 | 0 | 166 | 0 | 37 | 0 |

The rule requiring a majority of exact returns in both follow-up
domains with at least 20 failures apiece failed. These descriptors
can overlap. No in-bounds printed value closer than the continuous
answer achieved the target. All original validity indicators were
checked again using the independent native path.

## Checks and costs

The [full run](display_replay.py) agreed with native evaluation on
all 3,648 continuous and constrained queries, with empty sets
included. For the first comparison a separate oracle tested
985,512 split neighbors, bounds and original inputs. For the
second it scored all 480,680,256 allowed hundredths over these queries.
These are candidate evaluations, not independent cases.

| Source | Native hundredth scores | Fit ms | Snapshot ms | Continuous search ms | Lattice search ms | Display checks ms | Grid reference seconds | Total seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Banknote | 1,426,368 | 49.6 | 13.2 | 91.8 | 728.1 | 370.1 | 3.88 | 7.96 |
| Rice | 442,888,512 | 118.0 | 18.3 | 313.6 | 759.7 | 290.7 | 1500.01 | 1511.20 |
| HTRU2 | 36,365,376 | 312.5 | 31.0 | 306.9 | 596.2 | 260.9 | 140.54 | 154.15 |

Times are sums for one domain. Total includes loading, native
boundary checks and analysis. Other tasks shared this machine.
This is a correctness experiment. No runtime ranking follows.
See [the primary aggregates](results/display.json) and
[the follow-up counts](results/display_boundaries.json).

## Reproduce

Use [the XGBoost CPU environment and sources](XGBOOST.md), including
the three thread limits. The inputs and CC BY 4.0 credits are the
same. Inside `research/` run these commands.

```bash
make display-test
python3 -B xgb_data.py --download
python3 -B display_boundaries.py --check
```

That path refits the models, checks their identities, verifies
each continuous optimum natively and replays the printed formats.
It does not enumerate every hundredth. For the full independent
grid comparison and the per-query cross-check run the following.

```bash
python3 -B display_replay.py
python3 -B display_replay.py --check
python3 -B display_boundaries.py --check --with-ledgers
```

The [protocol](DISPLAY_PROTOCOL.md) fixes the parser, sample and
decision rules. Inputs are parsed first as Python float, then as
binary32. A direct rational check against adjacent binary32 values
detected no differences across the five tested renderings. An offline fixture separately shows that double
rounding is possible for constructed decimals.

The [projection](display_values.py) uses integer bisection through
the specified parser in each successful cell and compares exact
binary32 distances. It rechecks every selected value natively.
The [reference](display_reference.py) constructs all hundredths by
dividing integer indices by 100 and scores in batches of at most 65,536. The
experiment requires input magnitudes below 32,768 so adjacent
hundredths remain distinct. This is an illustrative display rule,
with no assertion that a particular sensor or action accepts two
places, or that model edits are causal.
