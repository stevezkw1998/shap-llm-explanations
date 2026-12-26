# When one edited input changes other attributions

Changing a single input can change how a tree ensemble distributes
attribution across **other, fixed inputs**. In a follow-up on 288
unused rows, 105 had a qualifying edit. Every one of these 105 showed
at least one attribution change above 4e-5 log-odds on a fixed input.
Across all three additive stump controls, the largest such difference
was zero on the very same pairs.

The size of the effect varied enough to **fail the prespecified
cross-domain criterion**. On steel, the net change on fixed inputs was
at least 10% of the native margin change in 52/59 cases. On beans it
was 7/31. All 15 satellite cases cleared that threshold, but there
were fewer than the 20 feasible cases required for a qualifying domain.
The practical lesson for a report is to separate which input changed
from how its attribution and the others changed.

## Primary results

Take the absolute value **after** summing attribution changes across
unchanged inputs. Divide by the absolute native change in class-1
log-odds. Call this the net ratio. The primary gate required a net
ratio of at least 10% on at least 25% of feasible rows in two domains,
each with at least 20 feasible rows. Only steel qualified.

| Source | Feasible | Empty | Net ratio ≥ 10% | Fraction | Row resampling range | Median net ratio |
|---|---:|---:|---:|---:|---:|---:|
| Steel | 59 | 37 | 52 | 88.1% | 79.7% to 94.9% | 31.8% |
| Bean | 31 | 65 | 7 | 22.6% | 9.7% to 38.7% | 5.6% |
| Landsat | 15 | 81 | 15 | 100.0% | 100.0% to 100.0% | 30.8% |

Ranges are the 2.5th and 97.5th percentiles over 2,500 seeded row
resamples of the observed feasible cases. A 100% to 100% range when
all 15 cases pass is a limitation of empirical resampling. It does
not imply population certainty.

| Source | Any fixed term changed | Median count | Median absolute share | Both signs | Net opposes margin change | Max fixed stump difference |
|---|---:|---:|---:|---:|---:|---:|
| Steel | 59 | 23 | 45.1% | 58 | 4 | 0 |
| Bean | 31 | 12 | 17.8% | 29 | 12 | 0 |
| Landsat | 15 | 29 | 41.6% | 15 | 0 | 0 |

Count a term only when its absolute change exceeds 4e-5 log-odds.
“Both signs” counts cases where at least one fixed term increases and
another decreases beyond that tolerance. The absolute share uses the
sum of absolute fixed-term changes divided by the sum of absolute
changes across **all** features. It avoids cancellation, unlike the
net ratio. The direction column counts strictly opposite signs of the
fixed net change and the margin change.

## Secondary grid comparison

| Source | Feasible | Net ratio ≥ 10% | Fraction | Median net ratio | Max fixed stump difference |
|---|---:|---:|---:|---:|---:|
| Steel | 59 | 52 | 88.1% | 31.2% | 0 |
| Bean | 31 | 8 | 25.8% | 5.8% | 0 |
| Landsat | 15 | 13 | 86.7% | 30.8% | 0 |

On beans, switching to a successful grid edit moves the count from
7 to 8 and crosses the 25% threshold. This is a sensitivity to which
edit was chosen. The prespecified nearest-edit result remains primary.

## Controls and report checks

Fit a second 96-tree model at depth one with all other settings held
fixed. Apply the exact same edits chosen on the depth-five model. A
stump uses at most one feature, so fixed inputs should keep their
attributions. No change was detected, including for the grid edits.
A control model does not have to attain the original model's target.

Across the original and edited rows and both model depths, the largest
independent per-term discrepancy was below 1.06e-6, and the largest
native additivity residual below 3.03e-6. Reconstructing the ratios
from the separate path calculation changed zero threshold decisions.
The direct check made 17,022,432 candidate edits, each used to check
a margin and probability. Reuse of previously fitted models and the
overlap between nearest and grid pairs preclude treating these as
independent findings.

**All 288 valid reports passed. All 3,090 controlled alterations were
rejected.** The original v2 arithmetic alone was intact in these cases.
That loader has no access to the independently selected model, the
question or the final wording. The whole-report check explicitly compares
all fields to a recomputed reference.

- For every row, change the model identity, support identity, positive
  class, one input, unit, allocation of two unequal contributions while
  preserving their sum, threshold direction, final prose or causal flag.
  These nine changes account for 2,592 trials.
- Invent an answer on 183 empty rows. Suppress an answer, change its
  probability or change a contrast component on 105 feasible rows.
- Each alteration is a separate fixture. The direct result for that
  row is reused across its fixtures. This tests the software contract.
  It provides no estimate of real narrative error rates or free-text
  recognition quality.

Single-run milliseconds below are means over 96 cases in a running
process, excluding fitting and setup. The two paths compute the same
format. The direct path also checks every support value and is the
verification cost. The full display command runs both. Checking a
submitted report runs the direct path. CLI process start and refitting
add separate costs.

| Source | Supported edits checked | Profile report ms | Direct report ms | Alterations rejected |
|---|---:|---:|---:|---:|
| Steel | 1,490,976 | 10.0 | 73.2 | 1078 |
| Bean | 15,267,840 | 10.7 | 709.7 | 1022 |
| Landsat | 263,616 | 10.5 | 31.5 | 990 |

## Try a checked report locally

These commands use the additional holdout population and the repository's
existing v2 adapter and contrast implementation. The original four CLI
commands remain unchanged. Follow the [CPU environment setup](EVIDENCE.md)
and run inside `research/`. You can stop after installing the local
package, running `make evidence-test` and downloading the data.
The full ranking experiment is optional for this report.

```bash
. .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
make contrast-test
python3 -B evidence_card.py show steel 0
mkdir -p outputs
python3 -B evidence_card.py make steel 0 > outputs/local-report.json
python3 -B evidence_card.py check steel 0 outputs/local-report.json
```

Choose `steel`, `bean` or `landsat` and a zero-based additional holdout
position from 0 through 95. That position is an index in the seeded
follow-up sample. The user selects the dataset and position independently
of the submitted JSON. Generated JSON contains observed inputs and belongs
in ignored local storage. The commands run offline once the source archives
and dependencies are available. There is no external model or service call.

- `show` computes and rechecks an answer, then displays the checked text.
- `make` performs the same check and emits the full local JSON.
- `check` fits the specified study model again and checks the submitted
  report. It prints only the regenerated text on success. Exit codes
  are 0 on agreement, 1 on validation or source failure and 2 for an
  invalid command line. A bad input can fail without displaying its text.

[The report code](evidence_card.py) first binds the training set, prior
evaluation set, ordered features, class-1 semantics, observed support and
model to the earlier [published digests](results/evidence.json). It then
uses a native SHAP explanation in log-odds and a separate probability
query. The profile search checks marginal training values. The checker
rebuilds the answer from an exhaustive native sweep and evaluates any
winner directly. It also recomputes the original and edited
[v2 records and contrast](../shap_local_v2.py). Both paths share the
fit, attribution API, field layout and rendering code. The independent
feature-by-feature path calculation is run in the study below, outside
the single-report CLI.

JSON verification compares a canonical serialization of the parsed
submitted object with a freshly generated reference. Whitespace and
object-key order may vary. Field types, list order, report wording and
all values must match after decoding. The parser rejects duplicate keys,
non-finite numbers and files above 1,000,000 bytes. This strict replay
check does not provide a digital signature or interpret arbitrary prose.
It cannot detect a mistake shared by both rendering paths. It will
reject a harmless paraphrase too. Use the pinned code and trusted local
environment. Alternative models, unrestricted prose, custom thresholds
and uploaded estimators are outside this contract.

## Reproduce the follow-up

```bash
python3 -B contrast_replay.py
python3 -B contrast_replay.py --check
```

The [frozen design](CONTRAST_PROTOCOL.md) has SHA-256
`d14aeaa918e477c15d4c3b378430b109218f08164f4a1fdb6231449ac0093cb2`.
It was recorded locally after the earlier ranking study informed this
question, before inspecting these new sample results. No external
timestamp is claimed. The three datasets, class mappings, feature
constraints and 96-tree models are the same as in the
[ranking study](EVIDENCE.md). See its source links and CC BY 4.0
attribution for the three UCI datasets. We change only the sample,
construct new edit pairs, and fit additional depth-one controls.

The [data loader](evidence_data.py) removes each earlier 384-row sample
from its eligible holdout. It draws another 96 distinct vectors per
domain without replacement, with seed 82016. None overlap the training
vectors or the earlier study rows. The same models and domains are
reused. Satellite neighborhoods may share pixels. These results are
conditional on these models, the specific opposite-probability target
and the chosen supported edit. They do not measure predictive accuracy,
human understanding or causal effects.

[The replay](contrast_replay.py) retains empty results, tests every
report and includes the edited row only when a solution exists. The
nearest supported edit is primary. An up-to-17-value grid supplies
a secondary comparison on its own feasible subset. Both queries can
yield the same edit. Rows and their grid alternatives are never counted
as independent observations. Aggregate results are in
[contrast_study.json](results/contrast_study.json). The checker
recounts the local event ledgers, compares all deterministic fields and
recomputes the decision separately from timing.

## Two distinct comparisons

Let m be the class-1 native margin and phi the complete vector of
path-dependent SHAP contributions. Compare two rows x and x' differing
only on input j, using one fitted model, output scale and attribution
reference. Define d as m(x') − m(x). The sum of the changes to all
contributions **except j** is u. The existing v2 contract reconciles
the margin difference with the baseline change, the edited input's
attribution change, u and a numerical residual.

For a one-input edit where d is nonzero we report |u| / |d|. This
statistic can exceed one if contributions offset. We also report the
fraction of the sum of absolute attribution changes attached to fixed
inputs. This second statistic is bounded by one, and reveals movement
that cancels in u. A fixed input with changed attribution has not
itself changed. The same fixed input can participate in different
tree paths in the two contexts.

A different Shapley game could take x itself as the sole reference and
replace a subset of its coordinates by those in x'. In that game a
coalition's prediction depends only on whether it includes j. Every
other feature is a null player and the entire margin change is assigned
to j. Thus comparing two ordinary contribution vectors and computing a
single-reference explanation of their difference answer different
questions. See [Sundararajan and Najmi on the choice of Shapley game](https://proceedings.mlr.press/v119/sundararajan20b.html)
and [Xu, Chau and Burden on pairwise explanations](https://arxiv.org/abs/2502.12525).
We do not benchmark those methods or claim a new attribution estimator.
