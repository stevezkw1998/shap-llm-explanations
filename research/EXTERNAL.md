# What can an explanation actually certify?

A model can assign a feature a negative contribution while giving exactly
the same prediction at every tested value of that feature. One released
soccer narrative describes two such features as supporting the positive
outcome. The class-1 attribution signs, the model's response to an edit
and the interpretation of the prose are three separate questions.

These are small exploratory replays of **external artifacts**. None
reproduces a full paper, tests human comprehension or establishes a
state-of-the-art result. The optional downloads are pinned by revision,
byte count and SHA-256 in [the input manifest](external_sources.json).
Check the original terms before downloading. This project does not
redistribute the original records, narratives, checkpoints or episodes.

## Run locally

Use Python 3.12 on Linux x86-64 in the isolated [research environment](README.md).
Run the following commands inside `research/`. The first two pilots need
no PyTorch. Install the remaining packages only for the FAX replay and the
full external test suite. The separate PyTorch command uses the CPU index.

```bash
. .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -m pip install -r external-requirements.txt
make
python3 -B external_replay.py fifa --download --check
python3 -B external_replay.py ttm --download --check

python3 -m pip install -r fax-requirements.txt
python3 -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.9.1+cpu
python3 -m pip check
make external-test
python3 -B external_replay.py fax --download --check
```

Omit `--download` to rerun offline. Use `--download --fetch-only` to cache
one source without running the experiment. A bad cache entry stops the
run. The scripts execute no downloaded Python files. The 13 offline tests
use invented inputs. The `--check` option checks aggregate types, keys,
counts and reference values, including digests. Absolute tolerance is
1e-12 for numerical summaries and 1e-4 for maximum policy Q-value
discrepancies. The replay separately requires identical policy actions.
Environment metadata is recorded but excluded from equality checks.
No external language model is called.

## FIFA · attribution, score and prose

Mateusz Cedro and David Martens released [the artifacts](https://github.com/ADMAntwerp/On-the-Importance-and-Evaluation-of-Narrativity-in-Natural-Language-AI-Explanations/tree/d00dc4bebff52b06bc41695a13f52c4aff5a47bd)
for [their narrativity study](https://arxiv.org/abs/2604.18311). Use the
FIFA files only. The upstream code license does not establish separate
rights to the underlying soccer data or generated text. See
[our implementation](external_fifa.py) and [aggregate results](results/external_fifa.json).

**Numerical reconstruction.** Recreate the released preprocessing
including full-table imputation and encoding, the original two splits
(seed 42), then refit the balanced random forest on 73 training and
25 validation rows in that order. This mirrors the original preprocessing
for reconstruction. It would leak information in a prospective evaluation.
Recover the class-1 probability of an award by traversing each tree. For
each subset of its active features, follow known splits and average unknown
branches by weighted child counts. Sum marginal differences with Shapley
weights and average across trees. Unused features are null players.

All 30 held-out rows, labels predicted by the model and four-decimal
attribution vectors matched. The maximum residual between base plus
unrounded contributions and the native probability was 1.12e-16 or less.
There were only 24 unordered team matchups and nine distinct reported
attribution vectors. The top-five input records in both released input
formats matched on all rows. Class descriptions matched literally in 20
and by their stated meaning in 30.

**Post-hoc score check.** For each of 30 cases, edit each of 19 numerical
columns separately. Exclude team, opponent, round and shootout indicator.
Check every float32 decision region in the inclusive fit-set min/max using
all raw sklearn thresholds and the two neighbors of each rounded threshold.
Also check every observed training value of that column. Preserve fixed
inputs, including any features mechanically dependent on the edited one.
Flat means all native probabilities equal the original probability exactly.

- Across 570 profiles, 480 were flat. There were 150 published nonzero
  contributions, 60 of them flat. Two original values lay outside their
  respective fit bounds.
- Restricting to original coordinates within bounds leaves **59 flat
  profiles among 149 reported nonzero contributions**. Restricting the
  candidate inputs further to observed training values yields the same
  count. The compiled profiles matched the native predictor within
  1.12e-16 at 2,018 boundary probes and 11,340 observed-value probes.
  These two probe sets can overlap.
- The free-form example is entry 18 (zero-based), source index 64 in
  [XAIstories Narratives](https://github.com/ADMAntwerp/On-the-Importance-and-Evaluation-of-Narrativity-in-Natural-Language-AI-Explanations/blob/d00dc4bebff52b06bc41695a13f52c4aff5a47bd/data/llm_outputs/xaistories_narratives/fifa.json).
  A single passage describes pass count and possession as supporting an
  award. Both reconstructed contributions toward an award are negative.
  Holding everything else fixed, both score profiles are flat. This is
  one correlated example. The reading of the sentence is an annotation.
  Its two signs and the score profiles can be checked numerically.

This behavior is compatible with correct SHAP values. Averaging across
coalitions and fixing every other coordinate need not yield the same
dependence. Neither operation identifies a causal effect.

**Structured text.** Use a full-string grammar for each of the three
released formats, rank by decreasing absolute published attribution with
source-column order breaking ties, and reject unrecognized or repeated
features. Count only the fields shown. This does not check arbitrary
descriptions inside parentheses or the quality of surrounding claims.

| Released format | Complete rows | Literal signs | Explicit ranks | Signs with clear orientation |
|---|---:|---:|---:|---:|
| Explingo compact | 30/30 | 150/150 | absent | 150/150 |
| TalkToModel-style template | 30/30 | 150/150 | 150/150 | 100/100 |
| Narrative template | 30/30 | 120/120 | 120/120 | 80/80 |

The two templates describe influence on a prediction whose target is
ambiguous on the ten class-0 rows. Their literal sign counts use the
award-positive scale. The last column excludes those rows for the templates.
Each template had 30 correct class descriptions. All 30 source indices in
the first template matched. A deterministic top-five renderer made from
the same source fields was an internal consistency check only.

**Free-form text.** An earlier single AI annotator recorded selected
explicit spans with method and case identifiers masked. Exclude development
indices 0, 1, 4, 10. Sample two positive and one negative prediction
(seed 260126) across five free-form methods, then shuffle (seed 260127).
This covers only 15 of 150 available free-form documents, three cases
and two distinct attribution vectors. There was no independent human review.

| Explicit field | Matching claims | Documents with a claim |
|---|---:|---:|
| Direction toward the award | 31/33 | 9/15 |
| Absolute rank | 10/10 | 10/15 |
| Team feature input value | 27/27 | 12/15 |

Fourteen of 45 document-by-field combinations had no annotated claim.
Input values do not measure numerical attribution magnitudes. We rescored
the frozen annotations locally. Their TSV contains copied spans and is
excluded, so these descriptive counts cannot be recreated automatically
from the published code alone. The scorer checks span membership, field
identity, duplicates and agreement with the record. It cannot decide
which spans should count or whether an interpretation is valid.

For a new independent annotation, use `python3 -B external_replay.py fifa
--view-sample` to display the same masked sample locally. Retain only
explicit team-level assertions. Omit implied signs, unclear orientation,
player-level substitutions and generic praise. Record one TSV row per
explicit field with headers `id`, `feature`, `metric`, `claim`, `span`.
Use the released feature headers, `sign` with +, - or 0, `rank` with a
one-based integer, or `value` with the observed numeric input. Run
`python3 -B external_replay.py fifa --annotations data/annotations.tsv`.
Only the new counts are saved under ignored `outputs/`. This optional
assessment is separate from `--check`. A general quality claim requires
human adjudication, independent domains and strong language baselines.

## TalkToModel · operation routing

Use the parsing suites in [Dylan Slack et al.'s repository](https://github.com/dylan-slack/TalkToModel/tree/73612ebb3e72f4f8172380bab8c7ba941e70224b)
for [TalkToModel](https://www.nature.com/articles/s42256-023-00692-8).
The three suites and public column names suffice. No underlying
COMPAS, diabetes or German credit records or pickled classifiers are used.
See [our implementation](external_ttm.py) and [aggregates](results/external_ttm.json).

The prediction target is an ordered sequence of operation and argument
types, preserving conjunctions. It omits the exact feature and value slots
and provides no numerical answer. Normalize case and whitespace within
domain. Of 561 question/program pairs, 26 repeated items in 14 groups
were dropped. No group had conflicting normalized reference programs.
The remaining 535 questions represent 145 domain/program clusters. We
retain the original programs, even when our narrow static checks flag
them. There are 55 context-dependent rows and 13 with static issues.
Among 182 questions with importance, explanation or change operations,
27 have at least one of these flags.

Hold out each domain in turn. Remove exact normalized test utterances
from the other two domains. Fit word TF-IDF nearest neighbors with
and without schema/number masking. The stronger local baseline uses
masked word and character features with a linear SVC. For each domain,
route the lowest-confidence 40% (rounded up) to the SVC, based on the
cosine similarity gap between the best neighbor and the best different
signature. The frozen implementation broke ties by string ID. Stable
source order, as initially planned, changes zero assignments.

| Subset | Questions / clusters | Raw nearest | Masked nearest | SVC | Selective | Matched random mean |
|---|---:|---:|---:|---:|---:|---:|
| All | 535 / 145 | 222 | 214 | 227 | 227 | 40.95% |
| Explanation-related | 182 / 48 | 91 | 89 | 91 | 90 | 49.35% |
| Standalone, no lint flags | 155 / 40 | 75 | 73 | 73 | 73 | 47.11% |

The four method columns are correct counts. The matched random mean uses
1,000 schedules (seed 176) with identical per-domain budgets. The replay
also checks the analytic expectation. All predictions were computed in
advance. The 215/535 fallback calls are a proxy, with no measured
latency benefit. Among explanation-related questions, 30 target signatures
were absent from the other domains. Selective accuracy was 49.45%.
The paired selective-minus-SVC difference was −0.55 percentage points,
with a within-domain program-cluster bootstrap range of −2.41 to +1.14
points (3,000 resamples, seed 177). Random routing tied or beat selection
in 56.1% of schedules. This misses the +3 point random-control gate and
does not establish noninferiority within 2 points of the SVC. The
200-independent-case target, executable answer truth and independent
human checks are also missing. No gold repair or new parser claim follows.

## FAX · verification of an edited policy input

Use the three policies and nine numerical episodes from
[Kim et al.'s FAX release](https://github.com/ml-postech/Faithful-Agentic-XAI/tree/f60157c9f28583783f4d2a779df6b33577fc131f)
for [Towards Faithful Agentic XAI](https://arxiv.org/abs/2605.27879v2).
See [the upstream third-party notices](https://github.com/ml-postech/Faithful-Agentic-XAI/blob/f60157c9f28583783f4d2a779df6b33577fc131f/THIRD_PARTY_NOTICES.md)
for Craftax, Crafter and Craftax Baselines. We use the input layout and
episode order from the pinned release. [Our replay](external_fax.py)
implements the forward pass independently, with no simulator, MACE
cache, trajectory state deserialization, explainers or language model.
[Aggregate results](results/external_fax.json) cover only this probe.

Only use the manifest-pinned inputs in a controlled environment.
The loader checks archive sizes and names, checks PyTorch unsafe globals,
uses CPU `weights_only=True` without adding globals, validates parameter
names, shapes, dtypes and finite values, and reads only the numerical
observation field with NumPy pickle disabled. Such checks are not a
general guarantee about arbitrary checkpoints.

For each policy, use the first episode for development and the remaining
two for evaluation. Sample 24 evenly spaced states per episode. Edit
health, food, drink or energy (indices 75–78), one at a time, to the
farther rounded 10th or 90th percentile from the first episode, breaking
ties toward the lower value and skipping no-ops. The target is the
argmax action on the edited observation. Edits may be off distribution.
An observation edit does not simulate a game transition.

The digest of 864 original/edited action pairs matched that of the
reviewed upstream class used in the initial replay. An independent NumPy
implementation agreed with all 1,080 batched PyTorch actions. Maximum
absolute Q discrepancy was 4.77e-6. All 36 individual calls also agreed
with their batched actions, with maximum discrepancy 6.68e-6.

Fit a standardized logistic risk model using only the 288 development
edits (72 states, 104 changes). Inputs include the base top-two Q gap
normalized by maximum absolute Q, edit magnitude, endpoints, feature
and policy. Rank held-out edits per policy, breaking ties by input
order. Queried cases receive the actual edited action and unchecked cases
retain the original action as an unverified prediction. Independently
rescore with stable array sorting and masks. Across the six held-out
episodes, 163 of 576 edits changed the action (144 states).

| Query fraction | Learned errors | Low margin | Margin / size | Random mean and central 95% |
|---|---:|---:|---:|---:|
| 25% | 77 | 83 | 84 | 122.01 [112, 131] |
| 50% | 34 | 38 | 33 | 81.44 [70, 93] |

Random ranges describe 500 matched-budget draws on these same episodes.
There are 163 errors with no queries and zero with all queries by
construction. At 50%, the learned method missed 34 changes among 288
unchecked cases. The simple ratio missed 33. These are wrong-action
counts across 576 edits. Neighboring states and edits of a common state
are dependent. Neither budget meets the earlier <=2% error gate.

The original joint targets of 95% directly verified coverage and at least
30% fewer calls are structurally incompatible when each query can verify
only one claim. This is an additional design limitation, independent of
the measured errors. Do not equate guessed actions, query counts or
randomization ranges with verified prose, measured wall time or population
uncertainty.
