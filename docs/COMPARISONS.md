# Version-aware attribution ledgers

These are deterministic software utilities. They do not compute new kinds of
SHAP values, verify arbitrary LLM prose, validate model quality, or establish
real-world causal effects. The four CLI commands require Python 3.9+ and no
third-party dependency. All new JSON envelopes use `schema_version: 1`.
The existing `explain` and `audit` input schemas, status codes and API remain
unchanged. The comparison CLI rejects duplicate JSON object fields. Numeric input fields must be
finite JSON numbers, not decimal strings. Derived decimal strings in contrast
outputs are explanatory precision fields, not a new input type. If any needed
numeric result or replay intermediate is not representable as a finite number,
the utility fails closed (CLI exit 2), rather than emitting infinity or a
partial effect estimate.

## 1. Compare two local SHAP records (shared reference)

```bash
python3 shap_narrative.py contrast examples/contrast_shared_reference.json
python3 shap_narrative.py contrast examples/contrast_changed_reference.json
# First exits 0 (shared_reference_delta); second exits 1 (arithmetic_only).
```

Each document contains `schema_version`, `old` and `new`. A local snapshot has:

| Field | Meaning |
| --- | --- |
| `target_id` | Explicit scalar output/class identity |
| `model_sha256` | Fingerprint of trained model and relevant preprocessing |
| `reference_sha256` | Fingerprint of exact explainer reference/background, including order/weights as applicable |
| `explainer` | Versioned algorithm and configuration identity (including random seeds/settings that affect the estimate) |
| `reference_semantics` | Explicit e.g. interventional or tree-path-dependent game |
| `record` | Original complete scalar `base`, `prediction`, `unit`, and `features` (`name` and `shap`) schema |
| `observed_inputs` | Either a complete map of uniquely identified model-input features to finite JSON scalars (including null where missing is actually recorded), or `null` if not disclosed/available |

Fingerprints must be lower-case SHA256 hex. The caller must generate them from
complete, canonical trusted artifacts and must establish that the scalar output
unit and target are correct. The utility checks schema, additivity, identifier
agreement and numerical reconciliation, not artifact authenticity or the SHAP
algorithm itself. Do not pass private feature values just to use this helper;
use `observed_inputs: null` if unavailable. Consistent unique feature IDs are
required. Contrast aligns the two vectors by name (not positional subtraction),
so reordering the same unique IDs is harmless; duplicate names, missing IDs and
changed feature sets are refused. In contrast, aggregate drift requires the same
explicit ordered feature contract for every snapshot and replay cell.

The ledger reports prediction and base differences; every signed feature
attribution delta; magnitude ranks before/after and of the deltas, equal ties;
and whether the **recorded input** changed, if available. Decimal string forms
of the signed deltas preserve the decimal comparison arithmetic without relying
on the rounded JSON numeric representation. It includes strongest
positive/negative changes and a reconciliation residual. Units stay in the
model's original output space. All ranks use absolute magnitude of the
corresponding values, not odds/probability transformations.

For fixed model, reference and explainer context, base values must agree within
the original numerical tolerance. When model/reference/explainer metadata
changes, only the arithmetic identity is supported (exit 1); the narrator
reports the context change and does not present it as a stable-reference
explanation or a performance regression. Incompatible target, unit, absent or
different complete feature identities, or inconsistent base versus same context
return `incompatible` (exit 1); malformed records return exit 2. In practice,
use exact raw model outputs and full-precision attributions, verify reconstruction
before this step, and never coerce a probability or truncate hidden features to
force the check to pass.

### Interaction control: “the attribution changed” is not “the input changed”

For the synthetic raw model `f(x,y) = x*y`, compare A=(0,1) and B=(1,1) against
shared single reference (0,0). Exact two-player Shapley enumeration yields
A=(0,0) and B=(0.5,0.5) attribution vectors. The output changes by +1, both
feature attributions change by +0.5, but only x's observed input changes. The
ledger correctly records y's unchanged input and increased attribution.

A different estimand uses A itself as B's explicit reference; then the same
raw model produces pair-reference Shapley values (+1,0). Thus subtracting two
shared-reference attribution vectors is not estimating the pair-reference
Shapley game, even with exact source values. See [Xu et al., Pairwise Shapley
Values](https://arxiv.org/abs/2502.12525) and [shapiq single-reference
example](https://shapiq.readthedocs.io/en/stable/auto_examples/trees/plot_tree_pathdependent_vs_interventional.html).
This utility performs the former ledger operation, not a substitute for the
latter estimator; neither is automatically a causal or intervention estimate.

## 2. Version-aware aggregate drift replay

```bash
python3 shap_narrative.py drift examples/drift_complete.json
python3 shap_narrative.py drift examples/drift_incomplete.json
# Complete returns exit 0; incomplete retains endpoint change but returns exit 1.
```

A document contains `schema_version`, `old`, `new` and `replay` (list of
intermediate snapshots). Each snapshot contains a `contract` and three
fingerprints `model_sha256`, `reference_sha256`, `evaluation_sha256`, plus a
`values` vector aligned with the contract's ordered feature IDs. Contract
fields: `feature_ids`, `target_id`, `unit` (`raw`, `log_odds`, `probability`),
`explainer`, `reference_semantics`, and `metric` (`mean_abs_shap` or
`mean_signed_shap`). `values` are precomputed aggregates, not individual
predictions or feature values. Include evaluation data identity and weights
in its hash. All contracts must exactly agree; incompatible target, scale,
feature order or explainer settings return exit 2 rather than silently aligning.

Fingerprint differences report changed artifacts; they do not imply those
artifacts caused metric changes or that a model degraded. To describe how the
recorded context contributed to the measured metric change, supply complete
replays for every joint combination of changed artifact versions. One changed
factor needs two cells, two need four, three need eight. Endpoints are included
and equivalent fingerprints deduplicate. A missing cell yields
`incomplete_replay`, `missing_factor_subsets`, `factor_effects: null`, and
`interactions: null`. Conflicting values for the same complete deterministic
context or unrelated replay states are rejected. For stochastic metrics, this
helper is not appropriate without an explicit deterministic aggregate/sampling
provenance contract.

For complete replay, define the vector-valued game G(S) as the aggregate
calculated with factors in S taken from the new snapshot and all others from the
old snapshot. Effects average each factor's incremental change across all
permutation orders; their sum reconstructs G(all)-G(empty). Separately reported
old-state interactions use inclusion-exclusion. This is a transparent allocation
convention for the actual replay table. It is not a new attribution estimator,
statistical drift test, method for causal inference or automatic root-cause
analysis. The input records do not require or contain raw private data. The
helper does not prove supplied fingerprints authentic or guarantee they record
all changing factors.

Related context: [SHAP Explanation Shift (TMLR)](https://eprints.soton.ac.uk/498603/1/ExplanationShift_TMLR_1_.pdf),
[Explanation Multiplicity in SHAP](https://arxiv.org/abs/2601.12654),
and the open [SHAP monitoring feature discussion](https://github.com/shap/shap/issues/5043).
This standalone comparator does not implement the proposed upstream store,
monitoring, plots or alerts and is not officially accepted by SHAP.

## Optional real-data CPU smoke test

```bash
# Optional dependencies only; use isolated Python 3.12 as validated.
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-replay.txt
.venv/bin/python examples/real_wine_replay.py
```

This script trains two small gradient-boosted classifiers on the public
dataset, uses disjoint held-out evaluation and train-only reference cohorts,
checks raw model output independently of SHAP, validates the local contrast,
and checks every aggregate change-mask allocation against an independent
Möbius-transform oracle. No API or LLM calls. This is a reproducible software
smoke test, not a research-method comparison or evidence of end-user benefit.

Dataset: Aeberhard, S. & Forina, M. (1992). Wine [Dataset]. UCI Machine
Learning Repository, [DOI](https://doi.org/10.24432/C5PC7J),
[dataset and CC BY 4.0 license](https://archive.ics.uci.edu/dataset/109/wine).
Loaded via scikit-learn's public bundled copy; no dataset records are distributed
in this repository.
