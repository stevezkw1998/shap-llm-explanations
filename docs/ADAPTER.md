# Convert one actual SHAP Explanation without guessing the model output

This optional Python-only adapter is intentionally small in scope. The
standard-library package does not depend on SHAP or NumPy. If you already
computed tabular SHAP values, pass the Explanation and an independently
queried model prediction, not a prediction reconstructed from SHAP itself.
The adapter checks shapes, names, finite values, explicit identities and
additivity. It cannot verify that caller-provided hashes, output labels,
scale, selected row or SHAP values are authentic.

## Basic API

This synthetic dependency-free example shows the interface and JSON shapes;
it is not an actual SHAP calculation.

```python
from types import SimpleNamespace
from shap_adapter import from_shap_explanation
from shap_narrative import explain

exp = SimpleNamespace(
    values=[[0.2, 0.3]], base_values=[0.1],
    feature_names=["a", "b"], output_names=None, data=None,
)
receipt = from_shap_explanation(
    exp, native_prediction=0.6, feature_ids=["a", "b"],
    model_sha256="a" * 64, reference_sha256="b" * 64,
    explainer="synthetic demonstration", reference_semantics="synthetic",
    row_id="synthetic-row-1", target_id="named-scalar", unit="log_odds",
)
print(receipt.receipt())
print(explain(receipt.to_record())["narrative"])
```

The repeated-letter identifiers above are synthetic placeholders. Real callers
must hash the actual trained model and relevant preprocessing plus exact
reference/background artifact (including any explainer downsampling, feature
order, weights and actual retained masker rows). A tree-path-dependent
reference requires the relevant tree statistics/model artifact and reference
semantics, not a fabricated background data hash. Record precise explainer
version and settings. Use a stable row identifier (a pseudonymous hash if
necessary); the adapter cannot establish that the scalar prediction came from
that row. Do not disclose private model input values to use the adapter.

Single-row arrays must be explicitly shaped **(1,F)** (scalar) or **(1,F,K)**
(multioutput). For an already sliced unbatched Explanation, set
`batched=False` for **(F,)** or **(F,K)**. No implicit row/output squeezing,
prediction class selection or unnamed feature inference is performed.
Actual multioutput use requires an integer `output_index` and independently
declared ordered `output_ids`; the selected ID must equal `target_id`.
If the Explanation reports non-generic output names different from those IDs,
provide explicit `expected_output_names` to document the mapping. Missing
feature names fail closed; named feature sets must be complete and unique.
If names differ in order, reject by default; `order_policy="align"`
explicitly aligns the same unique name set.

For a standard XGBoost binary logistic raw margin, query the native margin
(e.g. booster.predict(..., output_margin=True)) for that same row and declare
unit "log_odds" and the positive-class ID. Do not use predict_proba unless
the explainer produces the corresponding probability-space attribution.
For RF class probability, supply the selected native predict_proba coordinate
and explicit class axis; raw RF output is already probability. For standard
multiclass XGBoost raw output, use the selected native margin and unit "raw",
not an independently transformed one-vs-rest logit. Check model objectives
and output class ordering independently.

Inputs are omitted by default. `include_inputs=True` explicitly copies
scalar model-input values from Explanation.data when available; this may
expose sensitive data, and transformed/model inputs are not necessarily original
user-visible inputs. Missing input values are rejected by default; set
`missing_policy="null"` to record None/NaN as null rather than filling or
dropping an attribution. Any numeric observed input that cannot be represented
exactly in binary64 (including a nonrepresentable large integer or fractional
value) is rejected, rather than silently conflating distinct input values.
Infinities, missing/nonfinite attributions, nonfinite base/prediction,
incomplete feature lists and incompatible axes always fail closed.

## Native additivity, v1 versus explicit v2

The adapter computes base+sum(SHAP) and compares it to the separately supplied
native model output, using caller-selected absolute and relative tolerance
(default 1e-8 each; each bounded to [0, 2e-5] for this engineering prototype).
It never replaces, normalizes or silently rounds the native output.

`receipt.receipt()` contains native prediction, reconstruction, residual,
tolerance and `v1_export_compatible`. The reconstruction and residual in the
immutable receipt must themselves be genuine finite numeric scalars, not booleans.
Ordinary floating-point rounding may
pass explicit bounded tolerances while failing the original strict v1
numeric contract. In that case `to_record()` and `to_contrast_snapshot()`
raise instead of quietly altering output. For adapter-generated v1 contrast
snapshots, the explainer identity includes canonical JSON binding the original
explainer string, ordered output IDs/index and adapter numeric policy, plus the
fixed v1 export tolerance. A changed axis or policy is therefore an explicit
context change and allows only arithmetic-only v1 comparison. Use v2 when
axis/policy incompatibility must force abstention. The v1 APIs and existing CLI
are unchanged.

For a carefully authorized looser bounded numeric policy, explicitly use
the separate Python v2 path:

```python
from shap_local_v2 import describe_v2
relaxed = from_shap_explanation(
    exp, native_prediction=0.600001, feature_ids=["a", "b"],
    model_sha256="a" * 64, reference_sha256="b" * 64,
    explainer="synthetic demonstration", reference_semantics="synthetic",
    row_id="synthetic-row-2", target_id="named-scalar", unit="log_odds",
    abs_tol=2e-5, rel_tol=0,
)
v2 = relaxed.to_local_v2_snapshot()
print(describe_v2(v2)["narrative"])
assert not relaxed.v1_compatible
assert v2["record"]["prediction"] == 0.600001
```

V2 is a distinct `schema_version: 2` local snapshot with ordered complete
feature IDs, explicit output IDs and selected axis, strict provenance fields,
native prediction and a versioned numeric policy/residual receipt. This is not
input to v1 CLI or typed audit. `describe_v2` is a deterministic factual
renderer, not a verification of arbitrary LLM prose. V2 revalidation
recomputes the actual native discrepancy and rejects altered residuals, missing
features, unauthorized tolerances, and nonfinite/overflowed values.
`compare_v2(old,new)` aligns identical unique feature IDs, requires the
same target, unit, class-axis and identical numeric policy, and never silently
mixes v1/v2. Changed model/reference/explainer context is arithmetic-only.
Its native-output delta reconciles as base delta + feature attribution deltas
+ explicitly reported numeric residual component: the residual is not a
feature contribution. Per-snapshot native floating-point residuals and
decimal delta arithmetic are both disclosed instead of hidden. V2 is an
opt-in engineering candidate, not a universal tolerance recommendation;
a caller-provided relative error policy can permit larger absolute residuals
at large scales. Use tighter tolerances appropriate to the model/output.

For drift, `aggregate_drift_snapshot(rows, evaluation_sha256=...)`
aggregates all supplied validated receipts with equal weight and identical
ordered feature/target/axis/unit/model/reference/explainer/tolerance semantics.
Duplicate row IDs and heterogeneous contracts fail. The existing drift
contract's explainer field includes canonical JSON binding the original
explainer string, complete ordered output IDs/index, adapter numeric policy
and identity version. Therefore even separately aggregated snapshots with a
different output axis or policy are incompatible, not silently joined.
The caller must ensure equal
evaluation cohorts, exact fingerprint and no omitted rows; the helper cannot
check the completeness of an external dataset. As elsewhere, descriptive
attribution drift is neither proof of performance change nor causation.

For an optional version-pinned, CPU-only model-backed compatibility replay with independently
queried native outputs, see [the public Wine example](NATIVE_WINE_REPLAY.md).
